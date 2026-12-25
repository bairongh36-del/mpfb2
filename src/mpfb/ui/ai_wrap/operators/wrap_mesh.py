"""Operador principal de AI CC Wrap para envolver una malla externa con topología MPFB 2."""

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from .... import ClassManager
from ....services import LogService
from ....services import ModifierService
from ....services import ObjectService
from ....services import RigService
from ....services import TargetService
from ...mpfboperator import MpfbOperator

_LOG = LogService.get_logger("ai_wrap.operators.wrap_mesh")

_SHRINKWRAP_MOD_NAME = "MPFB_AI_Wrap_Shrinkwrap"
_SMOOTH_MOD_NAME = "MPFB_AI_Wrap_CorrectiveSmooth"
_BAKE_RESOLUTION = 2048


def resolve_wrap_objects(context):
    """Resuelve (basemesh, external_mesh) si la selección cumple los requisitos.

    Requiere exactamente 2 objetos seleccionados: un basemesh válido de MPFB 2 y una
    malla externa (no basemesh) como objeto activo.
    """
    if context is None:
        return None, None

    selected = list(getattr(context, "selected_objects", None) or [])
    if len(selected) != 2:
        return None, None

    active = getattr(context, "active_object", None)
    if active is None or active not in selected:
        return None, None

    if not ObjectService.object_is_any_mesh(active) or ObjectService.object_is_basemesh(active):
        return None, None

    other = selected[0] if selected[1] == active else selected[1]
    if not ObjectService.object_is_any_mesh(other) or not ObjectService.object_is_basemesh(other):
        return None, None

    return other, active


def _get_world_bbox(obj):
    """Calcula los vértices mínimo y máximo del Bounding Box mundial de un objeto."""
    world_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_vec = Vector((
        min(c.x for c in world_corners),
        min(c.y for c in world_corners),
        min(c.z for c in world_corners),
    ))
    max_vec = Vector((
        max(c.x for c in world_corners),
        max(c.y for c in world_corners),
        max(c.z for c in world_corners),
    ))
    return min_vec, max_vec


def _align_external_mesh(context, basemesh, external_mesh):
    """Fase 1: escala la malla externa a la altura Z del basemesh, centra X/Y y alinea pies en Z=0."""
    context.view_layer.update()

    base_min, base_max = _get_world_bbox(basemesh)
    ext_min, ext_max = _get_world_bbox(external_mesh)

    base_height = base_max.z - base_min.z
    ext_height = ext_max.z - ext_min.z

    if base_height <= 1e-6:
        raise ValueError("El basemesh de MPFB 2 tiene altura Z nula o inválida.")
    if ext_height <= 1e-6:
        raise ValueError("La malla externa tiene altura Z nula o inválida.")

    if abs(base_min.z) > 1e-4:
        root = basemesh.parent if basemesh.parent is not None else basemesh
        root.matrix_world = Matrix.Translation((0.0, 0.0, -base_min.z)) @ root.matrix_world
        context.view_layer.update()
        base_min, base_max = _get_world_bbox(basemesh)

    scale_ratio = base_height / ext_height
    external_mesh.matrix_world = Matrix.Scale(scale_ratio, 4) @ external_mesh.matrix_world
    context.view_layer.update()

    ext_min, ext_max = _get_world_bbox(external_mesh)
    base_center_x = (base_min.x + base_max.x) * 0.5
    base_center_y = (base_min.y + base_max.y) * 0.5
    ext_center_x = (ext_min.x + ext_max.x) * 0.5
    ext_center_y = (ext_min.y + ext_max.y) * 0.5

    delta = Vector((base_center_x - ext_center_x, base_center_y - ext_center_y, -ext_min.z))
    external_mesh.matrix_world = Matrix.Translation(delta) @ external_mesh.matrix_world
    context.view_layer.update()


def _snapshot_body_and_helpers(basemesh):
    """Captura índices y coordenadas previas de 'body' y vértices de helpers/JointCubes."""
    body_vg = basemesh.vertex_groups.get("body")
    if body_vg is None:
        return False, [], [], []

    jc_vg = basemesh.vertex_groups.get("JointCubes")
    hg_vg = basemesh.vertex_groups.get("HelperGeometry")
    body_vg_index = body_vg.index
    helper_vg_indices = {vg.index for vg in (jc_vg, hg_vg) if vg is not None}

    body_indices = []
    helper_indices = []
    pre_body_coords = []

    for vertex in basemesh.data.vertices:
        group_ids = {group.group for group in vertex.groups}
        if body_vg_index in group_ids:
            body_indices.append(vertex.index)
            pre_body_coords.append(vertex.co.copy())
        elif helper_vg_indices and not group_ids.isdisjoint(helper_vg_indices):
            helper_indices.append(vertex.index)

    return True, body_indices, helper_indices, pre_body_coords


def _propagate_displacement_to_helpers(basemesh, body_indices, helper_indices, pre_body_coords):
    """Desplaza JointCubes y HelperGeometry mediante promedio ponderado por distancia inversa."""
    if not body_indices or not helper_indices:
        return

    verts = basemesh.data.vertices
    kd = KDTree(len(body_indices))
    displacements = []

    for kd_idx, vert_idx in enumerate(body_indices):
        pre_co = pre_body_coords[kd_idx]
        kd.insert(pre_co, kd_idx)
        displacements.append(verts[vert_idx].co - pre_co)
    kd.balance()

    k = min(16, len(body_indices))
    for helper_idx in helper_indices:
        helper_co = verts[helper_idx].co
        weighted_disp = Vector((0.0, 0.0, 0.0))
        total_weight = 0.0
        for _co, kd_idx, dist in kd.find_n(helper_co, k):
            weight = 1.0 / (dist * dist + 1e-8)
            weighted_disp += displacements[kd_idx] * weight
            total_weight += weight
        if total_weight > 0.0:
            verts[helper_idx].co = helper_co + (weighted_disp / total_weight)

    basemesh.data.update()


def _wrap_and_smooth_basemesh(context, basemesh, external_mesh, shrinkwrap_offset, smooth_iterations):
    """Fase 2: aplica Shrinkwrap y Corrective Smooth preservando los Joint Helpers."""
    if context.active_object is not None and context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    ObjectService.deselect_and_deactivate_all()
    ObjectService.activate_blender_object(basemesh, context=context)

    if basemesh.data.shape_keys and len(basemesh.data.shape_keys.key_blocks) > 0:
        _LOG.info("Baking shape keys on basemesh before applying wrap modifiers")
        TargetService.bake_targets(basemesh)

    has_body_vg, body_indices, helper_indices, pre_body_coords = _snapshot_body_and_helpers(basemesh)
    saved_modifiers = [(mod, mod.show_viewport) for mod in basemesh.modifiers]
    temp_modifier_names = []

    try:
        for mod, _was_visible in saved_modifiers:
            mod.show_viewport = False

        shrinkwrap = ModifierService.create_modifier(
            basemesh, _SHRINKWRAP_MOD_NAME, 'SHRINKWRAP', move_to_top=True
        )
        temp_modifier_names.append(shrinkwrap.name)
        shrinkwrap.wrap_method = 'NEAREST_SURFACEPOINT'
        shrinkwrap.wrap_mode = 'ON_SURFACE'
        shrinkwrap.target = external_mesh
        shrinkwrap.offset = shrinkwrap_offset
        if has_body_vg:
            shrinkwrap.vertex_group = "body"

        smooth = None
        if smooth_iterations > 0:
            shrinkwrap.show_viewport = False
            smooth = ModifierService.create_modifier(
                basemesh, _SMOOTH_MOD_NAME, 'CORRECTIVE_SMOOTH', move_to_top=False
            )
            temp_modifier_names.append(smooth.name)

            with context.temp_override(object=basemesh):
                while basemesh.modifiers.find(smooth.name) > 1:
                    bpy.ops.object.modifier_move_up(modifier=smooth.name)

            smooth.smooth_type = 'LENGTH_WEIGHTED'
            smooth.iterations = smooth_iterations
            smooth.rest_source = 'BIND'
            if has_body_vg:
                smooth.vertex_group = "body"

            with context.temp_override(
                object=basemesh,
                active_object=basemesh,
                selected_objects=[basemesh],
                selected_editable_objects=[basemesh],
            ):
                bpy.ops.object.correctivesmooth_bind(modifier=smooth.name)

            if not smooth.is_bind:
                _LOG.warn("Corrective Smooth bind did not complete; falling back to ORCO rest source")
                smooth.rest_source = 'ORCO'
                smooth.use_only_smooth = True

            shrinkwrap.show_viewport = True

        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(basemesh, context=context)

        apply_order = [shrinkwrap.name]
        if smooth is not None:
            apply_order.append(smooth.name)

        with context.temp_override(
            object=basemesh,
            active_object=basemesh,
            selected_objects=[basemesh],
            selected_editable_objects=[basemesh],
        ):
            for mod_name in apply_order:
                bpy.ops.object.modifier_apply(modifier=mod_name)
                if mod_name in temp_modifier_names:
                    temp_modifier_names.remove(mod_name)

        if has_body_vg:
            _propagate_displacement_to_helpers(basemesh, body_indices, helper_indices, pre_body_coords)
    finally:
        for mod_name in list(temp_modifier_names):
            mod = basemesh.modifiers.get(mod_name)
            if mod is not None:
                basemesh.modifiers.remove(mod)

        for mod, was_visible in saved_modifiers:
            try:
                mod.show_viewport = was_visible
            except ReferenceError:
                pass

    context.view_layer.update()


def _refit_rig_if_present(context, basemesh, operator):
    """Fase 3: detecta un esqueleto asociado y ejecuta RigService.refit_existing_armature."""
    rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    if rig is None:
        return False

    ObjectService.deselect_and_deactivate_all()
    ObjectService.activate_blender_object(basemesh, context=context)
    if basemesh.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    try:
        RigService.refit_existing_armature(rig, basemesh)
        return True
    except ValueError as exc:
        _LOG.warn("Could not refit existing armature", exc)
        if operator is not None:
            operator.report({'WARNING'}, f"No se pudo reajustar el rig automáticamente: {exc}")
        return False


def _bake_diffuse_texture(context, basemesh, external_mesh, shrinkwrap_offset):
    """Fase 4: crea un material con imagen 2048x2048 y hornea el color difuso en Cycles."""
    mesh_data = basemesh.data
    if not mesh_data.uv_layers or len(mesh_data.uv_layers) == 0:
        raise ValueError("El basemesh de MPFB 2 no tiene un mapa UV para recibir el bake.")

    uv_layer = mesh_data.uv_layers.active or mesh_data.uv_layers[0]
    uv_layer.active = True
    uv_layer.active_render = True

    image_name = f"{basemesh.name}_AIWrap_Diffuse"
    bake_image = bpy.data.images.new(
        name=image_name,
        width=_BAKE_RESOLUTION,
        height=_BAKE_RESOLUTION,
        alpha=False,
    )
    bake_image.colorspace_settings.name = 'sRGB'

    mat_name = f"{basemesh.name}_AIWrap_Mat"
    bake_material = bpy.data.materials.new(name=mat_name)
    bake_material.use_nodes = True

    node_tree = bake_material.node_tree
    nodes = node_tree.nodes
    links = node_tree.links
    nodes.clear()

    output_node = nodes.new(type='ShaderNodeOutputMaterial')
    output_node.location = (300, 0)

    principled_node = nodes.new(type='ShaderNodeBsdfPrincipled')
    principled_node.location = (0, 0)
    links.new(principled_node.outputs['BSDF'], output_node.inputs['Surface'])

    tex_node = nodes.new(type='ShaderNodeTexImage')
    tex_node.location = (-350, 0)
    tex_node.image = bake_image
    links.new(tex_node.outputs['Color'], principled_node.inputs['Base Color'])

    for node in nodes:
        node.select = False
    tex_node.select = True
    nodes.active = tex_node

    mesh_data.materials.clear()
    mesh_data.materials.append(bake_material)

    scene = context.scene
    bake_settings = scene.render.bake
    cycles_settings = scene.cycles

    saved_engine = scene.render.engine
    saved_samples = cycles_settings.samples
    has_denoising = hasattr(cycles_settings, "use_denoising")
    saved_denoising = cycles_settings.use_denoising if has_denoising else None

    bake_attrs = [
        "use_pass_direct",
        "use_pass_indirect",
        "use_pass_color",
        "use_selected_to_active",
        "cage_extrusion",
        "max_ray_distance",
        "margin",
        "use_clear",
    ]
    saved_bake = {attr: getattr(bake_settings, attr) for attr in bake_attrs if hasattr(bake_settings, attr)}

    saved_vis = {
        "base_hide_render": basemesh.hide_render,
        "base_hide_viewport": basemesh.hide_viewport,
        "ext_hide_render": external_mesh.hide_render,
        "ext_hide_viewport": external_mesh.hide_viewport,
    }

    try:
        basemesh.hide_render = False
        basemesh.hide_viewport = False
        external_mesh.hide_render = False
        external_mesh.hide_viewport = False

        scene.render.engine = 'CYCLES'
        cycles_settings.samples = 4
        if has_denoising:
            cycles_settings.use_denoising = False

        bake_settings.use_pass_direct = False
        bake_settings.use_pass_indirect = False
        bake_settings.use_pass_color = True
        bake_settings.use_selected_to_active = True
        bake_settings.cage_extrusion = max(abs(shrinkwrap_offset) + 0.05, 0.05)
        bake_settings.max_ray_distance = 0.0
        bake_settings.margin = 16
        bake_settings.use_clear = True

        ObjectService.deselect_and_deactivate_all()
        external_mesh.select_set(True)
        basemesh.select_set(True)
        context.view_layer.objects.active = basemesh

        bpy.ops.object.bake(type='DIFFUSE')

        try:
            bake_image.pack()
        except Exception as exc:
            _LOG.warn("Could not pack baked image into .blend file", exc)
    finally:
        scene.render.engine = saved_engine
        cycles_settings.samples = saved_samples
        if has_denoising:
            cycles_settings.use_denoising = saved_denoising
        for attr, value in saved_bake.items():
            setattr(bake_settings, attr, value)
        basemesh.hide_render = saved_vis["base_hide_render"]
        basemesh.hide_viewport = saved_vis["base_hide_viewport"]
        external_mesh.hide_render = saved_vis["ext_hide_render"]
        external_mesh.hide_viewport = saved_vis["ext_hide_viewport"]

    return bake_image


class MPFB_OT_WrapExternalMeshOperator(MpfbOperator):
    """Envuelve la topología limpia de MPFB 2 sobre una malla externa y reajusta rig y textura."""

    bl_idname = "mpfb.wrap_external_mesh"
    bl_label = "AI CC Wrap"
    bl_description = (
        "Envuelve la topología limpia de MPFB 2 sobre una malla externa, "
        "reajusta el rig y opcionalmente hornea la textura difusa"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        basemesh, external_mesh = resolve_wrap_objects(context)
        return basemesh is not None and external_mesh is not None

    def hardened_execute(self, context):
        _LOG.enter()

        basemesh, external_mesh = resolve_wrap_objects(context)
        if basemesh is None or external_mesh is None:
            self.report(
                {'ERROR'},
                "Selecciona exactamente 2 objetos: primero el basemesh de MPFB 2 y luego la malla externa (activa).",
            )
            return {'CANCELLED'}

        from ..ai_wrap_panel import AI_WRAP_PROPERTIES

        scene = context.scene
        shrinkwrap_offset = AI_WRAP_PROPERTIES.get_value("shrinkwrap_offset", entity_reference=scene)
        smooth_iterations = AI_WRAP_PROPERTIES.get_value("smooth_iterations", entity_reference=scene)
        bake_texture = AI_WRAP_PROPERTIES.get_value("bake_texture", entity_reference=scene)

        if context.active_object is not None and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

        rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
        saved_pose_position = None
        if rig is not None and hasattr(rig.data, "pose_position"):
            saved_pose_position = rig.data.pose_position
            rig.data.pose_position = 'REST'

        rig_refitted = False
        bake_done = False

        try:
            try:
                _align_external_mesh(context, basemesh, external_mesh)
            except Exception as exc:
                _LOG.error("AI CC Wrap Phase 1 (alignment) failed", exc)
                self.report({'ERROR'}, f"Error en Fase 1 (Alineación): {exc}")
                return {'CANCELLED'}

            try:
                _wrap_and_smooth_basemesh(
                    context, basemesh, external_mesh, shrinkwrap_offset, smooth_iterations
                )
            except Exception as exc:
                _LOG.error("AI CC Wrap Phase 2 (wrap & smooth) failed", exc)
                self.report({'ERROR'}, f"Error en Fase 2 (Envoltorio): {exc}")
                return {'CANCELLED'}

            try:
                rig_refitted = _refit_rig_if_present(context, basemesh, self)
            except Exception as exc:
                _LOG.error("AI CC Wrap Phase 3 (rig refit) failed", exc)
                self.report({'ERROR'}, f"Error en Fase 3 (Reajuste de Rig): {exc}")
                return {'CANCELLED'}

            if bake_texture:
                try:
                    _bake_diffuse_texture(context, basemesh, external_mesh, shrinkwrap_offset)
                    bake_done = True
                except Exception as exc:
                    _LOG.error("AI CC Wrap Phase 4 (diffuse bake) failed", exc)
                    self.report({'ERROR'}, f"Error en Fase 4 (Bake de textura): {exc}")
                    return {'CANCELLED'}
        finally:
            if rig is not None and saved_pose_position is not None:
                try:
                    rig.data.pose_position = saved_pose_position
                except ReferenceError:
                    pass

        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(basemesh, context=context)

        summary_parts = [f"AI CC Wrap completado en '{basemesh.name}'"]
        if rig_refitted:
            summary_parts.append("rig reajustado")
        if bake_done:
            summary_parts.append("textura difusa 2048x2048 horneada")

        self.report({'INFO'}, " | ".join(summary_parts))
        return {'FINISHED'}


ClassManager.add_class(MPFB_OT_WrapExternalMeshOperator)
