"""Operador principal de AI Wearable Outfit para convertir mallas externas en ropa animable."""

import math

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .... import ClassManager
from ....entities.objectproperties import GeneralObjectProperties
from ....services import LogService
from ....services import ModifierService
from ....services import ObjectService
from ....services import RigService
from ....services import TargetService
from ....services import UiService
from ...mpfboperator import MpfbOperator

_LOG = LogService.get_logger("ai_outfit.operators.convert_outfit")

_REMESH_MOD_NAME = "MPFB_AI_Outfit_VoxelRemesh"
_UV_TRANSFER_MOD_NAME = "MPFB_AI_Outfit_UVTransfer"
_SHRINKWRAP_MOD_NAME = "MPFB_AI_Outfit_Shrinkwrap"
_DATA_TRANSFER_MOD_NAME = "MPFB_AI_Outfit_DataTransfer"
_MASK_PREFIX = "Hide_Outfit_"

_EXCLUDED_VGROUP_NAMES = frozenset({
    "body",
    "HelperGeometry",
    "JointCubes",
    "Left",
    "Mid",
    "Right",
    "Delete",
})
_EXCLUDED_VGROUP_PREFIXES = ("joint-", "helper-", _MASK_PREFIX)


def resolve_outfit_objects(context):
    """Resuelve (basemesh, outfit_mesh) si la selección cumple los requisitos.

    Requiere exactamente 2 objetos seleccionados: un basemesh válido de MPFB 2 y una
    malla de prenda externa (no basemesh) como objeto activo.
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


def _sanitize_mask_name(outfit_name):
    """Genera un nombre válido de Vertex Group / modificador Mask bajo el límite de 63 caracteres."""
    safe_name = UiService.as_valid_identifier(outfit_name)
    return f"{_MASK_PREFIX}{safe_name}"[:UiService.MAX_IDENTIFIER_LENGTH]


def _safe_invert(matrix):
    """Invierte una matriz usando inverted_safe() cuando está disponible."""
    if hasattr(matrix, "inverted_safe"):
        return matrix.inverted_safe()
    return matrix.inverted()


def _prepare_basemesh_modifiers(basemesh):
    """Desactiva temporalmente máscaras previas y modificadores Armature del basemesh.

    Mantiene activo el modificador 'Hide helpers' (MASK positivo sobre 'body') para
    exponer la superficie limpia y sin pose a Shrinkwrap, Data Transfer y Smart Mask.
    """
    saved_modifiers = []
    for mod in basemesh.modifiers:
        is_hide_helpers = (
            mod.type == 'MASK'
            and getattr(mod, "vertex_group", "") == "body"
            and not getattr(mod, "invert_vertex_group", False)
        )
        if mod.type == 'ARMATURE' or (mod.type == 'MASK' and not is_hide_helpers):
            saved_modifiers.append((mod, mod.show_viewport))
            mod.show_viewport = False
    return saved_modifiers


def _restore_modifiers(saved_modifiers):
    """Restaura la visibilidad de viewport de modificadores guardados previamente."""
    for mod, was_visible in saved_modifiers:
        try:
            mod.show_viewport = was_visible
        except ReferenceError:
            pass


def _estimate_voxel_size(outfit_mesh, target_faces):
    """Estima un tamaño de vóxel razonable a partir del área del bounding box mundial."""
    world_corners = [outfit_mesh.matrix_world @ Vector(corner) for corner in outfit_mesh.bound_box]
    dx = max(c.x for c in world_corners) - min(c.x for c in world_corners)
    dy = max(c.y for c in world_corners) - min(c.y for c in world_corners)
    dz = max(c.z for c in world_corners) - min(c.z for c in world_corners)
    approx_area = 2.0 * (dx * dy + dy * dz + dz * dx)
    if approx_area <= 1e-8:
        return 0.01
    return max(math.sqrt(approx_area / max(int(target_faces), 100)), 0.002)


def _remesh_outfit(context, outfit_mesh, target_faces, operator):
    """Fase 1: retopología QuadriFlow opcional con respaldo Voxel Remesh y preservación de UVs."""
    if context.active_object is not None and context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    if outfit_mesh.data.shape_keys and len(outfit_mesh.data.shape_keys.key_blocks) > 0:
        _LOG.info("Baking shape keys on outfit before remeshing")
        TargetService.bake_targets(outfit_mesh)

    has_original_uvs = bool(outfit_mesh.data.uv_layers and len(outfit_mesh.data.uv_layers) > 0)
    active_uv_name = None
    uv_backup = None
    backup_mesh = None
    temp_modifier_names = []

    if has_original_uvs:
        active_uv = outfit_mesh.data.uv_layers.active or outfit_mesh.data.uv_layers[0]
        active_uv_name = active_uv.name
        uv_backup = outfit_mesh.copy()
        backup_mesh = outfit_mesh.data.copy()
        uv_backup.data = backup_mesh
        uv_backup.name = f"{outfit_mesh.name}_UVBackup"
        context.scene.collection.objects.link(uv_backup)

    try:
        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(outfit_mesh, context=context)

        quadriflow_succeeded = False
        try:
            with context.temp_override(
                object=outfit_mesh,
                active_object=outfit_mesh,
                selected_objects=[outfit_mesh],
                selected_editable_objects=[outfit_mesh],
            ):
                result = bpy.ops.object.quadriflow_remesh(
                    mode='FACES',
                    target_faces=int(target_faces),
                    use_preserve_sharp=False,
                    use_preserve_boundary=True,
                    use_mesh_symmetry=False,
                    smooth_normals=True,
                )
            quadriflow_succeeded = ('FINISHED' in result)
        except RuntimeError as exc:
            _LOG.warn("QuadriFlow remesh failed; falling back to Voxel Remesh", exc)

        if not quadriflow_succeeded:
            voxel_size = _estimate_voxel_size(outfit_mesh, target_faces)
            remesh_mod = ModifierService.create_modifier(
                outfit_mesh, _REMESH_MOD_NAME, 'REMESH', move_to_top=True
            )
            temp_modifier_names.append(remesh_mod.name)
            remesh_mod.mode = 'VOXEL'
            remesh_mod.voxel_size = voxel_size
            remesh_mod.use_smooth_shade = True

            with context.temp_override(
                object=outfit_mesh,
                active_object=outfit_mesh,
                selected_objects=[outfit_mesh],
                selected_editable_objects=[outfit_mesh],
            ):
                bpy.ops.object.modifier_apply(modifier=remesh_mod.name)
            temp_modifier_names.remove(remesh_mod.name)

            if operator is not None:
                operator.report(
                    {'WARNING'},
                    f"QuadriFlow no pudo procesar la malla (posible geometría no manifold); "
                    f"se aplicó Voxel Remesh (voxel_size={voxel_size:.4f}).",
                )

        if uv_backup is not None:
            if not outfit_mesh.data.uv_layers or len(outfit_mesh.data.uv_layers) == 0:
                outfit_mesh.data.uv_layers.new(name=active_uv_name or "UVMap")

            uv_mod = ModifierService.create_modifier(
                outfit_mesh, _UV_TRANSFER_MOD_NAME, 'DATA_TRANSFER', move_to_top=True
            )
            temp_modifier_names.append(uv_mod.name)
            uv_mod.object = uv_backup
            uv_mod.use_loop_data = True
            uv_mod.data_types_loops = {'UV'}
            uv_mod.loop_mapping = 'POLYINTERP_NEAREST'
            uv_mod.layers_uv_select_src = 'ALL'
            uv_mod.layers_uv_select_dst = 'NAME'

            with context.temp_override(
                object=outfit_mesh,
                active_object=outfit_mesh,
                selected_objects=[outfit_mesh],
                selected_editable_objects=[outfit_mesh],
            ):
                bpy.ops.object.datalayout_transfer(modifier=uv_mod.name)
                bpy.ops.object.modifier_apply(modifier=uv_mod.name)
            temp_modifier_names.remove(uv_mod.name)
        else:
            if not outfit_mesh.data.uv_layers or len(outfit_mesh.data.uv_layers) == 0:
                outfit_mesh.data.uv_layers.new(name="UVMap")
            try:
                ObjectService.deselect_and_deactivate_all()
                ObjectService.activate_blender_object(outfit_mesh, context=context)
                bpy.ops.object.mode_set(mode='EDIT', toggle=False)
                bpy.ops.mesh.select_all(action='SELECT')
                bpy.ops.uv.smart_project()
            except Exception as exc:
                _LOG.warn("Could not auto-project UVs after remesh", exc)
            finally:
                if outfit_mesh.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT', toggle=False)
    finally:
        for mod_name in list(temp_modifier_names):
            mod = outfit_mesh.modifiers.get(mod_name)
            if mod is not None:
                outfit_mesh.modifiers.remove(mod)

        if uv_backup is not None:
            bpy.data.objects.remove(uv_backup, do_unlink=True)
        if backup_mesh is not None and backup_mesh.users == 0:
            bpy.data.meshes.remove(backup_mesh)

    context.view_layer.update()


def _apply_surface_offset(context, basemesh, outfit_mesh, surface_offset):
    """Fase 2: aplica Shrinkwrap en modo OUTSIDE_SURFACE para evitar penetraciones iniciales."""
    if context.active_object is not None and context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    if outfit_mesh.data.shape_keys and len(outfit_mesh.data.shape_keys.key_blocks) > 0:
        _LOG.info("Baking shape keys on outfit before surface offset")
        TargetService.bake_targets(outfit_mesh)

    saved_modifiers = [(mod, mod.show_viewport) for mod in outfit_mesh.modifiers]
    temp_modifier_names = []

    try:
        for mod, _was_visible in saved_modifiers:
            mod.show_viewport = False

        shrinkwrap = ModifierService.create_modifier(
            outfit_mesh, _SHRINKWRAP_MOD_NAME, 'SHRINKWRAP', move_to_top=True
        )
        temp_modifier_names.append(shrinkwrap.name)
        shrinkwrap.wrap_method = 'NEAREST_SURFACEPOINT'
        shrinkwrap.wrap_mode = 'OUTSIDE_SURFACE'
        shrinkwrap.target = basemesh
        shrinkwrap.offset = surface_offset

        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(outfit_mesh, context=context)

        with context.temp_override(
            object=outfit_mesh,
            active_object=outfit_mesh,
            selected_objects=[outfit_mesh],
            selected_editable_objects=[outfit_mesh],
        ):
            bpy.ops.object.modifier_apply(modifier=shrinkwrap.name)
        temp_modifier_names.remove(shrinkwrap.name)
    finally:
        for mod_name in list(temp_modifier_names):
            mod = outfit_mesh.modifiers.get(mod_name)
            if mod is not None:
                outfit_mesh.modifiers.remove(mod)
        _restore_modifiers(saved_modifiers)

    context.view_layer.update()


def _transfer_skin_weights(context, basemesh, outfit_mesh):
    """Fase 3: limpia grupos previos y transfiere pesos del basemesh mediante Data Transfer."""
    if context.active_object is not None and context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    outfit_mesh.vertex_groups.clear()

    saved_modifiers = [(mod, mod.show_viewport) for mod in outfit_mesh.modifiers]
    temp_modifier_names = []

    try:
        for mod, _was_visible in saved_modifiers:
            mod.show_viewport = False

        dt_mod = ModifierService.create_modifier(
            outfit_mesh, _DATA_TRANSFER_MOD_NAME, 'DATA_TRANSFER', move_to_top=True
        )
        temp_modifier_names.append(dt_mod.name)
        dt_mod.object = basemesh
        dt_mod.use_vert_data = True
        dt_mod.data_types_verts = {'VGROUP_WEIGHTS'}
        dt_mod.vert_mapping = 'POLYINTERP_NEAREST'
        dt_mod.layers_vgroup_select_src = 'ALL'
        dt_mod.layers_vgroup_select_dst = 'NAME'

        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(outfit_mesh, context=context)

        with context.temp_override(
            object=outfit_mesh,
            active_object=outfit_mesh,
            selected_objects=[outfit_mesh],
            selected_editable_objects=[outfit_mesh],
        ):
            bpy.ops.object.datalayout_transfer(modifier=dt_mod.name)
            bpy.ops.object.modifier_apply(modifier=dt_mod.name)
        temp_modifier_names.remove(dt_mod.name)

        for vgroup in list(outfit_mesh.vertex_groups):
            vg_name = vgroup.name
            if vg_name in _EXCLUDED_VGROUP_NAMES or vg_name.startswith(_EXCLUDED_VGROUP_PREFIXES):
                outfit_mesh.vertex_groups.remove(vgroup)
    finally:
        for mod_name in list(temp_modifier_names):
            mod = outfit_mesh.modifiers.get(mod_name)
            if mod is not None:
                outfit_mesh.modifiers.remove(mod)
        _restore_modifiers(saved_modifiers)

    context.view_layer.update()


def _parent_to_rig(basemesh, outfit_mesh, operator):
    """Fase 4: marca la prenda como Clothes, la emparenta al Skeleton y añade Armature."""
    GeneralObjectProperties.set_value("object_type", "Clothes", entity_reference=outfit_mesh)

    rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    if rig is None:
        if operator is not None:
            operator.report(
                {'WARNING'},
                "El basemesh no tiene un esqueleto asociado; se omitió el emparentamiento y el modificador Armature.",
            )
        return False

    world_matrix = outfit_mesh.matrix_world.copy()
    outfit_mesh.parent = rig
    outfit_mesh.matrix_parent_inverse = _safe_invert(rig.matrix_world)
    outfit_mesh.matrix_world = world_matrix

    RigService.ensure_armature_modifier(outfit_mesh, rig, move_to_top=True)
    return True


def _apply_smart_mask(context, basemesh, outfit_mesh, mask_threshold):
    """Fase 5: detecta piel cubierta mediante BVHTree y añade un Mask invertido en el basemesh."""
    context.view_layer.update()
    depsgraph = context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(outfit_mesh, depsgraph)

    base_mat = basemesh.matrix_world
    base_normal_mat = _safe_invert(base_mat.to_3x3()).transposed()
    outfit_mat = outfit_mesh.matrix_world
    outfit_inv = _safe_invert(outfit_mat)
    outfit_normal_mat = _safe_invert(outfit_mat.to_3x3()).transposed()
    to_outfit = outfit_inv @ base_mat
    to_outfit_dir = outfit_inv.to_3x3() @ base_mat.to_3x3()

    mesh_data = basemesh.data
    body_vg = basemesh.vertex_groups.get("body")
    if body_vg is not None:
        body_vg_index = body_vg.index
        target_indices = [
            v.index for v in mesh_data.vertices
            if any(group.group == body_vg_index for group in v.groups)
        ]
    else:
        target_indices = [v.index for v in mesh_data.vertices]

    verts = mesh_data.vertices
    covered_set = set()
    ray_limit = mask_threshold * 2.5

    for v_idx in target_indices:
        vertex = verts[v_idx]
        world_p = base_mat @ vertex.co
        p_local = to_outfit @ vertex.co

        loc, _norm, _idx, _dist_local = bvh.find_nearest(p_local)
        if loc is not None and (outfit_mat @ loc - world_p).length <= mask_threshold:
            covered_set.add(v_idx)
            continue

        world_n = base_normal_mat @ vertex.normal
        n_local = to_outfit_dir @ vertex.normal
        if world_n.length <= 1e-8 or n_local.length <= 1e-8:
            continue

        world_n_norm = world_n.normalized()
        n_local_norm = n_local.normalized()
        hit_loc, hit_norm, _hit_idx, _hit_dist = bvh.ray_cast(p_local + n_local_norm * 1e-4, n_local_norm)
        if hit_loc is not None and hit_norm is not None:
            if (outfit_mat @ hit_loc - world_p).length <= ray_limit:
                hit_world_n = outfit_normal_mat @ hit_norm
                if hit_world_n.length > 1e-8 and hit_world_n.normalized().dot(world_n_norm) > 0.25:
                    covered_set.add(v_idx)

    if not covered_set:
        return 0

    # Erosión conservadora O(F): excluir bordes parcialmente cubiertos para evitar huecos visibles
    border_verts = set()
    for poly in mesh_data.polygons:
        poly_verts = poly.vertices
        has_covered = False
        has_uncovered = False
        for v_idx in poly_verts:
            if v_idx in covered_set:
                has_covered = True
            else:
                has_uncovered = True
            if has_covered and has_uncovered:
                border_verts.update(poly_verts)
                break

    covered_indices = sorted(covered_set - border_verts)
    if not covered_indices:
        return 0

    mask_name = _sanitize_mask_name(outfit_mesh.name)
    if mask_name in basemesh.vertex_groups:
        basemesh.vertex_groups.remove(basemesh.vertex_groups[mask_name])

    mask_group = basemesh.vertex_groups.new(name=mask_name)
    mask_group.add(covered_indices, 1.0, 'REPLACE')

    mask_mod = None
    for mod in basemesh.modifiers:
        if mod.type == 'MASK' and getattr(mod, "vertex_group", "") == mask_name:
            mask_mod = mod
            break

    if mask_mod is None:
        mask_mod = basemesh.modifiers.new(name=mask_name, type='MASK')

    mask_mod.vertex_group = mask_name
    mask_mod.invert_vertex_group = True
    mask_mod.show_in_editmode = True
    mask_mod.show_on_cage = True

    return len(covered_indices)


class MPFB_OT_ConvertToWearableOutfitOperator(MpfbOperator):
    """Convierte una malla externa en ropa adaptable animable para un humano de MPFB 2."""

    bl_idname = "mpfb.convert_to_wearable_outfit"
    bl_label = "Convertir a Ropa Adaptable"
    bl_description = (
        "Convierte una malla externa en ropa adaptable animable para MPFB 2 "
        "con retopología opcional, ajuste anti-colisión, transferencia de pesos, rig y Smart Mask"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        basemesh, outfit_mesh = resolve_outfit_objects(context)
        return basemesh is not None and outfit_mesh is not None

    def hardened_execute(self, context):
        _LOG.enter()

        basemesh, outfit_mesh = resolve_outfit_objects(context)
        if basemesh is None or outfit_mesh is None:
            self.report(
                {'ERROR'},
                "Selecciona exactamente 2 objetos: primero el basemesh de MPFB 2 y luego la prenda externa (activa).",
            )
            return {'CANCELLED'}

        from ..ai_outfit_panel import AI_OUTFIT_PROPERTIES

        scene = context.scene
        enable_remesh = bool(AI_OUTFIT_PROPERTIES.get_value("enable_remesh", entity_reference=scene))
        remesh_faces = int(AI_OUTFIT_PROPERTIES.get_value("remesh_faces", entity_reference=scene))
        surface_offset = float(AI_OUTFIT_PROPERTIES.get_value("surface_offset", entity_reference=scene))
        enable_smart_mask = bool(AI_OUTFIT_PROPERTIES.get_value("enable_smart_mask", entity_reference=scene))
        mask_threshold = float(AI_OUTFIT_PROPERTIES.get_value("mask_threshold", entity_reference=scene))

        if context.active_object is not None and context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

        rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
        saved_pose_position = None
        if rig is not None and hasattr(rig.data, "pose_position"):
            saved_pose_position = rig.data.pose_position
            rig.data.pose_position = 'REST'

        saved_basemesh_mods = _prepare_basemesh_modifiers(basemesh)
        rig_linked = False
        hidden_verts = 0

        try:
            if enable_remesh:
                try:
                    _remesh_outfit(context, outfit_mesh, remesh_faces, self)
                except Exception as exc:
                    _LOG.error("AI Wearable Outfit Phase 1 (remesh) failed", exc)
                    self.report({'ERROR'}, f"Error en Fase 1 (Retopología): {exc}")
                    return {'CANCELLED'}

            try:
                _apply_surface_offset(context, basemesh, outfit_mesh, surface_offset)
            except Exception as exc:
                _LOG.error("AI Wearable Outfit Phase 2 (surface offset) failed", exc)
                self.report({'ERROR'}, f"Error en Fase 2 (Ajuste de superficie): {exc}")
                return {'CANCELLED'}

            try:
                _transfer_skin_weights(context, basemesh, outfit_mesh)
            except Exception as exc:
                _LOG.error("AI Wearable Outfit Phase 3 (weight transfer) failed", exc)
                self.report({'ERROR'}, f"Error en Fase 3 (Transferencia de pesos): {exc}")
                return {'CANCELLED'}

            try:
                rig_linked = _parent_to_rig(basemesh, outfit_mesh, self)
            except Exception as exc:
                _LOG.error("AI Wearable Outfit Phase 4 (rig parenting) failed", exc)
                self.report({'ERROR'}, f"Error en Fase 4 (Emparentamiento al rig): {exc}")
                return {'CANCELLED'}

            if enable_smart_mask:
                try:
                    hidden_verts = _apply_smart_mask(context, basemesh, outfit_mesh, mask_threshold)
                except Exception as exc:
                    _LOG.error("AI Wearable Outfit Phase 5 (smart mask) failed", exc)
                    self.report({'ERROR'}, f"Error en Fase 5 (Smart Mask): {exc}")
                    return {'CANCELLED'}
        finally:
            _restore_modifiers(saved_basemesh_mods)
            if rig is not None and saved_pose_position is not None:
                try:
                    rig.data.pose_position = saved_pose_position
                except ReferenceError:
                    pass

        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(outfit_mesh, context=context)

        summary_parts = [f"Prenda '{outfit_mesh.name}' convertida a ropa adaptable"]
        if enable_remesh:
            summary_parts.append("retopología aplicada")
        if rig_linked:
            summary_parts.append("vinculada al rig")
        if enable_smart_mask:
            summary_parts.append(f"Smart Mask ({hidden_verts} vértices ocultos)")

        self.report({'INFO'}, " | ".join(summary_parts))
        return {'FINISHED'}


ClassManager.add_class(MPFB_OT_ConvertToWearableOutfitOperator)
