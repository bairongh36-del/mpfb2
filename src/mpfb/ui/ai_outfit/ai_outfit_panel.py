"""Panel de interfaz de usuario para AI Wearable Outfit."""

import os

from ... import ClassManager
from ...services import LogService
from ...services import SceneConfigSet
from ...services import UiService
from ..abstractpanel import Abstract_Panel

_LOG = LogService.get_logger("ui.ai_outfit_panel")

_LOC = os.path.dirname(__file__)
AI_OUTFIT_PROPERTIES_DIR = os.path.join(_LOC, "properties")
AI_OUTFIT_PROPERTIES = SceneConfigSet.from_definitions_in_json_directory(AI_OUTFIT_PROPERTIES_DIR, prefix="AIO_")


class MPFB_PT_Ai_Outfit_Panel(Abstract_Panel):
    """Panel para convertir prendas externas en ropa adaptable animable sobre MPFB 2."""

    bl_label = "AI Wearable Outfit"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = UiService.get_value("OPERATIONSCATEGORY")
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 86

    def draw(self, context):
        """Dibuja instrucciones, controles de retopología, ajuste, Smart Mask y botón de ejecución."""
        _LOG.enter()

        layout = self.layout
        scene = context.scene

        info_box = self.create_box(layout, "Instrucciones")
        info_box.label(text="Selecciona el humano MPFB y luego la prenda externa (activa)", icon='INFO')

        from .operators.convert_outfit import resolve_outfit_objects
        basemesh, outfit_mesh = resolve_outfit_objects(context)
        if basemesh is not None and outfit_mesh is not None:
            info_box.label(text=f"Basemesh: {basemesh.name}", icon='CHECKMARK')
            info_box.label(text=f"Prenda: {outfit_mesh.name}", icon='CHECKMARK')
        else:
            info_box.label(text="Selección requerida: 2 mallas (prenda activa)", icon='ERROR')

        remesh_box = self.create_box(layout, "Retopología (Opcional)")
        AI_OUTFIT_PROPERTIES.draw_properties(scene, remesh_box, ["enable_remesh"])
        remesh_sub = remesh_box.column()
        remesh_sub.enabled = bool(AI_OUTFIT_PROPERTIES.get_value("enable_remesh", entity_reference=scene))
        AI_OUTFIT_PROPERTIES.draw_properties(scene, remesh_sub, ["remesh_faces"], slider=True)

        surface_box = self.create_box(layout, "Ajuste de Superficie")
        AI_OUTFIT_PROPERTIES.draw_properties(scene, surface_box, ["surface_offset"], slider=True)

        mask_box = self.create_box(layout, "Smart Outfit Layering")
        AI_OUTFIT_PROPERTIES.draw_properties(scene, mask_box, ["enable_smart_mask"])
        mask_sub = mask_box.column()
        mask_sub.enabled = bool(AI_OUTFIT_PROPERTIES.get_value("enable_smart_mask", entity_reference=scene))
        AI_OUTFIT_PROPERTIES.draw_properties(scene, mask_sub, ["mask_threshold"], slider=True)

        row = layout.row()
        row.scale_y = 1.3
        row.operator("mpfb.convert_to_wearable_outfit", text="Convertir a Ropa Adaptable", icon='MOD_CLOTH')


ClassManager.add_class(MPFB_PT_Ai_Outfit_Panel)
