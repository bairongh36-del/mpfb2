"""Panel de interfaz de usuario para AI CC Wrap."""

import os

from ... import ClassManager
from ...services import LogService
from ...services import SceneConfigSet
from ...services import UiService
from ..abstractpanel import Abstract_Panel

_LOG = LogService.get_logger("ui.ai_wrap_panel")

_LOC = os.path.dirname(__file__)
AI_WRAP_PROPERTIES_DIR = os.path.join(_LOC, "properties")
AI_WRAP_PROPERTIES = SceneConfigSet.from_definitions_in_json_directory(AI_WRAP_PROPERTIES_DIR, prefix="AIW_")


class MPFB_PT_Ai_Wrap_Panel(Abstract_Panel):
    """Panel para envolver la topología base de MPFB 2 sobre una malla externa."""

    bl_label = "AI CC Wrap"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = UiService.get_value("OPERATIONSCATEGORY")
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 85

    def draw(self, context):
        """Dibuja las instrucciones, parámetros y botón de ejecución del flujo AI CC Wrap."""
        _LOG.enter()

        layout = self.layout
        scene = context.scene

        info_box = self.create_box(layout, "Instrucciones")
        info_box.label(text="Selecciona el humano MPFB y luego la malla externa", icon='INFO')

        from .operators.wrap_mesh import resolve_wrap_objects
        basemesh, external_mesh = resolve_wrap_objects(context)
        if basemesh is not None and external_mesh is not None:
            info_box.label(text=f"Basemesh: {basemesh.name}", icon='CHECKMARK')
            info_box.label(text=f"Malla externa: {external_mesh.name}", icon='CHECKMARK')
        else:
            info_box.label(text="Selección requerida: 2 mallas (externa activa)", icon='ERROR')

        params_box = self.create_box(layout, "Parámetros")
        AI_WRAP_PROPERTIES.draw_properties(
            scene,
            params_box,
            ["shrinkwrap_offset", "smooth_iterations", "bake_texture"]
        )

        row = layout.row()
        row.scale_y = 1.3
        row.operator("mpfb.wrap_external_mesh", text="Ejecutar AI CC Wrap", icon='MOD_SHRINKWRAP')


ClassManager.add_class(MPFB_PT_Ai_Wrap_Panel)
