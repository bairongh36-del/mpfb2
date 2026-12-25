"""Panel de interfaz de usuario para AI 3D Generator."""

from ... import ClassManager
from ...services import LogService
from ...services import UiService
from ..abstractpanel import Abstract_Panel
from .ai_generator_properties import AI_GENERATOR_PROPERTIES

_LOG = LogService.get_logger("ui.ai_generator_panel")


class MPFB_PT_Ai_Generator_Panel(Abstract_Panel):
    """Panel para generar modelos 3D con IA (Meshy / Tripo) sin bloquear la UI."""

    bl_label = "AI 3D Generator"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = UiService.get_value("OPERATIONSCATEGORY")
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 84

    def draw(self, context):
        """Dibuja selector de proveedor, API key, modo, prompt/imagen, estado y botones."""
        _LOG.enter()

        layout = self.layout
        scene = context.scene

        from .operators.generate_3d import is_generation_running

        is_running = is_generation_running() or bool(
            AI_GENERATOR_PROPERTIES.get_value("is_generating", False, entity_reference=scene)
        )
        provider = AI_GENERATOR_PROPERTIES.get_value("provider", "MESHY", entity_reference=scene)
        mode = AI_GENERATOR_PROPERTIES.get_value("generation_mode", "TEXT_TO_3D", entity_reference=scene)
        asset_type = AI_GENERATOR_PROPERTIES.get_value("asset_type", "CHARACTER", entity_reference=scene)
        status_text = AI_GENERATOR_PROPERTIES.get_value("status", "En espera", entity_reference=scene)
        last_error = AI_GENERATOR_PROPERTIES.get_value("last_error", "", entity_reference=scene)

        auth_box = self.create_box(layout, "Proveedor y Credenciales")
        AI_GENERATOR_PROPERTIES.draw_property(scene, auth_box, "provider")
        if provider == "TRIPO":
            AI_GENERATOR_PROPERTIES.draw_property(scene, auth_box, "tripo_api_key")
        else:
            AI_GENERATOR_PROPERTIES.draw_property(scene, auth_box, "meshy_api_key")

        cfg_box = self.create_box(layout, "Configuración")
        AI_GENERATOR_PROPERTIES.draw_property(scene, cfg_box, "generation_mode")
        AI_GENERATOR_PROPERTIES.draw_property(scene, cfg_box, "asset_type")
        if asset_type == "CHARACTER" and mode == "TEXT_TO_3D":
            cfg_box.label(text="Pose en A/T añadida automáticamente para CC Wrap", icon='INFO')

        if mode == "TEXT_TO_3D":
            AI_GENERATOR_PROPERTIES.draw_property(scene, cfg_box, "prompt")
        else:
            AI_GENERATOR_PROPERTIES.draw_property(scene, cfg_box, "image_path")

        status_box = self.create_box(layout, "Estado")
        if is_running:
            status_icon = 'TIME'
        elif last_error:
            status_icon = 'ERROR'
        else:
            status_icon = 'INFO'
        status_box.label(text=str(status_text or "En espera"), icon=status_icon)

        if is_running:
            prog_row = status_box.row()
            prog_row.enabled = False
            AI_GENERATOR_PROPERTIES.draw_property(scene, prog_row, "progress", slider=True)

        if last_error:
            err_row = status_box.row()
            err_row.alert = True
            err_row.label(text=str(last_error), icon='ERROR')

        btn_row = layout.row()
        btn_row.scale_y = 1.3
        btn_row.enabled = not is_running
        btn_row.operator("mpfb.generate_3d_model", text="Generar Modelo 3D", icon='MESH_MONKEY')

        if is_running:
            cancel_row = layout.row()
            cancel_row.operator("mpfb.cancel_ai_generation", text="Cancelar Generación", icon='CANCEL')


ClassManager.add_class(MPFB_PT_Ai_Generator_Panel)
