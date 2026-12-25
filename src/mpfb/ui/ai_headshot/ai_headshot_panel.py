"""Panel de interfaz de usuario para AI Headshot CPU (MICA ONNX + MediaPipe)."""

from ... import ClassManager
from ...services import LogService
from ...services import UiService
from ..abstractpanel import Abstract_Panel
from .ai_headshot_properties import (
    AI_HEADSHOT_PROPERTIES,
    FLAME_MODEL_FILENAME,
    MICA_MODEL_FILENAME,
    get_hair_model_status,
    get_models_status,
)
from .operators.generate_hair import is_downloading_hair_model
from .operators.install_deps import get_deps_status, is_installing_deps

_LOG = LogService.get_logger("ui.ai_headshot_panel")


class MPFB_PT_Ai_Headshot_Panel(Abstract_Panel):
    """Panel para reconstrucción facial métrica en CPU con MICA ONNX y MediaPipe."""

    bl_label = "AI Headshot CPU"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = UiService.get_value("OPERATIONSCATEGORY")
    bl_options = {'DEFAULT_CLOSED'}
    bl_order = 87

    def draw(self, context):
        """Dibuja el selector de motor, estado de modelos/dependencias y controles."""
        _LOG.enter()

        layout = self.layout
        scene = context.scene

        models = get_models_status()
        hair_model = get_hair_model_status()
        downloading_hair = is_downloading_hair_model()
        deps = get_deps_status()
        installing = is_installing_deps()
        status_text = str(AI_HEADSHOT_PROPERTIES.get_value("status", "Listo", entity_reference=scene) or "Listo")
        last_error = str(AI_HEADSHOT_PROPERTIES.get_value("last_error", "", entity_reference=scene) or "")

        engine_box = self.create_box(layout, "Motor de Reconstrucción (CPU)")
        AI_HEADSHOT_PROPERTIES.draw_property(scene, engine_box, "engine")

        if models["ready"]:
            engine_box.label(text="Modelos MICA y FLAME detectados (CPU listo)", icon='CHECKMARK')
        else:
            warn_box = layout.box()
            warn_box.alert = True
            warn_box.label(text="Faltan archivos del modelo MICA:", icon='ERROR')
            if not models["has_mica"]:
                warn_box.label(text=f"• {MICA_MODEL_FILENAME}")
            if not models["has_flame"]:
                warn_box.label(text=f"• {FLAME_MODEL_FILENAME}")
            warn_box.label(text="Colócalos en src/mpfb/ui/ai_headshot/models/")
            warn_box.label(text="Generar en terminal:", icon='CONSOLE')
            warn_box.label(text="python tools/prepare_mica/build_models.py --flame-pkl <ruta>")

        btn_col = engine_box.column(align=True)
        btn_col.operator(
            "mpfb.verify_headshot_models",
            text="Verificar Modelos",
            icon='CHECKMARK',
        )
        btn_col.operator(
            "mpfb.open_headshot_models_folder",
            text="Abrir carpeta de modelos",
            icon='FILE_FOLDER',
        )

        if not deps["all_installed"] or installing:
            dep_box = layout.box()
            if installing:
                dep_box.label(text="Instalando dependencias CPU...", icon='TIME')
            else:
                dep_box.label(text=f"Faltan paquetes: {', '.join(deps['missing'])}", icon='INFO')
            btn = dep_box.row()
            btn.enabled = not installing
            btn.operator("mpfb.install_headshot_deps", text="Instalar Dependencias CPU", icon='IMPORT')

        cfg_box = self.create_box(layout, "Fotografía y Ajustes")
        AI_HEADSHOT_PROPERTIES.draw_property(scene, cfg_box, "image_path")
        AI_HEADSHOT_PROPERTIES.draw_property(scene, cfg_box, "identity_intensity", slider=True)
        AI_HEADSHOT_PROPERTIES.draw_property(scene, cfg_box, "smooth_iterations", slider=True)
        AI_HEADSHOT_PROPERTIES.draw_property(scene, cfg_box, "project_texture")

        hair_box = self.create_box(layout, "Cabello 3D (CPU)")
        AI_HEADSHOT_PROPERTIES.draw_property(scene, hair_box, "generate_hair")
        AI_HEADSHOT_PROPERTIES.draw_property(scene, hair_box, "hair_density", slider=True)
        AI_HEADSHOT_PROPERTIES.draw_property(scene, hair_box, "hair_thickness", slider=True)
        AI_HEADSHOT_PROPERTIES.draw_property(scene, hair_box, "hair_use_color_override")
        if bool(AI_HEADSHOT_PROPERTIES.get_value("hair_use_color_override", False, entity_reference=scene)):
            AI_HEADSHOT_PROPERTIES.draw_property(scene, hair_box, "hair_color_override")

        if hair_model["ready"]:
            hair_box.label(text="Modelo segmentador listo", icon='CHECKMARK')
        elif downloading_hair:
            hair_box.label(text="Descargando hair_segmenter.tflite...", icon='TIME')
        else:
            hair_box.label(text="Descarga automática en 1.er uso / respaldo activo", icon='INFO')

        hair_row = hair_box.row()
        hair_row.operator(
            "mpfb.generate_hair",
            text="Generar Cabello desde Foto",
            icon='CURVES_DATA',
        )

        if last_error or status_text != "Listo":
            st_box = self.create_box(layout, "Estado")
            st_box.label(text=status_text, icon='ERROR' if last_error else 'INFO')
            if last_error:
                err_row = st_box.row()
                err_row.alert = True
                err_row.label(text=last_error, icon='ERROR')

        run_row = layout.row()
        run_row.scale_y = 1.3
        run_row.operator("mpfb.generate_headshot", text="Generar Headshot 3D (CPU)", icon='USER')


ClassManager.add_class(MPFB_PT_Ai_Headshot_Panel)
