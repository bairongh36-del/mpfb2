"""Propiedades de escena para el módulo AI 3D Generator."""

import os

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty

from ...services import LogService

_LOG = LogService.get_logger("ui.ai_generator_properties")

PREFIX = "MPFB_AIG_"

_PROVIDER_ITEMS = [
    ("MESHY", "Meshy AI", "Generar modelos 3D usando la API REST de Meshy AI", 0),
    ("TRIPO", "Tripo 3D", "Generar modelos 3D usando la API REST de Tripo 3D", 1),
]

_GENERATION_MODE_ITEMS = [
    ("TEXT_TO_3D", "Texto a 3D", "Generar una malla 3D a partir de un prompt descriptivo", 0),
    ("IMAGE_TO_3D", "Imagen a 3D", "Generar una malla 3D a partir de una imagen de referencia", 1),
]

_ASSET_TYPE_ITEMS = [
    ("CHARACTER", "Personaje Completo", "Añade pose en A/T al prompt para optimizar AI CC Wrap", 0),
    ("OUTFIT", "Ropa o Accesorio", "Genera prendas o accesorios listos para AI Wearable Outfit", 1),
]


class _AiGeneratorProperties:
    """Gestiona el registro y acceso a propiedades MPFB_AIG_* en bpy.types.Scene."""

    def __init__(self):
        self._prefix = PREFIX
        self._registered = False
        self._register_scene_properties()

    def _register_scene_properties(self):
        definitions = {
            "provider": EnumProperty(
                name="Proveedor",
                description="API externa de generación 3D con IA",
                items=_PROVIDER_ITEMS,
                default="MESHY",
            ),
            "meshy_api_key": StringProperty(
                name="Meshy API Key",
                description="Clave de API de Meshy (también admite variable de entorno MESHY_API_KEY)",
                subtype='PASSWORD',
                default="",
            ),
            "tripo_api_key": StringProperty(
                name="Tripo API Key",
                description="Clave de API de Tripo (también admite variable de entorno TRIPO_API_KEY)",
                subtype='PASSWORD',
                default="",
            ),
            "generation_mode": EnumProperty(
                name="Modo",
                description="Modo de entrada para generar el modelo 3D",
                items=_GENERATION_MODE_ITEMS,
                default="TEXT_TO_3D",
            ),
            "asset_type": EnumProperty(
                name="Tipo de Activo",
                description="Tipo de activo a generar (afecta la mejora automática del prompt y el flujo posterior)",
                items=_ASSET_TYPE_ITEMS,
                default="CHARACTER",
            ),
            "prompt": StringProperty(
                name="Prompt",
                description="Descripción textual del personaje o prenda a generar en 3D",
                default="",
            ),
            "image_path": StringProperty(
                name="Imagen",
                description="Ruta local (PNG/JPG/WebP) o URL pública de la imagen de referencia",
                subtype='FILE_PATH',
                default="",
            ),
            "status": StringProperty(
                name="Estado",
                description="Estado actual del trabajo de generación 3D",
                default="En espera",
            ),
            "progress": IntProperty(
                name="Progreso",
                description="Porcentaje estimado de progreso de la tarea remota",
                default=0,
                min=0,
                max=100,
                subtype='PERCENTAGE',
            ),
            "is_generating": BoolProperty(
                name="Generando",
                description="Indica si hay una generación 3D ejecutándose en segundo plano",
                default=False,
            ),
            "last_error": StringProperty(
                name="Último error",
                description="Último error reportado durante la generación o importación",
                default="",
            ),
        }

        for short_name, prop_def in definitions.items():
            full_name = self.get_full_name(short_name)
            setattr(bpy.types.Scene, full_name, prop_def)
            _LOG.debug("Registered scene property", full_name)

        self._registered = True

    def get_full_name(self, short_name):
        """Devuelve el identificador completo MPFB_AIG_<short_name>."""
        return self._prefix + str(short_name)

    def get_value(self, short_name, default_value=None, entity_reference=None):
        """Lee una propiedad MPFB_AIG_* de la escena."""
        scene = entity_reference if entity_reference is not None else bpy.context.scene
        if scene is None:
            return default_value
        return getattr(scene, self.get_full_name(short_name), default_value)

    def set_value(self, short_name, value, entity_reference=None):
        """Escribe una propiedad MPFB_AIG_* en la escena."""
        scene = entity_reference if entity_reference is not None else bpy.context.scene
        if scene is None:
            return
        setattr(scene, self.get_full_name(short_name), value)

    def draw_property(self, scene, layout, short_name, **kwargs):
        """Dibuja una propiedad MPFB_AIG_* en un UILayout de Blender."""
        layout.prop(scene, self.get_full_name(short_name), **kwargs)

    def get_active_api_key(self, scene):
        """Obtiene la API Key del proveedor activo, con respaldo en variables de entorno."""
        provider = self.get_value("provider", "MESHY", entity_reference=scene)
        if provider == "TRIPO":
            key = str(self.get_value("tripo_api_key", "", entity_reference=scene) or "").strip()
            return key or os.environ.get("TRIPO_API_KEY", "").strip()
        key = str(self.get_value("meshy_api_key", "", entity_reference=scene) or "").strip()
        return key or os.environ.get("MESHY_API_KEY", "").strip()


AI_GENERATOR_PROPERTIES = _AiGeneratorProperties()
