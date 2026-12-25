"""Propiedades de escena y utilidades de ruta de modelos para AI Headshot CPU."""

import os

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)

from ...services import LogService

_LOG = LogService.get_logger("ui.ai_headshot_properties")

PREFIX = "MPFB_AIH_"

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
MICA_MODEL_FILENAME = "mica.onnx"
FLAME_MODEL_FILENAME = "flame_model.npz"

HAIR_CACHE_DIR = os.path.join(MODELS_DIR, "cache")
HAIR_SEGMENTER_FILENAME = "hair_segmenter.tflite"
HAIR_SEGMENTER_PATH = os.path.join(HAIR_CACHE_DIR, HAIR_SEGMENTER_FILENAME)

_ENGINE_ITEMS = [
    (
        "MICA_ONNX",
        "MICA Alta Precisión (ONNX CPU)",
        "Reconstrucción 3D métrica de alta fidelidad usando MICA ONNX y FLAME en CPU",
        0,
    ),
    (
        "MEDIAPIPE_FAST",
        "MediaPipe Rápido",
        "Ajuste facial rápido basado en landmarks 2.5D y targets nativos de MPFB 2",
        1,
    ),
]


def get_models_status():
    """Inspecciona la carpeta local models/ y devuelve el estado de mica.onnx y flame_model.npz."""
    mica_path = os.path.join(MODELS_DIR, MICA_MODEL_FILENAME)
    flame_path = os.path.join(MODELS_DIR, FLAME_MODEL_FILENAME)
    has_mica = os.path.isfile(mica_path)
    has_flame = os.path.isfile(flame_path)
    return {
        "models_dir": MODELS_DIR,
        "mica_path": mica_path,
        "flame_path": flame_path,
        "has_mica": has_mica,
        "has_flame": has_flame,
        "ready": has_mica and has_flame,
    }


def get_hair_model_status():
    """Inspecciona la caché local models/cache/ para el modelo ligero hair_segmenter.tflite."""
    return {
        "cache_dir": HAIR_CACHE_DIR,
        "model_path": HAIR_SEGMENTER_PATH,
        "ready": os.path.isfile(HAIR_SEGMENTER_PATH),
    }


class _AiHeadshotProperties:
    """Gestiona el registro y acceso a propiedades MPFB_AIH_* en bpy.types.Scene."""

    def __init__(self):
        self._prefix = PREFIX
        self._registered = False
        self._register_scene_properties()

    def _register_scene_properties(self):
        default_engine = (
            "MICA_ONNX"
            if os.path.isfile(os.path.join(MODELS_DIR, MICA_MODEL_FILENAME))
            else "MEDIAPIPE_FAST"
        )

        definitions = {
            "engine": EnumProperty(
                name="Motor",
                description="Motor de reconstrucción facial ejecutado en CPU",
                items=_ENGINE_ITEMS,
                default=default_engine,
            ),
            "image_path": StringProperty(
                name="Fotografía",
                description="Ruta a la fotografía facial frontal de referencia (PNG/JPG/WebP)",
                subtype='FILE_PATH',
                default="",
            ),
            "identity_intensity": FloatProperty(
                name="Intensidad de Identidad",
                description="Escala aplicada a los coeficientes FLAME o a los targets faciales",
                default=1.0,
                min=0.0,
                max=2.0,
                subtype='FACTOR',
            ),
            "smooth_iterations": IntProperty(
                name="Suavizado (Iteraciones)",
                description="Iteraciones de Corrective Smooth al transferir la malla FLAME al basemesh",
                default=5,
                min=0,
                max=30,
            ),
            "project_texture": BoolProperty(
                name="Proyectar Textura",
                description="Proyecta frontalmente la fotografía de referencia sobre la región facial",
                default=True,
            ),
            "generate_hair": BoolProperty(
                name="Generar Cabello 3D Automático",
                description="Genera casquete y mechones 3D procedurales desde la foto al ejecutar el Headshot",
                default=False,
            ),
            "hair_density": IntProperty(
                name="Densidad de Mechones",
                description="Número de mechones 3D procedurales sobre el cráneo",
                default=60,
                min=20,
                max=120,
            ),
            "hair_thickness": FloatProperty(
                name="Grosor de Mechón",
                description="Grosor base (bevel_depth en metros) de los mechones 3D",
                default=0.012,
                min=0.003,
                max=0.030,
                precision=4,
                step=0.1,
            ),
            "hair_use_color_override": BoolProperty(
                name="Sobrescribir Color",
                description="Usa un color personalizado en lugar del color extraído de la fotografía",
                default=False,
            ),
            "hair_color_override": FloatVectorProperty(
                name="Color de Cabello",
                description="Color personalizado opcional para el cabello 3D",
                subtype='COLOR',
                size=3,
                min=0.0,
                max=1.0,
                default=(0.12, 0.08, 0.05),
            ),
            "status": StringProperty(
                name="Estado",
                description="Estado actual del módulo AI Headshot CPU",
                default="Listo",
            ),
            "last_error": StringProperty(
                name="Último error",
                description="Último error reportado durante la reconstrucción o instalación",
                default="",
            ),
        }

        for short_name, prop_def in definitions.items():
            full_name = self.get_full_name(short_name)
            setattr(bpy.types.Scene, full_name, prop_def)
            _LOG.debug("Registered scene property", full_name)

        self._registered = True

    def get_full_name(self, short_name):
        """Devuelve el identificador completo MPFB_AIH_<short_name>."""
        return self._prefix + str(short_name)

    def get_value(self, short_name, default_value=None, entity_reference=None):
        """Lee una propiedad MPFB_AIH_* de la escena."""
        scene = entity_reference if entity_reference is not None else bpy.context.scene
        if scene is None:
            return default_value
        return getattr(scene, self.get_full_name(short_name), default_value)

    def set_value(self, short_name, value, entity_reference=None):
        """Escribe una propiedad MPFB_AIH_* en la escena."""
        scene = entity_reference if entity_reference is not None else bpy.context.scene
        if scene is None:
            return
        setattr(scene, self.get_full_name(short_name), value)

    def draw_property(self, scene, layout, short_name, **kwargs):
        """Dibuja una propiedad MPFB_AIH_* en un UILayout de Blender."""
        layout.prop(scene, self.get_full_name(short_name), **kwargs)


AI_HEADSHOT_PROPERTIES = _AiHeadshotProperties()
