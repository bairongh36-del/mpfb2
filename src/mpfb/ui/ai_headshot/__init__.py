"""Módulo UI para la funcionalidad AI Headshot CPU (MICA ONNX + MediaPipe)."""

from ...services import LogService

_LOG = LogService.get_logger("ai_headshot.init")
_LOG.trace("initializing ai_headshot module")

from .ai_headshot_properties import (
    AI_HEADSHOT_PROPERTIES,
    MODELS_DIR,
    get_hair_model_status,
    get_models_status,
)
from .ai_headshot_panel import MPFB_PT_Ai_Headshot_Panel
from .operators import *

__all__ = [
    "AI_HEADSHOT_PROPERTIES",
    "MODELS_DIR",
    "get_models_status",
    "get_hair_model_status",
    "MPFB_PT_Ai_Headshot_Panel",
    "MPFB_OT_InstallHeadshotDepsOperator",
    "MPFB_OT_OpenHeadshotModelsFolderOperator",
    "MPFB_OT_GenerateHeadshotOperator",
    "MPFB_OT_GenerateHairOperator",
    "MPFB_OT_VerifyHeadshotModelsOperator",
]
