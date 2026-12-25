"""Módulo UI para la funcionalidad AI 3D Generator."""

from ...services import LogService

_LOG = LogService.get_logger("ai_generator.init")
_LOG.trace("initializing ai_generator module")

from .ai_generator_properties import AI_GENERATOR_PROPERTIES
from .ai_generator_panel import MPFB_PT_Ai_Generator_Panel
from .operators import *

__all__ = [
    "AI_GENERATOR_PROPERTIES",
    "MPFB_PT_Ai_Generator_Panel",
    "MPFB_OT_Generate3DModelOperator",
    "MPFB_OT_CancelAiGenerationOperator",
]
