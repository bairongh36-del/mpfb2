"""Módulo UI para la funcionalidad AI CC Wrap."""

from ...services import LogService

_LOG = LogService.get_logger("ai_wrap.init")
_LOG.trace("initializing ai_wrap module")

from .ai_wrap_panel import AI_WRAP_PROPERTIES, MPFB_PT_Ai_Wrap_Panel
from .operators import *

__all__ = [
    "AI_WRAP_PROPERTIES",
    "MPFB_PT_Ai_Wrap_Panel",
    "MPFB_OT_WrapExternalMeshOperator",
]
