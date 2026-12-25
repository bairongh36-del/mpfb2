"""Módulo UI para la funcionalidad AI Wearable Outfit."""

from ...services import LogService

_LOG = LogService.get_logger("ai_outfit.init")
_LOG.trace("initializing ai_outfit module")

from .ai_outfit_panel import AI_OUTFIT_PROPERTIES, MPFB_PT_Ai_Outfit_Panel
from .operators import *

__all__ = [
    "AI_OUTFIT_PROPERTIES",
    "MPFB_PT_Ai_Outfit_Panel",
    "MPFB_OT_ConvertToWearableOutfitOperator",
]
