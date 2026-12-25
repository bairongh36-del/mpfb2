"""Operadores para el módulo AI Wearable Outfit."""

from ....services import LogService

_LOG = LogService.get_logger("ai_outfit.operators.init")
_LOG.trace("initializing ai_outfit operators")

from .convert_outfit import MPFB_OT_ConvertToWearableOutfitOperator

__all__ = [
    "MPFB_OT_ConvertToWearableOutfitOperator",
]
