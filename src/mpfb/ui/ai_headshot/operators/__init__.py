"""Operadores para el módulo AI Headshot CPU."""

from ....services import LogService

_LOG = LogService.get_logger("ai_headshot.operators.init")
_LOG.trace("initializing ai_headshot operators")

from .install_deps import (
    MPFB_OT_InstallHeadshotDepsOperator,
    MPFB_OT_OpenHeadshotModelsFolderOperator,
)
from .generate_headshot import MPFB_OT_GenerateHeadshotOperator
from .generate_hair import MPFB_OT_GenerateHairOperator
from .verify_models import MPFB_OT_VerifyHeadshotModelsOperator

__all__ = [
    "MPFB_OT_InstallHeadshotDepsOperator",
    "MPFB_OT_OpenHeadshotModelsFolderOperator",
    "MPFB_OT_GenerateHeadshotOperator",
    "MPFB_OT_GenerateHairOperator",
    "MPFB_OT_VerifyHeadshotModelsOperator",
]
