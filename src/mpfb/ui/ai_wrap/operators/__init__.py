"""Operadores para el módulo AI CC Wrap."""

from ....services import LogService

_LOG = LogService.get_logger("ai_wrap.operators.init")
_LOG.trace("initializing ai_wrap operators")

from .wrap_mesh import MPFB_OT_WrapExternalMeshOperator

__all__ = [
    "MPFB_OT_WrapExternalMeshOperator",
]
