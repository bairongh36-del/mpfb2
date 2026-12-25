"""Tests for the AI CC Wrap panel and scene-property registration."""

import bpy
from ... import dynamic_import

AI_WRAP_PROPERTIES = dynamic_import("mpfb.ui.ai_wrap.ai_wrap_panel", "AI_WRAP_PROPERTIES")


def test_panel_is_registered():
    assert hasattr(bpy.types, "MPFB_PT_Ai_Wrap_Panel")


def test_properties_not_none():
    assert AI_WRAP_PROPERTIES is not None


def test_scene_properties_are_registered():
    assert hasattr(bpy.types.Scene, "MPFB_AIW_shrinkwrap_offset")
    assert hasattr(bpy.types.Scene, "MPFB_AIW_smooth_iterations")
    assert hasattr(bpy.types.Scene, "MPFB_AIW_bake_texture")
