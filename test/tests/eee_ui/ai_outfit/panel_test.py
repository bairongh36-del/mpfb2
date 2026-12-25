"""Tests for the AI Wearable Outfit panel and scene-property registration."""

import bpy
from ... import dynamic_import

AI_OUTFIT_PROPERTIES = dynamic_import("mpfb.ui.ai_outfit.ai_outfit_panel", "AI_OUTFIT_PROPERTIES")


def test_panel_is_registered():
    assert hasattr(bpy.types, "MPFB_PT_Ai_Outfit_Panel")


def test_properties_not_none():
    assert AI_OUTFIT_PROPERTIES is not None


def test_scene_properties_are_registered():
    assert hasattr(bpy.types.Scene, "MPFB_AIO_enable_remesh")
    assert hasattr(bpy.types.Scene, "MPFB_AIO_remesh_faces")
    assert hasattr(bpy.types.Scene, "MPFB_AIO_surface_offset")
    assert hasattr(bpy.types.Scene, "MPFB_AIO_enable_smart_mask")
    assert hasattr(bpy.types.Scene, "MPFB_AIO_mask_threshold")
