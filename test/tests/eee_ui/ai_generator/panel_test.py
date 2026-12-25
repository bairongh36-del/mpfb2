"""Tests for the AI 3D Generator panel and scene-property registration."""

import bpy
from ... import dynamic_import

AI_GENERATOR_PROPERTIES = dynamic_import(
    "mpfb.ui.ai_generator.ai_generator_properties",
    "AI_GENERATOR_PROPERTIES",
)


def test_panel_is_registered():
    assert hasattr(bpy.types, "MPFB_PT_Ai_Generator_Panel")


def test_properties_not_none():
    assert AI_GENERATOR_PROPERTIES is not None


def test_scene_properties_are_registered():
    expected = (
        "MPFB_AIG_provider",
        "MPFB_AIG_meshy_api_key",
        "MPFB_AIG_tripo_api_key",
        "MPFB_AIG_generation_mode",
        "MPFB_AIG_asset_type",
        "MPFB_AIG_prompt",
        "MPFB_AIG_image_path",
        "MPFB_AIG_status",
        "MPFB_AIG_progress",
        "MPFB_AIG_is_generating",
        "MPFB_AIG_last_error",
    )
    for prop_name in expected:
        assert hasattr(bpy.types.Scene, prop_name), f"Missing {prop_name}"
