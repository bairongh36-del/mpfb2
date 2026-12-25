"""Tests for the AI Headshot CPU panel, properties, and models folder status."""

import os
import bpy
from ... import dynamic_import

props_mod = dynamic_import("mpfb.ui.ai_headshot.ai_headshot_properties")


def test_panel_is_registered():
    assert hasattr(bpy.types, "MPFB_PT_Ai_Headshot_Panel")


def test_properties_not_none():
    assert props_mod.AI_HEADSHOT_PROPERTIES is not None


def test_scene_properties_are_registered():
    expected = (
        "MPFB_AIH_engine",
        "MPFB_AIH_image_path",
        "MPFB_AIH_identity_intensity",
        "MPFB_AIH_smooth_iterations",
        "MPFB_AIH_project_texture",
        "MPFB_AIH_generate_hair",
        "MPFB_AIH_status",
        "MPFB_AIH_last_error",
    )
    for prop_name in expected:
        assert hasattr(bpy.types.Scene, prop_name), f"Missing {prop_name}"


def test_models_status_points_to_models_dir():
    status = props_mod.get_models_status()
    assert status["models_dir"].endswith(os.path.join("ai_headshot", "models"))
    assert status["mica_path"].endswith("mica.onnx")
    assert status["flame_path"].endswith("flame_model.npz")
