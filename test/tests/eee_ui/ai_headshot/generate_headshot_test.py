"""Tests for AI Headshot CPU operators (deps installer, folder opener, headshot generator)."""

import os
import tempfile
import bpy
from ... import dynamic_import, ObjectService
from .._helpers import MockOperatorBase, HumanFixture

deps_mod = dynamic_import("mpfb.ui.ai_headshot.operators.install_deps")
headshot_mod = dynamic_import("mpfb.ui.ai_headshot.operators.generate_headshot")
hair_mod = dynamic_import("mpfb.ui.ai_headshot.operators.generate_hair")
verify_mod = dynamic_import("mpfb.ui.ai_headshot.operators.verify_models")
props_mod = dynamic_import("mpfb.ui.ai_headshot.ai_headshot_properties")

AI_HEADSHOT_PROPERTIES = props_mod.AI_HEADSHOT_PROPERTIES
MPFB_OT_InstallHeadshotDepsOperator = deps_mod.MPFB_OT_InstallHeadshotDepsOperator
MPFB_OT_OpenHeadshotModelsFolderOperator = deps_mod.MPFB_OT_OpenHeadshotModelsFolderOperator
MPFB_OT_GenerateHeadshotOperator = headshot_mod.MPFB_OT_GenerateHeadshotOperator
MPFB_OT_GenerateHairOperator = hair_mod.MPFB_OT_GenerateHairOperator
MPFB_OT_VerifyHeadshotModelsOperator = verify_mod.MPFB_OT_VerifyHeadshotModelsOperator


def test_operators_are_registered():
    assert bpy.ops.mpfb.install_headshot_deps is not None
    assert bpy.ops.mpfb.open_headshot_models_folder is not None
    assert bpy.ops.mpfb.generate_headshot is not None
    assert bpy.ops.mpfb.generate_hair is not None
    assert bpy.ops.mpfb.verify_headshot_models is not None
    assert MPFB_OT_InstallHeadshotDepsOperator is not None
    assert MPFB_OT_OpenHeadshotModelsFolderOperator is not None
    assert MPFB_OT_GenerateHeadshotOperator is not None
    assert MPFB_OT_GenerateHairOperator is not None
    assert MPFB_OT_VerifyHeadshotModelsOperator is not None


def test_required_packages_are_cpu_only():
    assert deps_mod.REQUIRED_PACKAGES == ("onnxruntime", "opencv-python-headless", "mediapipe")


def test_hair_default_properties():
    scene = bpy.context.scene
    assert AI_HEADSHOT_PROPERTIES.get_value("hair_density", entity_reference=scene) == 60
    assert abs(AI_HEADSHOT_PROPERTIES.get_value("hair_thickness", entity_reference=scene) - 0.012) < 1e-6
    assert AI_HEADSHOT_PROPERTIES.get_value("hair_use_color_override", entity_reference=scene) is False


def test_poll_false_without_basemesh():
    ObjectService.deselect_and_deactivate_all()
    assert not MPFB_OT_GenerateHeadshotOperator.poll(bpy.context)
    assert not MPFB_OT_GenerateHairOperator.poll(bpy.context)


def test_poll_true_with_basemesh():
    with HumanFixture():
        assert MPFB_OT_GenerateHeadshotOperator.poll(bpy.context)


def test_hair_poll_requires_valid_image():
    scene = bpy.context.scene
    saved_path = AI_HEADSHOT_PROPERTIES.get_value("image_path", entity_reference=scene)
    try:
        with HumanFixture():
            AI_HEADSHOT_PROPERTIES.set_value("image_path", "/nonexistent/face.jpg", entity_reference=scene)
            assert not MPFB_OT_GenerateHairOperator.poll(bpy.context)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                AI_HEADSHOT_PROPERTIES.set_value("image_path", tmp_path, entity_reference=scene)
                assert MPFB_OT_GenerateHairOperator.poll(bpy.context)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    finally:
        AI_HEADSHOT_PROPERTIES.set_value("image_path", saved_path, entity_reference=scene)


def test_missing_photo_returns_cancelled():
    scene = bpy.context.scene
    saved_path = AI_HEADSHOT_PROPERTIES.get_value("image_path", entity_reference=scene)
    try:
        with HumanFixture():
            AI_HEADSHOT_PROPERTIES.set_value("image_path", "/nonexistent/face.jpg", entity_reference=scene)
            mockself = MockOperatorBase()
            result = MPFB_OT_GenerateHeadshotOperator.hardened_execute(mockself, bpy.context)
            assert result == {'CANCELLED'}
    finally:
        AI_HEADSHOT_PROPERTIES.set_value("image_path", saved_path, entity_reference=scene)


def test_verify_models_missing_reports_command():
    scene = bpy.context.scene
    saved_status = AI_HEADSHOT_PROPERTIES.get_value("status", entity_reference=scene)
    saved_error = AI_HEADSHOT_PROPERTIES.get_value("last_error", entity_reference=scene)
    try:
        status = props_mod.get_models_status()
        mockself = MockOperatorBase()
        result = MPFB_OT_VerifyHeadshotModelsOperator.hardened_execute(mockself, bpy.context)
        if not status["ready"]:
            assert result == {'CANCELLED'}
            last_error = AI_HEADSHOT_PROPERTIES.get_value("last_error", entity_reference=scene)
            assert "tools/prepare_mica/build_models.py" in last_error
        else:
            assert result in ({'FINISHED'}, {'CANCELLED'})
    finally:
        AI_HEADSHOT_PROPERTIES.set_value("status", saved_status, entity_reference=scene)
        AI_HEADSHOT_PROPERTIES.set_value("last_error", saved_error, entity_reference=scene)
