"""Tests for the AI 3D Generator operators and helper logic."""

import bpy
from ... import dynamic_import
from .._helpers import MockOperatorBase

gen_mod = dynamic_import("mpfb.ui.ai_generator.operators.generate_3d")
AI_GENERATOR_PROPERTIES = dynamic_import(
    "mpfb.ui.ai_generator.ai_generator_properties",
    "AI_GENERATOR_PROPERTIES",
)

MPFB_OT_Generate3DModelOperator = gen_mod.MPFB_OT_Generate3DModelOperator
MPFB_OT_CancelAiGenerationOperator = gen_mod.MPFB_OT_CancelAiGenerationOperator


def test_operators_are_registered():
    assert bpy.ops.mpfb.generate_3d_model is not None
    assert bpy.ops.mpfb.cancel_ai_generation is not None
    assert MPFB_OT_Generate3DModelOperator is not None
    assert MPFB_OT_CancelAiGenerationOperator is not None


def test_poll_states_when_idle():
    gen_mod.cancel_active_generation(scene=bpy.context.scene)
    assert MPFB_OT_Generate3DModelOperator.poll(bpy.context)
    assert not MPFB_OT_CancelAiGenerationOperator.poll(bpy.context)


def test_build_enhanced_prompt():
    char_prompt = gen_mod.build_enhanced_prompt("cyberpunk knight", "CHARACTER")
    assert "A-pose" in char_prompt
    assert len(char_prompt) <= 800

    tpose_prompt = gen_mod.build_enhanced_prompt("cyberpunk knight in T-pose", "CHARACTER")
    assert tpose_prompt == "cyberpunk knight in T-pose"

    outfit_prompt = gen_mod.build_enhanced_prompt("leather jacket", "OUTFIT")
    assert outfit_prompt == "leather jacket"


def test_validation_errors(monkeypatch):
    scene = bpy.context.scene
    monkeypatch.delenv("MESHY_API_KEY", raising=False)
    monkeypatch.delenv("TRIPO_API_KEY", raising=False)
    gen_mod.cancel_active_generation(scene=scene)

    saved_provider = AI_GENERATOR_PROPERTIES.get_value("provider", entity_reference=scene)
    saved_mode = AI_GENERATOR_PROPERTIES.get_value("generation_mode", entity_reference=scene)
    saved_key = AI_GENERATOR_PROPERTIES.get_value("meshy_api_key", entity_reference=scene)
    saved_prompt = AI_GENERATOR_PROPERTIES.get_value("prompt", entity_reference=scene)
    saved_img = AI_GENERATOR_PROPERTIES.get_value("image_path", entity_reference=scene)

    try:
        AI_GENERATOR_PROPERTIES.set_value("provider", "MESHY", entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("meshy_api_key", "", entity_reference=scene)
        mockself = MockOperatorBase()
        res = MPFB_OT_Generate3DModelOperator.hardened_execute(mockself, bpy.context)
        assert res == {'CANCELLED'}

        AI_GENERATOR_PROPERTIES.set_value("meshy_api_key", "msy_test_key", entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("generation_mode", "TEXT_TO_3D", entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("prompt", "", entity_reference=scene)
        mockself = MockOperatorBase()
        res = MPFB_OT_Generate3DModelOperator.hardened_execute(mockself, bpy.context)
        assert res == {'CANCELLED'}

        AI_GENERATOR_PROPERTIES.set_value("generation_mode", "IMAGE_TO_3D", entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("image_path", "/nonexistent/ref.png", entity_reference=scene)
        mockself = MockOperatorBase()
        res = MPFB_OT_Generate3DModelOperator.hardened_execute(mockself, bpy.context)
        assert res == {'CANCELLED'}
    finally:
        AI_GENERATOR_PROPERTIES.set_value("provider", saved_provider, entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("generation_mode", saved_mode, entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("meshy_api_key", saved_key, entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("prompt", saved_prompt, entity_reference=scene)
        AI_GENERATOR_PROPERTIES.set_value("image_path", saved_img, entity_reference=scene)
        gen_mod.cancel_active_generation(scene=scene)
