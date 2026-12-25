"""Tests for the AI Wearable Outfit operator (MPFB_OT_ConvertToWearableOutfitOperator)."""

import bpy
from ... import dynamic_import, ObjectService
from .._helpers import MockOperatorBase, HumanFixture, HumanWithRigFixture, SceneSnapshot

MPFB_OT_ConvertToWearableOutfitOperator = dynamic_import(
    "mpfb.ui.ai_outfit.operators.convert_outfit",
    "MPFB_OT_ConvertToWearableOutfitOperator",
)
AI_OUTFIT_PROPERTIES = dynamic_import(
    "mpfb.ui.ai_outfit.ai_outfit_panel",
    "AI_OUTFIT_PROPERTIES",
)


def _create_outfit_mesh(name="external_outfit_mesh", size=0.6, location=(0.0, 0.0, 1.2)):
    """Create a simple cube mesh object representing an external garment."""
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _select_pair(basemesh, active_obj):
    ObjectService.deselect_and_deactivate_all()
    basemesh.select_set(True)
    active_obj.select_set(True)
    ObjectService.activate_blender_object(active_obj)


def test_outfit_operator_is_registered():
    assert bpy.ops.mpfb.convert_to_wearable_outfit is not None
    assert MPFB_OT_ConvertToWearableOutfitOperator is not None


def test_outfit_poll_false_no_selection():
    ObjectService.deselect_and_deactivate_all()
    assert not MPFB_OT_ConvertToWearableOutfitOperator.poll(bpy.context)


def test_outfit_poll_false_single_basemesh():
    with HumanFixture() as fixture:
        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(fixture.basemesh)
        assert not MPFB_OT_ConvertToWearableOutfitOperator.poll(bpy.context)


def test_outfit_poll_false_three_selected():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        with HumanFixture() as fixture:
            garment1 = _create_outfit_mesh("garment1")
            garment2 = _create_outfit_mesh("garment2", location=(1.0, 0.0, 1.2))
            ObjectService.deselect_and_deactivate_all()
            fixture.basemesh.select_set(True)
            garment1.select_set(True)
            garment2.select_set(True)
            ObjectService.activate_blender_object(garment1)
            assert not MPFB_OT_ConvertToWearableOutfitOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_outfit_poll_false_basemesh_active():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        with HumanFixture() as fixture:
            garment = _create_outfit_mesh()
            _select_pair(garment, fixture.basemesh)
            assert not MPFB_OT_ConvertToWearableOutfitOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_outfit_poll_false_two_non_basemeshes():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        garment1 = _create_outfit_mesh("non_base_1")
        garment2 = _create_outfit_mesh("non_base_2", location=(1.0, 0.0, 1.2))
        _select_pair(garment1, garment2)
        assert not MPFB_OT_ConvertToWearableOutfitOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_outfit_poll_true_basemesh_and_active_outfit():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        with HumanFixture() as fixture:
            garment = _create_outfit_mesh()
            _select_pair(fixture.basemesh, garment)
            assert MPFB_OT_ConvertToWearableOutfitOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_outfit_executes_phases_2_to_5():
    snapshot = SceneSnapshot()
    snapshot.take()
    scene = bpy.context.scene
    saved_remesh = AI_OUTFIT_PROPERTIES.get_value("enable_remesh", entity_reference=scene)
    saved_offset = AI_OUTFIT_PROPERTIES.get_value("surface_offset", entity_reference=scene)
    saved_mask = AI_OUTFIT_PROPERTIES.get_value("enable_smart_mask", entity_reference=scene)
    saved_threshold = AI_OUTFIT_PROPERTIES.get_value("mask_threshold", entity_reference=scene)
    try:
        AI_OUTFIT_PROPERTIES.set_value("enable_remesh", False, entity_reference=scene)
        AI_OUTFIT_PROPERTIES.set_value("surface_offset", 0.002, entity_reference=scene)
        AI_OUTFIT_PROPERTIES.set_value("enable_smart_mask", True, entity_reference=scene)
        AI_OUTFIT_PROPERTIES.set_value("mask_threshold", 0.05, entity_reference=scene)

        with HumanWithRigFixture() as fixture:
            garment = _create_outfit_mesh(name="TestJacket", size=0.6, location=(0.0, 0.0, 1.2))
            _select_pair(fixture.basemesh, garment)

            mockself = MockOperatorBase()
            result = MPFB_OT_ConvertToWearableOutfitOperator.hardened_execute(mockself, bpy.context)

            assert result == {'FINISHED'}
            mockself.mock_report.assert_no_errors()

            mod_names = [m.name for m in garment.modifiers]
            assert "MPFB_AI_Outfit_Shrinkwrap" not in mod_names
            assert "MPFB_AI_Outfit_DataTransfer" not in mod_names
            assert any(m.type == 'ARMATURE' and m.object == fixture.rig for m in garment.modifiers)
            assert garment.parent == fixture.rig
            assert ObjectService.get_object_type(garment) == "Clothes"

            vg_names = {vg.name for vg in garment.vertex_groups}
            assert "JointCubes" not in vg_names
            assert "HelperGeometry" not in vg_names
            assert "body" not in vg_names
            assert not any(name.startswith("helper-") or name.startswith("joint-") for name in vg_names)
            assert len(vg_names) > 0

            mask_name = "Hide_Outfit_TestJacket"
            if mask_name in fixture.basemesh.vertex_groups:
                mask_mods = [
                    m for m in fixture.basemesh.modifiers
                    if m.type == 'MASK' and m.vertex_group == mask_name
                ]
                assert len(mask_mods) == 1
                assert mask_mods[0].invert_vertex_group is True
    finally:
        AI_OUTFIT_PROPERTIES.set_value("enable_remesh", saved_remesh, entity_reference=scene)
        AI_OUTFIT_PROPERTIES.set_value("surface_offset", saved_offset, entity_reference=scene)
        AI_OUTFIT_PROPERTIES.set_value("enable_smart_mask", saved_mask, entity_reference=scene)
        AI_OUTFIT_PROPERTIES.set_value("mask_threshold", saved_threshold, entity_reference=scene)
        snapshot.cleanup()
