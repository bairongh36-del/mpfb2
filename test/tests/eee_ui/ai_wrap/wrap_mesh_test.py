"""Tests for the AI CC Wrap operator (MPFB_OT_WrapExternalMeshOperator)."""

import bpy
from ... import dynamic_import, ObjectService
from .._helpers import MockOperatorBase, HumanFixture, HumanWithRigFixture, SceneSnapshot

MPFB_OT_WrapExternalMeshOperator = dynamic_import(
    "mpfb.ui.ai_wrap.operators.wrap_mesh",
    "MPFB_OT_WrapExternalMeshOperator",
)
AI_WRAP_PROPERTIES = dynamic_import(
    "mpfb.ui.ai_wrap.ai_wrap_panel",
    "AI_WRAP_PROPERTIES",
)


def _create_external_mesh(name="external_target_mesh", size=2.0, location=(1.5, -0.5, 1.0)):
    """Create a simple cube mesh object representing an external AI mesh."""
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _select_pair(basemesh, active_obj):
    ObjectService.deselect_and_deactivate_all()
    basemesh.select_set(True)
    active_obj.select_set(True)
    ObjectService.activate_blender_object(active_obj)


def test_wrap_operator_is_registered():
    assert bpy.ops.mpfb.wrap_external_mesh is not None
    assert MPFB_OT_WrapExternalMeshOperator is not None


def test_wrap_poll_false_no_selection():
    ObjectService.deselect_and_deactivate_all()
    assert not MPFB_OT_WrapExternalMeshOperator.poll(bpy.context)


def test_wrap_poll_false_single_basemesh():
    with HumanFixture() as fixture:
        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(fixture.basemesh)
        assert not MPFB_OT_WrapExternalMeshOperator.poll(bpy.context)


def test_wrap_poll_false_three_selected():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        with HumanFixture() as fixture:
            ext1 = _create_external_mesh("ext1")
            ext2 = _create_external_mesh("ext2", location=(3.0, 0.0, 1.0))
            ObjectService.deselect_and_deactivate_all()
            fixture.basemesh.select_set(True)
            ext1.select_set(True)
            ext2.select_set(True)
            ObjectService.activate_blender_object(ext1)
            assert not MPFB_OT_WrapExternalMeshOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_wrap_poll_false_basemesh_active():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        with HumanFixture() as fixture:
            ext = _create_external_mesh()
            _select_pair(ext, fixture.basemesh)
            assert not MPFB_OT_WrapExternalMeshOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_wrap_poll_false_two_non_basemeshes():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        ext1 = _create_external_mesh("ext_non_base_1")
        ext2 = _create_external_mesh("ext_non_base_2", location=(2.0, 0.0, 1.0))
        _select_pair(ext1, ext2)
        assert not MPFB_OT_WrapExternalMeshOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_wrap_poll_true_basemesh_and_active_external():
    snapshot = SceneSnapshot()
    snapshot.take()
    try:
        with HumanFixture() as fixture:
            ext = _create_external_mesh()
            _select_pair(fixture.basemesh, ext)
            assert MPFB_OT_WrapExternalMeshOperator.poll(bpy.context)
    finally:
        snapshot.cleanup()


def test_wrap_executes_phases_1_to_3_without_bake():
    snapshot = SceneSnapshot()
    snapshot.take()
    saved_bake = AI_WRAP_PROPERTIES.get_value("bake_texture", entity_reference=bpy.context.scene)
    saved_offset = AI_WRAP_PROPERTIES.get_value("shrinkwrap_offset", entity_reference=bpy.context.scene)
    saved_iters = AI_WRAP_PROPERTIES.get_value("smooth_iterations", entity_reference=bpy.context.scene)
    try:
        AI_WRAP_PROPERTIES.set_value("bake_texture", False, entity_reference=bpy.context.scene)
        AI_WRAP_PROPERTIES.set_value("shrinkwrap_offset", 0.0, entity_reference=bpy.context.scene)
        AI_WRAP_PROPERTIES.set_value("smooth_iterations", 5, entity_reference=bpy.context.scene)

        with HumanWithRigFixture() as fixture:
            ext = _create_external_mesh(size=2.0, location=(2.0, -1.0, 3.0))
            has_joint_cubes_before = "JointCubes" in fixture.basemesh.vertex_groups
            mod_names_after_wrap = None

            _select_pair(fixture.basemesh, ext)
            mockself = MockOperatorBase()
            result = MPFB_OT_WrapExternalMeshOperator.hardened_execute(mockself, bpy.context)

            assert result == {'FINISHED'}
            mockself.mock_report.assert_no_errors()

            mod_names_after_wrap = [m.name for m in fixture.basemesh.modifiers]
            assert "MPFB_AI_Wrap_Shrinkwrap" not in mod_names_after_wrap
            assert "MPFB_AI_Wrap_CorrectiveSmooth" not in mod_names_after_wrap

            if has_joint_cubes_before:
                assert "JointCubes" in fixture.basemesh.vertex_groups

            assert fixture.rig is not None
    finally:
        AI_WRAP_PROPERTIES.set_value("bake_texture", saved_bake, entity_reference=bpy.context.scene)
        AI_WRAP_PROPERTIES.set_value("shrinkwrap_offset", saved_offset, entity_reference=bpy.context.scene)
        AI_WRAP_PROPERTIES.set_value("smooth_iterations", saved_iters, entity_reference=bpy.context.scene)
        snapshot.cleanup()
