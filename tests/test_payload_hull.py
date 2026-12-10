"""Acquisition clears stale geometry supported by a measured three-dimensional payload."""
from types import SimpleNamespace

import numpy as np

from reham_robolab.motion import Checker
from reham_robolab.perception import FREE, OCC, SceneMap
from reham_robolab.reham import ReHAMHarness, ReHAMMotion


def _grasp_after_lift():
    # Sensor outputs at the merge boundary: a closed shell with a 44 mm width.
    # The former neck occupies its interior after the hand lifts the part 70 mm.
    p = np.array([0., 0., .32])
    xyz = np.stack(np.meshgrid(np.linspace(-.022, .022, 13), np.linspace(-.03, .03, 13),
                               np.linspace(-.10, 0., 21), indexing="ij"), axis=-1)
    surface = np.zeros(xyz.shape[:-1], bool)
    surface[[0, -1]] = surface[:, [0, -1]] = surface[:, :, [0, -1]] = True
    sam = p + xyz[surface]
    pad = p + xyz[-1].reshape(-1, 3)

    h = ReHAMHarness.__new__(ReHAMHarness)
    h.scene = SceneMap([-.1, -.1, .1], [.1, .1, .36], res=.005)
    h.table_xy, h.visual_table_z = (-.2, .2, -.2, .2), 0.
    h.objects, h.id_map, h.held = {}, {}, None
    h.gripper_geom = {"pad_z": (-.018, .018)}
    h.rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), p), finger_opening=lambda: .06)
    rm = SimpleNamespace(points=SimpleNamespace(group=np.array([]), radius=np.array([])))
    h.checker = Checker(rm, h.scene, h.objects)
    events = {}
    h.log = lambda event, **data: events.update({event: data})
    motion = ReHAMMotion.__new__(ReHAMMotion)
    motion.h, motion.rb, motion.frames = h, h.rb, ()
    motion.gripper_command, motion.grasp_name, motion.gaps = "close", "part", [.06] * 5
    motion.close_pose = np.eye(3), p - [0., 0., .07]
    motion._object_points = lambda *args, **kwargs: sam
    motion._pad_component = lambda *args, **kwargs: pad
    return motion, h.scene, events, p


def test_attach_clears_hull_interior_and_eroded_contour_preserving_external_fixture():
    motion, scene, events, p = _grasp_after_lift()
    neck = p + [0., 0., -.045]                 # 22 mm inside the current wall.
    contour = p + [.022 + .0105, -.015, -.025]
    fixture = p + [.022 + .014, .015, -.025]
    labelled = p + [.012, .015, -.045]
    empty_interior = p + [.006, -.013, -.056]
    scene.add_surface([neck, contour, fixture, labelled])
    scene.label[tuple(scene.index(labelled))] = 7
    empty_cell = tuple(scene.index(empty_interior))
    scene.state[empty_cell], scene.inferred[empty_cell] = OCC, True
    assert motion._attach("part")

    assert not events["v3_attached"]["merged"]  # The independent fixture vetoes expansion.
    for point in (fixture, labelled):
        assert np.min(np.linalg.norm(scene.cloud - point, axis=1)) < 1e-9
        assert scene.state[tuple(scene.index(point))] == OCC
    assert scene.label[tuple(scene.index(labelled))] == 7
    for point in (neck, contour):
        assert np.min(np.linalg.norm(scene.cloud - point, axis=1)) > .001
        assert scene.state[tuple(scene.index(point))] == FREE
    assert scene.state[empty_cell] == FREE and not scene.inferred[empty_cell]


def test_attach_accepts_complementary_pad_samples_after_excluding_the_grasp_origin():
    motion, scene, events, p = _grasp_after_lift()
    # The old object's top is now 14 mm inside the current side wall, where it
    # would veto fusion unless the pre-lift pose is considered during the check.
    old_top = p + [.008, 0., -.070]
    old_contour = p + [.022 + .0105, 0., -.025]
    scene.add_surface([old_top, old_contour])
    assert motion._attach("part")
    assert events["v3_attached"]["merged"]
    assert not len(scene.cloud)


def test_oblique_planar_sample_has_no_three_dimensional_interior():
    uv = np.stack(np.meshgrid(np.linspace(-.04, .04, 5), np.linspace(-.04, .04, 5)), axis=-1).reshape(-1, 2)
    shell = np.column_stack((uv, uv.sum(1))) + [0., 0., .15]
    off_plane = np.array([0., 0., .180])
    scene = SceneMap([-.1, -.1, 0.], [.1, .1, .3], res=.005)
    scene.add_surface([off_plane])
    assert scene.clear_box(np.eye(3), np.zeros(3), shell.min(0), shell.max(0), .015, shell) == 0
    np.testing.assert_allclose(scene.cloud, off_plane[None])
    assert scene.state[tuple(scene.index(off_plane))] == OCC
