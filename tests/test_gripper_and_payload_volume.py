"""Closed-loop gripper completion, loss detection, and payload volume carving."""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab.geometry import rotvec_to_mat
from reham_robolab.motion import Attached, Checker
from reham_robolab.perception import FREE, OCC, UNKNOWN, SceneMap
from reham_robolab.reham import ReHAMHarness, ReHAMMotion, _set_held_masks
from test_held_and_carve import _HeldScene


def _gripper_motion(command, position_error, rotation_error, velocity):
    """Encoder readbacks after a hold command reaches its PD equilibrium."""
    rb = SimpleNamespace(steps=0, posture=np.zeros(7), q=lambda: np.zeros(9))
    gap = .052 if command == "close" else .08469
    rb.finger_opening = lambda: gap
    rb.wrench = lambda: (np.zeros(3), np.zeros(3))
    rb.joint_vel = lambda: np.full(7, velocity(rb.steps))

    def eef_pose():
        if not rb.steps:
            return np.eye(3), np.zeros(3)
        return rotvec_to_mat([0., 0., rotation_error]), np.array([0., 0., position_error])

    def step(R, p, grip, posture):
        rb.steps += 1

    rb.eef_pose, rb.step = eef_pose, step
    motion = ReHAMMotion.__new__(ReHAMMotion)
    motion.rb = rb
    motion.h = SimpleNamespace(rm=SimpleNamespace(limits=np.tile([-2., 2.], (7, 1))),
                               held=None, held_width=None, checker=SimpleNamespace(attached=None))
    motion._obstacle_stop = motion.gap_floor = None
    motion.gaps = deque(maxlen=5)
    motion._self_collision = lambda: None
    motion._contact_predictor = lambda q, posture: lambda displacement: q[:7]
    result = motion._contact({"skill": "set_gripper", "gripper": command}, np.eye(3), np.zeros(3), "part")
    return motion, result


@pytest.mark.parametrize("command,drift,count", [("close", .004, 12), ("open", .006, 8)])
def test_stationary_gripper_accepts_pd_drift_after_two_quiet_samples(command, drift, count):
    # A moving sample just before the minimum duration must reset the quiet count.
    motion, result = _gripper_motion(command, drift, .07, lambda step: .061 if step == count - 1 else .015)
    assert result == (True, "stable_gap", {})
    assert motion.rb.steps == count + 1
    assert motion.gap_floor == (.052 if command == "close" else None)


@pytest.mark.parametrize("drift,rotation,speed", [(.016, 0., 0.), (.006, .11, 0.), (.006, .07, .061)])
def test_gripper_rejects_excess_deflection_or_arm_motion(drift, rotation, speed):
    motion, (success, reason, _) = _gripper_motion("close", drift, rotation, lambda step: speed)
    assert not success and reason == "segment_stall"
    assert motion.gap_floor is None


@pytest.mark.parametrize("old_floor", [None, .071, .058])
def test_attach_seeds_encoder_floor_and_observe_releases_empty_grasp(old_floor):
    scene = _HeldScene()
    motion, h = scene.motion, scene.h
    scene.observe(0)
    motion.gap_floor = old_floor
    assert motion._attach("part")
    assert motion.gap_floor == (min(old_floor, scene.opening) if old_floor is not None else scene.opening)

    # Capture applies the previous model's mask before observe reads the new encoder.
    shape = h.checker.attached.pts_site
    scene.opening = .002
    frames = scene.frames(1)
    _set_held_masks(frames, np.eye(3), scene.pose, shape)
    motion.observe(*frames)
    assert h.held is None and h.checker.attached is None and motion.gap_floor is None
    assert not h.objects and not h.id_map
    assert all("held_box" not in fr.meta and "held_mask" not in fr.meta for fr in frames)
    assert scene.body_points(h.scene.cloud).any()


def test_carve_hollow_payload_at_each_site_pose_preserves_occupied_voxels():
    # The shell lies 40 mm to 160 mm forward of the site, away from the arm.
    grid = np.stack(np.meshgrid([-.05, 0., .05], [-.06, 0., .06], [.04, .10, .16], indexing="ij"), -1)
    surface = np.delete(grid.reshape(-1, 3), 13, axis=0)
    rotation = rotvec_to_mat(np.array([0., np.pi / 2, 0.]))
    rm = SimpleNamespace(points=SimpleNamespace(local=[np.array([[0., 0., -.30]])], group=[0], radius=[.01]),
                         full_q=lambda q, finger: q)
    rm.fk = lambda q: (np.tile(np.eye(3), (len(q), 1, 1, 1)), np.zeros((len(q), 1, 3)))
    rm.site_pose = lambda q, R, P: (np.tile(rotation, (len(q), 1, 1)), q[:, :3])
    h = ReHAMHarness.__new__(ReHAMHarness)
    h.swept = []
    h.scene = SceneMap([-.2, -.2, -.1], [.5, .5, .3], res=.01)
    h.checker = Checker(rm, h.scene, {})
    h.rm = rm
    h.checker.attached = Attached(1, surface, .04)
    poses = np.zeros((2, 7))
    poses[1, :3] = [.07, .20, .05]
    interior = poses[:, :3] + np.array([0., 0., .10]) @ rotation.T
    occupied = interior + [0., .015, 0.]
    h.scene.add_surface(occupied)
    empty_cells, occupied_cells = tuple(h.scene.index(interior).T), tuple(h.scene.index(occupied).T)
    h.scene.label[occupied_cells] = 7
    h.carve_robot(poses, hulls=False)
    assert np.all(h.scene.state[empty_cells] == UNKNOWN)
    h.carve_robot(poses)
    assert np.all(h.scene.state[empty_cells] == FREE)
    assert np.all(h.scene.state[occupied_cells] == OCC) and np.all(h.scene.label[occupied_cells] == 7)
    np.testing.assert_allclose(h.scene.cloud, occupied)
    outside = interior + [0., .09, 0.]
    assert np.all(h.scene.state[tuple(h.scene.index(outside).T)] == UNKNOWN)
