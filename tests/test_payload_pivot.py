import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham_robolab.droid_sim import Frame
from reham_robolab.perception import OCC, ObjectModel, SceneMap, depth_disproves_points
from reham_robolab.reham import _set_held_masks
from test_held_and_carve import _HeldScene


def _pivot_frames(scene, step, angle, length=.280, mask_length=None):
    """RGB-D of the two faces of a bar rotating in the camera image plane."""
    rows, cols = np.indices((240, 360))
    k = np.array([[230., 0., 180.5], [0., 230., 120.5], [0., 0., 1.]])
    axis = np.array([np.cos(angle), -np.sin(angle)])
    perpendicular = np.array([-axis[1], axis[0]])
    frames = []
    for name, sign in (("external_left", 1), ("external_right", -1), ("wrist", 1)):
        pose = np.eye(4)
        pose[:3, :3] = [[sign, 0., 0.], [0., 0., sign], [0., -1., 0.]]
        pose[:3, 3] = [0., -sign * .4, .17]
        distance = .398
        x = sign * distance * (cols + .5 - k[0, 2]) / k[0, 0]
        z = .17 - distance * (rows + .5 - k[1, 2]) / k[1, 1]
        hand_xz = np.stack([x - scene.pose[0], z - scene.pose[2]], axis=-1)
        along = hand_xz @ axis
        part = (along >= -.003) & (along <= length) & (np.abs(hand_xz @ perpendicular) <= .008)
        rgb = np.zeros((*rows.shape, 3), np.uint8)
        rgb[:, :, 0] = part if mask_length is None else part & (along <= mask_length)
        background = 1.0 if name == "external_right" else np.inf
        depth = np.where(part, distance, background).astype(np.float32)
        if step == 1:
            # The old tip is hidden in every view. Once the old shaft is seen through,
            # a disconnected patch at this tip cannot remain attached to the new shaft.
            depth[x > scene.pose[0] + .235] = np.nan
        q = np.r_[scene.pose, np.zeros(4), scene.opening / 2, -scene.opening / 2]
        frames.append(Frame(name, rgb, depth, k, pose, np.zeros_like(part), step, q))
    return frames


def test_horizontal_to_hanging_payload_replaces_occluded_tip_at_fixed_gap():
    test_scene = _HeldScene()
    test_scene.pose[:] = [-.09, 0., .298]
    motion, h = test_scene.motion, test_scene.h
    events = []
    h.log = lambda event, **data: events.append((event, data))
    motion.observe(*_pivot_frames(test_scene, 0, 0.0))
    assert motion._attach("part")
    assert h.checker.attached.model_site[:, 0].max() > .27
    initial_gap = h.held_width
    motion._held_radius = .36  # Margin carried over from an earlier, broader observation.

    angle = np.deg2rad(85)
    motion.observe(*_pivot_frames(test_scene, 1, angle))
    live = h.checker.attached.model_site
    assert h.held_width == initial_gap
    assert any(event == "v3_payload_pivot" for event, _ in events)
    assert .015 <= (test_scene.pose[2] + live[:, 2].min()) <= .022
    assert live[:, 0].max() < .040
    assert h.checker.attached.pts_site[:, 0].max() < .040
    assert .30 <= motion._held_radius < .32
    axis = np.array([np.cos(angle), 0., -np.sin(angle)])
    probes = np.linspace(.01, .275, 16)[:, None] * axis
    assert cKDTree(live).query(probes)[0].max() < .006


def test_ray_disproof_preserves_masked_missing_and_foreground_pixels():
    k = np.array([[100., 0., 15.5], [0., 100., 3.5], [0., 0., 1.]])
    cols = np.array([3, 7, 11, 15, 19, 23, 27])
    z = .5
    points = np.column_stack([(cols + .5 - k[0, 2]) * z / k[0, 0], np.zeros(7), np.full(7, z)])
    depth = np.full((7, 31), np.inf)
    depth[3, 7] = np.nan
    depth[2, 11] = .495       # adjacent foreground protects the centre ray
    depth[3, 15] = .510       # only 10 mm behind this point
    depth[3, 19] = 12.0       # finite far clipping
    depth[3, 23] = -.01       # missing depth convention
    robot = np.zeros_like(depth, bool)
    robot[3, 27] = True
    f = Frame("external_left", np.zeros((*depth.shape, 3), np.uint8), depth, k, np.eye(4), robot, 1, np.zeros(9))
    assert depth_disproves_points(f, points, .012, occlusion_mask=robot).tolist() == [
        True, False, False, False, True, False, False
    ]


def test_local_ray_evidence_prunes_one_sample_without_shrinking_the_occluded_model():
    from reham_robolab.motion import Attached

    test_scene = _HeldScene()
    motion, h = test_scene.motion, test_scene.h
    p = np.array([0., 0., .4])
    old = np.column_stack([np.linspace(-.10, .10, 40), np.zeros(40), np.zeros(40)])
    att = Attached(1, old, 0., old, np.array([0., 0., 1.]))
    k = np.array([[800., 0., 220.5], [0., 800., 4.5], [0., 0., 1.]])
    depth = np.full((9, 450), np.nan)
    f = Frame("external_left", np.zeros((*depth.shape, 3), np.uint8), depth, k, np.eye(4),
              np.zeros_like(depth, bool), 1, np.zeros(9))
    uv, _ = f.project(p + old)
    u, v = np.floor(uv[20]).astype(int)
    depth[v-1:v+2, u-1:u+2] = 1.
    motion.frames = [f]
    h.held, h.held_width, motion._held_radius = 1, .06, .20
    updated = motion._update_held_surface(att, old[:8].copy(), np.eye(3), p, .06)
    distance = cKDTree(updated.model_site).query(old)[0]
    assert distance[20] > .005
    assert np.max(np.delete(distance, 20)) < 1e-10
    assert motion._held_radius == .20


def test_rigid_swing_replaces_model_and_clears_only_witnessed_ghost():
    scene = _HeldScene()
    scene.pose[:] = [-.09, 0., .298]
    h, motion = scene.h, scene.motion
    motion.observe(*_pivot_frames(scene, 0, 0.))
    assert motion._attach("part")
    old = h.checker.attached
    angle = np.deg2rad(85.)
    axis = np.array([np.cos(angle), 0., -np.sin(angle)])
    ghost = scene.pose + .16 * axis
    fixture = ghost + .024 * np.array([np.sin(angle), 0., np.cos(angle)])
    h.scene.add_surface([ghost, fixture])
    frames = _pivot_frames(scene, 1, angle)
    for fr in frames:
        # No ray from this observation sees through the neighbouring fixture.
        (u, v), = np.floor(fr.project(fixture[None])[0]).astype(int)
        fr.depth[v-2:v+3, u-2:u+3] = np.nan
        assert not depth_disproves_points(fr, ghost[None], .006, fr.robot_mask).any()
    motion.observe(*frames)

    assert h.checker.attached is not old
    assert h.checker.attached.model_site[:, 2].min() < -.27
    assert h.scene.state[tuple(h.scene.index(ghost))] != OCC
    assert cKDTree(h.scene.cloud).query(ghost)[0] > .0115
    assert h.scene.state[tuple(h.scene.index(fixture))] == OCC
    assert cKDTree(h.scene.cloud).query(fixture)[0] < 1e-10


@pytest.mark.parametrize("length,accepted", [(.28, True), (.36, False)])
def test_partial_grasp_uses_connected_pad_span_to_bound_lifted_swing(length, accepted):
    scene = _HeldScene()
    h, motion = scene.h, scene.motion
    scene.pose[:] = [-.09, 0., .022]
    motion.observe(*_pivot_frames(scene, 0, 0., length=.28, mask_length=.12))
    # This unlabelled return near the distal surface vetoes fusion at acquisition.
    h.scene.add_surface([scene.pose + [.24, .015, 0.]])
    h.scene.finalize()
    assert motion._attach("part")
    old = h.checker.attached
    assert .11 < np.linalg.norm(np.ptp(old.model_site, axis=0)) < .13
    span_ref = motion._held_span_ref
    assert .27 < span_ref < .29

    scene.pose[2] = .374
    angle = np.deg2rad(80.)
    frames = _pivot_frames(scene, 1, angle, length=length)
    old_world = scene.pose + old.model_site
    disproved = np.logical_or.reduce([
        depth_disproves_points(fr, old_world, .012, occlusion_mask=fr.robot_mask) for fr in frames
    ])
    assert disproved.sum() >= 60 and disproved.mean() >= .50
    motion.observe(*frames)
    live = motion._pad_component(np.eye(3), scene.pose, scene.opening)
    live_span = np.linalg.norm(np.ptp(live, axis=0))
    assert live_span == pytest.approx(length, abs=.01)
    assert bool(live_span <= 1.20 * span_ref) == accepted
    if accepted:
        updated = h.checker.attached
        assert updated is not old
        axis = np.array([np.cos(angle), 0., -np.sin(angle)])
        probes = np.linspace(.01, .275, 16)[:, None] * axis
        assert cKDTree(updated.model_site).query(probes)[0].max() < .006
        assert updated.model_site[:, 0].max() < .06
        assert updated.pts_site[:, 0].max() < .06
        assert motion._held_span_ref == max(span_ref, np.linalg.norm(np.ptp(updated.model_site, axis=0)))
    else:
        assert h.checker.attached is old
        assert motion._held_span_ref == span_ref
    motion._detach()
    assert motion._held_span_ref == 0.0


@pytest.mark.parametrize("obstruction", ["oversize", "labelled"])
def test_rejected_swing_preserves_old_model_and_excludes_new_pad_returns(obstruction):
    scene = _HeldScene()
    scene.pose[:] = [-.09, 0., .298]
    h, motion = scene.h, scene.motion
    length = .20 if obstruction == "oversize" else .28
    motion.observe(*_pivot_frames(scene, 0, 0., length=length))
    assert motion._attach("part")
    old = h.checker.attached
    angle = np.deg2rad(85.)
    axis = np.array([np.cos(angle), 0., -np.sin(angle)])
    distal = scene.pose + .18 * axis
    if obstruction == "labelled":
        patch = np.array([distal + [x, .015, z] for x in (-.003, .003) for z in (-.003, .003)])
        obj = ObjectModel(2, "fixture", "fixture", "obstacle", patch[:, 2].min())
        obj.set_points(patch)
        h.objects[2] = obj
    frames = _pivot_frames(scene, 1, angle)
    motion.observe(*frames)
    assert h.checker.attached is old
    live = motion._pad_component(np.eye(3), scene.pose, scene.opening, max_radius=.38)
    assert len(live) >= 64
    assert bool(np.linalg.norm(np.ptp(live, axis=0)) > 1.20 * np.linalg.norm(np.ptp(old.model_site, axis=0))) == (
        obstruction == "oversize"
    )
    assert not np.any(h.scene.state[tuple(h.scene.index(live).T)] == OCC)
    assert not len(h.scene.cloud) or cKDTree(h.scene.cloud).query(live)[0].min() > .012


@pytest.mark.parametrize("witness_y,accepted", [(.014, True), (0., False)])
def test_regular_extension_requires_clearance_after_current_ray_evidence(witness_y, accepted):
    scene = _HeldScene()
    h, motion = scene.h, scene.motion
    scene.observe(0, length=.10)
    assert motion._attach("part")
    old = h.checker.attached
    scene.pose[0] = .10
    witness = scene.pose + [0., witness_y, -.20]
    h.scene.add_surface([witness])
    frames = scene.frames(1, length=.30)
    seen_through = any(depth_disproves_points(fr, witness[None], .006, fr.robot_mask).any() for fr in frames)
    assert seen_through == accepted
    motion.observe(*frames)
    assert (h.checker.attached is not old) == accepted
    if accepted:
        assert h.checker.attached.model_site[:, 2].min() < -.29
    else:
        assert h.scene.state[tuple(h.scene.index(witness))] == OCC
        # The known witness survives. The newly rejected body remains absent.
        body = h.scene.cloud[scene.body_points(h.scene.cloud)]
        np.testing.assert_allclose(body, witness[None])


def test_live_3d_filter_keeps_foreground_twenty_centimetres_closer():
    k = np.array([[500., 0., 40.5], [0., 500., 16.5], [0., 0., 1.]])
    depth = np.full((33, 81), np.nan)
    depth[16, 16] = .60  # old held model
    depth[16, 50] = .60  # newly observed surface outside the old envelope
    depth[16, 54] = .40  # independent foreground near its projection
    fr = Frame("wrist", np.zeros((*depth.shape, 3), np.uint8), depth, k, np.eye(4),
               np.zeros_like(depth, bool), 1, np.zeros(9))
    returns, _ = fr.backproject()
    old, live, foreground = returns
    _set_held_masks((fr,), np.eye(3), old, np.zeros((1, 3)))
    scene = SceneMap([-.09, -.03, .35], [.09, .03, .65], res=.005)
    scene.integrate(fr, extra_mask=np.ones_like(depth, bool), held_box=fr.meta["held_box"], held_points=live[None])
    scene.finalize()
    np.testing.assert_allclose(scene.cloud, foreground[None])
    assert scene.state[tuple(scene.index(foreground))] == OCC
    assert scene.state[tuple(scene.index(live))] != OCC
