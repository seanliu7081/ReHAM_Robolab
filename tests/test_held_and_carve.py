"""Regression tests for observed obstacle history and attached-object geometry."""
from types import SimpleNamespace

import numpy as np

from reham_robolab.droid_sim import DroidSimRobot, Frame
from reham_robolab.perception import OCC, SceneMap
from reham_robolab.reham import ReHAMHarness, ReHAMMotion, _set_held_masks


def test_grazing_pixels_are_masked_without_erasing_a_previously_observed_surface():
    # A 16 mm gap separates the static surface from the arm as the arm crosses
    # its viewing ray. The grazing return falls six pixels from the mesh sample,
    # outside the original 11x11 depth-buffer filter but only 6 mm away in 3D.
    k = np.array([[500., 0., 8.5], [0., 500., 8.5], [0., 0., 1.]])
    static_point = np.array([0., 0., .516])
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.steps = 0
    rb.q = lambda: np.full(9, rb.steps, dtype=float)
    rb.robot_surface_world = lambda q=None: np.array([[1. if rb.steps == 0 else 0., 0., .5]])
    h = ReHAMHarness.__new__(ReHAMHarness)
    h.scene = SceneMap([-.0325, -.0325, .45], [.0325, .0325, .56], res=.005)
    h.rb, h.held, h.swept, h.recorder = rb, None, [], None
    h.checker = SimpleNamespace(attached=None, world_points=lambda q, finger: (rb.robot_surface_world()[None], None))
    h.rm = SimpleNamespace(points=SimpleNamespace(local=[]), full_q=lambda q, finger: q, fk=lambda q: ([], []))
    motion = ReHAMMotion.__new__(ReHAMMotion)
    motion.h, motion.frames = h, ()

    def frame(name, depth):
        edge = np.zeros_like(depth, bool)
        mask = rb._render_robot_mask(rb.q(), depth, k, np.eye(4), edge)
        return Frame(name, np.zeros((*depth.shape, 3), np.uint8), depth, k, np.eye(4),
                     mask, rb.steps, rb.q(), {"edge_mask": edge})

    missing = np.full((17, 17), np.nan, dtype=np.float32)
    first = missing.copy()
    first[8, 8] = static_point[2]
    motion.observe(frame("external_left", first), frame("external_right", missing), frame("wrist", missing))
    # Use the captured float32 position when selecting the corresponding voxel.
    static_index = tuple(h.scene.index(h.scene.cloud[0]))
    assert h.scene.state[static_index] == OCC
    np.testing.assert_allclose(h.scene.cloud, static_point[None], atol=1e-6)

    rb.steps = 1
    second = np.full_like(missing, np.inf)
    second[8, 8] = .5
    second[8, 14] = .5   # Within the current robot mesh's 12 mm band.
    second[14, 8] = .53  # Same pixel separation, with a 30 mm physical gap.
    left = frame("external_left", second)
    assert left.robot_mask[8, 14]
    assert not left.robot_mask[14, 8]
    assert not left.robot_mask[np.isposinf(second)].any()
    motion.observe(left, frame("external_right", missing), frame("wrist", missing))

    assert h.scene.state[static_index] == OCC
    assert np.any(np.linalg.norm(h.scene.cloud - static_point, axis=1) < 1e-6)
    assert not np.any(np.linalg.norm(h.scene.cloud - [.006, 0., .5], axis=1) < 1e-6)


def test_new_foreground_in_projected_payload_silhouette_is_measured():
    depth = np.full((33, 33), np.nan, dtype=np.float32)
    depth[16, 16] = .60
    depth[16, 20] = .40
    intrinsics = np.array([[500., 0., 16.5], [0., 500., 16.5], [0., 0., 1.]])
    frame = Frame("external_left", np.zeros((33, 33, 3), np.uint8), depth, intrinsics,
                  np.eye(4), np.zeros_like(depth, bool), 0, np.zeros(9))
    payload = np.array([0., 0., depth[16, 16]])
    _set_held_masks((frame,), np.eye(3), payload, np.zeros((1, 3)))
    assert frame.meta["held_mask"][16, 20]

    scene = SceneMap([-.015, -.015, .355], [.015, .015, .625], res=.01)
    scene.integrate(frame, extra_mask=frame.meta["held_mask"], held_box=frame.meta["held_box"])
    scene.finalize()
    foreground = np.array([.40 * 4 / 500, 0., .40])
    np.testing.assert_allclose(scene.cloud, foreground[None], atol=1e-7)
    assert scene.state[tuple(scene.index(foreground))] == OCC
    assert scene.state[tuple(scene.index(payload))] != OCC


def _pad_cloud_component(include_shelf):
    """A narrow 30 cm part with a small horizontal flange and an optional connected shelf."""
    p = np.array([0., 0., .405])
    # Vertical shaft with a 195-return flange 10 cm below the grasp.
    heights = np.arange(.105, .406, .005)
    offsets = np.array([[x, y] for x in (-.005, 0., .005) for y in (-.005, 0., .005)])
    shaft = np.column_stack((np.tile(offsets, (len(heights), 1)), np.repeat(heights, len(offsets))))
    flange = np.array([[x * .005, y * .005, .305] for x in range(-7, 8) for y in range(-6, 7)])
    points = np.vstack((shaft, flange))
    if include_shelf:
        # The shaft touches this plate; distance filtering alone would keep it connected.
        shelf = np.array([[x * .005, y * .005, .105] for x in range(-64, 65) for y in range(-12, 13)])
        points = np.vstack((points, shelf))
    motion = ReHAMMotion.__new__(ReHAMMotion)
    motion.h = SimpleNamespace(gripper_geom={"pad_z": (-.018, .018), "pad_y": .012},
                               scene=SceneMap([-.4, -.2, 0.], [.4, .2, .5], table_z=0.),
                               table_xy=(-.4, .4, -.2, .2), visual_table_z=0.)
    motion.frames = [SimpleNamespace(robot_mask=np.zeros(1, bool),
                                     backproject=lambda mask, stride: (points, None))]
    return motion._pad_component(np.eye(3), p, .060)


def test_compact_horizontal_flange_remains_connected_to_distal_shaft():
    pts = _pad_cloud_component(include_shelf=False)
    assert pts[:, 2].min() < .11
    assert np.count_nonzero(np.isclose(pts[:, 2], .305) & (np.abs(pts[:, 0]) > .017)) >= 75


def test_wide_horizontal_support_is_excluded_from_pad_component():
    pts = _pad_cloud_component(include_shelf=True)
    assert .112 <= pts[:, 2].min() < .125
    assert not np.any(np.abs(pts[:, 0]) > .040)
    assert np.count_nonzero(np.isclose(pts[:, 2], .305) & (np.abs(pts[:, 0]) > .017)) >= 75


class _HeldScene:
    """Pinhole RGB-D measurements of a rectangular part grasped at one end."""

    def __init__(self):
        from reham_robolab.motion import Checker

        self.pose = np.array([0., 0., .4])
        self.opening = .060
        h = ReHAMHarness.__new__(ReHAMHarness)
        h.table_xy = (-.25, .25, -.12, .12)
        h.table_z = h.visual_table_z = 0.
        h.scene = SceneMap([-.25, -.12, 0.], [.25, .12, .72], res=.01,
                           table_z=h.table_z, table_xy=h.table_xy)
        h.scene.out_of_view_free_z = .12
        h.gripper_geom = {"pad_z": (-.018, .018), "pad_y": .012, "pad_inner_open": .04}
        h.objects, h.id_map = {}, {}
        h.held = h.held_width = h.recorder = None
        h.rm = SimpleNamespace(points=SimpleNamespace(group=np.array([]), radius=np.array([])),
                               site_pose=lambda q: (np.eye(3)[None], q[:, :3]))
        h.rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), self.pose.copy()),
                               finger_opening=lambda: self.opening)
        h.checker = Checker(h.rm, h.scene, h.objects)
        h.carve_robot = lambda: None
        h.log = lambda *args, **kwargs: None
        # Red-channel mask stands in for a semantic segmenter; all downstream
        # extraction, reprojection, voxel fusion and clearance checks are real.
        h.seg = SimpleNamespace(detect=lambda rgb, query: [(rgb[:, :, 0] > 0, 1.)])
        self.motion = ReHAMMotion.__new__(ReHAMMotion)
        self.motion.rb = h.rb
        self.motion.h = self.h = h
        self.motion.frames = ()
        self.motion.gripper_command = "close"
        self.motion.grasp_name = self.motion.close_pose = self.motion.gap_floor = None
        self.motion.gaps = [.060] * 5
        self.motion._held_radius = .14

    def frames(self, step, length=.30, mask_length=None, half_width=.025, one_side=False, face_offset=0.):
        # The object moves in x; the fixed, opposing cameras see its two faces.
        # The wrist view shares the first perspective in this fixture.
        rows, cols = np.indices((180, 220))
        k = np.array([[200., 0., 110.5], [0., 200., 90.5], [0., 0., 1.]])
        frames = []
        for name, sign in (("external_left", 1), ("external_right", -1), ("wrist", 1)):
            transform = np.eye(4)
            transform[:3, :3] = [[sign, 0., 0.], [0., 0., sign], [0., -1., 0.]]
            transform[:3, 3] = [0., -sign * .4, .25]
            d = .398
            x = sign * d * (cols + .5 - k[0, 2]) / k[0, 0]
            z = .25 - d * (rows + .5 - k[1, 2]) / k[1, 1]
            visible = ((np.abs(x - self.pose[0] - face_offset) <= half_width) & (z <= self.pose[2])
                       & (z >= self.pose[2] - length))
            if one_side and sign < 0:
                visible[:] = False
            rgb = np.zeros((*rows.shape, 3), np.uint8)
            rgb[:, :, 0] = visible & (z >= self.pose[2] - (length if mask_length is None else mask_length))
            depth = np.where(visible, d, np.nan).astype(np.float32)
            q = np.r_[self.pose, np.zeros(4), self.opening / 2, -self.opening / 2]
            frames.append(Frame(name, rgb, depth, k, transform, np.zeros_like(visible), step, q))
        return frames

    def observe(self, step, **kwargs):
        self.motion.observe(*self.frames(step, **kwargs))

    def body_points(self, points):
        delta = points - self.pose
        return ((np.abs(delta[:, 0]) <= .031) & (np.abs(delta[:, 1]) <= .012)
                & (delta[:, 2] >= -.306) & (delta[:, 2] <= .006))


def test_attach_immediately_restores_prior_and_marks_current_frames():
    from reham_robolab.perception import FREE, UNKNOWN

    scene = _HeldScene()
    h = scene.h
    sky = tuple(h.scene.index([0., 0., .655]))
    scene.observe(0)
    assert not h.scene.seen[sky]
    assert h.scene.state[sky] == UNKNOWN and not h.scene.prior_free[sky]
    assert scene.body_points(h.scene.cloud).any()
    assert scene.motion._attach("part")
    assert h.scene.state[sky] == FREE and h.scene.prior_free[sky]
    assert not scene.body_points(h.scene.cloud).any()
    for frame in scene.motion.frames:
        assert frame.meta["held_mask"].any()
        _, _, lo, hi = frame.meta["held_box"]
        np.testing.assert_allclose(lo, h.checker.attached.pts_site.min(axis=0) - .015)
        np.testing.assert_allclose(hi, h.checker.attached.pts_site.max(axis=0) + .015)


def test_elastic_compression_and_self_occlusion_preserve_long_payload_without_ghosts():
    scene = _HeldScene()
    h, motion = scene.h, scene.motion
    scene.observe(0)
    assert motion._attach("part")
    assert h.checker.attached.model_site[:, 2].min() < -.29
    initial_radius = motion._held_radius
    assert initial_radius >= .31
    # Hide the lower body at normal 2 mm elastic compression. Then reveal it
    # after moving the hand beyond the original vacated box.
    scene.opening = .058
    for step, x, visible_length in ((1, .065, .10), (2, .125, .30), (3, .16, .10)):
        scene.pose[0] = x
        scene.observe(step, length=visible_length)
        assert h.checker.attached.model_site[:, 2].min() < -.29
        assert motion._held_radius >= initial_radius
        occupied_body = scene.body_points(h.scene.centers).reshape(h.scene.shape)
        assert not np.any((h.scene.state == OCC) & occupied_body)
        assert not scene.body_points(h.scene.cloud).any()


def test_large_gap_change_requires_sufficient_observed_extent_before_replacing_model():
    for visible_length, should_replace in ((.10, False), (.26, True)):
        scene = _HeldScene()
        h, motion = scene.h, scene.motion
        scene.observe(0)
        assert motion._attach("part")
        initial_radius = motion._held_radius
        scene.opening = .054
        scene.pose[0] = .08
        scene.observe(1, length=visible_length)
        distal_length = -h.checker.attached.model_site[:, 2].min()
        if should_replace:
            assert .25 < distal_length < .27
        else:
            assert distal_length > .29
        assert abs(h.held_width - scene.opening) < 1e-8
        assert motion._held_radius >= initial_radius


def test_large_gap_change_preserves_model_with_too_few_connected_samples():
    scene = _HeldScene()
    h, motion = scene.h, scene.motion
    scene.observe(0, length=.12)
    assert motion._attach("part")
    scene.opening = .054
    # A single visible strip spans over 75% of this part but contains <32
    # downsampled points. It must not replace the broad model of the grip.
    frames = scene.frames(1, length=.11, half_width=.001, one_side=True)
    motion.frames = frames
    live = motion._pad_component(np.eye(3), scene.pose, scene.opening)
    assert 8 <= len(live) < 32
    assert np.linalg.norm(np.ptp(live, axis=0)) >= .75 * np.linalg.norm(np.ptp(h.checker.attached.model_site, axis=0))
    motion.frames = ()
    motion.observe(*frames)
    assert np.ptp(h.checker.attached.model_site[:, 0]) > .040
    assert abs(h.held_width - scene.opening) < 1e-8


def test_pad_extension_uses_semantic_seed_and_respects_known_static_geometry():
    from reham_robolab.perception import ObjectModel

    for obstacle_x, obstacle_y, label, safe in ((.13, .006, 2, True), (0., .006, 2, False), (0., .015, 0, False)):
        scene = _HeldScene()
        h, motion = scene.h, scene.motion
        # The semantic mask sees the neck only. RGB-D is continuous to the tip;
        # a nearby known object or an independent unlabelled measured surface
        # 13 mm from that extension must veto merging, even in unobserved space.
        scene.observe(0, mask_length=.06)
        patch = np.array([[obstacle_x + i * .004, obstacle_y, scene.pose[2] - .24 + j * .004]
                          for i in range(-3, 4) for j in range(-2, 3)])
        h.scene.add_surface(patch)
        if label:
            obstacle = ObjectModel(label, "fixture", "fixture", "obstacle", patch[:, 2].min())
            obstacle.set_points(patch)
            h.objects[label] = obstacle
            h.id_map[obstacle.name] = label
            h.scene.insert_object(obstacle)
        h.scene.finalize()
        assert motion._attach("part")
        distal_length = -h.checker.attached.model_site[:, 2].min()
        if safe:
            assert distal_length > .29
        else:
            assert .045 < distal_length < .075
        occupied = tuple(h.scene.index(patch).T)
        assert np.all(h.scene.state[occupied] == OCC)
        assert np.all(h.scene.label[occupied] == label)


def test_newly_revealed_distal_geometry_can_expand_a_partial_grasp_model():
    scene = _HeldScene()
    h, motion = scene.h, scene.motion
    scene.observe(0, length=.10)
    assert motion._attach("part")
    assert -.11 < h.checker.attached.model_site[:, 2].min() < -.095
    scene.pose[0] = .13
    scene.observe(1, length=.30)
    assert h.checker.attached.model_site[:, 2].min() < -.29
    assert motion._held_radius > .31
    assert not scene.body_points(h.scene.cloud).any()


def test_attachment_uses_visible_semantic_surface_near_side_of_closed_pads():
    scene = _HeldScene()
    motion = scene.motion
    scene.observe(0, length=.08, half_width=.006, face_offset=.062)
    # The measured portion is hidden near the grip site. It sits within
    # association distance of a pad, while no pixel seeds the pad component.
    assert not len(motion._object_points("part", scene.pose[None], holding=True))
    assert not len(motion._pad_component(np.eye(3), scene.pose, scene.opening))
    assert motion._attach("part")
    assert scene.h.checker.attached.model_site[:, 0].min() > .05


def test_new_view_cannot_remove_occluded_beam_through_free_neighbors():
    # The old beam filled a connected 5x9 patch. In a new view the arm obscures
    # its centre and many adjacent rays genuinely see through the former edge.
    k = np.array([[110., 0., 16.5], [0., 110., 16.5], [0., 0., 1.]])
    scene = SceneMap([-.2, -.2, 0], [.2, .2, .6], res=.005)
    rgb = np.zeros((32, 32, 3), np.uint8)
    mask = np.zeros((32, 32), bool)
    first = np.full((32, 32), np.nan)
    first[14:19, 14:23] = .50
    scene.integrate(Frame("external_left", rgb, first, k, np.eye(4), mask, 0, np.zeros(9)))
    scene.finalize()
    centre = np.array([0., 0., .50])
    centre_cell = tuple(scene.index(centre))
    initial_count = len(scene.cloud)
    assert initial_count == 45 and scene.state[centre_cell] == OCC

    second = np.full_like(first, np.inf)
    second[:, 13:18] = .48
    mask[:, 13:18] = True
    scene.integrate(Frame("external_left", rgb, second, k, np.eye(4), mask, 1, np.zeros(9)))
    scene.finalize()
    assert len(scene.cloud) < initial_count - 5
    assert scene.state[centre_cell] == OCC
    assert np.any(np.linalg.norm(scene.cloud - centre, axis=1) < 1e-7)


def test_sky_ray_at_voxel_center_cannot_clear_an_occluded_corner_sample_or_its_label():
    from reham_robolab.perception import FREE

    k = np.array([[300., 0., 16.5], [0., 300., 16.5], [0., 0., 1.]])
    scene = SceneMap([-.2, -.2, 0.], [.2, .2, .6], res=.01)
    rgb = np.zeros((32, 32, 3), np.uint8)
    missing = np.full((32, 32), np.nan)
    clear_mask = np.zeros_like(missing, bool)

    def frame(depth, mask, step):
        return Frame("external_left", rgb, depth, k, np.eye(4), mask, step, np.zeros(9))

    # The target's measured return lies on the cell corner at pixel (16,16).
    # The cell centre projects three pixels away, where the second view sees sky.
    first = missing.copy()
    first[16, 16] = .50
    labels = np.zeros_like(first, dtype=np.int16)
    labels[16, 16] = 7
    scene.integrate(frame(first, clear_mask, 0), labels=labels)
    index = tuple(scene.index(np.array([0., 0., .50])))
    assert scene.state[index] == OCC and scene.label[index] == 7
    sky = np.full_like(first, np.inf)
    occluded = sky.copy()
    occluded[15:18, 15:18] = .48
    scene.integrate(frame(occluded, np.isfinite(occluded), 1))
    assert scene.state[index] == OCC and scene.label[index] == 7
    scene.merge_cloud()
    np.testing.assert_allclose(scene.cloud, [[0., 0., .50]])

    # Now the same ray actually sees through the former sample.
    scene.integrate(frame(sky, clear_mask, 2))
    assert scene.state[index] == FREE and scene.label[index] == 0
    scene.merge_cloud()
    assert not len(scene.cloud)


def test_attach_clears_witnessed_surface_but_keeps_static_points_at_both_grasp_poses():
    scene = _HeldScene()
    h = scene.h
    scene.observe(0)
    close_position = scene.pose + [-.12, 0., 0.]
    scene.motion.close_pose = np.eye(3), close_position
    # The old pose contributes one measured return belonging to the part. The two
    # separate fixture points lie 12 mm off the face, inside the 15 mm envelope.
    old_part = [-.12, -.0045, .25]  # 2.5 mm of slip from the reconstructed grasp face
    fixtures = np.array([[-.12, .014, .25], [0., .014, .25]])
    h.scene.add_surface(np.vstack([old_part, fixtures]))
    assert scene.motion._attach("part")
    assert not np.any(np.linalg.norm(h.scene.cloud - old_part, axis=1) < 1e-8)
    for point in fixtures:
        assert np.any(np.linalg.norm(h.scene.cloud - point, axis=1) < 1e-8)
        assert h.scene.state[tuple(h.scene.index(point))] == OCC


def test_grasp_clear_needs_a_surface_witness_and_preserves_shared_and_labelled_cells():
    from reham_robolab.perception import FREE, UNKNOWN

    scene = SceneMap([0, 0, 0], [.08, .05, .05], res=.01)
    shared_target, shared_static = [.001, .001, .001], [.009, .009, .009]
    labelled, target_only = [.021, .001, .001], [.031, .001, .001]
    scene.add_surface([shared_target, shared_static, labelled, target_only])
    scene.label[2, 0, 0] = 7
    scene.state[4, 0, 0] = OCC  # no cloud witness attributing this cell to the held object
    witnesses = np.array([shared_target, labelled, target_only, [.041, .001, .001]])
    assert scene.clear_box(np.eye(3), np.zeros(3), witnesses.min(0), witnesses.max(0), .015, witnesses) == 2
    np.testing.assert_allclose(scene.cloud, [shared_static, labelled])
    assert scene.state[0, 0, 0] == OCC
    assert scene.state[2, 0, 0] == OCC and scene.label[2, 0, 0] == 7
    assert scene.state[3, 0, 0] == FREE
    assert scene.state[4, 0, 0] == OCC
    assert scene.state[1, 0, 0] == UNKNOWN


def test_moving_held_envelope_and_trace_retries_preserve_historical_shelf():
    from reham_robolab.tracemotion import TraceMotion

    scene = _HeldScene()
    h = scene.h
    scene.observe(0)
    assert scene.motion._attach("part")
    surface_y = h.checker.attached.pts_site[:, 1].max()
    # A fixture becomes visible at the vacated grasp site. The wall at the future
    # hand pose was measured before the grasped object approaches to within 12 mm.
    fixtures = np.array([[0., -.002, .25], [.125, surface_y + .012, .25]])
    h.scene.add_surface(fixtures)
    scene.pose[0] = .125
    frames = scene.frames(1)
    for frame in frames:
        frame.depth.fill(np.nan)
    scene.motion.observe(*frames)
    attempts = []

    def snapshot(tag):
        for point in fixtures:
            assert np.any(np.linalg.norm(h.scene.cloud - point, axis=1) < 1e-8)
            assert h.scene.state[tuple(h.scene.index(point))] == OCC
        attempts.append(tag)

    transit = TraceMotion(h, device="cpu")
    transit._snapshot = snapshot
    transit.request = lambda *args: SimpleNamespace(ends=[])
    transit.plan = lambda *args: SimpleNamespace(result="certified", stats={}, end_index=None)
    transit.valid = lambda *args: len(attempts) == 2
    transit.react = lambda *args: None
    transit.execute = lambda *args: SimpleNamespace(status="done")
    assert transit.move([], "carry").status == "done"
    assert attempts == ["carry", "carry"]
