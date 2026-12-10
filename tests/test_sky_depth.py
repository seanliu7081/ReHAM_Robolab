"""Far-range rays carve observed free space without creating geometry."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab.droid_sim import (
    DroidSimRobot, Frame, LEFT_CAMERA, ROBOLAB_CAMERA_MAP, _downsample_rgbd_2x,
)
from reham_robolab.perception import FREE, UNKNOWN, SceneMap
from reham_robolab.measure import measure


def box_frame(raw):
    depth = np.asarray(raw, dtype=np.float32)
    rgb, depth, k, edge = _downsample_rgbd_2x(
        np.zeros((*depth.shape, 3), np.uint8), depth,
        np.array([[2., 0., 1.], [0., 2., 1.], [0., 0., 1.]]),
    )
    return Frame(LEFT_CAMERA, rgb, depth, k, np.eye(4), np.zeros_like(edge),
                 0, np.zeros(9), {"edge_mask": edge})


def ray_scene(frame):
    # One voxel-wide optical axis. Its centers are at z=0.1, 0.2, ..., 0.9 m.
    scene = SceneMap([-.05, -.05, .05], [.05, .05, .95], res=.1)
    scene.integrate(frame)
    scene.finalize()
    return scene


@pytest.mark.parametrize("block", [
    [[np.inf, np.inf], [np.inf, np.inf]],
    [[np.inf, 10.], [15., 998.]],
])
def test_far_depth_carves_free_without_cloud(block):
    frame = box_frame(block)
    assert frame.depth.dtype == np.float32
    assert np.isposinf(frame.depth).all() and not frame.meta["edge_mask"].any()
    scene = ray_scene(frame)
    assert np.all(scene.state == FREE)
    assert not len(scene.cloud)
    assert not len(frame.backproject()[0])


def test_mixed_block_carves_only_to_nearest_foreground():
    frame = box_frame([[.6, np.inf], [np.inf, np.inf]])
    assert frame.depth.item() == pytest.approx(.6)
    assert frame.meta["edge_mask"].item()
    scene = ray_scene(frame)
    assert scene.state[tuple(scene.index([0., 0., .3]))] == FREE
    assert scene.state[tuple(scene.index([0., 0., .8]))] == UNKNOWN
    assert not len(scene.cloud)
    assert not len(frame.backproject()[0])


@pytest.mark.parametrize("bad", [np.nan, -np.inf, -1.0, 0.0, .02])
def test_invalid_ray_is_unknown_unless_block_has_foreground(bad):
    frame = box_frame([[np.inf, 10.], [12., bad]])
    assert np.isnan(frame.depth).all()
    assert (ray_scene(frame).state == UNKNOWN).all()
    mixed = box_frame([[.6, .8], [bad, 999.]])
    assert mixed.depth.item() == pytest.approx(.6) and mixed.meta["edge_mask"].item()


def test_native_capture_distinguishes_far_invalid_and_measurable_depth():
    row = [np.inf, 800., 10., np.nan, -np.inf, .02, 0., -.1, 5.0, 9.0, .6]
    depth = np.tile(np.asarray(row, dtype=np.float32), (3, 1))
    h, w = depth.shape
    data = SimpleNamespace(output={
        "rgb": np.zeros((1, h, w, 3), np.uint8),
        "distance_to_image_plane": depth[None, ..., None],
    }, intrinsic_matrices=np.eye(3)[None])
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.env = SimpleNamespace(scene={ROBOLAB_CAMERA_MAP[LEFT_CAMERA]: SimpleNamespace(data=data)})
    rb.q = lambda: np.zeros(9)
    rb.robot_surface_world = lambda q: np.empty((0, 3))
    rb.steps = 0
    rb.downsample_2x = False
    rb._external_poses = {LEFT_CAMERA: np.eye(4)}
    frame = rb.capture(LEFT_CAMERA)
    np.testing.assert_array_equal(frame.depth[:, :3], np.full((h, 3), np.inf))
    assert np.isnan(frame.depth[:, 3:8]).all()
    np.testing.assert_allclose(frame.depth[:, 8:], depth[:, 8:])
    assert not frame.meta["edge_mask"][:, :8].any()
    assert np.isnan(frame.pixel_ray_point(2, 1)).all()
    assert np.isnan(frame.pixel_ray_point(8, 1)).all()


def test_no_point_measurement_on_sky_next_to_finite_surface():
    frame = box_frame(np.full((6, 6), 0.6))
    frame.depth[1, 1] = np.inf
    assert np.isnan(frame.pixel_ray_point(1, 1)).all()
    np.testing.assert_allclose(frame.pixel_ray_point(0, 0)[2], .6)
    request = {"id": "sky", "kind": "point", "view": LEFT_CAMERA,
               "pixel": [1, 1], "query": None, "region": None, "frame_id": 0}
    result = measure([frame], [request], 0, None)["results"][0]
    assert result["status"] == "unavailable" and result["reason"] == "selected_pixel_depth_unavailable"


def test_robot_silhouette_does_not_cover_far_pixels():
    rb = DroidSimRobot.__new__(DroidSimRobot)
    # Both rays project a robot point; the far ray must remain outside the mask.
    rb.robot_surface_world = lambda q: np.array([[1., 1., .5], [1.5, 1., .5]])
    depth = np.full((6, 6), np.inf, np.float32)
    depth[2, 2] = .5
    depth[3, 2] = np.nan
    mask = rb._render_robot_mask(None, depth, np.eye(3), np.eye(4))
    assert mask[2, 2] and mask[3, 2]
    assert not np.any(mask & np.isposinf(depth))
