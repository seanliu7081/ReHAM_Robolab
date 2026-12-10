"""v9 P1 spec section A (diagnostics/v9_m2_20261209/P1_SPEC.md): native-resolution point ranging, a point's
local_geometry from perception.grow_region, and rounding of measurement results. No simulator: the capture path runs
on a fake single-camera environment that returns synthetic native 1280x720 RGB-D."""
from __future__ import annotations

from dataclasses import replace
import importlib.util
from itertools import count
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab import measure, config
from reham_robolab.droid_sim import (
    DroidSimRobot, Frame, LEFT_CAMERA, RIGHT_CAMERA, ROBOLAB_CAMERA_MAP, _downsample_rgbd_2x,
)
from reham_robolab.perception import grow_region
from reham_robolab.measure import _grow_window, _local_geometry, _round_p1, _visible_patch, measure
from reham_robolab.protocol import _public

ROOT = Path(__file__).resolve().parents[1]
PRE_P1 = ROOT / "diagnostics" / "v9_m2_20261209" / "pre_p1"
M1_FLAGS = "F0,F1,F2,F3,F4,F5"
P1_FLAGS = "F0,F1,F2,F3,F4,F5,P1"
TIMESTAMPS = {"captured_at_s", "measured_at_s", "generated_at_s", "served_at_s", "age_s", "elapsed_s"}

K_NATIVE = np.array([[500.0, 0.0, 640.0], [0.0, 500.0, 360.0], [0.0, 0.0, 1.0]])
CAM_Z = 0.6


def looking_down(x=0.0, y=0.0, z=CAM_Z):
    """OpenCV camera above the table looking straight down: world z = z - depth, world y = -camera y."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [x, y, z]
    return T


def render_box(T=None, K=K_NATIVE, shape=(720, 1280), top=0.05, center=(0.03, -0.02), size=(0.10, 0.04), yaw=0.5):
    """Native depth of a table (world z = 0) with a box whose top face (z = top) is a size[0] x size[1] rectangle,
    long side at `yaw`. Only the top face is drawn (a downward camera sees no sides at this footprint)."""
    T = looking_down() if T is None else T
    H, W = shape
    rows, cols = np.mgrid[0:H, 0:W]
    ray = np.stack([(cols + 0.5 - K[0, 2]) / K[0, 0], (rows + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    dirs = ray @ T[:3, :3].T  # world direction per unit camera depth
    cam = T[:3, 3]

    def depth_to_plane(z):
        return (z - cam[2]) / dirs[..., 2]

    d_top = depth_to_plane(top)
    hit = cam + dirs * d_top[..., None]
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = hit[..., 0] - center[0], hit[..., 1] - center[1]
    inside = (np.abs(c * dx + s * dy) < size[0] / 2) & (np.abs(-s * dx + c * dy) < size[1] / 2) & (d_top > 0)
    return np.where(inside, d_top, depth_to_plane(0.0)).astype(np.float32), inside


def fake_robot(native_depth, T=None, K=K_NATIVE, processed_robot_mask=None, camera=LEFT_CAMERA, steps=0):
    H, W = native_depth.shape
    data = SimpleNamespace(output={"rgb": np.zeros((1, H, W, 3), np.uint8),
                                   "distance_to_image_plane": native_depth[None, ..., None]},
                           intrinsic_matrices=K[None])
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.env = SimpleNamespace(scene={ROBOLAB_CAMERA_MAP[camera]: SimpleNamespace(data=data)})
    rb.downsample_2x = True
    rb.steps = steps
    rb.q = lambda: np.zeros(9)

    def mask(q, depth, K, T_wc, edge_mask):
        return np.zeros(depth.shape, bool) if processed_robot_mask is None else processed_robot_mask.copy()

    rb._render_robot_mask = mask
    rb._external_poses = {camera: (looking_down() if T is None else T).copy()}
    return rb


def processed_pixel(world_xyz, frame):
    """Processed integer pixel (u, v) whose centre ray passes nearest to a world point."""
    uv, _ = frame.project(np.asarray(world_xyz, float)[None])
    return [int(np.floor(uv[0, 0])), int(np.floor(uv[0, 1]))]


def point_request(pixel, view=LEFT_CAMERA, id_="p", query=None):
    return {"id": id_, "kind": "point", "view": view, "pixel": list(pixel), "query": query, "region": None,
            "frame_id": 0}


def floats(value, key=None):
    if isinstance(value, dict):
        for k, item in value.items():
            yield from floats(item, k)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from floats(item, key)
    elif isinstance(value, float):
        yield key, value


# ----------------------------------------------------------------------------------------------- A1: capture
def test_capture_keeps_native_rgbd_only_under_p1():
    depth, _ = render_box()
    robot = np.zeros((360, 640), bool)
    robot[10:20, 30:50] = True
    frames = {}
    for version, flags in (("v8", ()), ("v9", M1_FLAGS), ("v9", P1_FLAGS)):
        config.configure(version, flags)
        frames[flags] = fake_robot(depth, processed_robot_mask=robot).capture(LEFT_CAMERA)
    v8_frame, m1_frame, p1_frame = frames[()], frames[M1_FLAGS], frames[P1_FLAGS]
    assert "native" not in v8_frame.meta and "native" not in m1_frame.meta
    for frame in (m1_frame, p1_frame):  # nothing else in the frame changes
        for name in ("rgb", "depth", "K", "T_wc", "robot_mask", "q"):
            np.testing.assert_array_equal(getattr(frame, name), getattr(v8_frame, name))
        np.testing.assert_array_equal(frame.meta["edge_mask"], v8_frame.meta["edge_mask"])
        assert (frame.meta["native_shape"], frame.meta["downsample_2x"], frame.step) == ((720, 1280), True, 0)
    native = p1_frame.meta["native"]
    assert set(native) == {"depth", "K", "robot_mask"}
    assert native["depth"].dtype == np.float32 and native["depth"].shape == (720, 1280)
    np.testing.assert_array_equal(native["depth"], depth)
    np.testing.assert_array_equal(native["K"], K_NATIVE)
    np.testing.assert_array_equal(p1_frame.K[:2], native["K"][:2] / 2)
    expected = np.zeros((720, 1280), bool)
    expected[20:40, 60:100] = True
    np.testing.assert_array_equal(native["robot_mask"], expected)


def _load_pre_p1(name, monkeypatch):
    """The pre-P1 copy of a module, loaded inside the live package (its relative imports resolve to the live ones)."""
    path = PRE_P1 / f"{name}.py"
    if not path.exists():
        pytest.skip(f"pre-P1 copy {path} is not available")
    spec = importlib.util.spec_from_file_location(f"reham_robolab._pre_p1_{name}", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("version,flags", [("v8", ()), ("v9", M1_FLAGS)])
def test_capture_without_p1_matches_pre_p1_module(version, flags, monkeypatch):
    old = _load_pre_p1("droid_sim", monkeypatch)
    depth, _ = render_box()
    config.configure(version, flags)
    new_frame = fake_robot(depth).capture(LEFT_CAMERA)
    rb = old.DroidSimRobot.__new__(old.DroidSimRobot)
    rb.__dict__.update(fake_robot(depth).__dict__)
    old_frame = rb.capture(LEFT_CAMERA)
    for name in ("rgb", "depth", "K", "T_wc", "robot_mask", "q"):
        np.testing.assert_array_equal(getattr(new_frame, name), getattr(old_frame, name))
    assert new_frame.meta.keys() == old_frame.meta.keys()


# ---------------------------------------------------------------------------------------------- A2: ranging
def capture_p1(depth, T=None, robot=None, camera=LEFT_CAMERA):
    config.configure("v9", P1_FLAGS)
    return fake_robot(depth, T=T, processed_robot_mask=robot, camera=camera).capture(camera)


def test_point_ranges_on_native_block_and_same_ray():
    depth, _ = render_box()
    frame = capture_p1(depth)
    pixel = processed_pixel([0.03, -0.02, 0.05], frame)
    config.configure("v9", M1_FLAGS)
    processed = measure([frame], [point_request(pixel)], 0, None)["results"][0]
    config.configure("v9", P1_FLAGS)
    native = measure([frame], [point_request(pixel)], 0, None, table_z=0.0)["results"][0]
    assert processed["status"] == native["status"] == "ok"
    assert "depth_source" not in processed and "local_geometry" not in processed
    assert native["depth_source"] == "native_1280x720"
    # a flat box top: the native block median and the processed block mean agree, and so does the ray
    assert native["depth_m"] == pytest.approx(CAM_Z - 0.05, abs=1e-4)
    np.testing.assert_allclose(native["point_world_m"], processed["point_world_m"], atol=1e-4)
    assert native["point_world_m"][2] == pytest.approx(0.05, abs=1e-4)


def edge_scene(block):
    """Processed 640x360 frame of a 0.5 m plane left of native column 2u+1 and a 0.9 m plane right of it, with the
    native 2x2 block under processed pixel (u, v) = (300, 180) replaced by `block`."""
    u, v = 300, 180
    native = np.full((720, 1280), 0.9, np.float32)
    native[:, :2 * u + 1] = 0.5
    native[2 * v:2 * v + 2, 2 * u:2 * u + 2] = block
    return capture_p1(native), [u, v]


def test_native_depth_is_lower_median_on_a_depth_edge():
    frame, pixel = edge_scene([[0.5, 0.9], [0.5, 0.9]])
    assert frame.meta["edge_mask"][pixel[1], pixel[0]]  # the processed pixel stores d_min and is an edge pixel
    result = measure([frame], [point_request(pixel)], 0, None, table_z=0.0)["results"][0]
    assert result["status"] == "ok" and result["depth_source"] == "native_1280x720"
    assert result["depth_m"] == 0.5  # np.median would report 0.7, a depth on neither surface
    ray = np.linalg.solve(K_NATIVE, [2 * pixel[0] + 1.0, 2 * pixel[1] + 1.0, 1.0])  # block centre
    np.testing.assert_allclose(result["point_world_m"], looking_down()[:3, :3] @ (ray * 0.5) + [0, 0, CAM_Z],
                               atol=1e-4)


def test_native_depth_odd_count_is_the_median():
    frame, pixel = edge_scene([[0.5, np.nan], [0.52, 0.9]])
    result = measure([frame], [point_request(pixel)], 0, None)["results"][0]
    assert result["depth_m"] == pytest.approx(0.52, abs=1e-4) and result["depth_source"] == "native_1280x720"


def test_block_without_valid_native_depth_falls_back_to_processed():
    depth, _ = render_box()
    frame = capture_p1(depth)
    pixel = processed_pixel([0.03, -0.02, 0.05], frame)
    u, v = pixel
    native = dict(frame.meta["native"])
    native["depth"] = native["depth"].copy()
    native["depth"][2 * v:2 * v + 2, 2 * u:2 * u + 2] = [[np.nan, 0.0], [np.inf, 7.0]]
    broken = replace(frame, meta={**frame.meta, "native": native})
    result = measure([broken], [point_request(pixel)], 0, None, table_z=0.0)["results"][0]
    assert result["status"] == "ok" and result["depth_source"] == "processed_640x360"
    assert result["depth_m"] == pytest.approx(float(frame.depth[v, u]), abs=1e-4)
    assert result["local_geometry"]["samples"] > 0  # processed frame region


def test_p1_without_native_data_uses_processed_frame():
    depth, _ = render_box()
    config.configure("v8")
    frame = fake_robot(depth).capture(LEFT_CAMERA)
    config.configure("v9", P1_FLAGS)
    pixel = processed_pixel([0.03, -0.02, 0.05], frame)
    result = measure([frame], [point_request(pixel)], 0, None, table_z=0.0)["results"][0]
    assert result["depth_source"] == "processed_640x360"
    assert result["local_geometry"]["horizontal_span_m"][0] == pytest.approx(0.10, abs=0.006)


# ------------------------------------------------------------------------------------- A3: local geometry
@pytest.mark.parametrize("yaw,expected_yaw", [(0.5, 0.5), (2.0, 2.0 - np.pi), (-1.2, -1.2)])
def test_local_geometry_of_a_box_top(yaw, expected_yaw):
    depth, inside = render_box(yaw=yaw)
    frame = capture_p1(depth)
    pixel = processed_pixel([0.03, -0.02, 0.05], frame)
    grip = [0.25, -0.02, 0.15]
    result = measure([frame], [point_request(pixel)], 0, None, table_z=0.0, grip_site_xyz=grip)["results"][0]
    geo = result["local_geometry"]
    assert list(geo) == ["horizontal_span_m", "major_axis_yaw_rad", "top_z_m", "nearest_point_to_grip_site_m",
                         "samples", "is_visible_patch_only"]
    assert geo["is_visible_patch_only"] is True
    assert geo["samples"] == int(inside.sum())  # the whole visible top face, nothing of the table
    major, minor = geo["horizontal_span_m"]
    pixel_m = (CAM_Z - 0.05) / K_NATIVE[0, 0]
    assert major == pytest.approx(0.10, abs=2 * pixel_m) and minor == pytest.approx(0.04, abs=2 * pixel_m)
    assert geo["major_axis_yaw_rad"] == pytest.approx(expected_yaw, abs=0.01)
    assert -np.pi / 2 < geo["major_axis_yaw_rad"] <= np.pi / 2
    assert geo["top_z_m"] == pytest.approx(0.05, abs=1e-4)
    # nearest visible top-face point to the grip site, by brute force over the native top-face pixels
    rows, cols = np.nonzero(inside)
    native_frame = Frame(LEFT_CAMERA, None, depth, K_NATIVE, looking_down(), np.zeros_like(inside), 0, np.zeros(9))
    points, _ = native_frame.backproject(inside)
    expected = points[np.argmin(np.linalg.norm(points - grip, axis=1))]
    np.testing.assert_allclose(geo["nearest_point_to_grip_site_m"], expected, atol=1e-4)


def test_local_geometry_absent_fields():
    depth, _ = render_box()
    frame = capture_p1(depth)
    request = point_request(processed_pixel([0.03, -0.02, 0.05], frame))
    no_table = measure([frame], [request], 0, None)["results"][0]
    assert no_table["status"] == "ok" and no_table["local_geometry"] is None
    no_grip = measure([frame], [request], 0, None, table_z=0.0)["results"][0]["local_geometry"]
    assert "nearest_point_to_grip_site_m" not in no_grip and no_grip["samples"] > 0
    config.configure("v9", M1_FLAGS)
    without_p1 = measure([frame], [request], 0, None, table_z=0.0, grip_site_xyz=[0, 0, 0])["results"][0]
    assert "local_geometry" not in without_p1 and "depth_source" not in without_p1


def test_table_pixel_gets_no_snapped_patch():
    """grow_region snaps a seed at table height to the nearest valid pixel (here the box): not the measured patch."""
    depth, _ = render_box()
    frame = capture_p1(depth)
    pixel = processed_pixel([0.03, 0.06, 0.0], frame)  # table, 4 cm from the box's long side
    region = grow_region(replace(frame, rgb=None), (pixel[1], pixel[0]), 0.0, radius=0.12, min_height=0.004)
    assert region.any() and not region[pixel[1], pixel[0]]
    result = measure([frame], [point_request(pixel)], 0, None, table_z=0.0)["results"][0]
    assert result["status"] == "ok" and result["local_geometry"] is None


def test_robot_mask_bounds_the_patch():
    depth, inside = render_box(yaw=0.0)
    probe = capture_p1(depth)
    u, v = processed_pixel([0.03, -0.02, 0.05], probe)
    robot = np.zeros((360, 640), bool)
    robot[:, u + 10:] = True  # the robot covers the box top right of column u + 10
    frame = capture_p1(depth, robot=robot)
    geo = measure([frame], [point_request([u, v])], 0, None, table_z=0.0)["results"][0]["local_geometry"]
    expected = inside.copy()
    expected[:, 2 * (u + 10):] = False
    assert geo["samples"] == int(expected.sum())
    on_robot = measure([frame], [point_request([u + 12, v])], 0, None, table_z=0.0)["results"][0]
    assert on_robot["status"] == "ok" and on_robot["local_geometry"] is None


def test_local_geometry_axis_conventions():
    pts = np.array([[0.0, y, 0.1] for y in np.linspace(-0.05, 0.05, 11)] + [[0.01, 0.0, 0.1]])
    geo = _local_geometry(pts, None)
    assert geo["major_axis_yaw_rad"] == pytest.approx(np.pi / 2)  # +-y wraps to +pi/2, never -pi/2
    assert geo["horizontal_span_m"] == pytest.approx([0.10, 0.01])
    single = _local_geometry(np.array([[0.1, 0.2, 0.3]]), [0, 0, 0])
    assert single["horizontal_span_m"] == [0.0, 0.0] and single["samples"] == 1
    assert single["nearest_point_to_grip_site_m"] == [0.1, 0.2, 0.3]


def _full_region_points(frame, seed_rc, table_z):
    region = grow_region(frame, seed_rc, table_z, radius=config.P_P1.grow_radius_m, min_height=config.P_P1.grow_min_height_m)
    if not region[seed_rc]:
        return np.zeros((0, 3))
    return frame.backproject(region)[0]


@pytest.mark.parametrize("case", ["far", "near_camera", "image_border", "processed_edges"])
def test_window_gives_the_full_frame_region(case):
    """_visible_patch runs grow_region on a window around the seed: same region as on the whole image."""
    config.configure("v9", P1_FLAGS)
    K = np.array([[120.0, 0.0, 80.0], [0.0, 120.0, 60.0], [0.0, 0.0, 1.0]])
    shape = (120, 160)
    if case == "near_camera":  # box top 6 cm below the camera: z_seed - radius < 0.02, the window is the image
        T, top, center = looking_down(z=0.11), 0.05, (0.0, 0.0)
    elif case == "image_border":
        T, top, center = looking_down(), 0.05, (0.20, 0.10)
    else:
        T, top, center = looking_down(), 0.05, (0.03, -0.02)
    depth, _ = render_box(T=T, K=K, shape=shape, top=top, center=center, size=(0.30, 0.04), yaw=0.3)
    frame = Frame(LEFT_CAMERA, None, depth, K, T, np.zeros(shape, bool), 0, np.zeros(9), meta={})
    if case == "processed_edges":
        rgb, d2, K2, edge = _downsample_rgbd_2x(np.zeros((*shape, 3), np.uint8), depth, K)
        frame = Frame(LEFT_CAMERA, rgb, d2, K2, T, np.zeros(d2.shape, bool), 0, np.zeros(9), meta={"edge_mask": edge})
    uv, _ = frame.project(np.array([[*center, top]]))
    seed = (int(uv[0, 1]), int(uv[0, 0]))
    sub, _ = _grow_window(frame, seed, config.P_P1.grow_radius_m)
    if case == "near_camera":
        assert sub.depth.shape == frame.depth.shape
    else:
        assert sub.depth.size < frame.depth.size
    windowed = _visible_patch(frame, seed, 0.0)
    full = _full_region_points(frame, seed, 0.0)
    assert len(windowed) > 0
    np.testing.assert_allclose(np.sort(windowed, axis=0), np.sort(full, axis=0), atol=1e-12)


# ------------------------------------------------------------------------------------------ A4: rounding
class MaskSegmenter:
    """Every query returns four whole-image candidates with long float scores."""

    def detect(self, rgb, query):
        mask = np.ones(rgb.shape[:2], bool)
        return [(mask, 0.87654321 - 0.1 * i) for i in range(4)]


def two_view_frames():
    depth, _ = render_box()
    config.configure("v9", P1_FLAGS)
    left = fake_robot(depth).capture(LEFT_CAMERA)
    T_right = looking_down(x=0.1)
    right_depth, _ = render_box(T=T_right)
    right = fake_robot(right_depth, T=T_right, camera=RIGHT_CAMERA).capture(RIGHT_CAMERA)
    return left, right


def test_p1_rounds_measurements_and_stays_public():
    left, right = two_view_frames()
    pixel = processed_pixel([0.03, -0.02, 0.05], left)
    requests = [point_request(pixel, id_="a"), point_request(pixel, id_="b", query="box"),
                {"id": "s", "kind": "surface", "view": LEFT_CAMERA, "pixel": pixel, "query": None, "region": None,
                 "frame_id": 0},
                {"id": "g", "kind": "segment", "view": LEFT_CAMERA, "pixel": None, "query": "box",
                 "region": [0, 0, 640, 360], "frame_id": 0}]
    out = measure([left, right], requests, 0, MaskSegmenter(), captured_at_s=1234.56789012,
                  table_z=0.0, grip_site_xyz=[0.25, -0.02, 0.15])
    assert [r["status"] for r in out["results"]] == ["ok"] * 4
    seen = set()
    for key, value in floats(out):
        decimals = 3 if key in TIMESTAMPS else config.P_P1.measure_decimals
        assert round(value, decimals) == value, (key, value)
        assert not (value == 0.0 and np.signbit(value)), key
        seen.add(key)
    assert {"captured_at_s", "elapsed_s", "point_world_m", "score", "difference_m", "top_z_m"} <= seen
    assert out["captured_at_s"] == 1234.568
    assert out["results"][0]["pixel"] == pixel and isinstance(out["results"][0]["observed_samples"], int)
    assert out["results"][1]["mask_candidates"][0]["score"] == 0.8765
    crossview = out["results"][0]["crossview"]["observations"][0]
    assert crossview["view"] == RIGHT_CAMERA and crossview["status"] == "surface_agreement"
    public = _public({"tool_results": [out]})
    text = json.dumps(public, allow_nan=False, separators=(",", ":"))
    first = public["tool_results"][0]["results"][1]
    assert first["mask_candidate_count"] == 4 and first["mask_candidates_omitted"] == 1
    assert len(first["mask_candidates"]) == 3
    assert '"local_geometry":{"horizontal_span_m":' in text


def test_round_p1_helper():
    value = {"a": 0.123456, "b": [1, 2.000049, True, None, "x"], "age_s": 12.34567, "n": -0.00001,
             "nested": {"served_at_s": 1.0004, "v": (0.11111, 3)}}
    assert _round_p1(value, 4) == {"a": 0.1235, "b": [1, 2.0, True, None, "x"], "age_s": 12.346, "n": 0.0,
                                   "nested": {"served_at_s": 1.0, "v": [0.1111, 3]}}
    assert not np.signbit(_round_p1(value, 4)["n"])
    assert isinstance(_round_p1(np.float32(0.5), 4), float)


# ------------------------------------------------------------------------------- v8 / M1 arm byte-identity
def _clock(module, monkeypatch, start=4498442.0):
    ticks = count()
    monkeypatch.setattr(module, "monotonic", lambda: start + 0.123456789 * next(ticks))


@pytest.mark.parametrize("version,flags", [("v8", ()), ("v9", M1_FLAGS)])
def test_measure_without_p1_matches_pre_p1_module(version, flags, monkeypatch):
    old = _load_pre_p1("v3_measure", monkeypatch)
    left, right = two_view_frames()  # P1 frames carry meta["native"]; without P1 it must not be read
    config.configure(version, flags)
    pixel = processed_pixel([0.03, -0.02, 0.05], left)
    requests = [point_request(pixel, id_="a"), point_request(pixel, id_="b", query="box"),
                point_request([5, 5], id_="t"),
                {"id": "s", "kind": "surface", "view": LEFT_CAMERA, "pixel": pixel, "query": None, "region": None,
                 "frame_id": 0}]
    outputs = []
    for module, kwargs in ((old, {}), (measure, {}), (measure, {"table_z": 0.0, "grip_site_xyz": [0, 0, 0]})):
        _clock(module, monkeypatch)
        outputs.append(json.dumps(module.measure([left, right], requests, 0, MaskSegmenter(),
                                                 captured_at_s=4498441.5, **kwargs)))
    assert outputs[0] == outputs[1] == outputs[2]
