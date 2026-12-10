"""v9 F1 transit_self_clearance (plan §2.1, M0 tests in §3): F1.1 robot-silhouette seen marking, F1.2 off-table
protection, F1.4 retime joint-speed limit, and the archived-snapshot replay on a handful of requests."""
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab import config
from reham_robolab.droid_sim import Frame
from reham_robolab.levels import LADDER, LIMITS, LIMITS_HOLDING
from reham_robolab.perception import FREE, OCC, UNKNOWN, SceneMap
from reham_robolab.self_clearance import (object_shadow, offtable_protected, out_of_view_prior,
                                             protected_columns, trace_limits)
from traceplan.certify import certify
from traceplan.contract import ArmResult
from traceplan.retime import retime

ROOT = Path(__file__).resolve().parents[1]
QD = np.asarray(config.P_F1.qd_max)


# ------------------------------------------------------------------------------------------------ F1.1
def down_camera(depth, robot_mask):
    """A full-frame pinhole camera 1 m above the origin looking straight down (OpenCV axes: x right, y down)."""
    K = np.array([[100., 0., 32.], [0., 100., 32.], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1., -1., -1.])
    T[2, 3] = 1.0
    return Frame("external_left", np.zeros((*depth.shape, 3), np.uint8), depth.astype(np.float32), K, T,
                 robot_mask, 0, np.zeros(9))


def synthetic_view():
    """Table at z = 0 everywhere, an arm link at z = 0.40 (robot_mask) with a few invalid robot pixels, and, outside
    the robot mask, a block of missing returns (NaN) and a block of far returns (+inf)."""
    depth = np.full((64, 64), 1.0)
    mask = np.zeros((64, 64), bool)
    depth[24:40, 24:32], mask[24:40, 24:32] = 0.60, True        # arm link, 0.40 m above the table
    depth[24:28, 24:28] = np.nan                                 # invalid depth inside the robot silhouette
    depth[24:32, 32:40] = np.nan                                 # invalid depth outside it
    depth[32:40, 32:40] = np.inf                                 # far returns outside it
    return depth, mask


def integrate_once(flags):
    config.configure(*flags)
    depth, mask = synthetic_view()
    frame = down_camera(depth, mask)
    scene = SceneMap([-.1, -.1, -.02], [.1, .1, .58], res=.02, table_z=0.0)
    scene.out_of_view_free_z = 0.12
    scene.integrate(frame)
    before = scene.state.copy()
    scene.finalize()
    config.reset()
    return scene, frame, before


def pixel_classes(scene, frame):
    uv, z = frame.project(scene.centers)
    u, v = np.floor(uv).astype(int).T
    H, W = frame.depth.shape
    inside = (z > .03) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    assert inside.all()                                          # the whole grid is in this full frame
    d = frame.depth[v, u]
    robot = frame.robot_mask[v, u]
    return robot.reshape(scene.shape), np.isnan(d).reshape(scene.shape), np.isposinf(d).reshape(scene.shape)


def test_f1_1_robot_pixels_are_not_seen_and_invalid_depth_outside_the_mask_still_is():
    v8, frame, v8_state = integrate_once(("v8",))
    f1, _, f1_state = integrate_once(("v9", "F1"))
    robot, nan, inf = pixel_classes(f1, frame)
    assert robot.any() and (nan & ~robot).any() and (inf & ~robot).any() and (nan & robot).any()
    # v8's `seen` is untouched: every in-frustum voxel, robot pixels included
    assert v8.seen.all() and f1.seen.all()
    assert not v8.seen_clear.any()                               # F1 state is not maintained under v8
    # F1.1: seen outside the robot silhouette only; NaN / +inf pixels outside it count, NaN robot pixels do not
    np.testing.assert_array_equal(f1.seen_clear, ~robot)
    assert f1.seen_clear[nan & ~robot].all() and f1.seen_clear[inf & ~robot].all()
    assert not f1.seen_clear[nan & robot].any()
    # F1.1 changes only the seen marking: the integrated geometry is v8's
    np.testing.assert_array_equal(v8_state, f1_state)
    np.testing.assert_array_equal(v8.cloud, f1.cloud)
    np.testing.assert_array_equal(v8.skin, f1.skin)


def test_f1_1_frees_headroom_behind_the_arm_but_not_behind_missing_returns():
    v8, frame, _ = integrate_once(("v8",))
    f1, _, _ = integrate_once(("v9", "F1"))
    robot, nan, inf = pixel_classes(f1, frame)
    z = f1.centers.reshape(*f1.shape, 3)[..., 2]
    behind_arm = robot & (z >= .12) & (z < .39)                  # occluded by the link, above the prior's floor
    assert behind_arm.any()
    assert (v8.state[behind_arm] == UNKNOWN).all() and not v8.prior_free.any()
    assert (f1.state[behind_arm] == FREE).all() and f1.prior_free[behind_arm].all()
    # a missing return outside the silhouette is a real observation gap: it stays unknown
    gap = nan & ~robot & (z >= .12)
    assert gap.any() and (f1.state[gap] == UNKNOWN).all() and not f1.prior_free[gap].any()
    # far returns carve as in v8; below the prior's floor nothing is freed
    assert (f1.state[inf & ~robot & (z > .05)] == FREE).all()
    assert not f1.prior_free[z < .12].any()
    # v8 voxels are a subset: F1 never keeps unknown what v8 freed
    assert not (v8.prior_free & ~f1.prior_free).any()


# ------------------------------------------------------------------------------------------------ F1.2
def column_grid():
    """Columns along x from the base (0, 0.05) outwards, 1 cm voxels, table top at z = 0.5 for x >= 0.50."""
    res, tz = .01, .5
    xs = (np.arange(100) + .5) * res
    ys = (np.arange(10) + .5) * res
    zc = tz - .05 + (np.arange(40) + .5) * res                  # centres from table - 0.045 to table + 0.345
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = np.zeros((100, 10, 40), bool)
    free = np.zeros_like(occ)
    return occ, free, zc, np.stack([X, Y], -1), tz, (.5, 1.0, -1., 1.), np.array([0., .05])


def col(x):
    return int(x / .01), 5


def k_at(zc, tz, dz):
    return int(np.argmin(np.abs(zc - (tz + dz))))


def v8_protected(occ, zc, xy, tz, txy):
    """perception.py:296-305 verbatim, as a function of the same inputs."""
    high = occ[:, :, zc > tz + .25].any(axis=2)
    x, y = xy[..., 0], xy[..., 1]
    off = (x < txy[0] - .03) | (x > txy[1] + .03) | (y < txy[2] - .03) | (y > txy[3] + .03)
    return high | (off & occ.any(axis=2))


def test_f1_2_column_rule():
    occ, free, zc, xy, tz, txy, base = column_grid()
    plate, far_plate, crossed, tall, on_tall, on_low = (col(x) for x in (.205, .455, .445, .105, .705, .805))
    for c in (plate, far_plate, crossed):
        occ[c + (k_at(zc, tz, -.005),)] = True                   # mount-plate return, 5 mm below the table top
    free[crossed + (k_at(zc, tz, .185),)] = True                 # a free ray above table + 0.15 m
    occ[tall + (k_at(zc, tz, .025),)] = True                     # off-table, 25 mm above the table: a structure
    occ[on_tall + (k_at(zc, tz, .265),)] = True
    occ[on_low + (k_at(zc, tz, .105),)] = True
    v8 = v8_protected(occ, zc, xy, tz, txy)
    f1 = protected_columns(occ, free, zc, xy, tz, txy, base)
    for c in (plate, far_plate, crossed, tall, on_tall):
        assert v8[c]
    assert not f1[plate]                                         # low plate within r_mount 0.40 m: exempt
    assert f1[far_plate]                                         # beyond r_mount and never crossed: protects
    assert not f1[crossed]                                       # beyond r_mount but a free ray passed above
    assert f1[tall] and f1[on_tall]
    assert not v8[on_low] and not f1[on_low]
    assert not (f1 & ~v8).any()
    # without a base axis the mount exemption is off
    assert protected_columns(occ, free, zc, xy, tz, txy, None)[plate]
    # without table_xy only the tall-column rule is left (v8 too)
    np.testing.assert_array_equal(protected_columns(occ, free, zc, xy, tz, None, base), occ[:, :, zc > tz + .25].any(2))


def test_f1_2_height_thresholds_use_voxel_centres():
    occ, free, zc, xy, tz, txy, base = column_grid()
    dist = np.full(occ.shape[:2], .3)                            # inside r_mount: only the +0.02 m rule protects
    lo, hi = col(.105), col(.115)
    occ[lo + (k_at(zc, tz, .015),)] = True
    occ[hi + (k_at(zc, tz, .025),)] = True
    prot = offtable_protected(occ, free, zc, tz, dist)
    assert not prot[lo] and prot[hi]


@pytest.mark.parametrize("seed", range(5))
def test_f1_2_protection_is_a_subset_of_v8(seed):
    rng = np.random.default_rng(seed)
    occ, free, zc, xy, tz, txy, base = column_grid()
    occ[:] = rng.random(occ.shape) < .02
    free[:] = ~occ & (rng.random(occ.shape) < .3)
    f1 = protected_columns(occ, free, zc, xy, tz, txy, base)
    assert not (f1 & ~v8_protected(occ, zc, xy, tz, txy)).any()


def mount_scene():
    """Off-table low mount plate around the base at the origin, table top z = 0 for x >= 0.45, nothing seen."""
    scene = SceneMap([-.3, -.3, -.1], [1.0, .3, .6], res=.02, table_z=0., table_xy=(.45, 1.0, -.3, .3))
    scene.robot_zone = (0., 0., .15, -.05, .45)
    scene.out_of_view_free_z = .12
    plate = scene.index(np.array([[x, y, -.01] for x in np.arange(-.25, .3, .02) for y in np.arange(-.25, .26, .02)
                                  if np.hypot(x, y) > .16]))
    scene.state[tuple(plate.T)] = OCC
    return scene


def test_f1_2_mount_plate_no_longer_locks_the_headroom_around_the_base():
    v8 = mount_scene()
    v8.finalize()
    config.configure("v9", "F1")
    f1 = mount_scene()
    f1.finalize()
    above_plate = f1.index([.25, 0., .30])
    assert v8.state[tuple(above_plate)] == UNKNOWN               # v8: the plate column protects up to the top
    assert f1.state[tuple(above_plate)] == FREE and f1.prior_free[tuple(above_plate)]
    assert not (v8.prior_free & ~f1.prior_free).any()


def test_f1_2_unexplained_low_return_far_from_the_base_still_protects():
    config.configure("v9", "F1")
    scene = mount_scene()
    far = scene.index([.41, .21, -.01])                          # off-table (x < 0.42), 0.46 m from the base axis
    scene.state[tuple(far)] = OCC
    scene.finalize()
    for dz in (.15, .35):
        assert scene.state[tuple(scene.index([.41, .21, dz]))] == UNKNOWN
    assert scene.prior_free[tuple(scene.index([.25, 0., .30]))]  # the mount plate itself is still exempt
    # the same return once a free ray has crossed its column above table + 0.15 m
    scene = mount_scene()
    scene.state[tuple(far)] = OCC
    scene.state[tuple(scene.index([.41, .21, .25]))] = FREE
    scene.finalize()
    assert scene.prior_free[tuple(scene.index([.41, .21, .35]))]


# ------------------------------------------------------------------------------------------------ prior and shadows
def prior_inputs(rng, shape=(30, 20, 30)):
    state = rng.choice(np.array([UNKNOWN, FREE, OCC], np.int8), size=shape, p=[.7, .25, .05])
    label = np.where((state == OCC) & (rng.random(shape) < .5), rng.integers(1, 4, shape), 0).astype(np.int16)
    seen = rng.random(shape) < .6
    seen_clear = seen & (rng.random(shape) < .5)
    inferred = (state == UNKNOWN) & (rng.random(shape) < .05)
    res = .02
    xs, ys = ((np.arange(n) + .5) * res for n in shape[:2])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    zc = -.1 + (np.arange(shape[2]) + .5) * res
    return state, label, seen, seen_clear, inferred, zc, np.stack([X, Y], -1), res


def v8_prior(state, unknown, seen, zc, xy, tz, txy, z_min, res):
    from scipy import ndimage
    prot = v8_protected(state == OCC, zc, xy, tz, txy) if txy is not None else (state == OCC)[:, :, zc > tz + .25].any(2)
    far = ~prot
    if prot.any():
        far = ndimage.distance_transform_edt(~prot, sampling=res) > .10 + 1e-9
    return unknown & ~seen & far[..., None] & (zc >= z_min)


@pytest.mark.parametrize("seed", range(4))
def test_f1_prior_extends_v8_and_keeps_object_shadows_v8_kept(seed):
    rng = np.random.default_rng(seed)
    state, label, seen, seen_clear, inferred, zc, xy, res = prior_inputs(rng)
    tz, txy, base = 0., (.2, .6, -1., 1.), np.array([0., .2])
    unknown = (state == UNKNOWN) & ~inferred
    old = v8_prior(state, unknown, seen, zc, xy, tz, txy, .12, res)
    new = out_of_view_prior(state, label, unknown, seen, seen_clear, zc, xy, tz, txy, base, .12, res)
    assert not (old & ~new).any()                                # F1 frees everything v8 freed
    shadow = object_shadow(state, label)
    assert (shadow > 0).any()
    assert not (new & ~old & seen & (shadow > 0)).any()          # a shadow voxel v8 kept (seen) stays unknown
    assert not (new & inferred).any() and not (new & (state != UNKNOWN)).any()
    # with seen_clear == seen F1.1 adds nothing: only F1.2 can free more
    same = out_of_view_prior(state, label, unknown, seen, seen, zc, xy, tz, txy, base, .12, res)
    assert not (same & seen).any()


def test_object_shadow_matches_finalize():
    rng = np.random.default_rng(7)
    state, label, *_ = prior_inputs(rng)
    scene = SceneMap([0, 0, 0], [.6, .4, .6], res=.02)
    scene.state[:], scene.label[:] = state, label
    scene.finalize()                                              # no priors configured: state is unchanged
    np.testing.assert_array_equal(scene.state, state)
    np.testing.assert_array_equal(object_shadow(state, label), scene.shadow)


def test_v8_prior_branch_is_unchanged():
    rng = np.random.default_rng(3)
    state, label, seen, seen_clear, inferred, zc, xy, res = prior_inputs(rng, (20, 20, 30))
    scene = SceneMap([0, 0, -.1], [.4, .4, .5], res=res, table_z=0., table_xy=(.2, .4, -1., 1.))
    scene.out_of_view_free_z = .12
    scene.state[:], scene.label[:], scene.seen[:], scene.seen_clear[:] = state, label, seen, seen_clear
    expected = v8_prior(state, state == UNKNOWN, seen, scene.centers.reshape(*scene.shape, 3)[0, 0, :, 2],
                        scene.centers.reshape(*scene.shape, 3)[:, :, 0, :2], 0., scene.table_xy, .12, res)
    scene._apply_free_priors()
    np.testing.assert_array_equal(scene.prior_free, expected)


# ------------------------------------------------------------------------------------------------ F1.4
def cfg(limits=LIMITS, **extra):
    c = {k: LADDER[k] for k in ("tube0", "tube_k", "v_min", "tube_w", "w_min")}
    c.update({k: limits[k] for k in ("v_max", "a_max", "w_max", "dt", "v_slow")})
    c.update(extra)
    return c


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def straight_path(n=32, length=.30, sweep=6.0):
    p = np.c_[np.linspace(0., length, n), np.zeros(n), np.full(n, .3)]
    R = np.repeat(np.eye(3)[None], n, 0)
    q = np.zeros((n, 7))
    q[:, 0] = np.linspace(0., sweep, n)                           # a fast elbow-flip-like joint sweep
    return p, R, q, np.linspace(0., 1., n), np.ones(n)


def turn_in_place_path():
    """16 samples turning 1 rad about z in place (wrist turns 4 rad), then 16 samples translating 20 cm, then
    4 samples with pose fixed while joint 3 moves (a null-space posture change)."""
    a = np.r_[np.linspace(0., 1., 16), np.ones(20)]
    x = np.r_[np.zeros(16), np.linspace(0., .2, 17)[1:], np.full(4, .2)]
    p = np.c_[x, np.zeros(36), np.full(36, .3)]
    R = np.stack([rot_z(v) for v in a])
    q = np.zeros((36, 7))
    q[:16, 6] = np.linspace(0., 4.0, 16)
    q[16:, 6] = 4.0
    q[32:, 3] = np.linspace(0., .5, 4)
    return p, R, q, np.linspace(0., 1., 36), np.ones(36)


def joint_ratio(T):
    return float((np.abs(np.diff(T.q, axis=0)) / (T.t[1] - T.t[0]) / QD).max())


def test_f1_4_without_a_limit_the_retimer_is_v8():
    p, R, q, s, slack = straight_path()
    a, b = retime(p, R, q, s, slack, cfg()), retime(p, R, q, s, slack, cfg(qd_max=None))
    c = retime(p, R, q, s, slack, cfg(qd_max=(1e9,) * 7))        # a limit that never binds changes nothing
    for f in ("t", "p", "R", "q", "tube", "speed"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
        np.testing.assert_array_equal(getattr(a, f), getattr(c, f))


@pytest.mark.parametrize("limits", [LIMITS, LIMITS_HOLDING])
def test_f1_4_caps_joint_speed_along_the_path(limits):
    p, R, q, s, slack = straight_path()
    free = retime(p, R, q, s, slack, cfg(limits))
    capped = retime(p, R, q, s, slack, cfg(limits, qd_max=tuple(QD)))
    assert joint_ratio(free) > 1.2
    assert joint_ratio(capped) <= 1 + 1e-9
    assert capped.t[-1] > free.t[-1]
    np.testing.assert_allclose(capped.p[-1], p[-1]) and np.testing.assert_allclose(capped.q[-1], q[-1])
    assert capped.speed.max() <= free.speed.max() + 1e-12


def test_f1_4_caps_turns_in_place_and_posture_changes():
    p, R, q, s, slack = turn_in_place_path()
    free = retime(p, R, q, s, slack, cfg())
    capped = retime(p, R, q, s, slack, cfg(qd_max=tuple(QD)))
    assert joint_ratio(free) > 1.5                               # the wrist outruns its limit; the posture jumps
    assert joint_ratio(capped) <= 1 + 1e-9
    np.testing.assert_allclose(capped.q[-1], q[-1])


def test_f1_4_certify_passes_the_request_limit():
    p, R, q, s, slack = straight_path()
    obj = SimpleNamespace(flags={}, dense_report=lambda th, n: {"rows": [], "slack": {"clear": slack}, "p": p, "R": R,
                                                                  "ts": s, "slow": np.zeros(len(p), bool)})
    arm = lambda R_, p_, s_, q_ref: ArmResult(True, q, clearance=np.ones(len(p)))   # noqa: E731
    cand = SimpleNamespace(src=None, q=None)
    req = SimpleNamespace(margins=LADDER, limits=LIMITS, start_q=np.zeros(7))
    ok, v8_cert = certify(obj, None, req, cand, arm, n=len(p))
    assert ok and joint_ratio(v8_cert["timed"]) > 1.2
    np.testing.assert_array_equal(v8_cert["timed"].t, retime(p, R, q, s, slack, cfg()).t)
    req.limits = {**LIMITS, "qd_max": tuple(QD)}
    ok, f1_cert = certify(obj, None, req, cand, arm, n=len(p))
    assert ok and joint_ratio(f1_cert["timed"]) <= 1 + 1e-9


def test_trace_limits_follow_the_switch():
    assert trace_limits(LIMITS) is LIMITS and trace_limits(LIMITS_HOLDING) is LIMITS_HOLDING
    config.configure("v9", "F1")
    lim = trace_limits(LIMITS_HOLDING)
    assert lim is not LIMITS_HOLDING and "qd_max" not in LIMITS_HOLDING
    assert lim["qd_max"] == tuple(config.P_F1.qd_max) and {k: lim[k] for k in LIMITS_HOLDING} == LIMITS_HOLDING
    config.configure("v9", "F2")
    assert trace_limits(LIMITS) is LIMITS


# ------------------------------------------------------------------------------------------------ archived snapshots
REPLAY = ROOT / "scripts" / "self_clearance_replay.py"
SLOTS = ROOT / "runs" / "robolab120_baseline_seed0" / "slots"
MODEL = (Path(os.environ["REHAM_RETIME_MODEL"]) if os.environ.get("REHAM_RETIME_MODEL")
         else ROOT / "analysis" / "f1_retime_model.py")
HANDFUL = {   # task/request -> why it is here
    "GreenSpoonsInPotTask/req_0012_v3_transit.pkl": "F1 makes it overspeed J2 1.95x; F1.4 must cap it",
    "BananaInBowlTask/req_0003_v3_transit.pkl": "mount-plate columns near the base (plan §1.1 item 1)",
    "PickUpBluePitcherTask/req_0003_v3_transit.pkl": "the transit target's temporary shadow is in the snapshot",
}


@pytest.mark.skipif(not (SLOTS.exists() and MODEL.exists()), reason="needs the archived v8 run and the offline model")
def test_f1_snapshot_replay_on_a_handful(tmp_path):
    fs = [SLOTS / k.split("/")[0] / k.split("/")[0] / "v3_trace_ep0" / "trace" / k.split("/")[1] for k in HANDFUL]
    fs = [f for f in fs if f.exists()]
    assert len(fs) == len(HANDFUL)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run([sys.executable, str(REPLAY), str(tmp_path), "--deltas", "0", "--nproc", str(len(fs)),
                    "--files", *map(str, fs)], check=True, env=env, cwd=ROOT, capture_output=True, timeout=600)
    rows = {Path(r["f"]).parts[-5] + "/" + Path(r["f"]).name: r for r in pickle.load(open(tmp_path / "rows.pkl", "rb"))}
    assert set(rows) == set(HANDFUL)
    for key, r in rows.items():
        assert "error" not in r, key
        assert r["certify"]["inline_mismatch"] == [], key      # certify() times it as the model's inline chain
        # the harness rule times every path exactly like the reference rule the plan's numbers came from
        assert r["f1"]["d0"]["dur"] == r["ref6"]["d0"]["dur"]
        assert r["f1"]["d0"]["dur"] < r["base"]["d0"]["dur"]
        assert r["release"]["shadow_f1"] == 0 and r["release"]["shadow_f1_live"] == 0
        assert r["f1"]["d0_qd"]["qd_ratio"] <= 1 + 1e-9
        assert r["release"]["prot_near_base"]["f1"] < r["release"]["prot_near_base"]["v8"]
    spoons = rows["GreenSpoonsInPotTask/req_0012_v3_transit.pkl"]
    assert spoons["f1"]["d0"]["qd_ratio"] > 1.9 and spoons["f1"]["d0_qd"]["dur"] > spoons["f1"]["d0"]["dur"]
    assert rows["PickUpBluePitcherTask/req_0003_v3_transit.pkl"]["release"]["shadow_f1_strict"] > 0
    summary = (tmp_path / "summary.json").read_text()
    assert '"model_retime_is_work_copy": true' in summary
