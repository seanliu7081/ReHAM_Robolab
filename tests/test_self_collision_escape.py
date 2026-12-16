"""v9 F7 `self_collision_escape` (PLAN rev 2 step 1). Part A: the self-distance utilities of droid_model (PLAN 1.1),
the pure helpers of self_escape (1.2, incl. SegmentGuard, ReliefRatchet, WristResidual), the switch log (1.7) and the
F7 config entries (1.8). Part B: the contact integration in reham.py (PLAN 1.5, the candidate loop, 1.6, the agent
feedback), on the real _contact / execute() over contact_plant.WallPlant. CPU only, no simulator. `F7-n` in a
docstring = design test n of PLAN step 1.

Fixture: tests/data/f7_stop_states.json = design/f7_scratch2/f7_stop_states.json plus the exact HDF5 states (q9), the
golden values of the calibrated fine sampler (proto3.fine_w), the dense references of the five stops and the unrounded
fine sequences of critique_physics/relief_pd (ReliefRatchet calibration)."""
import ast
import hashlib
import io
import json
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

import contact_plant
from reham_robolab import config
from reham_robolab import self_escape as se
from reham_robolab.exceptions import EpisodeStopped, StageFailure
from reham_robolab.geometry import quat_wxyz_to_mat
from reham_robolab.protocol import HAND_TO_SITE
from reham_robolab.droid_model import (
    DroidControllerModel,
    DroidRobotModel,
    DroidSelfCollisionCheck,
    SelfDistance,
    _sample_triangles,
    _voxel_downsample,
)

ROOT = Path(__file__).resolve().parents[1]
FIX = json.loads((Path(__file__).parent / "data" / "f7_stop_states.json").read_text())
STATES = {s["key"]: s for s in FIX["states"]}
STOPS = ("s1b_takemugs_657", "s1b_putmugs_1331", "s2_takemugs_1145", "full_toolorg_1741", "full_toolorg_2369")
P = config.P_SELF_COLLISION_ESCAPE


@pytest.fixture(scope="module")
def rm():
    return DroidRobotModel()


@pytest.fixture(scope="module")
def sg(rm):
    return DroidSelfCollisionCheck(rm)


def q9_of(key):
    return np.array(STATES[key]["q9"], dtype=float)


def _brute(sg, q, cap):
    """Independent reference: world-frame samples, a KD tree per body, every guarded pair, no sphere cull."""
    R, Pw = sg.rm.fk(np.atleast_2d(q)[:1])
    world = {b: Pw[0, b] + pts @ R[0, b].T for b, pts in sg.samples.items()}
    trees, best, arg = {}, float(cap), None
    for k, (a, b) in enumerate(sg.pairs):
        if a not in trees:
            trees[a] = cKDTree(world[a])
        dd, _ = trees[a].query(world[b], k=1, distance_upper_bound=cap)
        m = float(dd.min())
        if m < best:
            best, arg = m, k
    return best, arg


def _postures(rm, n_random=500, n_near=40, seed=0):
    rng = np.random.default_rng(seed)
    lim = rm.limits[:7]
    f_lo, f_hi = se.finger_target(rm, "close"), se.finger_target(rm, "open")
    out = [q9_of(k) for k in STATES]
    for key in STOPS:
        q0 = q9_of(key)
        for _ in range(n_near):
            q = q0.copy()
            q[:7] = np.clip(q[:7] + rng.normal(0.0, 0.02, 7), lim[:, 0], lim[:, 1])
            out.append(q)
    for _ in range(n_random):
        out.append(se.full_q(rng.uniform(lim[:, 0], lim[:, 1]), rng.uniform(f_lo, f_hi)))
    return out


# ------------------------------------------------------------------------------------------------ PLAN 1.1 (droid_model)

def test_distance_matches_check(rm, sg):
    """F7-1: on the fixtures, 200 perturbed stop postures and 500 seeded random postures, distance(q).d < 4 mm iff
    check(q) fires, and d equals an independent brute-force minimum within 1e-9 (exact cap: d == min(true, cap))."""
    n_band = 0
    for q in _postures(rm):
        sd = sg.distance(q)
        in_band = sd.d < 0.004
        n_band += in_band
        assert in_band == (sg.check(q) is not None)
        ref, _ = _brute(sg, q, 0.06)
        assert abs(sd.d - ref) <= 1e-9
    assert n_band >= 50                       # both sides of the band are exercised
    for key in STATES:                        # an uncapped call returns the true minimum
        q = q9_of(key)
        assert abs(sg.distance(q, cap=1.0).d - _brute(sg, q, 1.0)[0]) <= 1e-9
        assert abs(sg.distance(q, cap=1.0).d - STATES[key]["golden"]["d12_m"]) <= 1e-9


def test_distance_witness_consistent(rm, sg):
    """F7-2: the pair is a guarded pair and |pa - pb| == d; no pair iff d == cap."""
    names = rm.body_names
    for q in _postures(rm, n_random=100, n_near=20, seed=1):
        sd = sg.distance(q)
        if sd.pair is None:
            assert sd.d == 0.06 and sd.pa is None and sd.pb is None
            continue
        assert sd.pair in sg.pairs and sd.d < 0.06
        assert abs(float(np.linalg.norm(sd.pa - sd.pb)) - sd.d) <= 1e-9
        assert sg.pair_name(sd.pair) == f"{names[sd.pair[0]]}-{names[sd.pair[1]]}"
    for key in STOPS:
        assert sg.pair_name(sg.distance(q9_of(key)).pair) == STATES[key]["golden"]["d12_pair"]
    assert sg.pair_name(None) is None and sg.pair_name(-1) is None
    assert sg.pair_name(0) == sg.pair_name(sg.pairs[0])


def test_distance_many_matches_distance(rm, sg):
    """F7-3: a 128-sample Q (the TM 638 -> 657 lead-up and perturbed stops): element k of distance_many(Q, cap) equals
    min(distance(Q[k]).d, cap), and its pair index names the same pair."""
    q0, q1 = q9_of("s1b_takemugs_638"), q9_of("s1b_takemugs_657")
    Q = [q0 + s * (q1 - q0) for s in np.linspace(0.0, 1.0, 48)]
    rng = np.random.default_rng(3)
    for i in range(48):
        q = q9_of(STOPS[i % len(STOPS)]).copy()
        q[:7] += rng.normal(0.0, 0.01, 7)
        Q.append(q)
    Q.extend(_postures(rm, n_random=32, n_near=0, seed=5)[len(STATES):])
    Q = np.array(Q)
    for cap in (0.006, 0.02, 0.06):
        d, idx = sg.distance_many(Q, cap)
        assert d.shape == (128,) and idx.shape == (128,)
        for k in range(len(Q)):
            ref = sg.distance(Q[k], cap=cap)
            assert abs(d[k] - min(ref.d, cap)) <= 1e-12
            if ref.pair is None:
                assert idx[k] == -1 and d[k] == cap
            else:
                assert sg.pairs[idx[k]] == ref.pair
        assert ((d < cap) == (idx >= 0)).all() and (d < cap).any()
        assert cap == 0.06 or (d >= cap).any()           # every guarded posture here has a pair within 6 cm
    d, idx = sg.distance_many(np.zeros((0, 9)), 0.06)
    assert d.shape == (0,) and idx.shape == (0,)


def _dense_pair(rm, q, pair, spacing=0.0015):
    R, Pw = rm.fk(q[None])
    pts = []
    for b in pair:
        rng = np.random.default_rng(7)
        local = _voxel_downsample(
            np.concatenate([_sample_triangles(v, f, spacing, rng) for v, f in rm.body_meshes[b]], axis=0), spacing)
        pts.append(Pw[0, b] + local @ R[0, b].T)
    return float(cKDTree(pts[0]).query(pts[1], k=1)[0].min())


def test_fine_distance_tracks_dense(rm, sg):
    """F7-4: at the five stops, fine <= d12 (+1e-9) and |fine - dense| <= 0.5 mm, against the design's dense
    reference (1.5 mm samples, every guarded pair) and against 1.5 mm samples of the fine witness pair built here."""
    for key in STOPS:
        q = q9_of(key)
        d12, fine = sg.distance(q), sg.fine_distance(q)
        assert fine.d <= d12.d + 1e-9
        assert abs(fine.d - STATES[key]["dense_m"]) <= 0.0005
        assert abs(fine.d - _dense_pair(rm, q, fine.pair)) <= 0.0005
        assert abs(float(np.linalg.norm(fine.pa - fine.pb)) - fine.d) <= 1e-9


def _source_hashes(path):
    src = path.read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "DroidSelfCollisionCheck")
    return {n.name: hashlib.sha256(ast.get_source_segment(src, n).encode()).hexdigest()[:16]
            for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("__init__", "check")}


def test_check_and_init_untouched(rm):
    """F7-5: the new calls leave the 12 mm samples, bounds, pairs, check() results and the global RNG as they were;
    __init__ and check() keep the base tree's source (hashes of their source segments, base tree 5f476d5 + WIP)."""
    assert _source_hashes(ROOT / "src" / "reham_robolab" / "droid_model.py") == {
        "__init__": "a15da72ee5e2c725", "check": "d1d58263f7db1d84"}
    sg = DroidSelfCollisionCheck(rm)

    def snapshot(g):
        return (
            {b: g.samples[b].tobytes() for b in g.samples},
            {b: np.asarray(g.bound_center[b]).tobytes() for b in g.bound_center},
            dict(g.bound_radius),
            list(g.pairs),
        )

    before = snapshot(sg)
    keys = list(STATES)
    checks_before = [sg.check(q9_of(k)) for k in keys]
    rng_state = np.random.get_state()
    for k in keys:
        q = q9_of(k)
        sg.distance(q)
        sg.fine_distance(q)
        sg.fine_pairs(q)
        sg.clearance(q, window=0.001)
    sg.distance_many(np.array([q9_of(k) for k in keys]), 0.06)
    assert snapshot(sg) == before
    assert snapshot(DroidSelfCollisionCheck(rm)) == before
    assert [sg.check(q9_of(k)) for k in keys] == checks_before
    assert [DroidSelfCollisionCheck(rm).check(q9_of(k)) for k in keys] == checks_before
    assert checks_before.count("robot_self_collision") == len(STOPS)
    after = np.random.get_state()
    assert rng_state[0] == after[0] and np.array_equal(rng_state[1], after[1]) and rng_state[2:] == after[2:]


def test_witness_gradient_matches_finite_difference(rm, sg):
    """F7-6: at each stop, g . dq matches fine(q + dq) - fine(q) within 20 % for dq = +-1e-4 rad along the gradient,
    whenever the fine witness samples do not change. (Off the gradient direction the curvature of |pa - pb| at 0.13 mm
    (PM 1331) alone gives errors up to 24 %, so only the gradient direction is pinned.)"""
    for key in STOPS:
        q = q9_of(key)
        fd = sg.fine_distance(q)
        g = se.witness_gradient(rm, q, fd)
        R, Pw = rm.fk(q[None])
        a, b = fd.pair
        la, lb = R[0, a].T @ (fd.pa - Pw[0, a]), R[0, b].T @ (fd.pb - Pw[0, b])
        dirs = [g / np.linalg.norm(g), -g / np.linalg.norm(g)]
        checked = 0
        for u in dirs:
            dq = 1e-4 * u
            qn = q.copy()
            qn[:7] += dq
            fn = sg.fine_distance(qn)
            if fn.pair != fd.pair:
                continue
            Rn, Pn = rm.fk(qn[None])
            same = (np.allclose(Rn[0, a].T @ (fn.pa - Pn[0, a]), la, atol=1e-9)
                    and np.allclose(Rn[0, b].T @ (fn.pb - Pn[0, b]), lb, atol=1e-9))
            pred = float(g @ dq)
            if not same:
                continue
            assert abs((fn.d - fd.d) - pred) <= 0.2 * abs(pred), (key, fn.d - fd.d, pred)
            checked += 1
        assert checked >= 1, key
    assert np.array_equal(se.witness_gradient(rm, q9_of(STOPS[0]), SelfDistance(0.03, None, None, None)), np.zeros(7))


def test_fine_distance_order_independent_and_golden(rm):
    """F7-25: two guards whose fine samples were built in different body orders give identical fine_distance and
    fine_pairs; the golden values of PLAN 1.1 hold (exactly, so within 1e-6 m), with the golden pair and witness."""
    g1, g2 = DroidSelfCollisionCheck(rm), DroidSelfCollisionCheck(rm)
    for b in reversed(range(len(rm.body_names))):
        g2._fine_body(b, 0.003)
    for key in STATES:
        q = q9_of(key)
        f1, f2 = g1.fine_distance(q), g2.fine_distance(q)
        assert f1.d == f2.d and f1.pair == f2.pair
        assert np.array_equal(f1.pa, f2.pa) and np.array_equal(f1.pb, f2.pb)
        p1, p2 = g1.fine_pairs(q), g2.fine_pairs(q)
        assert [(p.d, p.pair) for p in p1] == [(p.d, p.pair) for p in p2]
        gold = STATES[key]["golden"]
        assert abs(f1.d - gold["fine_m"]) <= 1e-6
        assert g1.pair_name(f1.pair) == gold["fine_pair"]
        assert np.allclose(f1.pa, gold["fine_pa"], atol=1e-9) and np.allclose(f1.pb, gold["fine_pb"], atol=1e-9)
        # fine_pairs: ascending, within the window, element 0 is fine_distance
        assert p1[0].d == f1.d and p1[0].pair == f1.pair
        assert all(p.d <= f1.d + 0.001 for p in p1) and [p.d for p in p1] == sorted(p.d for p in p1)
        # clearance(): one FK for the three calls, same values
        c = g1.clearance(q, window=0.001)
        d12 = g1.distance(q)
        assert c.d12.d == d12.d and c.d12.pair == d12.pair
        assert c.fine.d == f1.d and c.fine.pair == f1.pair and np.array_equal(c.fine.pa, f1.pa)
        assert [(p.d, p.pair) for p in c.pairs] == [(p.d, p.pair) for p in p1]
        assert g1.clearance(q).pairs is None
        c2 = g1.clearance(q, window=0.001, d12=d12)                     # a caller's own d12 is reused
        assert c2.d12 is d12 and c2.fine.d == c.fine.d and [p.d for p in c2.pairs] == [p.d for p in c.pairs]
    golden = {k: STATES[k]["golden"]["fine_m"] for k in STOPS}
    assert [round(1e3 * golden[k], 2) for k in STOPS] == [1.57, 0.13, 0.28, 0.46, 2.23]   # PLAN 1.1's list
    far = q9_of("s1b_takemugs_638")                                                        # d12 29.5 mm
    fd = g1.fine_distance(far, cap=0.02)                                                   # nothing within the cap
    assert (fd.d, fd.pair, fd.pa, fd.pb) == (0.02, None, None, None) and g1.fine_pairs(far, cap=0.02) == []
    c = g1.clearance(far, window=0.001, fine_cap=0.02)
    assert c.pairs == [] and c.fine.pair is None and c.fine.d == 0.02 and c.d12.d == g1.distance(far).d


# ------------------------------------------------------------------------------------------ PLAN 1.2 (self_escape)

def test_self_escape_is_pure():
    """F7-22: self_escape imports only numpy, scipy, dataclasses / typing / weakref, droid_model and geometry (AST)."""
    tree = ast.parse((ROOT / "src" / "reham_robolab" / "self_escape.py").read_text())
    allowed_abs = {"numpy", "scipy", "dataclasses", "typing", "weakref"}
    allowed_rel = {"droid_model", "geometry"}
    seen = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                seen.append(alias.name)
                assert alias.name.split(".")[0] in allowed_abs, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                assert node.module in allowed_rel, node.module
            else:
                assert node.module.split(".")[0] in allowed_abs, node.module
            seen.append(f"{'.' * node.level}{node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("__import__", "exec", "eval")
    assert ".droid_model" in seen
    src = (ROOT / "src" / "reham_robolab" / "self_escape.py").read_text()
    for word in ("config", "droid_sim", "robolab", "isaac", "protocol"):
        assert f"import {word}" not in src and f"from .{word}" not in src


def test_f7_shared_entry_points(rm, sg):
    """full_q / finger_target / preview_clearance / has_finger / guard_of (PLAN 1.2)."""
    q = q9_of("s1b_putmugs_1331")
    for f in (0.04, 0.0123, -0.0015):
        assert np.array_equal(se.full_q(q[:7], f), rm.full_q(q[:7], f)[0])
    assert se.finger_target(rm, "open") == float(rm.f_eff_from_theta(0.0)) == pytest.approx(0.04)
    assert se.finger_target(rm, "close") == float(rm.f_eff_from_theta(rm.theta_max))
    with pytest.raises(ValueError):
        se.finger_target(rm, "half")
    pc = se.preview_clearance(sg, q[:7], q[7])
    assert pc.d == sg.distance(q).d and pc.pair == sg.distance(q).pair
    names = rm.body_names
    idx = {n: i for i, n in enumerate(names)}
    assert se.has_finger(rm, (idx["panda_link5"], idx["left_outer_finger"]))
    assert not se.has_finger(rm, (idx["panda_link1"], idx["panda_link5"]))
    assert se.has_finger(rm, (idx["panda_link1"], idx["base_link"])) and not se.has_finger(rm, None)

    class H:
        pass

    h = H()
    h.rm = rm
    g1 = se.guard_of(h)
    assert isinstance(g1, DroidSelfCollisionCheck) and se.guard_of(h) is g1        # one guard per rm
    assert not any(isinstance(v, DroidSelfCollisionCheck) for v in vars(rm).values())   # nothing set on rm
    assert g1.distance(q).d == sg.distance(q).d
    h.motion_v3 = H()
    h.motion_v3.self_guard = sg
    assert se.guard_of(h) is sg                                                     # the motion's own guard first
    h2 = H()
    h2.rm = DroidRobotModel()
    g2 = se.guard_of(h2)
    assert g2 is not g1 and g2.distance(q).d == sg.distance(q).d
    assert h2.rm in se._GUARDS
    rm2_id = id(h2.rm)
    del h2, g2
    import gc
    gc.collect()
    assert all(id(k) != rm2_id for k in se._GUARDS.keys())                         # the cache entry died with rm


def test_f7_zone_verdict_branches():
    """zone_verdict (F7_DESIGN 2.1 + R9 momentum_band), mm values."""
    z, b, e = 0.0055, 0.004, 1e-4
    v = lambda now, pred, zero: se.zone_verdict(now * 1e-3, pred * 1e-3, zero * 1e-3, z, b, e)
    assert v(8.0, 6.0, 7.0) == "clear"                    # stays outside the zone
    assert v(8.0, 9.0, 3.0) == "clear"                    # does not approach
    assert v(5.0, 5.2, 3.0) == "clear"                    # inside, but not approaching (d_pred >= d_now)
    assert v(8.0, 5.0, 4.5) == "better_than_coast"
    assert v(8.0, 5.0, 5.05) == "momentum"                # not worse than the coast, coast outside the band
    assert v(8.0, 3.55, 3.6) == "momentum_band"           # R9: the coast itself enters the band
    assert v(8.0, 3.45, 3.6) == "enter_zone"              # worse than a coast that enters the band
    assert v(8.0, 5.0, 6.0) == "enter_zone"


def test_f7_scale_to_zone_bisection():
    calls = []

    def d_of(s):
        calls.append(s)
        return 0.0065 - 0.002 * s                         # crosses 5.5 mm at s = 0.5

    s = se.scale_to_zone(d_of, 0.0055, 5)
    assert s == 0.5 and len(calls) == 6 and calls[0] == 0.0
    assert se.scale_to_zone(lambda s: 0.0065 - 0.0032 * s, 0.0055, 5) == 0.3125    # largest multiple of 1/32 below
    assert se.scale_to_zone(lambda s: 0.005, 0.0055, 5) == 0.0                        # the coast is in the zone


def test_f7_relief_ratchet_calibration():
    """ReliefRatchet (R8) on the unrounded relief_pd fine sequences: TM 657 progresses at every relieved step, S2 1145
    progresses at step 7 and keeps relieving, TO 1741 / TO 2369 stop after step 8, PM 1331 after step 10."""
    expect = {"S1b TakeMugs 657": None, "S1b PutMugs 1331": 10, "S2 TakeMugs 1145": None,
              "full ToolOrg a 1741": 8, "full ToolOrg b 2369": 8}
    for name, seq in FIX["relief_pd_fine_m"].items():
        r = se.ReliefRatchet(P)
        off_after, progress = None, []
        for k in range(1, len(seq)):
            assert r.active
            progress.append(r.observe(seq[k - 1], seq[k]))
            if not r.active:
                off_after = k
                break
        assert off_after == expect[name], name
        if name == "S1b TakeMugs 657":
            assert all(progress)
        if name == "S2 TakeMugs 1145":
            assert progress[:6] == [False] * 6 and progress[6]
    r = se.ReliefRatchet(replace(P, relief_patience=0))
    assert not r.active


def test_f7_null_relief_and_escape_twist(rm, sg):
    """null_relief_posture (F7_DESIGN 2.3 (b)) and escape_twist (2.6): unit directions with the design's values at the
    five stops; a 1 mm damped-least-squares hand step along the direction raises the fine clearance at every stop.
    (At 5 mm, TO 1741 dips from 0.46 to 0.40 mm: another sample pair of link1-link5 closes first; the design's own
    escape_dirs.json shows the same at 5 mm on d12, 2.65 -> 2.23. PLAN r6 / test 11 state 5 mm; see step-1 notes.)"""
    cm = DroidControllerModel(rm)
    design = {"s1b_takemugs_657": ([0.61, -0.79, -0.07], 9.1), "s1b_putmugs_1331": ([0.62, -0.71, -0.33], 2.2),
              "s2_takemugs_1145": ([-0.14, 0.29, 0.95], 2.5), "full_toolorg_1741": ([0.92, 0.26, 0.30], 4.9),
              "full_toolorg_2369": ([0.79, 0.20, 0.58], 9.4)}
    for key in STOPS:
        q = q9_of(key)
        fd = sg.fine_distance(q)
        g = se.witness_gradient(rm, q, fd)
        tw = se.escape_twist(rm, q, g, cm.lam)
        assert abs(np.linalg.norm(tw["translation_dir"]) - 1.0) <= 0.01
        assert abs(np.linalg.norm(tw["rotation_axis"]) - 1.0) <= 0.01
        assert np.allclose(tw["translation_dir"], design[key][0], atol=0.006)
        assert abs(tw["mm_per_cm"] - design[key][1]) <= 0.06
        J = rm.jacobian(q[None])[0]
        Jp = J.T @ np.linalg.inv(J @ J.T + cm.lam ** 2 * np.eye(6))
        qn = q.copy()
        qn[:7] += Jp @ np.r_[0.001 * tw["translation_dir"], 0.0, 0.0, 0.0]
        assert sg.fine_distance(qn).d > fd.d, key
        post = se.null_relief_posture(J, g, q[:7], 0.1, cm.lam)
        assert abs(np.linalg.norm(post - q[:7]) - 0.1) <= 1e-12
        assert float(g @ (post - q[:7])) > 0.0                       # relief raises clearance to first order
        gn = se.null_component(J, g, cm.lam)                         # damped projection: task motion shrinks
        assert np.allclose(post - q[:7], 0.1 * gn / np.linalg.norm(gn), atol=1e-15)
        assert np.linalg.norm(J @ gn) < np.linalg.norm(J @ g)
        assert se.null_relief_posture(J, g, q[:7], 0.0, cm.lam) is None
    assert se.null_relief_posture(np.eye(6, 7), np.r_[np.ones(6), 0.0], np.zeros(7), 0.1, 0.0) is None


def test_f7_escape_line_search_rule():
    """D26: escape_profile / escape_line_search on a linear stand-in robot (hand twist = q[:6]): the valid length is
    the last step with fine non-decreasing within 0.01 mm, the walk stops at the first larger drop or before a step
    that leaves the joint limits; the reported candidate has the largest fine at its valid length among those valid
    for >= 5 mm (0.04 rad), the first on a tie (the gradient direction before the base axes); none -> null."""
    class _LinRM:
        limits = np.array([[-1.0, 1.0]] * 9)

        def jacobian(self, q):
            J = np.zeros((len(q), 6, 7))
            J[:, :, :6] = np.eye(6)
            return J

    rm_ = _LinRM()
    q0 = np.zeros(9)
    up = {"translation_dir": np.array([1.0, 0.0, 0.0]), "rotation_axis": np.zeros(3)}
    # fine = hand x (a 6 mm ridge along +x) plus a 4e-6 m per-step wobble along y (inside the 0.01 mm tolerance)
    def fine(q):
        return min(q[0], 0.012 - q[0]) + (4e-6 if round(q[1] / 0.001) % 2 else 0.0)

    fines, valid = se.escape_profile(rm_, fine, q0, (1.0, 0.0, 0.0), False, 0.001, 10, 0.0)
    assert valid == 6 and len(fines) == 8 and abs(fines[6] - 0.006) < 1e-12       # stops after the first drop
    fines, valid = se.escape_profile(rm_, fine, q0, (0.0, -1.0, 0.0), False, 0.001, 10, 0.0)
    assert valid == 10 and len(fines) == 11                                        # the wobble is tolerated
    ls = se.escape_line_search(rm_, fine, q0, up, 0.0)
    assert ls["translation_candidate"] == "grad" and abs(ls["valid_m"] - 0.006) < 1e-12
    assert abs(ls["gain_m"] - 0.006) < 1e-12 and [c["candidate"] for c in ls["translation_candidates"]] == [
        "grad", "+x", "-x", "+y", "-y", "+z", "-z"]                                 # +x ties grad: grad is first
    assert ls["rotation_candidate"] == "+x" and ls["valid_rad"] == 0.1 and ls["rot_gain_m"] == 0.0
    assert [c["candidate"] for c in ls["rotation_candidates"]][0] == "+x"          # zero gradient axis: skipped
    # joint limits: q0 + 3 steps is the last inside, so +x is valid for 3 < 5 steps and not reported
    rm_.limits = np.array([[-1.0, 0.0035]] * 9)
    ls = se.escape_line_search(rm_, lambda q: q[0], q0, up, 0.0)
    assert [c["valid_steps"] for c in ls["translation_candidates"]][:2] == [3, 3]
    assert ls["translation_candidate"] not in ("grad", "+x") and ls["gain_m"] == 0.0
    # every direction dips at once: null translation and rotation
    rm_.limits = np.array([[-1.0, 1.0]] * 9)
    ls = se.escape_line_search(rm_, lambda q: -float(np.linalg.norm(q[:6])), q0, up, 0.0)
    assert ls["translation_dir"] is None and ls["valid_m"] is None and ls["gain_m"] is None
    assert ls["rotation_axis"] is None and ls["valid_rad"] is None and ls["rot_gain_m"] is None
    assert ls["evals"] == 7 * 2 + 6 * 2


def test_f7_finger_sweep_rule(rm, sg):
    """SegmentGuard.start for set_gripper (F7_DESIGN 2.3 (a) with R9: sweep_enter uses band_m), on the S1b PutMugs
    1331 arm posture at several finger openings, and TM 657 (no finger in the pair)."""
    q = q9_of("s1b_putmugs_1331")
    fo, fc = se.finger_target(rm, "open"), se.finger_target(rm, "close")
    at = lambda f: se.full_q(q[:7], f)

    def start(q9, target, skill="set_gripper"):
        ev = []
        g = se.SegmentGuard(sg, rm, P, skill, lambda n, **kw: ev.append((n, kw)))
        return g.start(q9, target), ev

    kind, ev = start(at(fc), fo)                        # closed (13.4 mm) commanded open: the sweep reaches 2.6 mm
    assert kind == "sweep_enter" and [n for n, _ in ev] == ["v9_f7_stopped"]
    assert ev[0][1]["kind"] == "sweep_enter" and ev[0][1]["decision"] == "stopped" and ev[0][1]["actions"] == 0
    kind, ev = start(at(0.0301), 0.03406)               # 7.1 mm -> 4.76 mm: between band and zone, allowed (R9)
    assert kind is None and ev == []
    kind, ev = start(at(0.03406), fo)                   # inside Z (4.76 mm), finger pair, opening lowers fine
    assert kind == "sweep_worse"
    assert [n for n, _ in ev] == ["v9_f7_segment_start", "v9_f7_stopped"]
    st = ev[0][1]
    assert st["decision"] == "info" and st["verdict"] == "sweep_worse" and st["finger_in_pair"] is True
    assert st["sweep"]["min_fine"] < st["fine"] - 0.0008 and st["sweep"]["target_opening_m"] == round(fo, 5)
    kind, ev = start(q, fc)                             # PM 1331 close: the sweep rises, allowed in the band
    assert kind is None and ev[0][1]["decision"] == "allowed" and ev[0][1]["verdict"] == "sweep_ok"
    assert ev[0][1]["v8_would_stop"] is True and ev[0][1]["in_band"] is True
    kind, ev = start(q9_of("s1b_takemugs_657"), fo)    # link1-link5: no finger in the pair, allowed (user item 3)
    assert kind is None and ev[0][1]["verdict"] == "no_finger_pair" and ev[0][1]["sweep"]["min_fine"] is None
    kind, ev = start(q, None, skill="wait")             # wait does not sweep
    assert kind is None and ev[0][1]["verdict"] == "no_sweep" and ev[0][1]["sweep"] is None
    kind, ev = start(q, None, skill="move_relative")    # a moving skill is never refused at the start
    assert kind is None and ev[0][1]["verdict"] == "moving"


def test_f7_segment_guard_on_real_states(rm, sg):
    """SegmentGuard on the TM 657 stop (moving skill), DECISIONS D27: in-band start (the segment-entry d12), relief
    (passed explicitly), the step away from the witness allowed, the step toward it refused as worse_than_coast (below
    the entry clearance minus noise and below the plain coast), measured_in_band, measured_worse; entered_band from
    the PM lead-up; scaling on the TM lead-up."""
    cm = DroidControllerModel(rm)
    ev = []
    log = lambda n, **kw: ev.append((n, kw))
    q = q9_of("s1b_takemugs_657")
    d0 = sg.distance(q).d
    g = se.SegmentGuard(sg, rm, replace(P, relief_rad=0.10), "move_relative", log)
    assert g.start(q) is None and g.inside() and g.inside(q) and g.d_entry == d0
    assert ev[-1][0] == "v9_f7_segment_start" and ev[-1][1]["decision"] == "allowed" and ev[-1][1]["in_band"]
    J = rm.jacobian(q[None])[0]
    post = g.relief(q, J, cm.lam)
    assert post is not None and g.relief_skip is None and abs(np.linalg.norm(post - q[:7]) - 0.1) <= 1e-12
    assert g.relief_info["pair"] == "panda_link1-panda_link5" and g.relief_info["expected_gain"] > 0
    fd = sg.fine_distance(q)
    u = se.witness_gradient(rm, q, fd)
    u = u / np.linalg.norm(u)
    away, toward = q.copy(), q.copy()
    away[:7] += 0.004 * u
    toward[:7] -= 0.004 * u
    assert g.preview(q, away, q) == "in_zone_ok"
    n, rec = ev[-1]
    assert n == "v9_f7_allowed" and rec["kind"] == "in_zone_ok" and rec["v8_would_stop"] is True
    assert rec["s_dir"] > 0 and rec["n_dir_pairs"] >= 1 and rec["fine_min"] == round(fd.d, 5)
    assert rec["ref"] == round(d0, 5) and rec["d_zero"] == round(d0, 5) and rec["d_pred"] > rec["d_now"]
    assert rec["f_pred"] > rec["f_now"] and rec["seg_step"] == 0 and "step" not in rec and "event" not in rec
    n_ev = len(ev)
    assert g.preview(q, toward, q) == "worse_than_coast" and len(ev) == n_ev  # stops are logged by stop()
    assert g.last["d_pred"] < d0 - P.noise_m and g.last["s_dir"] < 0
    assert g.stop("worse_than_coast") == "worse_than_coast"
    n, rec = ev[-1]
    assert n == "v9_f7_stopped" and rec["kind"] == "worse_than_coast" and rec["pair"] == "panda_link1-panda_link5"
    assert rec["d_pred"] < rec["d_now"] and rec["f9_biased"] is False and rec["actions"] == 0
    assert g.preview(q, q, q) == "coast" and ev[-1][1]["kind"] == "coast"     # coasting inside Z: allowed, logged
    # escape step executed exactly as predicted: not stopped, still in the band -> measured_in_band
    assert g.preview(q, away, q) == "in_zone_ok"
    assert g.measured(away) is None
    n, rec = ev[-1]
    assert n == "v9_f7_allowed" and rec["kind"] == "measured_in_band" and rec["v8_would_stop"] is True
    assert g.actions == 1 and g.d_entry == d0 and rec["ref"] == round(d0, 5) and rec["bound"] == round(d0, 5)
    # a step that ends below the entry clearance minus noise and more than noise below its plain coast's prediction
    # (here the coast at `away` itself) -> measured_worse (post-step stop)
    assert g.preview(away, away, away) == "coast"
    deep = q.copy()
    deep[:7] -= 0.004 * u
    assert g.measured(deep) == "measured_worse"
    assert ev[-1][0] == "v9_f7_stopped" and ev[-1][1]["kind"] == "measured_worse" and ev[-1][1]["actions"] == 2
    assert ev[-1][1]["bound"] == round(sg.distance(away).d, 5) and ev[-1][1]["ref"] == round(d0, 5)

    # entered_band: the look-ahead said "clear", the measured state is in the band
    ev.clear()
    q_far, q_in = q9_of("s1b_putmugs_1296"), q9_of("s1b_putmugs_1331")
    g = se.SegmentGuard(sg, rm, P, "move_relative", log)
    assert g.start(q_far) is None and ev == [] and not g.inside()
    q_step = q_far.copy()
    q_step[0] += 0.002
    assert g.preview(q_far, q_step, q_far) == "clear" and ev == []
    assert g.measured(q_in) == "entered_band"
    assert ev[-1][0] == "v9_f7_stopped" and ev[-1][1]["kind"] == "entered_band"

    # outside the zone, a command entering it is scaled to the largest fraction that keeps d12 >= zone_m
    ev.clear()
    q0, q1 = q9_of("s1b_takemugs_638"), q9_of("s1b_takemugs_657")
    q_now, q_pred = q0 + 0.85 * (q1 - q0), q0 + 0.90 * (q1 - q0)
    g = se.SegmentGuard(sg, rm, P, "move_relative", log)
    assert g.start(q_now) is None and not g.inside()
    assert g.preview(q_now, q_pred, q_now) == "enter_zone" and ev == []
    s = g.scale(lambda s: q_now + s * (q_pred - q_now))
    assert P.min_scale <= s < 1.0
    assert sg.distance(q_now + s * (q_pred - q_now)).d >= P.zone_m
    assert sg.distance(q_now + (s + 1 / 32) * (q_pred - q_now)).d < P.zone_m
    g.scaled(s, joint_blocked=False, obstacle_stop=False)
    n, rec = ev[-1]
    assert n == "v9_f7_scaled" and rec["decision"] == "scaled" and rec["scale"] == round(s, 6)
    assert rec["d_pred_scaled"] >= round(P.zone_m, 5) > rec["d_pred_full"] and g.d_pred >= P.zone_m
    assert g.measured(q_now + s * (q_pred - q_now)) is None


class _StubGuard:
    """Stands in for DroidSelfCollisionCheck: a state is identified by q9[0]; TABLE[id] = (d12, fine, extra pairs)."""

    def __init__(self, table):
        self.table = table

    def _sd(self, d, cap, pair=(1, 5)):
        return SelfDistance(min(d, cap), pair if d < cap else None, np.zeros(3), np.full(3, d))

    def distance(self, q, cap=0.06):
        return self._sd(self.table[round(float(q[0]), 6)][0], cap)

    def clearance(self, q, cap=0.06, window=None, slack=0.0045, spacing=0.003, fine_cap=0.03, d12=None):
        d, f, extra = (self.table[round(float(q[0]), 6)] + ((),))[:3]
        fine = self._sd(f, fine_cap)
        pairs = None if window is None else [fine] + [self._sd(x, fine_cap, pair=(2, 6)) for x in extra]
        return se.SelfClearance(self._sd(d, cap), fine, pairs)

    def pair_name(self, pair):
        return None if pair is None else f"b{pair[0]}-b{pair[1]}"


class _StubModel:
    body_names = ["panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5",
                  "left_outer_finger"]


def _q(i):
    q = np.zeros(9)
    q[0] = i
    q[7], q[8] = 0.04, -0.04
    return q


def test_f7_preview_decision_table(monkeypatch):
    """Every SegmentGuard verdict on stub clearances (mm), DECISIONS D27: the look-ahead outside Z against the coast
    passed (the plain coast); inside Z a step is allowed iff its d12 stays >= the segment-entry d12 - noise and >= the
    floor, or is no worse (eps) than the plain coast, else floor / worse_than_coast (moving) or hold_worse (hold); the
    directional value (every window pair) and the fine metric are logged, never refusals; coast; the measured rules
    and the segment-entry clearance; the ReliefRatchet."""
    T = {}

    def state(i, d, f, extra=()):
        T[round(float(i), 6)] = (d / 1000.0, f / 1000.0, tuple(x / 1000.0 for x in extra))
        return _q(i)

    grads = {}
    monkeypatch.setattr(se, "witness_gradient", lambda rm, q9, sd: grads.get(sd.pair, np.zeros(7)))
    sg = _StubGuard(T)
    ev = []
    log = lambda n, **kw: ev.append((n, kw))
    mk = lambda skill="move_relative", **kw: se.SegmentGuard(sg, _StubModel(), replace(P, **kw), skill, log)

    out, p_far, p_clear, p_btc, z_btc, p_mom, z_mom, p_mb, z_mb, p_ez, z_ez = (
        state(1, 8, 7), state(2, 9, 8), state(3, 6, 5), state(4, 5, 4), state(5, 4.5, 4), state(6, 5, 4),
        state(7, 5.05, 4), state(8, 3.55, 3), state(9, 3.6, 3), state(10, 5, 4), state(11, 6, 5))
    g = mk()
    g.start(out)
    assert g.preview(out, p_far, out) == "clear" and g.preview(out, p_clear, out) == "clear"
    assert g.preview(out, p_btc, z_btc) == "better_than_coast" and ev[-1][1]["kind"] == "better_than_coast"
    assert g.preview(out, p_mom, z_mom) == "momentum" and ev[-1][1]["d_zero"] == 0.00505
    assert g.preview(out, p_mb, z_mb) == "momentum_band" and ev[-1][1]["v8_would_stop"] is False
    n_ev = len(ev)
    assert g.preview(out, p_ez, z_ez) == "enter_zone" and len(ev) == n_ev
    assert g.stop("enter_zone", f9_biased=True) == "preview_enter_zone"
    assert ev[-1][1]["kind"] == "preview_enter_zone" and ev[-1][1]["f9_biased"] is True
    assert ev[-1][1]["fine_min"] == 0.007                               # every pre-step event carries fine_min

    now = state(20, 3, 1.5)                                              # entry 3 mm: 2.7 mm with noise
    grads[(1, 5)] = np.r_[1.0, np.zeros(6)]                              # g . dq = dq[0] (state ids differ by 1)
    g = mk()
    assert g.start(now) is None and g.d_entry == pytest.approx(0.003)
    # clause 1: >= entry - noise and >= floor, even when worse than the plain coast
    assert g.preview(now, state(21, 2.75, 1.0), state(22, 3.5, 1.5)) == "in_zone_ok"
    rec = ev[-1][1]
    assert rec["kind"] == "in_zone_ok" and rec["ref"] == 0.003 and rec["d_zero"] == 0.0035 and rec["d_pred"] == 0.00275
    # neither clause: worse_than_coast
    assert g.preview(now, state(23, 2.65, 1.5), state(24, 3.0, 1.5)) == "worse_than_coast"
    # clause 2: no worse than the plain coast within eps (0.1 mm), even below entry - noise
    assert g.preview(now, state(25, 2.0, 1.5), state(26, 2.08, 1.5)) == "in_zone_ok"
    assert g.preview(now, state(27, 2.0, 1.5), state(28, 2.15, 1.5)) == "worse_than_coast"
    # floor: below 1 mm and worse than the plain coast; allowed when the coast goes there too
    assert g.preview(now, state(29, 0.8, 1.5), state(30, 2.0, 1.5)) == "floor"
    assert g.preview(now, state(31, 0.8, 1.5), state(32, 0.85, 1.5)) == "in_zone_ok"
    # the directional value on every window pair (R9) and the fine metric are logged, not refusals (D27.3)
    two = state(40, 3, 1.5, extra=(2.2,))
    grads[(2, 6)] = np.r_[-1.0, np.zeros(6)]
    p, z = state(42.00003, 2.9, 0.1), state(42, 3, 1.5)
    assert g.preview(two, p, z) == "in_zone_ok"
    assert g.last["n_dir_pairs"] == 2 and g.last["s_dir"] < -P.dir_eps_m and ev[-1][1]["f_pred"] == 0.0001
    # coast inside Z: always allowed and logged
    assert g.preview(now, now, now) == "coast" and ev[-1][1]["kind"] == "coast"
    # hold skills (D27.4): the same rule against the plain hold, hold_worse; no directional value
    gh = mk("wait")
    gh.start(now)
    assert gh.preview(now, state(60, 2.65, 1.5), state(59, 3.0, 1.5)) == "hold_worse"
    assert gh.preview(now, state(61, 2.75, 0.2), state(59, 3.0, 1.5)) == "in_zone_ok"
    assert ev[-1][1]["s_dir"] is None and "s_dir" not in gh.last
    assert gh.preview(now, state(62, 0.9, 0.2), state(63, 0.95, 1.5)) == "in_zone_ok"   # no worse than the hold
    assert gh.preview(now, state(64, 0.9, 1.5), state(65, 1.2, 1.5)) == "hold_worse"    # below the floor and the hold
    assert gh.relief(now, np.eye(6, 7), 0.025) is None and gh.relief_skip == "hold"

    # measured rule (D27.3, d12): below entry - noise (or the floor) and more than noise below the plain coast's
    # predicted d12 of the step (`bound`)
    g = mk()
    g.start(now)
    assert g.preview(now, state(70, 2.8, 1.5), state(69, 3.0, 1.5)) == "in_zone_ok"   # plain coast 3.0 mm
    assert g.measured(state(71, 2.75, 1.5)) is None                                    # >= entry - noise
    assert g.preview(state(71, 2.75, 1.5), state(72, 2.0, 1.5), state(72.5, 2.05, 1.5)) == "in_zone_ok"
    assert g.measured(state(73, 1.8, 1.5)) is None                                     # within noise of 2.05
    assert g.preview(state(73, 1.8, 1.5), state(74, 1.8, 1.5), state(74.5, 1.85, 1.5)) == "in_zone_ok"
    assert g.measured(state(75, 1.5, 1.5)) == "measured_worse"                         # < 2.7 and < 1.85 - 0.3
    rec = ev[-1][1]
    assert rec["kind"] == "measured_worse" and rec["ref"] == 0.003 and rec["bound"] == 0.00185 and rec["actions"] == 3
    g = mk()
    g.start(state(76, 1.2, 0.5))                                                       # entry 1.2 mm
    assert g.preview(state(76, 1.2, 0.5), state(77, 1.1, 0.5), state(77.5, 1.3, 0.5)) == "in_zone_ok"
    assert g.measured(state(78, 0.95, 0.5)) == "measured_worse"                        # below the floor, < 1.3 - 0.3
    # the segment-entry clearance: the first in-zone measured state when the segment starts outside; leaving Z resets
    g = mk()
    g.start(out)
    assert g.d_entry is None
    assert g.preview(out, state(80, 3.7, 1), state(81, 3.75, 1)) == "momentum_band"
    assert g.measured(state(82, 3.5, 1)) is None and g.d_entry == pytest.approx(0.0035)   # predicted 3.7: noise
    assert g.preview(state(82, 3.5, 1), state(83, 3.25, 1), state(83.5, 3.4, 1)) == "in_zone_ok"
    assert g.measured(state(84, 7, 6)) is None and g.d_entry is None
    # entered_band only when the look-ahead missed by more than noise_m
    g = mk()
    g.start(out)
    assert g.preview(out, state(85, 6, 5), out) == "clear"
    assert g.measured(state(86, 3.5, 1)) == "entered_band"

    # ReliefRatchet through measured(): relieved steps without progress switch relief off after relief_patience
    J = np.c_[np.eye(6), np.zeros(6)]                                                   # joint 7 is the null space
    grads[(1, 5)] = np.r_[np.zeros(6), 1.0]
    g = mk(relief_rad=0.1, relief_patience=3)
    cur = state(100, 3, 1.5)
    g.start(cur)
    for k in range(3):
        assert g.relief(cur, J, 0.0) is not None and g.relief_info["null_norm"] == pytest.approx(1.0)
        assert g.preview(cur, state(101 + k, 3, 1.6), state(100.5 + k, 3, 1.5), relief_rad=0.1) == "in_zone_ok"
        cur = state(101 + k, 3, 1.6)
        assert g.measured(cur) is None                                                  # 1.6 <= 1.5 + 0.3: no progress
    assert not g.ratchet.active and g.ratchet.best == pytest.approx(0.0015)
    assert g.relief(cur, J, 0.0) is None and g.relief_skip == "ratchet"
    g = mk(relief_rad=0.0)
    g.start(now)
    assert g.relief(now, J, 0.0) is None and g.relief_skip == "off"
    g = mk(relief_rad=0.1)
    g.start(out)
    assert g.relief(out, J, 0.0) is None and g.relief_skip == "outside"
    assert all("step" not in kw and "event" not in kw and "t" not in kw for _, kw in ev)
    assert all(kw["decision"] in ("allowed", "scaled", "stopped", "info") for _, kw in ev)


def test_f7_segment_guard_logging_never_raises(rm, sg):
    def bad_log(name, **kw):
        raise RuntimeError("log down")

    g = se.SegmentGuard(sg, rm, P, "move_relative", bad_log)
    q = q9_of("s1b_takemugs_657")
    assert g.start(q) is None and g.preview(q, q, q) == "coast"
    assert [e[0] for e in g.log_errors] == ["v9_f7_segment_start", "v9_f7_allowed"]


def test_wrist_residual_on_sagging_plant(rm, sg):
    """F7-33 (pure part): a plant whose J5-J7 equilibrium sags 40 mrad below the command (holding) against the plain
    joint-PD predictor; with the EMA residual (R10) the d12 preview error is <= 0.3 mm from the second step on
    (without it, it is larger); the residual resets on a grip change and is not used with an empty hand."""
    cm = DroidControllerModel(rm)
    sag = np.r_[np.zeros(4), 0.04, 0.04, 0.04]
    q = q9_of("s2_takemugs_1145")
    finger = q[7]
    q7, qd7 = q[:7].copy(), np.zeros(7)
    fd = sg.fine_distance(q)
    u = se.witness_gradient(rm, q, fd)
    u = u / np.linalg.norm(u)
    res = se.WristResidual(P)
    assert res.on_segment(("mug", "close")) is False and res.applied() is None
    plain_err, corr_err = [], []
    for k in range(8):
        q_cmd = q7 + 0.004 * u                       # a moving command away from the contact
        q_pred, _ = cm.predict_joint_step(q7, qd7, q_cmd)
        q_true, qd7 = cm.predict_joint_step(q7, qd7, q_cmd, tau_load=cm.kp_q * sag)
        d_true = sg.distance(se.full_q(q_true, finger)).d
        plain_err.append(abs(sg.distance(se.full_q(q_pred, finger)).d - d_true))
        corr_err.append(abs(sg.distance(se.full_q(res.correct(q_pred), finger)).d - d_true))
        res.update(q_true, q_pred, holding=True)
        q7 = q_true
    assert max(corr_err[1:]) <= 0.0003 and max(plain_err) > 0.0003
    assert len(res.applied()) == 3 and all(x < 0 for x in res.applied())
    q9c = res.correct(se.full_q(q7, finger))
    assert np.array_equal(q9c[:4], q7[:4]) and np.array_equal(q9c[7:], [finger, -finger])
    assert res.on_segment(("mug", "close")) is False and res.e is not None             # same grip: kept
    assert res.on_segment((None, "open")) is True and res.e is None                    # grip change: reset
    res.update(q7, q7 + 0.01, holding=True)
    res.update(q7, q7, holding=False)                                                   # empty hand: reset, unused
    assert res.e is None and res.correct(q9c) is q9c and res.applied() is None
    # SegmentGuard judges corrected copies and logs the residual it applied
    res.update(q7 + np.r_[0, 0, 0, 0, 0.001, 0.001, 0.001], q7, holding=True)
    ev = []
    g = se.SegmentGuard(sg, rm, P, "move_relative", lambda n, **kw: ev.append((n, kw)), resid=res)
    g.start(q)
    assert g.preview(q, q, q) == "coast" and ev[-1][1]["resid_applied"] == [0.001, 0.001, 0.001]


# -------------------------------------------------------------------------------------- PLAN 1.8 (config) and 1.7

ANCHORS = {
    ("baseline", ()): "32bbca9e",
    ("execution", ()): "32bbca9e",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1")): "32bbca9e",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1", "T1")): "befbab08",
    ("full", ()): "a02301a8",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1")): "23653576",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1", "T2")): "b0ddd5a3",
}


def test_f7_params_and_hashes():
    """F7-20: the hash anchors of PLAN 0.4 hold, F7 is in no preset, its params enter params() only when on, and the
    defaults are the step-1 table's (relief_rad 0.0: built, off by default, DECISIONS D1 revised)."""
    for (mode, flags), h in ANCHORS.items():
        config.configure(mode, flags)
        assert config.params_hash()[:8] == h, (mode, flags)
        assert "F7" not in config.params() and not config.on("self_collision_escape")
    assert not any("F7" in flags for _, flags in config.MODES.values())
    # F7 landed right after T2 (step 1); F8 and F9 land after it (PLAN 1.8), so FLAGS[-1] is no longer F7
    assert config.FLAGS[config.FLAGS.index("T2") + 1] == "F7" and config.FEATURE_NAMES["F7"] == "self_collision_escape"
    assert config.parse_flags("self_collision_escape") == {"F7"} == config.parse_flags("F7")
    assert "F7" in config.IMPLEMENTED
    config.configure("v9", "F0,F1,F2,F3,F4,F5,P1,P2,T1,F7")
    assert config.on("self_collision_escape") and config.mode_name() == "custom"
    assert config.params()["F7"] == asdict(config.P_SELF_COLLISION_ESCAPE)
    assert config.params_hash()[:8] != "a02301a8"
    assert config.F7Params is config.SelfCollisionEscapeParams and config.P_F7 is config.P_SELF_COLLISION_ESCAPE
    assert asdict(config.P_F7) == {
        "band_m": 0.004, "zone_m": 0.0055, "eps_m": 1e-4, "min_scale": 0.25, "scale_iters": 5,
        "fine_spacing_m": 0.003, "fine_slack_m": 0.0045, "dir_eps_m": 2e-5, "dir_pair_window_m": 0.001,
        "dip_m": 0.0005, "noise_m": 0.0003, "floor_m": 0.001, "relief_rad": 0.0, "relief_cap_m": 0.001,
        "relief_patience": 8, "relief_scene_tol_m": 0.0005, "relief_joint_band_rad": 0.015, "resid_alpha": 0.3,
        "resid_joints": (5, 6, 7), "sweep_n": 5, "trace_need_m": 0.0045, "trace_end_m": 0.0055,
        "trace_dip_m": 0.0005, "trace_relief_max": 32, "trace_cap_m": 0.006, "ik_prefer": True,
    }
    config.reset()
    assert config.params_hash()[:8] == "32bbca9e"


class _Rb:
    steps = 17


def _harness_with_log():
    from reham_robolab.reham import ReHAMHarness

    h = ReHAMHarness.__new__(ReHAMHarness)
    h.t0 = 0.0
    h.rb = _Rb()
    h._events = io.StringIO()
    return h


def _records(h):
    return [json.loads(line) for line in h._events.getvalue().splitlines()]


def test_switch_log_reserved_keys_and_never_raises():
    """F7-34: switch_log renames a reserved key and records it; an exception inside a switch log is recorded and
    logged as v9_switch_log_error, never raised; switch_safe returns the fallback; BaseExceptions pass through."""
    from reham_robolab.exceptions import EpisodeStopped
    from reham_robolab.reham import switch_log, switch_safe

    h = _harness_with_log()
    switch_log(h, "v9_f7_allowed", decision="allowed", d_now=0.003)
    rec = _records(h)[-1]
    assert rec["event"] == "v9_f7_allowed" and rec["step"] == 17 and rec["d_now"] == 0.003
    assert getattr(h, "switch_log_errors", None) is None
    switch_log(h, "v9_f7_allowed", step=3, event="x", t=1.0, decision="allowed")
    recs = _records(h)
    err, rec = recs[-2], recs[-1]
    assert err["event"] == "v9_switch_log_error" and err["name"] == "v9_f7_allowed" and "step" in err["error"]
    assert rec["event"] == "v9_f7_allowed" and rec["step"] == 17 and rec["step_kw"] == 3
    assert rec["event_kw"] == "x" and rec["t_kw"] == 1.0
    assert len(h.switch_log_errors) == 1 and h.switch_log_errors[0]["name"] == "v9_f7_allowed"

    class Boom:
        def __init__(self):
            self.calls = 0

        def log(self, event, **kw):
            self.calls += 1
            raise OSError("disk full")

    b = Boom()
    switch_log(b, "v9_f8_zone", decision="info")                 # never raises
    assert len(b.switch_log_errors) == 1 and "OSError" in b.switch_log_errors[0]["error"] and b.calls == 2

    def helper(x):
        raise KeyError(x)

    assert switch_safe(h, helper, "k", fallback={"ok": False}) == {"ok": False}
    assert h.switch_log_errors[-1]["name"] == "helper" and "KeyError" in h.switch_log_errors[-1]["error"]
    assert _records(h)[-1]["event"] == "v9_switch_log_error"
    assert switch_safe(h, lambda a, b=0: a + b, 2, b=3) == 5

    def stop():
        raise EpisodeStopped("environment_terminated")

    with pytest.raises(EpisodeStopped):
        switch_safe(h, stop)
    switch_log(object(), "v9_f7_allowed", decision="allowed")    # no log: no-op


# ============================================================================== PLAN step 1, part B (reham.py contact)
# Rigs (F7_DESIGN 5): the real _contact / execute() on contact_plant.WallPlant, started from a fixture stop state
# (arm and finger angles, joint velocities, rb.posture and the gripper command of the logged step) with the design
# rig's switches F2 + F5 (design/f7_scratch2/replay_rig.py) plus F7. make_motion stubs _self_collision, so the rigs
# set motion.self_guard to the real guard (F7 never calls the stub). The relief is built and off by default (DECISIONS
# D1 revised): rigs run at the default (relief_rad 0.0) unless they test the relief option, which they pass explicitly
# (replace(P, relief_rad=RELIEF)). S2 TakeMugs states run with the S2 run's chassis switches (F6 on), as replay r3.

F7_RIG = ("F2", "F5", "F7")
S2_RIG = F7_RIG + ("F6",)
RELIEF = 0.10
WRIST_TURN = [0.15487885467579426, 0.11990621007158266, -0.8473372178391841, 0.4936138981280153]
SEG = {  # logged commands (F7_DESIGN 5, design/f7_scratch2): state, candidate, xyz (offset or target), quaternion
    "tm657_retreat": ("s1b_takemugs_657", {"skill": "move_relative"}, [0.003, -0.013, -0.030], None),
    "tm657_open": ("s1b_takemugs_657", {"skill": "set_gripper", "gripper": "open"}, None, None),
    "pm1331_reverse": ("s1b_putmugs_1331", {"skill": "move_relative"}, [0.009, -0.054, -0.013], None),
    "pm1331_wrist": ("s1b_putmugs_1331", {"skill": "move_to_pose"}, [0.276, -0.247, 0.57], WRIST_TURN),
    "pm1331_close": ("s1b_putmugs_1331", {"skill": "set_gripper", "gripper": "close"}, None, None),
    "s2_1145_move_b": ("s2_takemugs_1145", {"skill": "move_relative"}, [0.031, 0.013, 0.002], None),
    "s2_1145_wait": ("s2_takemugs_1145", {"skill": "wait", "max_steps": 5}, None, None),
    "tm657_wait": ("s1b_takemugs_657", {"skill": "wait", "max_steps": 5}, None, None),
    "pm1331_wait": ("s1b_putmugs_1331", {"skill": "wait", "max_steps": 5}, None, None),
    "to1741_descent": ("full_toolorg_1741", {"skill": "move_to_pose"}, [0.28, 0.079, 0.036], None),
    "lead_638": ("s1b_takemugs_638", {"skill": "move_to_pose"}, [0.37, -0.015, 0.31], None),
    "lead_1296": ("s1b_putmugs_1296", {"skill": "move_relative"}, [-0.015, 0.074, 0.01], None),
    "lead_1119": ("s2_takemugs_1119", {"skill": "move_relative"}, [-0.055, -0.013, 0.002], None),
}
FB = {  # 2 cm move_relative along the start state's agent-visible hand_escape_translation_dir (D26: measured)
    "tm657_fb": "s1b_takemugs_657", "to2369_fb": "full_toolorg_2369",
}
GRAD = {  # 2 cm move_relative along escape_twist's translation direction on the fine witness gradient: D26's first
    # candidate, used as a test device where a relieved escape-like move is needed (at TO 1741 the measured agent
    # direction is null: no candidate stays non-decreasing for 5 mm, D26)
    "to1741_grad": "full_toolorg_1741",
}
POST_KINDS = ("measured_in_band", "entered_band", "measured_worse")


@pytest.fixture(scope="module")
def cm(rm):
    return DroidControllerModel(rm)


@contextmanager
def _f7(flags=F7_RIG, **params):
    """Switches plus explicit F7 parameters for one rig run; both restored on exit (conftest resets switches too)."""
    saved = config.P_SELF_COLLISION_ESCAPE
    config.configure("v9", flags)
    config.P_SELF_COLLISION_ESCAPE = replace(saved, **params)
    try:
        yield config.P_SELF_COLLISION_ESCAPE
    finally:
        config.P_SELF_COLLISION_ESCAPE = saved
        config.reset()


class _Events(list):
    """h.log stand-in keeping (event, rb.steps at log time, fields)."""

    def __init__(self, rb):
        super().__init__()
        self.rb = rb

    def __call__(self, event, **fields):
        self.append((event, self.rb.steps, fields))

    def of(self, event):
        return [f for e, _, f in self if e == event]

    def f7(self):
        return [(e, s, f) for e, s, f in self if e.startswith("v9_f7")]


def _rig(rm, cm, sg, key, *, q7=None, qd7=None, finger_theta=None, gripper=None, plant=None):
    """WallPlant + DroidSimRobot + ReHAMMotion at fixture state `key` (overrides: arm angles, velocities, finger angle,
    gripper command, plant); the trajectory of measured states is kept in .traj."""
    st = STATES[key]
    q7 = q9_of(key)[:7] if q7 is None else np.asarray(q7, dtype=float)
    plant = contact_plant.WallPlant(rm, q7) if plant is None else plant
    plant.data.joint_pos[0, :7] = q7
    plant.data.joint_pos[0, 7] = st["finger_theta"] if finger_theta is None else finger_theta
    plant.data.joint_vel[0, :7] = st["qd7"] if qd7 is None else qd7
    rb = contact_plant.make_robot(rm, plant)
    gripper = st["gripper_command"] if gripper is None else gripper
    rb.grip_cmd = 1.0 if gripper == "close" else -1.0
    rb.posture = np.array(st["posture7"], dtype=float)
    traj = []
    rb.on_step = lambda robot, *args: traj.append(robot.q().copy())
    ev = _Events(rb)
    motion = contact_plant.make_motion(rm, cm, rb, log=ev)
    motion.gripper_command = gripper
    motion.self_guard = sg
    return SimpleNamespace(rb=rb, motion=motion, ev=ev, traj=traj, plant=plant, q0=rb.q(), sg=sg, rm=rm)


def _segment(r, cand, xyz=None, quat=None, name="obj"):
    """One real _contact run from the rig's current state; d = d12 of the measured states after each step."""
    R0, p0 = r.rb.eef_pose()
    skill = cand["skill"]
    if xyz is None:
        pg = p0
    else:
        pg = p0 + np.asarray(xyz, dtype=float) if skill == "move_relative" else np.asarray(xyz, dtype=float)
    Rg = R0 if quat is None else quat_wxyz_to_mat(np.asarray(quat, dtype=float)) @ HAND_TO_SITE
    start, n0 = r.rb.steps, len(r.traj)
    d_start = r.sg.distance(r.rb.q()).d
    ok, reason, detail = r.motion._contact(dict(cand, quaternion_wxyz=quat), Rg, pg, name)
    assert getattr(r.motion.h, "switch_log_errors", None) is None      # PLAN 1.7: no swallowed switch-log error
    d = [r.sg.distance(q).d for q in r.traj[n0:]]
    return SimpleNamespace(ok=ok, reason=reason, detail=detail, actions=r.rb.steps - start, start=start, d=d,
                           d_start=d_start, d_end=d[-1] if d else d_start, d_min=min([d_start] + d))


def _feedback_dir(r, P_=None):
    """The agent-visible hand_escape_translation_dir of the rig's current state (ReHAMMotion._f7_feedback, D26)."""
    g = se.SegmentGuard(r.sg, r.rm, P_ or config.P_SELF_COLLISION_ESCAPE, "move_relative")
    d = r.motion._f7_feedback(g, r.rb.q(), "worse_than_coast")["hand_escape_translation_dir"]
    assert d is not None, "D26: no measured escape direction at this state"
    return np.array(d)


def _gradient_dir(r, P_=None):
    """escape_twist's translation direction on the fine witness gradient of the rig's current state, rounded like an
    agent-visible direction (P1's _unit): the pre-D26 feedback direction, kept as a test device (GRAD)."""
    from reham_robolab.reham import _unit

    g = se.SegmentGuard(r.sg, r.rm, P_ or config.P_SELF_COLLISION_ESCAPE, "move_relative")
    q = r.rb.q()
    c = g.clearance_at(q)
    wit = c.fine if c.fine.pair is not None else c.d12
    return np.array(_unit(se.escape_twist(r.rm, q, se.witness_gradient(r.rm, q, wit), r.motion.h.cm.lam)[
        "translation_dir"]))


_RUNS = {}


def _fresh(rm, cm, sg, name, flags=F7_RIG, **params):
    """One (uncached) rig run of SEG[name], FB[name] or GRAD[name] -> (rig, segment)."""
    with _f7(flags, **params):
        if name in FB:
            r = _rig(rm, cm, sg, FB[name])
            s = _segment(r, {"skill": "move_relative"}, (0.02 * _feedback_dir(r)).tolist())
        elif name in GRAD:
            r = _rig(rm, cm, sg, GRAD[name])
            s = _segment(r, {"skill": "move_relative"}, (0.02 * _gradient_dir(r)).tolist())
        else:
            state, cand, xyz, quat = SEG[name]
            r = _rig(rm, cm, sg, state)
            s = _segment(r, cand, xyz, quat)
    return r, s


def _run(rm, cm, sg, name, flags=F7_RIG, **params):
    """Cached rig run of SEG[name], FB[name] or GRAD[name] -> (rig, segment)."""
    key = (name, flags, tuple(sorted(params.items())))
    if key not in _RUNS:
        _RUNS[key] = _fresh(rm, cm, sg, name, flags, **params)
    return _RUNS[key]


def _pre_step(ev):
    """F7's pre-step judgements (allowed / scaled / brake_scaled / stopped before a step): (rb.steps at log time, event,
    fields)."""
    return [(s, e, f) for e, s, f in ev
            if e in ("v9_f7_allowed", "v9_f7_scaled", "v9_f7_brake_scaled", "v9_f7_stopped")
            and f.get("kind") not in POST_KINDS]


def _joint_gaps(rm, traj):
    """Per-joint minimum distance (rad) of the measured states to the nearer joint limit (J1-J7)."""
    lim = np.asarray(rm.limits, dtype=float)[:7]
    q = np.asarray([np.asarray(t, dtype=float)[:7] for t in traj])
    return np.minimum(q - lim[:, 0], lim[:, 1] - q).min(axis=0)


class _Fresh:
    """A frame stand-in whose step is always rb.steps: check_obstacle never refreshes the (stubbed) scene."""

    def __init__(self, rb):
        self.rb = rb

    @property
    def step(self):
        return self.rb.steps


def _obstacle(checker, exclude, measured, initial, previous, p):
    """_contact_obstacle's stop rule without the witness lookup in the scene (the stubbed scene has none)."""
    for body, (clearance, point, threshold) in measured.items():
        if clearance >= threshold or clearance >= min(initial[body][0], previous[body][0]) - 0.0005:
            continue
        return {"body": body, "clearance_m": round(float(clearance), 4),
                "body_point_xyz_m": np.round(point, 4).tolist()}
    return None


def _no_log_errors(r):
    assert getattr(r.motion.h, "switch_log_errors", None) is None


def test_contact_golden_unchanged_when_off(rm, cm, sg):
    """F7-7: contact_plant's golden scenarios (tests/data/contact_baseline_golden.json, recorded on the v8 base) are
    reproduced with F7 off and with F7 on: the commanded arm stays > 6 mm from self contact (25-29 mm) there."""
    golden = json.loads((Path(__file__).parent / "data" / "contact_baseline_golden.json").read_text())["scenarios"]
    scenarios = contact_plant.scenarios(rm)
    for name in ("A_free_30mm", "A_wall_stick", "A_short_6mm", "A_short_8mm_wall"):
        q0, goal, wall, sticky = scenarios[name]
        g = golden[name]
        for flags in ((), ("F7",)):
            run = contact_plant.run_segment(rm, cm, q0, goal, wall, sticky, flags)
            assert (run["ok"], run["reason"], run["steps"]) == (g["ok"], g["reason"], g["steps"]), (name, flags)
            actions = np.array(run["actions"], np.float32)
            np.testing.assert_allclose(actions, np.array(g["actions"], np.float32), rtol=0.0, atol=1e-6)
            far = min(sg.distance(rm.full_q(a[None, :7].astype(float), 0.04)[0]).d for a in actions)
            assert far > 0.006


def test_precheck_refuses_when_off(rm, cm, sg):
    """F7-8: S1b TakeMugs 657 with the real self guard and F7 off: v8's pre-check refuses at 0 actions (today's
    behaviour); with F7 on the same logged retreat is judged step by step instead."""
    with _f7(("F2", "F5")):
        r = _rig(rm, cm, sg, "s1b_takemugs_657")
        del r.motion._self_collision                 # make_motion's stub -> ReHAMMotion._self_collision (self_guard)
        s = _segment(r, *SEG["tm657_retreat"][1:])
    assert (s.ok, s.reason, s.actions, s.detail) == (False, "robot_self_collision", 0, {})
    assert r.ev.f7() == []
    r, s = _run(rm, cm, sg, "tm657_retreat")
    assert s.actions > 0 and r.ev.of("v9_f7_segment_start")[0]["in_band"] is True


@pytest.mark.parametrize("name", ["lead_638", "lead_1296"])
def test_lookahead_stops_outside_band(rm, cm, sg, name):
    """F7-9 (as amended by DECISIONS D32): the logged S1b lead-ups stop before any measured state enters the band,
    ending >= 5.2 mm. PutMugs 1296 (no brake composition at its last steps) scales exactly one step, then stops with
    preview_enter_zone. TakeMugs 638: its last composed step (v8's J4 brake active) would enter the zone; D32 sends it
    with the brake delta scaled (one v9_f7_brake_scaled, alpha 7/16, predicted d12 >= zone_m), and v8's own pre-step
    joint rule then blocks the next composed step (J4, predicted margin < 10 mrad): the segment ends joint_limit at
    5.55 mm, J4 never below 10 mrad (round 1: preview_enter_zone one step earlier; a v8 joint-limit stop the
    full-brake step did not have, reported per D32's acceptance)."""
    r, s = _run(rm, cm, sg, name)
    assert not s.ok and s.actions > 10 and min(s.d) >= P.band_m and s.d_end >= 0.0052
    if name == "lead_1296":
        assert (s.reason, s.detail["self_stop"]) == ("robot_self_collision", "preview_enter_zone")
        (stop,) = r.ev.of("v9_f7_stopped")
        assert stop["kind"] == "preview_enter_zone" and stop["actions"] == s.actions and stop["f9_biased"] is False
        assert len(r.ev.of("v9_f7_scaled")) == 1 and not r.ev.of("v9_f7_brake_scaled")
    else:
        assert (s.reason, s.detail["joint"]) == ("joint_limit", 4) and not r.ev.of("v9_f7_stopped")
        assert s.detail["predicted_margin_rad"] < 0.010 <= s.detail["margin_rad"]        # v8's pre-step rule
        (bs,) = r.ev.of("v9_f7_brake_scaled")
        assert (bs["trigger"], bs["alpha"], bs["hand_scale"], bs["brake_joints"]) == ("preview_enter_zone", 0.4375,
                                                                                      None, [4])
        assert bs["d_full"] < P.zone_m <= bs["d_alpha"] and bs["seg_step"] == s.actions - 1
        assert not bs["joint_blocked"] and not bs["obstacle_stop"]
        assert _joint_gaps(rm, r.traj)[3] >= 0.010
    _no_log_errors(r)


def test_s2_leadup_brake_scaled_outside_band(rm, cm, sg):
    """DECISIONS D32 acceptance (S2 TM): the 1119 -> 1145 lead-up (S2 switches) never measures d12 below the 4 mm band.
    Its composed steps that would enter the zone (v8's J4 brake) continue with the brake delta scaled (every
    v9_f7_brake_scaled: trigger preview_enter_zone, alpha < 1, the full hand command judged clear), so the hand
    arrives at the logged target outside the zone; J4 stays above v8's 10 mrad joint-rule margin."""
    r, s = _run(rm, cm, sg, "lead_1119", flags=S2_RIG)
    assert min(s.d) >= P.band_m and s.d_end >= P.zone_m
    assert (s.ok, s.reason) == (True, "arrived") and not r.ev.of("v9_f7_stopped")
    bs = r.ev.of("v9_f7_brake_scaled")
    assert len(bs) >= 10 and {(f["trigger"], f["kind"]) for f in bs} == {("preview_enter_zone", "clear")}
    assert all(f["alpha"] < 1.0 and f["hand_scale"] is None and 4 in f["brake_joints"] for f in bs)
    assert all(f["d_full"] < P.zone_m and not f["joint_blocked"] and not f["obstacle_stop"] for f in bs)
    assert _joint_gaps(rm, r.traj)[3] >= 0.010
    _no_log_errors(r)


def test_escape_from_inside_band(rm, cm, sg):
    """F7-10 (default: relief off, DECISIONS D1 revised): the PutMugs 1331 reverse move ends > 20 mm from self contact;
    TO 2369 and TM 657 moved 2 cm along the state's hand_escape_translation_dir arrive > 15 mm away; d12 never goes
    below the start there (the segment entry); no step carries relief."""
    r, s = _run(rm, cm, sg, "pm1331_reverse")
    assert s.d_start < P.band_m and s.actions > 20 and s.d_end > 0.020 and s.d_min >= P.floor_m
    for name in ("tm657_fb", "to2369_fb"):
        r, s = _run(rm, cm, sg, name)
        assert (s.ok, s.reason) == (True, "arrived") and s.d_start < P.band_m
        assert s.d_end > 0.015 and s.d_min >= s.d_start - 1e-9
        assert not r.ev.of("v9_f7_relieved")


def _rotation_xyz_quat(rm, q9, axis, angle):
    """A move_relative's zero offset and target hand quaternion for a rotation of `angle` rad about the world axis at
    the grip site (quaternion_wxyz is the hand frame; site = hand @ HAND_TO_SITE), as replay r3's rotation_cmd."""
    from reham_robolab.geometry import mat_to_quat_wxyz, rotvec_to_mat

    R0 = rm.site_pose(np.asarray(q9, dtype=float)[None])[0][0]
    Rg = rotvec_to_mat(angle * np.asarray(axis, dtype=float) / np.linalg.norm(axis)) @ R0
    return [0.0, 0.0, 0.0], mat_to_quat_wxyz(Rg @ HAND_TO_SITE.T).tolist()


def _s2_1145_rotation(rm, cm, sg):
    """Cached: the D26-reported rotation at S2 TakeMugs 1145 (S2 switches, relief off), at its reported angle ->
    (rig, feedback fields, segment)."""
    if "s2_1145_rotation" not in _RUNS:
        with _f7(S2_RIG):
            r = _rig(rm, cm, sg, "s2_takemugs_1145")
            g = se.SegmentGuard(r.sg, r.rm, config.P_SELF_COLLISION_ESCAPE, "move_relative")
            fb = r.motion._f7_feedback(g, r.rb.q(), "worse_than_coast")
            xyz, quat = _rotation_xyz_quat(rm, r.q0, fb["hand_escape_rotation_axis"], fb["hand_escape_valid_rad"])
            _RUNS["s2_1145_rotation"] = (r, fb, _segment(r, {"skill": "move_relative"}, xyz, quat))
    return _RUNS["s2_1145_rotation"]


def _check_brake_scaled_in_zone(f, trigger):
    """A v9_f7_brake_scaled event inside the zone (DECISIONS D32.2): the composed step (full brake) was refused with
    `trigger` (its d12 below the entry clearance minus noise and below the plain coast), the sent step (brake delta
    scaled by alpha < 1, full hand command) is allowed on D27.3's rule; J4 is in the brake. Logged metres are rounded
    to 1e-5 (the tolerance)."""
    tol = 1e-5
    assert f["trigger"] == trigger and f["kind"] == "in_zone_ok" and 0.0 <= f["alpha"] < 1.0
    assert f["hand_scale"] is None and 4 in f["brake_joints"] and not f["joint_blocked"] and not f["obstacle_stop"]
    assert f["d_full"] < f["ref"] - P.noise_m + tol and f["d_full"] < f["d_plain"] - P.eps_m + tol
    assert f["d_alpha"] == f["d_alpha_full"] and (f["d_alpha"] >= f["ref"] - P.noise_m - tol
                                                    or f["d_alpha"] >= f["d_plain"] - P.eps_m - tol)


def test_s2_1145_move_b_brake_scaled(rm, cm, sg):
    """DECISIONS D32 (replaces round 1's refusal at 0 actions): at S2 TakeMugs 1145 (S2 switches, relief off) the
    logged `move b` composed with v8's full J4 brake falls below the entry clearance minus noise and below the plain
    coast; D32 sends it with the brake delta scaled (alpha < 1) and the hand arrives > 20 mm from self contact, d12
    never below the entry clearance minus noise; J4 stays above v8's 10 mrad joint-rule margin."""
    r, s = _run(rm, cm, sg, "s2_1145_move_b", flags=S2_RIG)
    assert (s.ok, s.reason) == (True, "arrived") and s.d_end > 0.020
    assert s.d_min >= s.d_start - P.noise_m and not r.ev.of("v9_f7_stopped")
    bs = r.ev.of("v9_f7_brake_scaled")
    assert bs and bs[0]["seg_step"] == 0
    for f in bs:
        _check_brake_scaled_in_zone(f, "worse_than_coast")
    assert _joint_gaps(rm, r.traj)[3] >= 0.010
    _no_log_errors(r)


def test_s2_1145_d26_rotation_escapes(rm, cm, sg):
    """DECISIONS D28 r3 (iii) at S2 TakeMugs 1145, as amended by D32 (round 1's strict xfail, REVIEW_physics B3): D26
    reports a rotation axis (no translation); that rotation, at its reported angle, arrives with end >= zone_m and min
    >= floor_m (d12 never below the entry clearance minus noise), its first step brake-scaled (v8's J4 brake delta
    scaled, the composed step refused worse_than_coast); J4 stays above v8's 10 mrad joint-rule margin."""
    r, fb, s = _s2_1145_rotation(rm, cm, sg)
    assert fb["hand_escape_translation_dir"] is None and fb["hand_escape_rotation_axis"] is not None
    assert (s.ok, s.reason) == (True, "arrived") and s.d_end >= P.zone_m and s.d_min >= P.floor_m
    assert s.d_min >= s.d_start - P.noise_m and not r.ev.of("v9_f7_stopped")
    bs = r.ev.of("v9_f7_brake_scaled")
    assert bs and bs[0]["seg_step"] == 0
    for f in bs:
        _check_brake_scaled_in_zone(f, "worse_than_coast")
    assert _joint_gaps(rm, r.traj)[3] >= 0.010
    _no_log_errors(r)


def _dls_walk(rm, cm, sg, q9, vec, rotation, n):
    """D26 re-measurement, written independently of self_escape.escape_profile: the fine clearance (P's slack and
    spacing, cap 0.03 m) after k = 0..n damped-least-squares hand steps of 1 mm (or 0.02 rad about the grip site)
    along the world-frame vector vec, re-linearised every step, fingers fixed; stops before a step that leaves the
    joint limits."""
    step = 0.02 if rotation else 0.001
    lim = np.asarray(rm.limits, dtype=float)[:7]
    q = np.array(q9, dtype=float)

    def fine(x):
        return sg.fine_distance(x, slack=P.fine_slack_m, spacing=P.fine_spacing_m, cap=0.03).d

    out = [fine(q)]
    for _ in range(n):
        J = rm.jacobian(q[None])[0]
        v = step * np.asarray(vec, dtype=float)
        tw = np.r_[0.0, 0.0, 0.0, v] if rotation else np.r_[v, 0.0, 0.0, 0.0]
        qn = q.copy()
        qn[:7] += J.T @ np.linalg.solve(J @ J.T + cm.lam ** 2 * np.eye(6), tw)
        if np.any(qn[:7] < lim[:, 0]) or np.any(qn[:7] > lim[:, 1]):
            break
        q = qn
        out.append(fine(q))
    return out


def _check_d26(rm, cm, sg, q, d):
    """DECISIONS D26 criterion (test 11 and replay r6) on the agent-visible fields d of the state q: a reported
    direction (axis) is a unit vector, non-decreasing in fine clearance (0.01 mm) at every 1 mm (0.02 rad) step up to
    its valid length (>= 5 mm / 0.04 rad), with the reported gain within 0.05 mm of the re-measured one, the per-cm
    (per-0.1-rad) gain present only at the full 10 mm (0.1 rad); a null one has no candidate (escape_twist's
    direction on the fine witness gradient, the six base axes) staying non-decreasing for 5 mm (0.04 rad)."""
    c = se.SegmentGuard(sg, rm, P, "move_relative").clearance_at(q)
    wit = c.fine if c.fine.pair is not None else c.d12
    tw = se.escape_twist(rm, q, se.witness_gradient(rm, q, wit), cm.lam)
    for vkey, lkey, gkey, pkey, rot, step, n, need in (
            ("hand_escape_translation_dir", "hand_escape_valid_mm", "hand_escape_gain_mm", "hand_escape_mm_per_cm",
             False, 1.0, 10, 5),
            ("hand_escape_rotation_axis", "hand_escape_valid_rad", "hand_escape_rot_gain_mm",
             "hand_escape_mm_per_0p1_rad", True, 0.02, 5, 2)):
        if d[vkey] is None:
            assert d[lkey] is None and d[gkey] is None and d[pkey] is None
            grad = np.asarray(tw["rotation_axis" if rot else "translation_dir"], dtype=float)
            cands = ([grad] if np.linalg.norm(grad) > 0.5 else []) + [sgn * np.eye(3)[i] for i in range(3)
                                                                       for sgn in (1.0, -1.0)]
            for v in cands:
                f = _dls_walk(rm, cm, sg, q, v, rot, need)
                assert len(f) < need + 1 or any(f[k] < f[k - 1] - 1e-5 for k in range(1, need + 1)), (vkey, v)
            continue
        u = np.asarray(d[vkey], dtype=float)
        assert abs(np.linalg.norm(u) - 1.0) <= 0.01
        k_valid = int(round(d[lkey] / step))
        assert need <= k_valid <= n and abs(k_valid * step - d[lkey]) < 1e-9
        f = _dls_walk(rm, cm, sg, q, u, rot, k_valid)
        assert len(f) == k_valid + 1 and all(f[k] >= f[k - 1] - 1e-5 for k in range(1, k_valid + 1)), (vkey, f)
        assert abs(1e3 * (f[-1] - f[0]) - d[gkey]) <= 0.05, (vkey, 1e3 * (f[-1] - f[0]), d[gkey])
        if k_valid == n:
            assert abs(d[pkey] - d[gkey]) <= 0.006
        else:
            assert d[pkey] is None


@pytest.mark.parametrize("name, pair", [("to1741_descent", "panda_link1-panda_link5"),
                                        ("pm1331_wrist", "panda_link5-left_outer_finger")])
def test_worsening_steps_refused_inside_band(rm, cm, sg, name, pair):
    """F7-11 (as amended by DECISIONS D26 and D27): the logged worsening commands at TO 1741 (descent) and PutMugs 1331
    (wrist turn) are refused at 0 actions with worse_than_coast (predicted d12 below the entry clearance minus noise
    and below the plain coast) and the expected pair; the feedback direction and axis meet D26's criterion,
    re-measured independently (_check_d26). TO 1741's translation is null (every candidate dips within 5 mm; the
    PLAN's old 5 mm check failed there), its rotation axis is measured; PM 1331's translation is valid for the full
    10 mm."""
    r, s = _run(rm, cm, sg, name)
    d = s.detail
    assert (s.ok, s.reason, s.actions, d["self_stop"], d["self_pair"]) == (
        False, "robot_self_collision", 0, "worse_than_coast", pair)
    assert d["self_clearance_m"] == round(sg.distance(r.q0).d, 5)
    _check_d26(rm, cm, sg, r.q0, d)
    assert d["hand_escape_rotation_axis"] is not None
    if name == "to1741_descent":
        assert d["hand_escape_translation_dir"] is None
    else:
        assert d["hand_escape_valid_mm"] == 10.0 and d["hand_escape_mm_per_cm"] > 0
    (stop,) = r.ev.of("v9_f7_stopped")
    assert stop["kind"] == "worse_than_coast" and stop["actions"] == 0 and stop["seg_step"] == 0
    assert stop["d_pred"] < stop["ref"] - P.noise_m and stop["d_pred"] < stop["d_zero"] - P.eps_m


def test_set_gripper_inside_band(rm, cm, sg):
    """F7-12 (the user's F7 item 3 on d12, DECISIONS D27): TM 657 open (pair link1-link5, no finger) and PutMugs 1331
    close (finger pair, the d12 sweep does not drop) reach stable_gap; a synthetic open from f_eff 0.03406 at the 1331
    arm posture (inside the zone, finger pair; the sweep lowers d12 below the entry clearance minus noise) is refused
    at 0 actions with sweep_worse."""
    for name, verdict in (("tm657_open", "no_finger_pair"), ("pm1331_close", "sweep_ok")):
        r, s = _run(rm, cm, sg, name)
        assert (s.ok, s.reason) == (True, "stable_gap") and not r.ev.of("v9_f7_stopped")
        (st,) = r.ev.of("v9_f7_segment_start")
        assert (st["verdict"], st["decision"], st["in_band"], st["v8_would_stop"]) == (verdict, "allowed", True, True)
        if verdict == "sweep_ok":
            assert st["sweep"]["min_d"] >= st["d"] - P.eps_m
    with _f7():
        r = _rig(rm, cm, sg, "s1b_putmugs_1331", gripper="close",
                 finger_theta=float(rm.theta_from_finger(0.03406)))
        s = _segment(r, {"skill": "set_gripper", "gripper": "open"})
    assert (s.ok, s.reason, s.actions) == (False, "robot_self_collision", 0)
    assert (s.detail["self_stop"], s.detail["self_pair"]) == ("sweep_worse", "panda_link5-left_outer_finger")
    (st,) = r.ev.of("v9_f7_segment_start")
    assert st["verdict"] == "sweep_worse" and st["finger_in_pair"] is True and st["decision"] == "info"
    assert st["sweep"]["min_d"] < st["d"] - P.noise_m and st["sweep"]["min_fine"] is not None
    assert [f["kind"] for f in r.ev.of("v9_f7_stopped")] == ["sweep_worse"]


def test_hold_steps_inside_band(rm, cm, sg):
    """F7-13 (DECISIONS D27.4, D28 (v) as amended by D32.5): a hold (wait) inside the zone is judged against the plain
    hold. At S2 TakeMugs 1145 (S2 switches, holding posture, relief off) v8's J4 brake composition lowers the
    predicted d12 below the entry clearance minus noise and below the plain hold (round 1: hold_worse at 0 actions;
    logged S2 without F7: 3.49 -> 1.89 mm); D32 sends each hold with the brake delta scaled: the wait completes, no
    measured state below the entry clearance minus noise. The TM 657 and PutMugs 1331 waits (no brake drift) complete
    unchanged; no hold carries relief."""
    r, s = _run(rm, cm, sg, "s2_1145_wait", flags=S2_RIG)
    assert (s.ok, s.reason, s.actions) == (True, "wait_elapsed", 5) and not r.ev.of("v9_f7_stopped")
    assert s.d_min >= s.d_start - P.noise_m
    bs = r.ev.of("v9_f7_brake_scaled")
    assert [f["seg_step"] for f in bs] == list(range(5)) and all(f["skill"] == "wait" for f in bs)
    for f in bs:
        _check_brake_scaled_in_zone(f, "hold_worse")
    assert _joint_gaps(rm, r.traj)[3] >= 0.010 and not r.ev.of("v9_f7_relieved")
    for name in ("tm657_wait", "pm1331_wait"):
        r, s = _run(rm, cm, sg, name)
        assert (s.ok, s.reason, s.actions) == (True, "wait_elapsed", 5), name
        assert not r.ev.of("v9_f7_relieved") and not r.ev.of("v9_f7_stopped")
        pre = [f for _, _, f in _pre_step(r.ev)]                    # one per step that starts inside the zone
        inside = sum(d < P.zone_m for d in [s.d_start] + s.d[:-1])
        assert len(pre) == inside >= 1 and pre[0]["seg_step"] == 0 and pre[0]["v8_would_stop"] is True
        assert all(f["relief_rad"] == 0.0 and f["skill"] == "wait" for f in pre)
        assert {f["kind"] for f in pre} <= {"coast", "in_zone_ok"}


S2_HOLD = {s["step"]: s for s in json.loads((Path(__file__).parent / "data" / "f7_s2_hold_states.json").read_text())[
    "states"]}


@pytest.mark.parametrize("step", [1144, 1145])
def test_s2_waits_complete_brake_scaled(rm, cm, sg, step):
    """DECISIONS D28 (v) as amended by D32.5: the S2 TakeMugs waits at the logged HDF5 states 1144 and 1145
    (tests/data/f7_s2_hold_states.json; the rig as replay r3's: S2 switches, posture of the 1145 fixture, gripper
    closed, 10 steps) complete without any measured state below the segment-entry d12 minus noise; the holds that v8's
    J4 brake composition would drive below it are sent brake-scaled (trigger hold_worse, alpha < 1); J4 stays above
    v8's 10 mrad joint-rule margin."""
    st = S2_HOLD[step]
    with _f7(S2_RIG):
        r = _rig(rm, cm, sg, st["rig_key"], q7=st["q7"], qd7=st["qd7"], finger_theta=st["finger_theta"],
                 gripper=st["gripper_command"])
        s = _segment(r, {"skill": "wait", "max_steps": 10})
    assert round(1e3 * s.d_start, 3) == st["d12_mm"] and s.d_start < P.zone_m
    assert (s.ok, s.reason, s.actions) == (True, "wait_elapsed", 10) and not r.ev.of("v9_f7_stopped")
    assert s.d_min >= s.d_start - P.noise_m
    bs = r.ev.of("v9_f7_brake_scaled")
    assert bs
    for f in bs:
        _check_brake_scaled_in_zone(f, "hold_worse")
    pre = _pre_step(r.ev)
    assert sorted(f["seg_step"] for _, _, f in pre) == list(range(10))     # one pre-step judgement per hold step
    assert _joint_gaps(rm, r.traj)[3] >= 0.010
    _no_log_errors(r)


def test_f7_brake_alpha_bisection():
    """DECISIONS D32.2: self_escape.brake_alpha evaluates alpha 0 first (None when even the unbraked step is refused),
    then bisects [0, 1] to 1/16 (alpha 1, the composed step F7 refused, is never evaluated): the largest allowed alpha
    on the 1/16 grid, in at most 5 evaluations."""
    calls = []

    def upto(limit):
        def allowed(a):
            calls.append(a)
            return a <= limit
        return allowed

    assert se.BRAKE_ALPHA_ITERS == 4
    for limit, alpha, seq in ((0.3, 0.25, [0.0, 0.5, 0.25, 0.375, 0.3125]), (-1.0, None, [0.0]),
                              (2.0, 15 / 16, [0.0, 0.5, 0.75, 0.875, 0.9375]),
                              (0.0, 0.0, [0.0, 0.5, 0.25, 0.125, 0.0625])):
        calls.clear()
        assert se.brake_alpha(upto(limit)) == alpha and calls == seq, limit
    for t in np.linspace(0.0, 0.999, 41):                               # monotone allowance: floor(16 t) / 16
        assert se.brake_alpha(lambda a: a <= t) == np.floor(16 * t) / 16, t


@pytest.mark.parametrize("case", ["joint", "obstacle"])
def test_f7_brake_scaled_step_ends_as_v8_decides(rm, cm, sg, case):
    """DECISIONS D32.4: v8's joint rule (joint_preview) and check_obstacle run unchanged on the brake-scaled step, and
    one that they refuse ends exactly as v8 decides (F7 never sends it). Stubs (as F7-23): a brake posture moving J4
    (v8's J4 brake is active at TM 638); the composed step is judged worse_than_coast, every brake fraction allowed
    (judge stubbed), so alpha = 15/16; the predictor gives the composed step a free 1e-4 rad J1 motion and the
    brake-scaled step J2 5 mrad above its lower limit (case joint: v8's joint_stop, margins from that prediction) or a
    1e-4 rad J1 motion that the stubbed scene reads as an arm obstacle (case obstacle: obstacle_clearance, recorded
    for the next segment). 0 actions; v9_f7_brake_scaled is the only pre-step event; no F7 stop."""
    lim = rm.limits[:7]
    with _f7(("F7",)):
        r = _rig(rm, cm, sg, "s1b_takemugs_638", qd7=np.zeros(7))      # 29.5 mm from self contact
        q_now = r.q0[:7].copy()
        free, special = q_now.copy(), q_now.copy()
        free[0] += 1e-4
        if case == "joint":
            special[1] = lim[1, 0] + 0.005                                 # J2 5 mrad above its lower limit
        else:
            special[0] -= 1e-4
        braked = []

        def brake_posture(q, limits, base, brake, predict, q_zero, moving=False):
            step = np.array(base, dtype=float)
            step[3] += 0.05
            braked.append(step)
            return step

        def predictor(q_full, posture, q_bias=None):
            composed = bool(braked) and np.array_equal(posture, braked[-1])

            def predict(command):
                if not np.any(np.asarray(command)):
                    return q_now.copy()
                return free.copy() if composed else special.copy()
            predict.posture_gain = np.zeros((7, 7))
            return predict

        far = {"arm": (1.0, np.zeros(3), 0.005), "palm": (1.0, np.zeros(3), 0.003)}

        def clearances(checker, exclude, q, finger):
            hit = case == "obstacle" and bool(np.array_equal(np.asarray(q), special))
            return dict(far, arm=(0.001, np.ones(3), 0.005)) if hit else dict(far)

        guard = r.motion._f7_guard

        def stub_guard(skill):
            g = guard(skill)
            g.preview = lambda q9, q_pred, q_zero, relief_rad=0.0: "worse_than_coast"
            g.judge = lambda q9, q_pred, q_zero, relief_rad=0.0: "in_zone_ok"
            return g

        m = r.motion
        m._contact_predictor, m._contact_clearances, m._contact_obstacle = predictor, clearances, _obstacle
        m._brake_posture, m.frames, m._f7_guard = brake_posture, (_Fresh(r.rb), ), stub_guard
        s = _segment(r, {"skill": "move_relative"}, [0.0, 0.0, 0.03])
    q_before = r.q0[:7]
    prev_gap = np.minimum(q_before - lim[:, 0], lim[:, 1] - q_before)
    (bs,) = r.ev.of("v9_f7_brake_scaled")
    assert (bs["trigger"], bs["alpha"], bs["hand_scale"], bs["seg_step"]) == ("worse_than_coast", 0.9375, None, 0)
    assert bs["brake_joints"] == [int(j) + 1 for j in np.flatnonzero(prev_gap < 0.04)] and 4 in bs["brake_joints"]
    assert s.actions == 0 and not r.ev.of("v9_f7_stopped") and not r.ev.of("v9_f7_scaled")
    assert [e for _, e, _ in _pre_step(r.ev)] == ["v9_f7_brake_scaled"]
    if case == "joint":
        pred_gap = np.minimum(special - lim[:, 0], lim[:, 1] - special)
        expected = {"joint": 2, "q": round(float(q_before[1]), 4), "margin_rad": round(float(prev_gap[1]), 4),
                    "predicted_margin_rad": round(float(pred_gap[1]), 4)}
        assert (s.ok, s.reason, s.detail) == (False, "joint_limit", expected)
        assert (bs["joint_blocked"], bs["obstacle_stop"]) == (True, False)
        assert bs["gap_pred_alpha_rad"][1] == round(float(pred_gap[1]), 6)
        assert bs["gap_pred_full_rad"][1] == round(float(prev_gap[1]), 6)              # the composed step: free
    else:
        assert (s.ok, s.reason, s.detail["body"]) == (False, "obstacle_clearance", "arm")
        assert (bs["joint_blocked"], bs["obstacle_stop"]) == (False, True) and r.motion._obstacle_stop[0] == 0


def _script_loop(rm, cm, sg, flags, contact_script, transit_result):
    """execute() with three candidates (contact 0, contact 1, transit 2) whose _contact / _transit are scripted."""
    with _f7(flags):
        r = _rig(rm, cm, sg, "s1b_takemugs_657")
        calls = []

        def contact(c, R, p, name):
            calls.append(("contact", c["tag"]))
            ok, why, detail = contact_script[c["tag"]]
            return ok, why, dict(detail)

        def transit(goals, name):
            calls.append(("transit", [g[0] for g in goals]))
            return transit_result

        r.motion._contact, r.motion._transit = contact, transit
        _, p0 = r.rb.eef_pose()
        segment = {"object": "obj", "candidates": [
            {"skill": "move_relative", "xyz_m": [0.0, 0.0, 0.01], "quaternion_wxyz": None, "profile": "contact",
             "tag": 0},
            {"skill": "move_relative", "xyz_m": [0.0, 0.01, 0.0], "quaternion_wxyz": None, "profile": "contact",
             "tag": 1},
            {"skill": "move_to_pose", "xyz_m": (p0 + [0.0, 0.0, 0.1]).tolist(), "quaternion_wxyz": None,
             "profile": "transit", "tag": 2}]}
        return r, calls, r.motion.execute(segment)


def test_candidate_loop_continues_after_self_refusal(rm, cm, sg):
    """F7-14: candidate 0 refused for self collision at 0 actions, candidate 1 fails in place: with F7 on, candidate 1
    and then the transit group run and v9_f7_escalated is logged; with F7 off the loop breaks after candidate 0."""
    script = {0: (False, "robot_self_collision", {"self_stop": "worse_than_coast"}),
              1: (False, "obstacle_clearance", {"body": "arm"})}
    arrived = (True, "arrived", {"candidate": 2})
    r, calls, out = _script_loop(rm, cm, sg, F7_RIG, script, arrived)
    assert calls == [("contact", 0), ("contact", 1), ("transit", [2])]
    assert out == {"ok": True, "reason": "arrived", "actions": 0, "candidate": 2}
    assert r.ev.of("v9_f7_escalated") == [{"decision": "escalated", "candidate": 0, "profile": "contact",
                                           "remaining": 2, "self_stop": "worse_than_coast"}]
    assert not r.ev.of("v9_f7_feedback")
    script[0] = (False, "robot_self_collision", {})
    r, calls, out = _script_loop(rm, cm, sg, ("F2", "F5"), script, arrived)
    assert calls == [("contact", 0)]
    assert out == {"ok": False, "reason": "robot_self_collision", "actions": 0, "candidate": 0}
    assert r.ev.f7() == []


def test_first_self_refusal_returned_when_all_refused(rm, cm, sg):
    """DECISIONS D36: when every alternative after the kept 0-action self refusal is refused for self collision too,
    execute() returns the FIRST refusal (the agent's chosen candidate 0, its fields); self_escalated_reason is the last
    alternative's reason and self_escalated_candidates lists every alternative tried after it, in order, with its
    self_stop (null for another reason). v9_f7_feedback carries the returned result."""
    first = {"self_stop": "worse_than_coast", "self_pair": "panda_link1-panda_link5", "self_clearance_m": 0.00349,
             "hand_escape_rotation_axis": [0.0, 0.0, -1.0]}
    script = {0: (False, "robot_self_collision", first), 1: (False, "robot_self_collision", {"self_stop": "floor"})}
    transit = (False, "robot_self_collision", {"self_stop": "preview_enter_zone"})
    r, calls, out = _script_loop(rm, cm, sg, F7_RIG, script, transit)
    assert calls == [("contact", 0), ("contact", 1), ("transit", [2])]
    tried = [{"candidate": 1, "reason": "robot_self_collision", "self_stop": "floor"},
             {"candidate": 2, "reason": "robot_self_collision", "self_stop": "preview_enter_zone"}]
    assert out == dict(first, ok=False, reason="robot_self_collision", actions=0, candidate=0,
                       self_escalated_reason="robot_self_collision", self_escalated_candidates=tried)
    assert [(f["candidate"], f["remaining"], f["self_stop"]) for f in r.ev.of("v9_f7_escalated")] == [
        (0, 2, "worse_than_coast"), (1, 1, "floor")]
    (fb,) = r.ev.of("v9_f7_feedback")
    assert fb == dict(first, decision="info", candidate=0, self_escalated_reason="robot_self_collision",
                      self_escalated_candidates=tried)
    json.dumps(fb)
    script[1] = (False, "obstacle_clearance", {"body": "arm"})               # mixed: a non-self alternative
    r, calls, out = _script_loop(rm, cm, sg, F7_RIG, script, transit)
    assert (out["candidate"], out["self_stop"], out["self_escalated_reason"]) == (0, "worse_than_coast",
                                                                                   "robot_self_collision")
    assert out["self_escalated_candidates"] == [{"candidate": 1, "reason": "obstacle_clearance", "self_stop": None},
                                                tried[1]]
    assert "body" not in out
    _no_log_errors(r)


def _escalated(rm, cm, sg):
    """F7-26 rig, cached: the real TO 1741 descent (refused by F7 at 0 actions), then a transit group that returns
    no_path at 0 actions."""
    if "escalated" not in _RUNS:
        with _f7():
            r = _rig(rm, cm, sg, "full_toolorg_1741")
            r.motion._transit = lambda goals, name: (False, "no_path", {"detail": "nothing certified"})
            _, cand, xyz, _ = SEG["to1741_descent"]
            _, p0 = r.rb.eef_pose()
            segment = {"object": "obj", "candidates": [
                dict(cand, xyz_m=xyz, quaternion_wxyz=None, profile="contact"),
                {"skill": "move_to_pose", "xyz_m": (p0 + [0.0, 0.0, 0.1]).tolist(), "quaternion_wxyz": None,
                 "profile": "transit"}]}
            _RUNS["escalated"] = (r, r.motion.execute(segment))
    return _RUNS["escalated"]


def test_self_refusal_then_no_path_returns_self_result(rm, cm, sg):
    """F7-26 (DECISIONS D36): candidate 0 is refused by F7 at 0 actions, the transit group then returns no_path at 0
    actions: the result is F7's refusal (its fields, candidate 0) with self_escalated_reason no_path and the transit
    group (candidate 1) listed in self_escalated_candidates."""
    from reham_robolab.reham import F7_FEEDBACK_KEYS

    r, out = _escalated(rm, cm, sg)
    assert (out["ok"], out["reason"], out["actions"], out["candidate"]) == (False, "robot_self_collision", 0, 0)
    assert (out["self_stop"], out["self_pair"]) == ("worse_than_coast", "panda_link1-panda_link5")
    assert (out["self_escalated_reason"], out["self_escalated_candidates"]) == (
        "no_path", [{"candidate": 1, "reason": "no_path", "self_stop": None}])
    assert "detail" not in out                                     # the transit's own detail is not merged
    assert r.ev.of("v9_f7_escalated") == [{"decision": "escalated", "candidate": 0, "profile": "contact",
                                           "remaining": 1, "self_stop": "worse_than_coast"}]
    (fb,) = r.ev.of("v9_f7_feedback")
    assert fb == dict({k: out[k] for k in F7_FEEDBACK_KEYS if k in out}, decision="info", candidate=0)
    (seg,) = r.ev.of("v9_f7_segment")
    assert (seg["skill"], seg["actions"], seg["ok"], seg["reason"]) == ("move_to_pose", 0, False,
                                                                         "robot_self_collision")
    _no_log_errors(r)


def test_null_relief_moves_elbow_not_hand(rm, cm, sg):
    """F7-15 (relief passed explicitly): at S2 TakeMugs 1145 and TO 1741 the one-step coast with the relief posture
    (null_relief_posture, 0.1 rad) moves the grip site < 0.5 mm and raises fine by >= 0.05 mm against the same coast
    without relief, posture = q7 itself (no null-space pull: v8's posture_home pulls on its own, at S2 1145 harder
    than the relief, NOTES part B). On a relieved run the relief posture is sent and posture_home is back after every
    step; with F7 off rb.posture is never changed."""
    with _f7(relief_rad=RELIEF):
        for key in ("s2_takemugs_1145", "full_toolorg_1741"):
            r = _rig(rm, cm, sg, key)
            q = r.q0
            fd = sg.fine_distance(q)
            post = se.null_relief_posture(cm.coupling(q)[1], se.witness_gradient(rm, q, fd), q[:7], RELIEF, cm.lam)

            def coast(base):
                return se.full_q(r.motion._contact_predictor(q, base)(np.zeros(6)), q[7])

            q_r, q_n = coast(post), coast(q[:7].copy())
            hand = float(np.linalg.norm(rm.site_pose(q_r[None])[1][0] - rm.site_pose(q_n[None])[1][0]))
            assert hand < 0.0005, key
            assert sg.fine_distance(q_r).d >= sg.fine_distance(q_n).d + 0.00005, key
            assert se.arm_sample_motion(sg, q_r, q_n) > hand                  # the elbow moves more than the hand
    for flags in (F7_RIG, ("F2", "F5")):
        with _f7(flags, relief_rad=RELIEF):
            r = _rig(rm, cm, sg, "full_toolorg_1741")
            home = r.rb.posture.copy()                                       # inside the clip bounds at this state
            sent, after = [], []
            step, pose = r.rb.step, r.rb.eef_pose

            def spy_step(*args, **kw):
                sent.append(np.array(kw["posture"]))
                return step(*args, **kw)

            def spy_pose():
                after.append((r.rb.steps, r.rb.posture.copy()))
                return pose()

            r.rb.step, r.rb.eef_pose = spy_step, spy_pose
            s = _segment(r, {"skill": "move_relative"}, (0.02 * _gradient_dir(r)).tolist())
        assert (s.ok, s.reason) == (True, "arrived") and s.actions > 5
        assert all(np.array_equal(p, home) for _, p in after)
        relieved = [f for f in r.ev.of("v9_f7_relieved") if f["relief_scale"] > 0]
        moved = sum(not np.array_equal(p, home) for p in sent)
        if "F7" in flags:
            assert len(relieved) >= 3 and moved >= len(relieved)
        else:
            assert relieved == [] and moved == 0 and r.ev.f7() == []


def test_feedback_fields_survive_stop_details(rm, cm, sg):
    """F7-21: P1's _stop_details keeps F7's flat result fields (scalars, 3-vectors) and leaves a null one out (as it
    leaves every None out; D26 nulls a direction without a measured escape); DECISIONS D36's self_escalated_candidates
    (a list of {candidate, reason, self_stop}) is not flat: the history's stop record leaves it out as it leaves every
    list of dicts out (the latest result keeps it); CHASSIS_FEEDBACK_FIELDS documents every one; the agent prompt,
    instructions() and _capabilities(), is byte-identical with F7 on (no prompt text change, DECISIONS D2; PLAN 0.6).
    TO 1741 (escalated): null translation, measured rotation; PM 1331 (wrist turn refused): both measured."""
    from reham_robolab.protocol import CHASSIS_FEEDBACK_FIELDS, ReHAMProtocol, instructions
    from reham_robolab.reham import F7_FEEDBACK_KEYS, _stop_details

    _, out = _escalated(rm, cm, sg)
    _, s = _run(rm, cm, sg, "pm1331_wrist")
    for res, nulls in ((out, {"hand_escape_translation_dir", "hand_escape_valid_mm", "hand_escape_gain_mm",
                              "hand_escape_mm_per_cm"}), (s.detail, {"self_escalated_reason",
                                                                     "self_escalated_candidates"})):
        stop = _stop_details(res)
        for key in F7_FEEDBACK_KEYS:
            if key in nulls:
                assert res.get(key) is None and key not in stop, key
            elif key == "self_escalated_candidates":
                assert isinstance(res[key], list) and res[key] and key not in stop, key
            else:
                assert res[key] is not None and key in stop, key
        for key in ("hand_escape_translation_dir", "hand_escape_rotation_axis"):
            if key not in nulls:
                assert len(stop[key]) == 3 and all(isinstance(x, float) for x in stop[key])
    stop = _stop_details(out)
    assert stop["self_stop"] == "worse_than_coast" and stop["self_escalated_reason"] == "no_path"
    assert set(F7_FEEDBACK_KEYS) <= set(CHASSIS_FEEDBACK_FIELDS)
    assert all(CHASSIS_FEEDBACK_FIELDS[k][0] == "self_collision_escape" for k in F7_FEEDBACK_KEYS)
    proto = ReHAMProtocol.__new__(ReHAMProtocol)
    config.configure("full")
    prompt, caps = instructions(), json.dumps(proto._capabilities(), sort_keys=True)
    config.configure("v9", config.MODES["full"][1] + ("F7",))
    assert instructions() == prompt and json.dumps(proto._capabilities(), sort_keys=True) == caps


@pytest.mark.parametrize("brake", [False, True])
def test_f7_scaled_step_rechecks_joints_and_obstacles(rm, cm, sg, brake):
    """F7-23 (R3; DECISIONS D32.3): F7 scales a step (preview and scale stubbed: enter_zone, s = 0.5; a predictor stub
    that is nonlinear in the command). A scaled q_pred that is joint-blocked returns joint_limit with joint_blocked;
    an obstacle detail on the scaled step (fresh baseline: the scaled prediction and its coast) returns
    obstacle_clearance with obstacle_stop and the stop recorded for the next segment. Without a brake composition (v8's
    _brake_posture stubbed to the base posture) that is v9_f7_scaled; with v8's J4 brake active at TM 638 (the real
    _brake_posture: J4 37.9 mrad from its limit) no brake fraction is allowed (alpha 0 is enter_zone too), so D32.3's
    hand-scale runs on the unbraked step: one v9_f7_brake_scaled (alpha 0, hand_scale 0.5) with the same re-checks."""
    lim = rm.limits[:7]
    for case in ("joint", "obstacle"):
        with _f7(("F7",)):
            r = _rig(rm, cm, sg, "s1b_takemugs_638", qd7=np.zeros(7))      # 29.5 mm from self contact
            q_now = r.q0[:7].copy()
            special = q_now.copy()
            if case == "joint":
                special[1] = lim[1, 0] + 0.005                                 # J2 5 mrad above its lower limit
            else:
                special[0] += 1e-4

            def predictor(q_full, posture, q_bias=None):
                def predict(command):
                    n = float(np.linalg.norm(command[:3]))
                    return special.copy() if 0.0 < n < 0.004 else q_now.copy()   # only the scaled 2.5 mm step
                predict.posture_gain = np.zeros((7, 7))                        # (_brake_posture reads it)
                return predict

            far = {"arm": (1.0, np.zeros(3), 0.005), "palm": (1.0, np.zeros(3), 0.003)}
            seen = []

            def clearances(checker, exclude, q, finger):
                hit = bool(np.array_equal(np.asarray(q), special))
                seen.append(hit)
                return dict(far, arm=(0.001, np.ones(3), 0.005)) if hit else dict(far)

            guard = r.motion._f7_guard

            def scaled_guard(skill):
                g = guard(skill)
                g.preview = lambda q9, q_pred, q_zero, relief_rad=0.0: "enter_zone"
                g.scale = lambda q_of_scale: (q_of_scale(0.5), 0.5)[1]
                return g

            m = r.motion
            m._contact_predictor, m._contact_clearances, m._contact_obstacle = predictor, clearances, _obstacle
            m.frames, m._f7_guard = (_Fresh(r.rb),), scaled_guard
            if not brake:
                m._brake_posture = lambda q, limits, base, brake_, predict, q_zero, moving=False: base
            s = _segment(r, {"skill": "move_relative"}, [0.0, 0.0, 0.03])
        if brake:
            (sc,) = r.ev.of("v9_f7_brake_scaled")
            assert (sc["alpha"], sc["hand_scale"], sc["kind"], sc["trigger"], sc["decision"]) == (
                0.0, 0.5, "scaled", "preview_enter_zone", "scaled")
            assert sc["brake_joints"] == [4] and not r.ev.of("v9_f7_scaled")
        else:
            (sc,) = r.ev.of("v9_f7_scaled")
            assert sc["scale"] == 0.5 and sc["decision"] == "scaled" and not r.ev.of("v9_f7_brake_scaled")
        if case == "joint":
            assert (s.ok, s.reason, s.actions, s.detail["joint"]) == (False, "joint_limit", 0, 2)
            assert (sc["joint_blocked"], sc["obstacle_stop"]) == (True, False)
        else:
            assert (s.ok, s.reason, s.actions, s.detail["body"]) == (False, "obstacle_clearance", 0, "arm")
            assert (sc["joint_blocked"], sc["obstacle_stop"]) == (False, True)
            assert seen[-2:] == [True, False] and r.motion._obstacle_stop[0] == 0
        assert not r.ev.of("v9_f7_stopped")


F7_EVENT_FIELDS = {
    "v9_f7_segment_start": {"decision", "skill", "d", "fine", "pair", "in_band", "finger_in_pair", "sweep", "verdict",
                            "v8_would_stop"},
    "v9_f7_allowed": {"decision", "seg_step", "skill", "kind", "d_now", "d_pred", "d_zero", "f_now", "f_pred",
                      "f_zero", "fine_min", "ref", "v8_would_stop"},
    "v9_f7_scaled": {"decision", "seg_step", "skill", "scale", "d_now", "d_pred_full", "d_pred_scaled", "d_zero",
                     "fine_min", "joint_blocked", "obstacle_stop"},
    "v9_f7_brake_scaled": {"decision", "seg_step", "skill", "trigger", "kind", "alpha", "hand_scale", "d_now", "d_full",
                           "d_alpha_full", "d_alpha", "d_plain", "ref", "fine_min", "gap_before_rad",
                           "gap_pred_full_rad", "gap_pred_alpha_rad", "brake_joints", "joint_blocked",
                           "obstacle_stop", "resid_applied", "v8_would_stop"},
    "v9_f7_stopped": {"decision", "seg_step", "skill", "kind", "actions", "d_now", "d_pred", "d_zero", "f_now",
                      "f_pred", "f_zero", "fine_min", "ref", "bound", "pair", "f9_biased"},
    "v9_f7_relieved": {"decision", "seg_step", "kind", "relief_rad", "relief_scale", "cap_scale", "dropped_by",
                       "null_norm", "f_now", "fine_best", "expected_gain", "clear_relieved", "clear_unrelieved",
                       "v8_would_stop"},
    "v9_f7_escalated": {"decision", "candidate", "remaining"},
    "v9_f7_transit": {"decision", "request_id", "status", "planned_min_d", "planned_end_d", "measured_end_d",
                      "measured_min_d"},
    "v9_f7_feedback": {"decision", "candidate", "self_stop", "self_pair", "self_clearance_m",
                       "hand_escape_translation_dir", "hand_escape_rotation_axis", "hand_escape_valid_mm",
                       "hand_escape_gain_mm", "hand_escape_valid_rad", "hand_escape_rot_gain_mm",
                       "hand_escape_mm_per_cm", "hand_escape_mm_per_0p1_rad"},
    "v9_f7_segment": {"decision", "skill", "seg_first_step", "seg_last_step", "actions", "ok", "reason"},
}
F7_TRACE_EVENT_FIELDS = {  # part C (TRACE): test_trace_f7_events_and_ik_archive; the contact rigs never log it
    "v9_f7_trace": {"decision", "id", "mode", "start_d", "start_fine", "calls", "refused", "relieved", "ik_reordered",
                    "prior_changed", "rerouted", "result", "certified_min_d", "certified_end_d", "f7_s"},
}
F7_DECISIONS = {"v9_f7_segment_start": {"allowed", "info"}, "v9_f7_allowed": {"allowed"},
                "v9_f7_scaled": {"scaled"}, "v9_f7_brake_scaled": {"scaled"}, "v9_f7_stopped": {"stopped"},
                "v9_f7_relieved": {"relieved", "info"},
                "v9_f7_escalated": {"escalated"}, "v9_f7_transit": {"info"}, "v9_f7_feedback": {"info"},
                "v9_f7_segment": {"info"}, "v9_f7_trace": {"escalated", "stopped", "info"}}
F7_METRES = ("d", "fine", "d_now", "d_pred", "d_zero", "f_now", "f_pred", "f_zero", "fine_min", "ref", "bound",
             "d_pred_full", "d_pred_scaled", "fine_best", "expected_gain", "arm_motion", "planned_min_d",
             "planned_end_d", "measured_end_d", "measured_min_d", "self_clearance_m", "self_predicted_clearance_m",
             "start_d", "start_fine", "certified_min_d", "certified_end_d", "d_full", "d_alpha_full", "d_alpha",
             "d_plain")


def _check_f7_event(name, f, start=None, step=None):
    need = F7_EVENT_FIELDS[name] if name in F7_EVENT_FIELDS else F7_TRACE_EVENT_FIELDS[name]
    if name == "v9_f7_relieved" and f.get("kind") == "trace_start":
        need = need - {"seg_step"} | {"request_id"}                  # PLAN 5.1: seg_step or request_id (TRACE)
    assert need <= set(f), (name, need - set(f))
    assert f["decision"] in F7_DECISIONS[name], (name, f["decision"])
    assert not {"t", "step", "event"} & set(f) and not any(k.endswith("_kw") for k in f)
    json.dumps(f)                                                     # JSON-native values only (no numpy scalars)
    for k in F7_METRES:
        x = f.get(k)
        assert x is None or (isinstance(x, float) and abs(x) < 0.1 and x == round(x, 5)), (name, k, x)
    for k in ("clear_relieved", "clear_unrelieved"):
        if f.get(k) is not None:
            assert set(f[k]) == {"arm", "palm", "plane"}
            assert all(v is None or v == round(v, 5) for v in f[k].values())
    for k in ("relief_rad", "relief_scale", "cap_scale", "scale", "null_norm", "alpha", "hand_scale"):
        if f.get(k) is not None:
            assert f[k] == round(f[k], 6)
    if name == "v9_f7_brake_scaled":                                   # DECISIONS D32.6
        assert f["trigger"] in {"preview_enter_zone", "worse_than_coast", "floor", "hold_worse"}
        assert 0.0 <= f["alpha"] < 1.0 and f["alpha"] * 16 == int(f["alpha"] * 16)      # the 1/16 grid
        for k in ("gap_before_rad", "gap_pred_full_rad", "gap_pred_alpha_rad"):
            assert len(f[k]) == 7 and all(isinstance(x, float) and x == round(x, 6) for x in f[k]), k
        assert f["brake_joints"] and all(isinstance(j, int) and 1 <= j <= 7 for j in f["brake_joints"])
        assert f["v8_would_stop"] is (f["d_now"] < P.band_m)
    if name == "v9_f7_trace":
        assert isinstance(f["f7_s"], float) and f["f7_s"] == round(f["f7_s"], 4) and "f7_ms" not in f   # SI
    if name == "v9_f7_allowed":
        assert f["v8_would_stop"] is (f["d_now"] < P.band_m)          # in-band allowed steps: v8 would have stopped
        if f["kind"] not in POST_KINDS:
            assert {"s_dir", "n_dir_pairs", "relief_rad", "resid_applied"} <= set(f)
    if name == "v9_f7_segment_start":
        assert f["v8_would_stop"] is f["in_band"] is (f["d"] < P.band_m)
    if start is not None and "seg_step" in f:
        assert step - start == f["seg_step"], (name, step, start, f["seg_step"])   # the harness step at log time


def test_f7_event_schema(rm, cm, sg):
    """F7-24: every F7 event of the rigs carries `decision` and its listed fields (PLAN step 1 events table), SI units
    (m rounded to 1e-5, rad to 1e-6), JSON-native values and no reserved key; seg_step equals the harness step count
    of the segment at log time (pre-step events before the step, measured ones after it); in-band allowed events say
    v8_would_stop. One relieved run also goes through the real ReHAMHarness.log (step = rb.steps per record)."""
    from reham_robolab.reham import ReHAMHarness, _ReHAMTransit

    seen = set()
    for name in ("lead_1296", "to1741_grad", "pm1331_close", "tm657_retreat", "s2_1145_wait", "pm1331_reverse"):
        r, s = _run(rm, cm, sg, name, **({} if name.startswith("lead") else {"relief_rad": RELIEF}))
        for e, step, f in r.ev.f7():
            _check_f7_event(e, f, s.start, step)
            seen.add(e)
        (seg,) = r.ev.of("v9_f7_segment")
        assert (seg["seg_first_step"], seg["seg_last_step"], seg["actions"]) == (s.start + 1, s.actions, s.actions)
    r, out = _escalated(rm, cm, sg)
    for e, step, f in r.ev.f7():
        _check_f7_event(e, f)
        seen.add(e)
    h = SimpleNamespace(rm=rm, rb=SimpleNamespace(steps=4, q=lambda: q9_of("full_toolorg_1741")))
    h.log = _Events(h.rb)
    t = _ReHAMTransit.__new__(_ReHAMTransit)
    t.h = h
    config.configure("v9", ("F7",))
    t._f7_transit_log(SimpleNamespace(request_id="r1"), SimpleNamespace(timed=SimpleNamespace(
        q=np.linspace(q9_of("full_toolorg_2369")[:7], q9_of("full_toolorg_1741")[:7], 5))), 0.04,
        SimpleNamespace(status="done", measured_q=None), None)
    (e, _, f), = h.log
    _check_f7_event(e, f)
    seen.add(e)
    assert seen == set(F7_EVENT_FIELDS)
    # the real harness log: "step" = rb.steps at log time, never overridden by a field
    with _f7(relief_rad=RELIEF):
        r = _rig(rm, cm, sg, "full_toolorg_1741")
        hh = ReHAMHarness.__new__(ReHAMHarness)
        hh.t0, hh.rb, hh._events = time.time(), r.rb, io.StringIO()
        hh.rm, hh.cm, hh.held, hh.held_width, hh.checker = rm, cm, None, None, r.motion.h.checker
        r.motion.h = hh
        s = _segment(r, {"skill": "move_relative"}, (0.02 * _gradient_dir(r)).tolist())
    recs = [json.loads(line) for line in hh._events.getvalue().splitlines()]
    f7 = [rec for rec in recs if rec["event"].startswith("v9_f7")]
    assert len(f7) > 5 and getattr(hh, "switch_log_errors", None) is None
    for rec in f7:
        f = {k: v for k, v in rec.items() if k not in ("t", "step", "event")}
        _check_f7_event(rec["event"], f, s.start, rec["step"])
    assert f7[-1]["event"] == "v9_f7_segment" and f7[-1]["step"] == f7[-1]["seg_last_step"] == s.actions


def _wall(rm, m, c):
    """_contact_clearances stand-in: the arm samples (group 0) against the plane {x: x . m = c} (thresholds as v8's)."""
    def clearances(checker, exclude, q, finger):
        W = rm.points_world(rm.full_q(np.asarray(q, dtype=float)[None, :7], finger), groups=(0,))[0]
        d = c - W @ m
        k = int(d.argmin())
        return {"arm": (float(d[k]), W[k], 0.005), "palm": (1.0, np.zeros(3), 0.003)}
    return clearances


def test_relief_is_judged_as_a_command(rm, cm, sg):
    """F7-27 (R8 scene clause; relief passed explicitly): the TO 1741 escape (2 cm along the feedback direction) with a
    wall plane beside the elbow, placed 5 mm beyond the arm along the relief's own elbow motion (its first relieved
    step, measured in a run without the wall):
    - the scene clause drops the relief that approaches the wall (dropped_by "scene"), no relieved prediction comes
      closer than min(threshold, unrelieved) - 0.5 mm and the run never comes closer than that bound of the
      relief-off run; the dropped relief is not sent (the first step equals the relief-off run's). (Relief off, the
      DECISIONS D27 rule refuses this gradient-direction move after 3 actions: D26 reports no translation there.);
    - with the clause disabled (relief_scene_tol_m = 1 m), check_obstacle against q_zero_home catches the relieved
      step; it is not sent either (NOTES part B deviation: the relief is dropped, dropped_by "obstacle", and the
      unrelieved step goes on as v8 judges it);
    - a wait at the same state carries no relief and logs no v9_f7_relieved."""
    spy = {}
    with _f7(relief_rad=RELIEF):
        r = _rig(rm, cm, sg, "full_toolorg_1741")
        xyz = (0.02 * _gradient_dir(r)).tolist()
        gate = r.motion._f7_relief_gate

        def first_gate(f7, q_full, *args):
            out = gate(f7, q_full, *args)
            if not spy:
                relieved, displacement = args[-1], args[5]
                spy.update(q=q_full.copy(), r=relieved[7], nr=out["home"]["predict"](relieved[6] * displacement))
            return out

        r.motion._f7_relief_gate = first_gate
        _segment(r, {"skill": "move_relative"}, xyz)
    finger = float(np.clip((spy["q"][7] - spy["q"][8]) / 2.0, -0.005, 0.04))
    arm = lambda q7: rm.points_world(rm.full_q(np.asarray(q7)[None, :7], finger), groups=(0,))[0]
    Wr, Wn = arm(spy["r"]), arm(spy["nr"])
    k = int(np.linalg.norm(Wr - Wn, axis=1).argmax())
    m = (Wr[k] - Wn[k]) / np.linalg.norm(Wr[k] - Wn[k])
    clearances = _wall(rm, m, float((arm(spy["q"][:7]) @ m).max()) + 0.005)
    runs = {}
    for label, params, cand, x in (("on", {"relief_rad": RELIEF}, {"skill": "move_relative"}, xyz),
                                   ("hook", {"relief_rad": RELIEF, "relief_scene_tol_m": 1.0},
                                    {"skill": "move_relative"}, xyz),
                                   ("off", {"relief_rad": 0.0}, {"skill": "move_relative"}, xyz),
                                   ("wait", {"relief_rad": RELIEF}, {"skill": "wait", "max_steps": 5}, None)):
        with _f7(**params):
            r = _rig(rm, cm, sg, "full_toolorg_1741")
            r.motion._contact_clearances, r.motion._contact_obstacle = clearances, _obstacle
            r.motion.frames = (_Fresh(r.rb),)
            s = _segment(r, cand, x)
        wall = [clearances(None, (), q[:7], finger)["arm"][0] for q in [r.q0] + r.traj]
        runs[label] = (r, s, wall)
        _no_log_errors(r)
    r, s, wall = runs["on"]
    rel = r.ev.of("v9_f7_relieved")
    assert (rel[0]["seg_step"], rel[0]["decision"], rel[0]["dropped_by"], rel[0]["relief_scale"]) == (
        0, "info", "scene", 0.0)
    applied = [f for f in rel if f["relief_scale"] > 0]
    assert applied, "the relief still runs where it does not approach the wall"
    for f in applied:
        assert f["clear_relieved"]["arm"] >= min(0.005, f["clear_unrelieved"]["arm"]) - 0.0005 - 1e-9
    _, s_off, wall_off = runs["off"]
    assert (s.ok, s.reason) == (True, "arrived")
    assert (s_off.ok, s_off.reason, s_off.detail["self_stop"]) == (False, "robot_self_collision", "worse_than_coast")
    assert min(wall) >= min(0.005, min(wall_off)) - 0.0005
    assert np.array_equal(r.traj[0], runs["off"][0].traj[0])          # step 0: the dropped relief was not sent
    r, s, _ = runs["hook"]
    first = [(f["decision"], f["dropped_by"]) for f in r.ev.of("v9_f7_relieved") if f["seg_step"] == 0]
    assert first == [("relieved", None), ("info", "obstacle")]
    assert s.actions > 0 and np.array_equal(r.traj[0], runs["off"][0].traj[0])
    r, s, _ = runs["wait"]
    assert (s.ok, s.reason) == (True, "wait_elapsed") and not r.ev.of("v9_f7_relieved")


def test_relief_cap_and_ratchet(rm, cm, sg):
    """F7-28 (relief passed explicitly): every applied relief moves the arm samples <= relief_cap_m = 1 mm against the
    unrelieved prediction (the cap scales several steps); on the dithering TO 1741 contact (a 2 cm move tangential to
    the escape direction, fine 0.46-0.6 mm) the relief stops after relief_patience = 8 relieved steps without
    progress and stays off. (S2 1145's escape with relief: the strict xfail above.)"""
    r, s = _run(rm, cm, sg, "to1741_grad", relief_rad=RELIEF)
    applied = [f for f in r.ev.of("v9_f7_relieved") if f["relief_scale"] > 0]
    assert len(applied) >= 5 and all(f["arm_motion"] <= P.relief_cap_m + 1e-5 for f in applied)
    assert any(f["cap_scale"] < 1.0 for f in applied)
    with _f7(relief_rad=RELIEF) as P7:
        r = _rig(rm, cm, sg, "full_toolorg_1741")
        u = _gradient_dir(r)
        a = np.cross(u, [0.0, 0.0, 1.0])
        s = _segment(r, {"skill": "move_relative"}, (-0.02 * a / np.linalg.norm(a)).tolist())
    rel = r.ev.of("v9_f7_relieved")
    applied = [f for f in rel if f["relief_scale"] > 0]
    ratchet = [f for f in rel if f["dropped_by"] == "ratchet"]
    assert len(applied) == P7.relief_patience == 8 and [f["seg_step"] for f in applied] == list(range(8))
    assert len(ratchet) == 1 and ratchet[0]["seg_step"] == 8 and ratchet[0]["decision"] == "info"
    assert max(f["f_now"] for f in applied) <= applied[0]["f_now"] + P.noise_m        # no progress while relieved
    assert s.actions > 8 and min(s.d) >= P.floor_m
    _no_log_errors(r)


INERT_RIGS = ("tm657_retreat", "pm1331_reverse", "pm1331_wrist", "s2_1145_move_b", "to1741_descent", "tm657_fb",
              "to2369_fb", "to1741_grad", "pm1331_close", "tm657_wait")


def test_relief_off_is_inert(rm, cm, sg, monkeypatch):
    """DECISIONS D1 revised: at the default relief_rad 0.0 the relief code is inert (no relief computation, no relief
    gate, no v9_f7_relieved event, v8's composition unchanged). Every relief-capable rig (moving skills starting inside
    the zone; holds) at the default is identical (result, detail, actions, measured trajectory, every event) to the
    same rig on a build whose SegmentGuard.relief, relief gate and ratchet log raise if they are reached."""
    from reham_robolab.reham import ReHAMMotion

    assert P.relief_rad == 0.0

    def snap(r, s):
        ev = [(e, st, json.dumps(f, sort_keys=True, default=str)) for e, st, f in r.ev]
        return (s.ok, s.reason, json.dumps(s.detail, sort_keys=True, default=str), s.actions,
                np.asarray(r.traj).tobytes(), ev)

    base = {}
    for name in INERT_RIGS:
        r, s = _run(rm, cm, sg, name)
        assert not r.ev.of("v9_f7_relieved") and r.ev.of("v9_f7_segment_start"), name
        base[name] = snap(r, s)

    def never(*args, **kwargs):
        raise AssertionError("relief code reached at relief_rad 0.0")

    monkeypatch.setattr(se.SegmentGuard, "relief", never)
    monkeypatch.setattr(ReHAMMotion, "_f7_relief_gate", never)
    monkeypatch.setattr(ReHAMMotion, "_f7_ratchet_log", never)
    for name in INERT_RIGS:
        assert snap(*_fresh(rm, cm, sg, name)) == base[name], name


def test_touch_rule_and_multi_pair(rm, cm, sg, monkeypatch):
    """F7-29 (as amended by DECISIONS D27.3): at TO 1741 (fine 0.46 mm: PLAN R9's touch regime) the first-order
    directional value and the fine metric are logged, not refusals: a joint step tangential to every window pair that
    lowers the fine minimum by more than noise_m (R9's touch_worse) is allowed while its d12 stays >= the entry
    clearance minus noise; a synthetic second pair within 1 mm that a step closes (R9's `toward`, n_dir_pairs 2) is
    allowed on the same d12 rule; the step toward the witness, whose d12 falls below the entry clearance minus noise
    and below the coast, is refused (worse_than_coast); the PutMugs 1331 reverse move (fine 0.13 mm) is allowed."""
    q = q9_of("full_toolorg_1741")
    d0 = sg.distance(q).d
    c = sg.clearance(q, window=P.dir_pair_window_m, slack=P.fine_slack_m, spacing=P.fine_spacing_m, fine_cap=0.03)
    assert c.fine.d < P.dip_m + P.noise_m and len(c.pairs) == 1
    G = np.array([se.witness_gradient(rm, q, sd) for sd in c.pairs])
    tangent = np.linalg.svd(G)[2][len(G):]
    rng = np.random.default_rng(0)
    found = None
    for _ in range(300):
        v = tangent.T @ rng.normal(size=len(tangent))
        for mag in (0.01, 0.02, 0.04):
            qp = q.copy()
            qp[:7] += mag * v / np.linalg.norm(v)
            fine = sg.fine_distance(qp, slack=P.fine_slack_m, spacing=P.fine_spacing_m, cap=0.03).d
            if fine < c.fine.d - P.noise_m and sg.distance(qp).d >= d0 - P.noise_m + 1e-6:
                found = qp
                break
        if found is not None:
            break
    assert found is not None
    g = se.SegmentGuard(sg, rm, P, "move_relative")
    g.start(q)
    assert g.preview(q, found, q) == "in_zone_ok"
    last = g.last
    assert last["s_dir"] >= -P.dir_eps_m and last["f_pred"] < last["f_now"] - P.noise_m
    assert last["d_pred"] >= d0 - P.noise_m and sg.distance(found).d >= P.floor_m
    # the step toward the witness: below entry - noise and below the coast -> worse_than_coast (s_dir < 0, logged)
    escape = G[0] / np.linalg.norm(G[0])
    back = q.copy()
    back[:7] -= 0.004 * escape
    g = se.SegmentGuard(sg, rm, P, "move_relative")
    g.start(q)
    assert g.preview(q, back, q) == "worse_than_coast" and g.last["s_dir"] < -P.dir_eps_m
    assert g.last["d_pred"] < d0 - P.noise_m
    # a second pair within the 1 mm window that the step closes: logged on every pair (R9), not a refusal
    qp = q.copy()
    qp[:7] += 0.002 * escape
    g = se.SegmentGuard(sg, rm, P, "move_relative")
    g.start(q)
    assert g.preview(q, qp, q) == "in_zone_ok" and g.last["n_dir_pairs"] == 1 and g.last["s_dir"] > 0
    extra = SelfDistance(c.fine.d + 0.0005, sg.pairs[0], np.zeros(3), np.full(3, 0.0005))
    real_clearance, real_gradient = sg.clearance, se.witness_gradient

    class TwoPairs:
        def __getattr__(self, attr):
            return getattr(sg, attr)

        def clearance(self, q9, **kw):
            out = real_clearance(q9, **kw)
            if kw.get("window") is not None and np.array_equal(q9, q):
                out = se.SelfClearance(out.d12, out.fine, list(out.pairs) + [extra])
            return out

    monkeypatch.setattr(se, "witness_gradient", lambda rm_, q9, sd, h=1e-4: (
        -escape if sd is extra or sd.pair == extra.pair and np.array_equal(sd.pb, extra.pb)
        else real_gradient(rm_, q9, sd, h)))
    g = se.SegmentGuard(TwoPairs(), rm, P, "move_relative")
    g.start(q)
    assert g.preview(q, qp, q) == "in_zone_ok" and g.last["n_dir_pairs"] == 2 and g.last["s_dir"] < -P.dir_eps_m
    monkeypatch.undo()
    r, s = _run(rm, cm, sg, "pm1331_reverse")
    first = [f for st, e, f in _pre_step(r.ev) if f["seg_step"] == 0]
    assert len(first) == 1 and first[0]["kind"] == "in_zone_ok" and first[0]["f_now"] < P.dip_m + P.noise_m


def test_momentum_band(rm, sg):
    """F7-30 (R9) on real states of the TakeMugs 638 -> 657 lead-up: outside the zone (5.8 mm) with a coast that enters
    the band, a command whose d_pred >= d_zero - eps is allowed as momentum_band; one with d_pred < d_zero - eps is
    enter_zone, and since the coast is already in the band the scale is 0 (< min_scale): the harness stops it."""
    q0, q1 = q9_of("s1b_takemugs_638"), q9_of("s1b_takemugs_657")
    at = lambda a: q0 + a * (q1 - q0)
    q_now = at(0.88)
    a_zero = next(a for a in np.arange(0.90, 1.0, 0.005) if sg.distance(at(a)).d < 0.0039)
    q_zero, q_ok, q_bad = at(a_zero), at(a_zero - 0.002), at(a_zero + 0.01)
    d_now, d_zero, d_ok, d_bad = (sg.distance(x).d for x in (q_now, q_zero, q_ok, q_bad))
    assert d_now >= P.zone_m and d_zero < P.band_m
    assert d_zero - P.eps_m <= d_ok <= d_zero + P.eps_m and d_bad < d_zero - P.eps_m
    ev = []
    g = se.SegmentGuard(sg, rm, P, "move_relative", lambda n, **kw: ev.append((n, kw)))
    assert g.start(q_now) is None and not g.inside()
    assert g.preview(q_now, q_ok, q_zero) == "momentum_band"
    assert ev[-1][0] == "v9_f7_allowed" and ev[-1][1]["kind"] == "momentum_band"
    assert ev[-1][1]["v8_would_stop"] is False and ev[-1][1]["d_zero"] < P.band_m
    n = len(ev)
    assert g.preview(q_now, q_bad, q_zero) == "enter_zone" and len(ev) == n
    assert g.scale(lambda s: q_zero + s * (q_bad - q_zero)) == 0.0 < P.min_scale
    assert g.stop("enter_zone") == "preview_enter_zone" and ev[-1][1]["kind"] == "preview_enter_zone"


def test_sweep_reachable_opening_and_band(rm, cm, sg):
    """F7-31 (R9): the segment-start sweep runs only for set_gripper commands that change the finger command, to the
    reachable opening: a close while holding sweeps to the measured opening; _transit's settle wait (an internal
    _contact caller) does not sweep and is logged by v9_f7_segment; an open from outside the zone whose sweep minimum
    lies between 4 and 5.5 mm is allowed, one whose sweep enters the band is refused (sweep_enter)."""
    fo, fc = se.finger_target(rm, "open"), se.finger_target(rm, "close")
    starts = {}
    for held in (None, "mug"):
        with _f7():
            r = _rig(rm, cm, sg, "s1b_putmugs_1331", gripper="open")
            r.motion.h.held = held
            s = _segment(r, {"skill": "set_gripper", "gripper": "close"})
        assert (s.ok, s.reason) == (True, "stable_gap")
        (starts[held],) = r.ev.of("v9_f7_segment_start")
    assert starts[None]["sweep"]["target_opening_m"] == round(fc, 5)
    assert starts["mug"]["sweep"]["target_opening_m"] == round(float(r.q0[7]), 5) == round(fo, 5)
    # _f7_finger_target: moving skills, wait and unchanged commands do not sweep; a release after a stalled close does
    with _f7():
        r = _rig(rm, cm, sg, "s1b_putmugs_1331", gripper="close", finger_theta=float(rm.theta_from_finger(0.02)))
        m = r.motion
        for cand, before, cmd in (({"skill": "move_relative"}, "open", "open"), ({"skill": "wait"}, "open", "close"),
                                  ({"skill": "set_gripper"}, "close", "close")):
            m.gripper_command = cmd
            assert m._f7_finger_target(cand, before) is None
        m.gripper_command = "open"
        assert m._f7_finger_target({"skill": "set_gripper"}, "close") == fo   # fingers still at 20 mm, commanded open
        m.gripper_command = "close"
        assert m._f7_finger_target({"skill": "set_gripper"}, "open") == fc
    # _transit's settle wait while the fingers close: no sweep, its own v9_f7_segment
    with _f7():
        r = _rig(rm, cm, sg, "s1b_putmugs_1331", gripper="close")
        r.motion._refresh, r.motion._attach, r.motion.grasp_name = (lambda: None), (lambda name: False), "obj"
        R0, p0 = r.rb.eef_pose()
        assert r.rb.finger_opening() > 0.002
        assert r.motion._transit([(0, R0, p0 + [0.0, 0.0, 0.1])], "obj")[:2] == (False, "payload_not_visible")
    (st,) = r.ev.of("v9_f7_segment_start")
    assert (st["skill"], st["verdict"], st["sweep"]) == ("wait", "no_sweep", None)
    (seg,) = r.ev.of("v9_f7_segment")
    assert (seg["skill"], seg["actions"], seg["reason"], seg["seg_first_step"], seg["seg_last_step"]) == (
        "wait", 5, "wait_elapsed", 1, 5)
    # opens from outside the zone (PutMugs lead-up arm posture, closed fingers)
    qa, qb = q9_of("s1b_putmugs_1296"), q9_of("s1b_putmugs_1331")
    for alpha, expect in ((0.92, "allowed"), (1.0, "sweep_enter")):
        q7 = qa[:7] + alpha * (qb[:7] - qa[:7])
        sweep = se.finger_sweep(sg, se.full_q(q7, fc), fo, P.sweep_n).d
        with _f7():
            r = _rig(rm, cm, sg, "s1b_putmugs_1331", q7=q7, qd7=np.zeros(7), gripper="close",
                     finger_theta=rm.theta_max)
            s = _segment(r, {"skill": "set_gripper", "gripper": "open"})
        assert s.d_start >= P.zone_m
        if expect == "allowed":
            assert P.band_m <= sweep < P.zone_m and (s.ok, s.reason) == (True, "stable_gap")
            assert not r.ev.of("v9_f7_stopped")
        else:
            assert sweep < P.band_m and (s.ok, s.reason, s.actions) == (False, "robot_self_collision", 0)
            assert s.detail["self_stop"] == "sweep_enter"


def test_hold_site_only_for_hold_skills(rm, cm, sg):
    """F7-32: a step logs at most one F7 pre-step judgement, exactly one when it starts inside the zone (a moving skill
    is judged at the moving site only, a hold skill at the hold site only); G3a: every in-band sent step has an
    allowed or scaled pre-step event."""
    for name, params in (("to1741_grad", {"relief_rad": RELIEF}), ("pm1331_reverse", {"relief_rad": RELIEF}),
                         ("s2_1145_wait", {"relief_rad": RELIEF}), ("lead_1296", {}), ("tm657_retreat",
                                                                                       {"relief_rad": RELIEF})):
        r, s = _run(rm, cm, sg, name, **params)
        pre = _pre_step(r.ev)
        starts = [s.d_start] + s.d                                      # d12 at the start of each step
        for k in range(s.actions + (0 if s.ok else 1)):
            here = [(e, f) for st, e, f in pre if st == s.start + k]
            assert len(here) <= 1, (name, k, here)
            if starts[k] < P.zone_m and k < s.actions:
                assert len(here) == 1 and here[0][1]["decision"] in ("allowed", "scaled"), (name, k)
                assert here[0][1]["seg_step"] == k


class _SagPlant(contact_plant.WallPlant):
    """WallPlant whose J5-J7 settle `sag` rad below the command (a held object's load on the wrist)."""

    def __init__(self, rm, q0, sag):
        super().__init__(rm, q0)
        self.sag = float(sag)

    def step(self, action):
        a = action.clone()
        a[0, 4:7] = a[0, 4:7] - self.sag
        return super().step(a)


def test_wrist_residual_in_the_contact_loop(rm, cm, sg):
    """F7-33 (integration of R10): on a WallPlant whose J5-J7 equilibrium sags 40 mrad (holding: closed fingers stopped
    above 2 mm), a wait and then the S2 TakeMugs 1119 lead-up (F6 on): the one-step d12 preview error of the corrected
    prediction F7 judges is <= 0.3 mm from each segment's second step on (the plain predictor's exceeds it), and the
    lead-up still stops outside the band, on a judgement that used the residual. A grip change resets the residual;
    with an empty hand it is not used."""
    with _f7(F7_RIG + ("F6",)):
        q9 = q9_of("s2_takemugs_1119")
        r = _rig(rm, cm, sg, "s2_takemugs_1119", plant=_SagPlant(rm, q9[:7], 0.04), gripper="close")
        assert r.rb.finger_opening() > 0.002
        res = se.WristResidual(config.P_SELF_COLLISION_ESCAPE)
        r.motion._f7_resid = res
        calls = []
        update = res.update

        def spy(q_after, q_pred, holding=True):
            calls.append((np.array(q_after), np.array(q_pred), holding, None if res.e is None else res.e.copy()))
            return update(q_after, q_pred, holding=holding)

        res.update = spy
        s_wait = _segment(r, {"skill": "wait", "max_steps": 3})
        s = _segment(r, *SEG["lead_1119"][1:])
        f = float(r.rb.q()[7])
        plain, corrected = [], []
        for q_after, q_pred, holding, e in calls:
            assert holding is True
            d_true = sg.distance(se.full_q(q_after, f)).d
            plain.append(abs(sg.distance(se.full_q(q_pred, f)).d - d_true))
            q_c = q_pred.copy()
            if e is not None:
                q_c[4:7] += e
            corrected.append(abs(sg.distance(se.full_q(q_c, f)).d - d_true))
        assert s_wait.reason == "wait_elapsed" and len(calls) == s_wait.actions + s.actions
        assert max(corrected[1:]) <= 0.0003 < max(plain)
        assert s.reason == "robot_self_collision" and min(s.d) >= P.band_m and s.d_end >= 0.0052
        # the refused step was judged with the residual (judged against the plain coast, DECISIONS D27, the lead-up's
        # earlier steps are `clear` and not logged, so the stop's judgement context is read)
        assert r.motion._f7_segment.last["resid_applied"] is not None
        assert all(fl.get("resid_applied") for fl in r.ev.of("v9_f7_allowed") if fl["seg_step"] > 0)
        # grip change: the next segment starts with no residual; an empty hand never uses one. (The plant keeps
        # sagging, so the uncorrected hold under-predicts: the first measured state ends 0.7 mm below the entry d12
        # and more than noise below the plain hold's prediction, and the D27.3 measured rule stops the wait.)
        r.motion.gripper_command = "open"
        n = len(r.ev)
        s3 = _segment(r, {"skill": "wait", "max_steps": 3})
        assert res.e is None
        assert (s3.reason, s3.detail["self_stop"], s3.actions) == ("robot_self_collision", "measured_worse", 1)
        assert all(fl.get("resid_applied") is None for e_, _, fl in r.ev[n:] if e_ == "v9_f7_allowed")
        assert all(c[2] is False for c in calls[-s3.actions:])


def test_f7_transit_logged_on_exception_paths(rm, monkeypatch):
    """F7-35 (PLAN 1.6, R7): a drop-check StageFailure and an EpisodeStopped inside TraceMotion.execute each log
    v9_f7_transit (status raised:<reason or type>) and propagate unchanged; a done transit and a stopped one are logged
    with their status (the stopped one still raises StageFailure); F7 off logs nothing. A contact run that raises gets
    its v9_f7_segment (raised:...) and the exception propagates unchanged."""
    from reham_robolab.reham import _ReHAMTransit
    from reham_robolab.tracemotion import TraceMotion

    q_end = q9_of("full_toolorg_1741")
    path = np.linspace(q9_of("full_toolorg_2369")[:7], q_end[:7], 6)
    rb = SimpleNamespace(steps=7, q=lambda: q_end.copy())
    h = SimpleNamespace(rm=rm, rb=rb)
    h.log = _Events(rb)
    t = _ReHAMTransit.__new__(_ReHAMTransit)
    t.h = h
    req, resp = SimpleNamespace(request_id="r3"), SimpleNamespace(timed=SimpleNamespace(q=path))
    guard = DroidSelfCollisionCheck(rm)
    d_path = [guard.distance(x, cap=0.02).d for x in rm.full_q(path, 0.04)]
    expect = {"decision": "info", "request_id": "r3", "planned_min_d": round(min(d_path), 5),
              "planned_end_d": round(d_path[-1], 5), "measured_end_d": round(guard.distance(q_end, cap=0.02).d, 5)}

    def raising(exc):
        def execute(self, *args):
            raise exc
        return execute

    for exc, status in ((StageFailure("grip_lost", measured_gap_mm=3.1), "raised:grip_lost"),
                        (EpisodeStopped("environment_terminated"), "raised:EpisodeStopped")):
        for flags in (("F7",), ()):
            config.configure("v9", flags) if flags else config.reset()
            monkeypatch.setattr(TraceMotion, "execute", raising(exc))
            n = len(h.log)
            with pytest.raises(type(exc)) as info:
                t.execute(req, resp, None, -1.0, 0.04)
            assert info.value is exc
            logged = [f for e, _, f in h.log[n:] if e == "v9_f7_transit"]
            assert logged == ([dict(expect, status=status, measured_min_d=None)] if flags else [])
    config.configure("v9", ("F7",))
    for status in ("done", "contact"):
        result = SimpleNamespace(status=status, info={}, measured_q=np.r_[path[-2:], [q_end[:7]]])
        result.measured_q = rm.full_q(result.measured_q, 0.04)
        monkeypatch.setattr(TraceMotion, "execute", lambda self, *args, _r=result: _r)
        if status == "done":
            assert t.execute(req, resp, None, -1.0, 0.04) is result
        else:
            with pytest.raises(StageFailure) as info:
                t.execute(req, resp, None, -1.0, 0.04)
            assert info.value.reason == "contact"
        rec = h.log.of("v9_f7_transit")[-1]
        m_min = min(guard.distance(x, cap=0.02).d for x in result.measured_q)
        assert rec == dict(expect, status=status, measured_min_d=round(m_min, 5))
    assert getattr(h, "switch_log_errors", None) is None
    # R7: a contact run that raises (EpisodeStopped from a robot step) gets its v9_f7_segment, the exception unchanged
    cm = DroidControllerModel(rm)
    with _f7():
        r = _rig(rm, cm, guard, "s1b_takemugs_638")                     # 29.5 mm from self contact
        step = r.rb.step
        stop = EpisodeStopped("environment_terminated")

        def stopping(*args, **kw):
            if r.rb.steps == 2:
                raise stop
            return step(*args, **kw)

        r.rb.step = stopping
        with pytest.raises(EpisodeStopped) as info:
            _segment(r, {"skill": "move_relative"}, [0.0, 0.0, 0.02])
        assert info.value is stop
    (seg,) = r.ev.of("v9_f7_segment")
    assert seg == {"decision": "info", "skill": "move_relative", "seg_first_step": 1, "seg_last_step": 2,
                   "actions": 2, "ok": False, "reason": "raised:EpisodeStopped"}


# ------------------------------------------------------------------------------------- part C: TRACE (PLAN 1.4)
# Fixture tests/data/f7_trace_rollouts.json (impl/step1/partc/build_trace_fixture.py): archived TRACE rollouts of
# ToolOrg ep0 (requests 0038, 0039 from TO 1741, 0045 from TO 2369) and four constructed ones, with the v8 base's
# ArmResult digests; rig tests/f7_trace_rig.py.
import f7_trace_rig as rig  # noqa: E402

TR = rig.load()


def _trace(rm, sg, name, scene="far"):
    return rig.run(rm, sg, TR["cases"][name], scene)


def _n(name):
    return len(TR["cases"][name]["Q"])


def test_trace_arm_check_identical_when_off(rm, sg):
    """F7-16: TRACE's arm check with F7 off gives the v8 base's ArmResult bytes (ok, why, at_t, clearance, slack, q,
    detail) on every fixture rollout, among them 0038's and the one ending at 0038's archived end posture, in a free
    scene and with a plane that refuses (arm_clearance); no F7 attribute on either check. With F7 on, every result the
    self term does not decide (ok, or a v8 term first) is byte-equal to the base's."""
    from reham_robolab.body import make_ik_check

    config.reset()
    base = TR["base_digests"]
    assert set(base) == set(TR["cases"]) and len(base) == 7
    for name in TR["cases"]:
        for scene in rig.SCENES:
            arm, res = _trace(rm, sg, name, scene)
            assert rig.digest(res) == base[name][scene], (name, scene)
            assert not hasattr(arm, "f7_stats")
    assert base["to0038"]["far"]["ok"] and base["to0038_end"]["far"]["ok"]
    assert {base[n]["plane"]["reason"] for n in base} == {"arm_clearance"}
    h = SimpleNamespace(rm=rm, rb=SimpleNamespace(q=lambda: np.zeros(9)))
    ik = make_ik_check(h, 0.04)
    assert not hasattr(ik, "f7_reorders") and not hasattr(ik, "f7_stats")
    decided = set()
    with _f7(("F7",)):
        for name in TR["cases"]:
            for scene in rig.SCENES:
                arm, res = _trace(rm, sg, name, scene)
                assert arm.f7_stats["calls"] == 1
                if res.reason == "self_collision":                 # v8's q, min_clearance and slack stay as they are
                    decided.add((name, scene))
                    dig = rig.digest(res)
                    assert all(dig[k] == base[name][scene][k] for k in ("q", "min_clearance", "clearance")), name
                    continue
                assert rig.digest(res) == base[name][scene], (name, scene)
    assert decided == {("to0038", "far"), ("to0038_end", "far"), ("to0038_end_band", "far"), ("to2369_deeper", "far")}


def test_trace_self_term_refuses_end_in_zone(rm, sg):
    """F7-17: with F7 on, the rollout ending at 0038's archived end posture (d12 2.19 mm) is refused: ok False, why
    self_collision, detail.need 0.0055 (trace_end_m), at the final sample. The archived 0038 rollout itself is refused
    mid-path first (sample 124, d12 3.18 mm, need trace_need_m). An end at d12 5.0 mm, between the two needs, is refused
    by the end need alone: with trace_end_m = trace_need_m it passes, byte-equal to F7 off. The self term leaves v8's
    min_clearance and slack as they are."""
    base = TR["base_digests"]
    with _f7(("F7",)) as P7:
        arm, res = _trace(rm, sg, "to0038_end")
        assert not res.ok and res.reason == "self_collision" and res.at_t == 1.0
        assert res.detail["need"] == P7.trace_end_m == 0.0055 and res.detail["relief"] is False
        assert res.detail["d"] == 0.0022 and res.detail["pair"] == sg.pair_name(sg.distance(
            rm.full_q(np.array(TR["cases"]["to0038_end"]["Q"][-1])[None], TR["cases"]["to0038_end"]["finger"])[0]).pair)
        dig = rig.digest(res)
        assert (dig["min_clearance"], dig["clearance"], dig["q"]) == tuple(
            base["to0038_end"]["far"][k] for k in ("min_clearance", "clearance", "q"))
        st = arm.f7_stats
        assert (st["calls"], st["refused"], st["relieved"], st["start_fine"]) == (1, 1, 0, None)
        assert st["start_d"] == 0.006 and st["last"]["ok"] is False and st["last"]["relief_samples"] == 0
        _, res = _trace(rm, sg, "to0038")
        assert not res.ok and res.reason == "self_collision" and res.at_t == 124 / 127
        assert res.detail == {"pair": "panda_link1-panda_link5", "d": 0.0032, "need": 0.0045, "relief": False}
        _, res = _trace(rm, sg, "to0038_end_band")
        assert not res.ok and res.reason == "self_collision" and res.at_t == 1.0
        assert P7.trace_need_m <= res.detail["d"] < P7.trace_end_m and res.detail["need"] == 0.0055
    with _f7(("F7",), trace_end_m=0.0045):
        arm, res = _trace(rm, sg, "to0038_end_band")
        assert res.ok and rig.digest(res) == base["to0038_end_band"]["far"] and arm.f7_stats["refused"] == 0


def test_trace_start_relief_allows_escape(rm, sg):
    """F7-18: start relief (ratchet on the fine metric, trace_dip_m) for rollouts that start inside the need.
    - TO1741 -> 0039's archived rollout (d12 2.65 mm, fine 0.46 mm at the start): ok, byte-equal to F7 off; 20 relief
      samples, all refined; the fine metric dips 0.32 mm on the way, inside trace_dip_m.
    - trace_dip_m = 0 refuses it at its first dip (sample 1), detail.relief True.
    - Going 1 mm deeper (fine) first is refused. TO1741's fine is 0.46 mm, so that rollout starts at TO 2369 (fine
      2.23 mm, 0045 its archived exit): 1.0 mm deeper, back, then 0045 is refused on the way down (relief True, need
      trace_need_m); 0.3 mm deeper (inside trace_dip_m) passes, as does 0045 itself."""
    base = TR["base_digests"]
    with _f7(("F7",)) as P7:
        arm, res = _trace(rm, sg, "to0039")
        assert res.ok and rig.digest(res) == base["to0039"]["far"]
        st = arm.f7_stats
        assert (st["calls"], st["refused"], st["relieved"]) == (1, 0, 1)
        assert round(st["start_d"], 5) == 0.00265 and round(st["start_fine"], 5) == 0.00046
        last = st["last"]
        assert last["ok"] and last["relief_samples"] == last["fine_samples"] == 20
        assert 0.0003 < st["start_fine"] - last["fine_min"] < P7.trace_dip_m             # the 0.32 mm dip
        assert last["fine_best"] >= st["start_fine"] and last["min_d"] < P7.trace_need_m < last["end_d"]
        for name in ("to0045", "to2369_shallow"):
            arm, res = _trace(rm, sg, name)
            assert res.ok and rig.digest(res) == base[name]["far"], name
            last = arm.f7_stats["last"]
            assert arm.f7_stats["relieved"] == 1 and last["fine_samples"] == last["relief_samples"] > 0   # D33
        arm, res = _trace(rm, sg, "to2369_deeper")
        assert not res.ok and res.reason == "self_collision" and res.detail["relief"] is True
        assert res.detail["need"] == P7.trace_need_m and 1 <= round(res.at_t * (_n("to2369_deeper") - 1)) <= 6
        assert arm.f7_stats["refused"] == 1
        f0, last = arm.f7_stats["start_fine"], arm.f7_stats["last"]
        fine = _fine_seq(rm, sg, TR["cases"]["to2369_deeper"], last["relief_samples"])     # every relief sample
        assert round(1e3 * (f0 - min(fine)), 3) == 1.0                                      # it goes 1.0 mm deeper
        i = round(res.at_t * (_n("to2369_deeper") - 1))               # D34: the fine checks stop at the first
        assert last["fine_samples"] == i + 1 and last["fine_min"] == min(fine[:i + 1])     # refusal (the ratchet's)
    with _f7(("F7",), trace_dip_m=0.0):
        arm, res = _trace(rm, sg, "to0039")
        assert not res.ok and res.reason == "self_collision" and res.detail["relief"] is True
        assert res.at_t == 1 / 127 and arm.f7_stats["refused"] == 1


# DECISIONS D33 (round 2): tests/data/f7_trace_d33.json (impl/step1/round2_trace/make_d33_rollouts.py) = the two arm
# calls of T1-22 TakeMugs 0017's F7-on straight replan under the round-1 term (planner rollouts, never executed).
D33 = json.loads((Path(__file__).parent / "data" / "f7_trace_d33.json").read_text())


def _fine_seq(rm, sg, case, n):
    """Fine metric (the term's calibrated settings) on samples 0..n-1 of a D33 case."""
    Q9 = rm.full_q(np.array(case["Q"], float), case["finger"])
    return [sg.fine_distance(Q9[k], slack=P.fine_slack_m, spacing=P.fine_spacing_m, cap=se.FINE_CAP).d
            for k in range(n)]


def test_trace_relief_floor_refuses_dip_below_floor(rm, sg):
    """D33, the floor: arm2 is 0017's re-route that round 1 certified. It starts at d12 2.789 mm (fine 0.440 mm) and
    dips to d12 0.731 mm inside the start relief (4 relief samples below 1 mm) while its fine ratchet stays within
    trace_dip_m on every sample. D33 refuses it at its first relief sample with d12 < min(floor_m, d0 - noise_m) =
    1 mm (relief True, d below the floor). Without the floor (floor_m 0) the full-window ratchet passes it, so the floor
    clause alone decides; with floor_m above d0 - noise_m the start-relative bound d0 - noise_m applies."""
    case = D33["cases"]["t122_0017_arm2"]
    assert case["round1"]["ok"] is True
    Q = np.array(case["Q"], float)
    n = len(Q)
    ds = sg.distance_many(rm.full_q(Q, case["finger"]), cap=P.trace_cap_m)[0]
    with _f7(("F7",)) as P7:
        arm, res = rig.run(rm, sg, case)
        st = arm.f7_stats
        d0, relief_n = st["start_d"], st["last"]["relief_samples"]
        assert round(1e3 * d0, 3) == 2.789 and min(P7.floor_m, d0 - P7.noise_m) == P7.floor_m == 0.001
        assert relief_n == 86 and round(1e3 * ds[:relief_n].min(), 3) == 0.731
        below = np.flatnonzero(ds[:relief_n] < P7.floor_m)
        assert len(below) == 4
        assert not res.ok and res.reason == "self_collision" and res.at_t == below[0] / (n - 1)
        assert res.detail["relief"] is True and res.detail["d"] < P7.floor_m and st["refused"] == 1
    with _f7(("F7",), floor_m=0.0):                       # the ratchet on every relief sample passes it
        arm, res = rig.run(rm, sg, case)
        last = arm.f7_stats["last"]
        assert res.ok and last["relief_samples"] == last["fine_samples"] == 86
        assert arm.f7_stats["start_fine"] - last["fine_min"] < P.trace_dip_m
    with _f7(("F7",), floor_m=0.004) as P7:               # d0 - noise_m (2.489 mm) < floor_m: the start bound
        arm, res = rig.run(rm, sg, case)
        first = np.flatnonzero(ds[:relief_n] < d0 - P7.noise_m)[0]
        assert not res.ok and res.at_t == first / (n - 1) and res.detail["relief"] is True
        assert res.detail["d"] == round(float(ds[first]), 4) and P7.floor_m > d0 - P7.noise_m > ds[first]


def test_trace_relief_checks_every_sample(rm, sg):
    """D33, every relief sample: arm1 of the same replan has 64 relief samples. Round 1 fine-checked 32 of them (evenly
    spaced) and refused at sample 37. On every relief sample its first ratchet violation is sample 36, one the old
    subsample skipped: D33 refuses at 36 (relief True, d12 above the floor, so the ratchet decides; trace_dip_m
    unchanged)."""
    case = D33["cases"]["t122_0017_arm1"]
    assert case["round1"]["ok"] is False and case["round1"]["at_t"] == 37 / 127
    rel = np.arange(64)
    old = rel[np.unique(np.round(np.linspace(0.0, 63, 32)).astype(int))]     # round 1's evenly spaced subsample
    assert 36 not in old and 37 in old
    with _f7(("F7",)) as P7:
        arm, res = rig.run(rm, sg, case)
        st = arm.f7_stats
        assert st["last"]["relief_samples"] == 64 and st["refused"] == 1
        assert not res.ok and res.reason == "self_collision" and res.at_t == 36 / 127
        assert res.detail["relief"] is True and res.detail["d"] >= P7.floor_m
        fine = _fine_seq(rm, sg, case, 37)
        best = np.maximum.accumulate([st["start_fine"]] + fine)                 # best[k] = max(f0, fine[:k])
        assert fine[36] < best[36] - P7.trace_dip_m
        assert all(fine[k] >= best[k] - P7.trace_dip_m for k in range(36))       # 36 is the first violation


# DECISIONS D34 (round 2): the term's optimisation (one FK per rollout, early exit at the first refused sample, the
# d12 hint of the fine checks, distance_many's cluster cull) must give D33's answers.
def _d33_term(sg, P7, rm, Q, finger, f0, d0):
    """The D33 self term as written before D34 (per-sample fine_distance on every relief sample, vectorised ratchet)."""
    Q9 = rm.full_q(Q, finger)
    ds, pk = sg.distance_many(Q9, cap=P7.trace_cap_m)
    need = np.full(len(Q), P7.trace_need_m)
    need[-1] = P7.trace_end_m
    relief = np.zeros(len(Q), bool)
    if f0 is not None:
        out = np.flatnonzero(ds >= P7.trace_need_m)
        relief[: out[0] if len(out) else len(Q)] = True
        relief[-1] = False
    bad = (ds < need) & ~relief
    idx, fk = np.zeros(0, int), np.zeros(0)
    if relief.any():
        bad |= relief & (ds < min(P7.floor_m, d0 - P7.noise_m))
        idx = np.flatnonzero(relief & (ds < P7.trace_cap_m))
        fk = np.array([sg.fine_distance(Q9[k], slack=P7.fine_slack_m, spacing=P7.fine_spacing_m,
                                        cap=se.FINE_CAP).d for k in idx])
        bad[idx] |= fk < np.maximum.accumulate(np.r_[f0, fk])[:-1] - P7.trace_dip_m
    return SimpleNamespace(bad=bad, ds=ds, pk=pk, need=need, relief=relief, idx=idx, fk=fk)


def test_trace_self_term_d34_same_answers(rm, sg):
    """D34: on every TRACE fixture rollout (tests/data/f7_trace_rollouts.json, f7_trace_d33.json) and the parameter
    variants of the D33 tests, the optimised term gives D33's d12, pair indices, needs, relief window and first refused
    sample (none, or the same index); a rollout without a refusal has D33's fine checks bit for bit, a refused one a
    prefix of them that ends at its first refusal. With `stop` (v8's first refused sample) no later sample is
    fine-checked."""
    from reham_robolab.body import _f7_self_term

    cases = [TR["cases"][k] for k in TR["cases"]] + [D33["cases"][k] for k in D33["cases"]]
    n_ok = n_refused = 0
    for params in ({}, {"trace_dip_m": 0.0}, {"floor_m": 0.0}, {"floor_m": 0.004}):
        P7 = replace(P, **params)
        for case in cases:
            start_q, finger, Q, _ = rig.arrays(case)
            q0f = se.full_q(start_q, finger)
            d0 = sg.distance(q0f, cap=P7.trace_cap_m).d
            f0 = (sg.fine_distance(q0f, slack=P7.fine_slack_m, spacing=P7.fine_spacing_m, cap=se.FINE_CAP).d
                  if d0 < P7.trace_need_m else None)
            ref, new = _d33_term(sg, P7, rm, Q, finger, f0, d0), _f7_self_term(sg, P7, rm, Q, finger, f0, d0)
            for k in ("ds", "pk", "need", "relief"):
                assert np.array_equal(getattr(ref, k), getattr(new, k)), k
            assert ref.bad.any() == new.bad.any()
            if not ref.bad.any():
                n_ok += 1
                assert np.array_equal(ref.idx, new.idx) and np.array_equal(ref.fk, new.fk)
                continue
            n_refused += 1
            i = int(np.argmax(ref.bad))
            assert int(np.argmax(new.bad)) == i
            m = len(new.idx)
            assert np.array_equal(new.idx, ref.idx[:m]) and np.array_equal(new.fk, ref.fk[:m])
            d12_bad = ((ref.ds < ref.need) & ~ref.relief) | (ref.relief & (ref.ds < min(P7.floor_m, d0 - P7.noise_m)))
            # checked: the relief samples before the first refusal, plus the refusing one when the ratchet refused it
            assert m == int((ref.idx < i).sum()) + int(not d12_bad[i])
    assert n_ok >= 8 and n_refused >= 8
    # stop: TO1741 -> 0039 passes with 20 relief samples; v8 refusing sample 5 leaves samples 0-4 fine-checked
    start_q, finger, Q, _ = rig.arrays(TR["cases"]["to0039"])
    q0f = se.full_q(start_q, finger)
    d0 = sg.distance(q0f, cap=P.trace_cap_m).d
    f0 = sg.fine_distance(q0f, slack=P.fine_slack_m, spacing=P.fine_spacing_m, cap=se.FINE_CAP).d
    full, cut = _f7_self_term(sg, P, rm, Q, finger, f0, d0), _f7_self_term(sg, P, rm, Q, finger, f0, d0, stop=5)
    assert len(full.idx) == 20 and not full.bad.any() and not cut.bad.any()
    assert cut.idx.tolist() == [0, 1, 2, 3, 4] and np.array_equal(cut.fk, full.fk[:5])


def test_d34_fine_and_d12_from_fk_rows(rm, sg):
    """D34 helpers: a row of a batched rm.fk equals the single-row FK; fine_distance_fk on those rows (with the
    distance_many hint, a hint below the true value, or none) equals fine_distance (value, pair, witness, bit for bit);
    distance_many_fk equals distance_many; warm_guard builds every cache without changing a result."""
    rows = []
    for case in [TR["cases"][k] for k in TR["cases"]] + [D33["cases"][k] for k in D33["cases"]]:
        _, finger, Q, _ = rig.arrays(case)
        Q9 = rm.full_q(Q, finger)
        R, Pw = rm.fk(Q9)
        d, pk = sg.distance_many_fk(R, Pw, P.trace_cap_m)
        d2, pk2 = sg.distance_many(Q9, P.trace_cap_m)
        assert np.array_equal(d, d2) and np.array_equal(pk, pk2)
        rows += [(Q9[k], R[k], Pw[k], d[k]) for k in np.flatnonzero(d < P.trace_need_m)[::3]]
    assert len(rows) >= 40
    kw = {"slack": P.fine_slack_m, "spacing": P.fine_spacing_m, "cap": se.FINE_CAP}
    for q, R0, P0, d12 in rows:
        R1, P1 = rm.fk(q[None])
        assert np.array_equal(R1[0], R0) and np.array_equal(P1[0], P0)
        ref = sg.fine_distance(q, **kw)
        for hint in (d12, None, 0.5 * d12):
            got = sg.fine_distance_fk(R0, P0, d12=hint, **kw)
            assert got.d == ref.d and got.pair == ref.pair
            assert np.array_equal(got.pa, ref.pa) and np.array_equal(got.pb, ref.pb)
    lazy, warm = DroidSelfCollisionCheck(rm), se.warm_guard(DroidSelfCollisionCheck(rm), P.fine_spacing_m)
    bodies = {b for pair in warm.pairs for b in pair}
    cache = warm._sd_cache_get()
    assert set(cache["trees"]) == set(cache["cull"]) == bodies
    assert set(cache["fine"]) == {(b, P.fine_spacing_m) for b in bodies}
    for q, _, _, _ in rows[::4]:
        a, b = lazy.fine_distance(q, **kw), warm.fine_distance(q, **kw)
        assert a.d == b.d and a.pair == b.pair and np.array_equal(a.pa, b.pa)
        assert lazy.distance(q).d == warm.distance(q).d


def test_d34_shared_fk_rows_same_values(rm, sg, cm):
    """D34 FK sharing: v8's arm points from the arm check's own FK rows equal rm.points_world(q) and the self term on
    those rows equals the term's own FK (TRACE fixture rollouts, bit for bit); D26's line search with fine_of_fk (one FK
    per state, the Jacobian on the same rows) returns exactly what it returns with fine_of alone, at the five stops."""
    from reham_robolab.body import _f7_self_term

    for case in [TR["cases"][k] for k in TR["cases"]] + [D33["cases"][k] for k in D33["cases"]]:
        start_q, finger, Q, _ = rig.arrays(case)
        Q9 = rm.full_q(Q, finger)
        fk9 = rm.fk(Q9)
        assert np.array_equal(rm.points_world(Q9, groups=[0], fk=fk9), rm.points_world(Q9, groups=[0]))
        q0f = se.full_q(start_q, finger)
        d0 = sg.distance(q0f, cap=P.trace_cap_m).d
        f0 = (sg.fine_distance(q0f, slack=P.fine_slack_m, spacing=P.fine_spacing_m, cap=se.FINE_CAP).d
              if d0 < P.trace_need_m else None)
        a, b = _f7_self_term(sg, P, rm, Q, finger, f0, d0), _f7_self_term(sg, P, rm, Q, finger, f0, d0, fk_rows=fk9)
        for k in ("bad", "ds", "pk", "need", "relief", "idx", "fk"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k
    kw = {"slack": P.fine_slack_m, "spacing": P.fine_spacing_m, "cap": se.FINE_CAP}
    for key in STOPS:
        q = q9_of(key)
        tw = se.escape_twist(rm, q, se.witness_gradient(rm, q, sg.fine_distance(q, **kw)), cm.lam)
        one = se.escape_line_search(rm, lambda x: sg.fine_distance(x, **kw).d, q, tw, cm.lam)
        two = se.escape_line_search(rm, lambda x: sg.fine_distance(x, **kw).d, q, tw, cm.lam,
                                    fine_of_fk=lambda R0, P0: sg.fine_distance_fk(R0, P0, **kw).d)
        assert json.dumps(one, sort_keys=True, default=repr) == json.dumps(two, sort_keys=True, default=repr)
        assert one["evals"] >= 10


def test_d34_guard_warmed_at_construction_with_f7_only():
    """D34: ReHAMMotion.__init__ warms its self_guard's caches (self_escape.warm_guard, fine_spacing_m) inside the
    F7-on block only (AST of the constructor: the call sits under `if config.on("self_collision_escape")`)."""
    src = (ROOT / "src" / "reham_robolab" / "reham.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "ReHAMMotion")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    hits = []
    for node in ast.walk(init):
        if isinstance(node, ast.If) and "self_collision_escape" in ast.unparse(node.test):
            hits += [c for c in ast.walk(node) if isinstance(c, ast.Call) and ast.unparse(c.func).endswith(
                "self_escape.warm_guard")]
    assert len(hits) == 1 and "fine_spacing_m" in ast.unparse(hits[0])
    assert ast.unparse(init).count("warm_guard") == 1


def test_ik_prefers_self_clear_solution(rm, sg, monkeypatch):
    """F7-19: solve_ik stub returning [outside JOINT_SLACK, in zone (TO 1741), in zone (TO 2369), clear (0038's start),
    clear (0044's start)]. F7 off: the first JOINT_SLACK solution (TO 1741). F7 on: the first self-clear one in v8's
    order (0038's start): the corrected index ok[argsort(...)] (sols[order[0]] would be TO 2369), stable (not 0044's),
    one JSON-native record with v8's and F7's choice. No record when the first JOINT_SLACK solution is clear or when
    every solution ends in the zone (v8's choice stands); ik_prefer False keeps v8's answer and attributes."""
    from reham_robolab.body import JOINT_SLACK, make_ik_check

    f = TR["ik"]["finger"]
    zA, zB = q9_of("full_toolorg_1741")[:7], q9_of("full_toolorg_2369")[:7]
    cC, cD = (np.array(TR["ik"]["clear_q7"][k]) for k in ("to0038_start", "to0044_start"))
    bad = cC.copy()
    bad[3] = rm.limits[3, 1] - 0.5 * JOINT_SLACK
    calls = []

    def h_of(sols):
        def solve_ik(R, p, q0, n_random=24, finger=0.04):
            calls.append((n_random, finger))
            return np.array(sols, float)
        return SimpleNamespace(rm=SimpleNamespace(limits=rm.limits, solve_ik=solve_ik),
                               rb=SimpleNamespace(q=lambda: np.r_[cC, f, -f]), motion_v3=SimpleNamespace(self_guard=sg))

    R, p = np.eye(3), np.array([0.45, 0.05, 0.30])
    sols = [bad, zA, zB, cC, cD]
    config.reset()
    ik = make_ik_check(h_of(sols), f)
    ok, q = ik(R, p)
    assert ok and np.array_equal(q, zA) and not hasattr(ik, "f7_reorders") and calls == [(8, f)]
    with _f7(("F7",)) as P7:
        ik = make_ik_check(h_of(sols), f)
        ok, q = ik(R, p, q_seed=zB)
        assert ok and np.array_equal(q, cC)
        (rec,) = ik.f7_reorders
        json.dumps(rec)
        assert (rec["ok_index"], rec["v8_index"], rec["chosen_index"], rec["n_random"]) == ([1, 2, 3, 4], 1, 3, 8)
        assert rec["q_v8"] == zA.tolist() and rec["q_chosen"] == cC.tolist() and rec["q_seed"] == zB.tolist()
        assert rec["q0"] == zB.tolist() and rec["finger"] == f and rec["cap_m"] == P7.trace_end_m
        assert rec["ok_self_d"][2:] == [P7.trace_end_m] * 2 and all(d < P7.zone_m for d in rec["ok_self_d"][:2])
        assert rec["self_d_v8"] == rec["ok_self_d"][0] and rec["self_d_chosen"] == P7.trace_end_m
        assert ik.f7_stats["checked"] == 1 and ik.f7_stats["ms"] > 0
        for case, want in (([bad, cD, zA, cC], cD), ([zB, zA], zB)):
            ik = make_ik_check(h_of(case), f)
            ok, q = ik(R, p)
            assert ok and np.array_equal(q, want) and ik.f7_reorders == []
    with _f7(("F7",), ik_prefer=False):
        ik = make_ik_check(h_of(sols), f)
        ok, q = ik(R, p)
        assert ok and np.array_equal(q, zA) and not hasattr(ik, "f7_reorders")


def _tm_rig(rm, sg, monkeypatch, plans):
    """TraceMotion.plan() on the TRACE rig: a service stub whose k-th plan() makes the calls of plans[k] (an ik call
    through a solve_ik stub when given, then the arm check on the request's rollout) and returns its result. plan(rid,
    case, snap) installs the case's harness on h first (the arm check takes its start from rb.q())."""
    from reham_robolab.tracemotion import TraceMotion

    ev = _Events(SimpleNamespace(steps=0))
    h = SimpleNamespace(log=ev, _tick=lambda *a: None)
    sols, cur = [], {}
    monkeypatch.setattr(rm, "solve_ik", lambda R, p, q0, n_random=24, finger=0.04: np.array(sols, float))

    class Svc:
        def plan(self, req, snap, arm, ik):
            ik_sols, result = plans.pop(0)
            if ik_sols:
                sols[:] = ik_sols
                ik(np.eye(3), np.array([0.45, 0.05, 0.30]))
            start_q, finger, Q, p = rig.arrays(cur["case"])
            arm(*rig.arm_inputs(rm, Q, p, finger))
            return SimpleNamespace(result=result, stats={"stage": "fast_path"}, valid_while=None, standoff=None,
                                   end_index=None, quote=None, look_at=None, findings=None)

    tm = TraceMotion(h)
    tm._svc = Svc()

    def plan(rid, case, snap, mode="straight"):
        cur["case"] = case = TR["cases"][case] if isinstance(case, str) else case
        start_q, finger, Q, _ = rig.arrays(case)
        h.__dict__.update(rig.harness(rm, sg, Q, start_q, finger).__dict__)
        req = SimpleNamespace(request_id=rid, meta={"tag": "t"}, ends=[], mode=mode, scene_version=0, terms=[])
        return req, tm.plan(req, snap, finger)
    return h, ev, plan


def test_trace_f7_events_and_ik_archive(rm, sg, monkeypatch):
    """F7 TRACE events (PLAN step 1 events, 5.1) through the real TraceMotion.plan():
    - a straight request whose IK answer F7 reorders and whose rollout ends at 0038's end posture: refused,
      uncertified -> v9_f7_trace stopped; the reorder record is archived in req.meta["f7_ik"];
    - the full request on the same snapshot, certifying TO1741 -> 0039 through the start relief: v9_f7_trace
      escalated (rerouted by the straight request's changes, prior_changed 2) and v9_f7_relieved kind trace_start
      (request_id, v8_would_stop false);
    - on a new snapshot, a certified rollout that starts clear and stays clear logs no F7 event; TO 2369 -> 0045 logs
      v9_f7_trace info (start in the zone, not rerouted) and a trace_start relief.
    Every F7 event passes the F7 schema (decision, SI rounding, JSON-native, no reserved key); no switch-log error.
    F7 off: no f7 meta and no F7 event."""
    zA = q9_of("full_toolorg_1741")[:7]
    cC = np.array(TR["ik"]["clear_q7"]["to0038_start"])
    c38 = TR["cases"]["to0038"]
    clear = {**c38, "Q": c38["Q"][:64], "p": c38["p"][:64]}
    snap1 = object()
    with _f7(("F7",)) as P7:
        h, ev, plan = _tm_rig(rm, sg, monkeypatch, [([zA, cC], "no_path"), (None, "certified"),
                                                    (None, "certified"), (None, "certified")])
        r1, _ = plan("0001_t", "to0038_end", snap1)
        r2, _ = plan("0002_t", "to0039", snap1, mode="trace")
        assert [c[0] for c in r1.meta["callbacks"]] == ["ik", "arm"] and r2.meta["f7_ik"] == []
        (rec,) = r1.meta["f7_ik"]
        assert rec["chosen_index"] == 1 and rec["q_chosen"] == cC.tolist() and r1.meta["callbacks"][0][2][0]
        assert np.array_equal(r1.meta["callbacks"][0][2][1], cC)
        t1, t2 = ev.of("v9_f7_trace")
        assert (t1["decision"], t1["refused"], t1["ik_reordered"], t1["rerouted"]) == ("stopped", 1, 1, False)
        assert t1["result"] == "no_path" and t1["certified_min_d"] is None and t1["certified_end_d"] is None
        assert t1["id"] == t1["request_id"] == "0001_t" and t1["mode"] == "straight" and t1["prior_changed"] == 0
        assert (t2["decision"], t2["rerouted"], t2["prior_changed"]) == ("escalated", True, 2)
        assert (t2["refused"], t2["relieved"], t2["ik_reordered"], t2["calls"]) == (0, 1, 0, 1)
        assert t2["start_d"] == 0.00265 and t2["start_fine"] == 0.00046 and t2["mode"] == "trace"
        assert t2["certified_min_d"] < P7.trace_need_m and t2["certified_end_d"] == P7.trace_cap_m
        (rel,) = ev.of("v9_f7_relieved")
        assert (rel["kind"], rel["decision"], rel["request_id"], rel["v8_would_stop"]) == \
            ("trace_start", "relieved", "0002_t", False)
        assert rel["relief_samples"] == rel["fine_samples"] == 20 and rel["f_now"] == 0.00046
        assert rel["fine_min"] < rel["f_now"] <= rel["fine_best"] and "seg_step" not in rel
        n = len(ev)
        plan("0003_t", clear, object())
        assert len(ev) == n + 2 and not ev.f7()[3:]
        plan("0004_t", "to0045", object())
        t4 = ev.of("v9_f7_trace")[2]
        assert (t4["decision"], t4["rerouted"], t4["prior_changed"], t4["relieved"]) == ("info", False, 0, 1)
        assert t4["start_d"] < P7.zone_m and ev.of("v9_f7_relieved")[1]["request_id"] == "0004_t"
        for e, _, f in ev.f7():
            _check_f7_event(e, f)
        assert len(ev.f7()) == 5 and not getattr(h, "switch_log_errors", None)
    h, ev, plan = _tm_rig(rm, sg, monkeypatch, [([zA, cC], "no_path"), (None, "certified")])
    r1, _ = plan("0001_t", "to0038_end", snap1)
    r2, _ = plan("0002_t", "to0039", snap1)
    assert "f7_ik" not in r1.meta and "f7_ik" not in r2.meta and not ev.f7()
    assert np.array_equal(r1.meta["callbacks"][0][2][1], zA)
    assert [e for e, _, _ in ev] == ["trace_request", "trace_result"] * 2
