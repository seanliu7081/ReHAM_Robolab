"""v9 F8 zone_guard_align (PLAN rev 2 step 2; F8_DESIGN.md sections 2 and 5; DECISIONS D3-D5, D21). CPU only, analytic
scenes (traceplan.synthetic.box_scene, exact SDF), no simulator, no model calls.

Three parts, one switch:
- F8.1 (PE-11): inside a start/end zone StepGuard's need follows the certified plan near the current path index,
  need = min(Zc, max(P - a, Zc - b)) with P = min of the plan's clearance over samples k1-1..k1+1 (F8_DESIGN 2.2
  exactly: the positive-anchor floor of physics m8 is disabled by default, DECISIONS D46, and acts only with an explicit
  value); run_timed passes k only to index-aware guards;
- F8.2 (PE-14): look_rule skips the held entity, carried by the request meta key look_exclude_held;
- F8.3 (D5, D21): the arm end floor on the destination only, in make_arm_check and in StepGuard's arm Zc, with D21's
  out-of-map rule (an arm point deeper outside the map box than the start's deepest + 5 mm keeps v8's need).

The user's two tests are test 2 (a certified in-zone sample at the floor executed 1-2 mm deeper does not stop) and
test 3 (a step deeper than the plan minus the allowance stops). Test numbers follow PLAN step 2's list.
"""
from __future__ import annotations

import io
import json
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab import body, config
from reham_robolab import tracemotion as TM
from reham_robolab.body import _zone_need, make_arm_check
from reham_robolab.exceptions import EpisodeStopped, StageFailure
from reham_robolab.guard import StepGuard
from reham_robolab.levels import LADDER, tube
from reham_robolab.motion import ExecResult, Executor
from traceplan import synthetic as S
from traceplan.contract import GROUPS
from traceplan.diagnose import look_rule, nearest_entity
from traceplan.service import _Plan

P8 = config.P_ZONE_GUARD_ALIGN
A, B = P8.tracking_allowance_m, P8.max_relax_m
ZONE = 0.05
HAND = S.default_hand(0.08)
FINGER = HAND.groups == GROUPS.index("finger")
GUARD_ARM = LADDER["guard"]["arm"]
FAR = np.array([5.0, 5.0, 5.0])
approx = pytest.approx


def _f8_on(*extra):
    config.configure("v9", ("F8",) + tuple(extra))


# ============================================================================================ rigs
class _PointArm:
    """rm stand-in (test_trace_end_zone_and_arm_slack's, with a movable arm point): q[:3] is the grip-site position
    (orientation R_DOWN), q[3:6] the one arm point (FAR: far from everything)."""
    limits = np.tile([-10.0, 10.0], (9, 1))
    points = SimpleNamespace(group=np.array([0]))

    def full_q(self, Q, finger=None):
        return np.asarray(Q, float)

    def site_pose(self, Q):
        Q = np.asarray(Q, float)
        return np.repeat(S.R_DOWN[None], len(Q), 0), Q[:, :3].copy()

    def points_world(self, Q, groups=None, fk=None):
        return np.atleast_2d(np.asarray(Q, float))[:, None, 3:6].copy()


def qv(p, arm=FAR):
    return np.r_[np.asarray(p, float), np.asarray(arm, float), 0.0]


def timed_of(P, arm=None):
    P = np.asarray(P, float)
    K = len(P)
    arm = np.repeat(FAR[None], K, 0) if arm is None else np.asarray(arm, float)
    return SimpleNamespace(p=P, R=np.repeat(S.R_DOWN[None], K, 0), q=np.c_[P, arm, np.zeros(K)],
                           t=np.arange(K) / 15.0, tube=np.full(K, 0.004))


def make_guard(snap, timed, align=P8, contact=None, start_q=None):
    h = SimpleNamespace(rm=_PointArm(), checker=SimpleNamespace(pr=np.array([0.01])),
                        rb=SimpleNamespace(q=lambda: np.zeros(9)))
    req = SimpleNamespace(bodies=HAND, start_q=(timed.q[0] if start_q is None else start_q).copy())
    kw = {} if align is None else {"align": align}
    return StepGuard(h, snap, req, timed, LADDER, ZONE, contact=contact, **kw)


def v8_check(g, q):
    """StepGuard.check of v8 (5f476d5, guard.py 157-181), verbatim: the reference for the off path."""
    q = np.asarray(q, float)[:7]
    Rs, ps = g.rm.site_pose(g.rm.full_q(q[None]))
    near = [np.linalg.norm(ps[0] - e) < g.zone for e in g.ends]
    jgap = float(np.minimum(q - g.lim[:, 0], g.lim[:, 1] - q).min())
    jneed = g.cfg["joint_margin"]
    if near[0]:
        jneed = min(jneed, max(0.001, g.j0 - 0.001))
    if jgap < jneed:
        return {"group": "joint_limit", "clearance": float(jgap - jneed), "need": 0.0}
    cur = g._clear(Rs[0], ps[0], q)
    for n, (cs, zs) in cur.items():
        gg = g.base.get(n, n)
        for val, need, j in ((cs, g.guard[gg], 0), (zs, g.plane[gg], 1)):
            if near[0]:
                need = min(need, g.at_ends[0][n][j] - 0.001)
            if near[1]:
                if n == "arm":
                    need = (g.guard[n], g.plane[n])[j]
                else:
                    need = min(need, g.at_ends[1][n][j] - 0.001)
            if val < need:
                return {"group": n if j == 0 else "plane_" + n, "clearance": float(val), "need": float(need)}
    return None


def capture_needs(g):
    """Wrap a guard's F8 contract: every evaluated (check, need_v8, Zc, need, anchor, P) goes to the returned list."""
    seen, cur = [], {}
    chk, con = g._f8_check, g._f8_contract

    def wrap_check(n, j, val, need_v8, *a):
        cur["nj"], cur["v8"], cur["val"] = (n, j), need_v8, val
        return chk(n, j, val, need_v8, *a)

    def wrap_con(zc, p_win, anchor):
        out = con(zc, p_win, anchor)
        seen.append(SimpleNamespace(nj=cur["nj"], need_v8=cur["v8"], zc=zc, need=out[0], anchor=anchor, P=p_win,
                                    clamped=out[2], val=cur["val"]))
        return out

    g._f8_check, g._f8_contract = wrap_check, wrap_con
    return seen


# Rig A: the hand over a flat block; vertical offsets of the grip site change the finger clearance 1:1
BLOCK = {"id": "block", "center": [0.45, 0.0, 0.05], "half": [0.25, 0.2, 0.05]}          # top face z = 0.10
X0, DX, Z0 = 0.30, 0.01, 0.12


@pytest.fixture(scope="module")
def block():
    return S.box_scene(boxes=[BLOCK])


def finger_c(snap, p):
    X = np.asarray(p, float) + HAND.centers[FINGER] @ S.R_DOWN.T
    return float((snap.exact(X, (), False) - HAND.radii[FINGER]).min())


def at_clear(snap, x, c):
    """Grip site above the block at x whose finger scene clearance is c."""
    return np.array([x, 0.0, Z0 + c - finger_c(snap, (x, 0.0, Z0))])


def block_path(snap, cs):
    return np.array([at_clear(snap, X0 + i * DX, c) for i, c in enumerate(cs)])


# Rig B: one arm point beside a wall (its -y face at y = 0.28); the hand high above everything
WALL = {"id": "wall", "center": [0.45, 0.30, 0.15], "half": [0.2, 0.02, 0.15]}


def arm_at(c, x=0.45, z=0.2):
    """An arm point whose clearance (pr 10 mm) to WALL is c."""
    return np.array([x, 0.28 - 0.01 - c, z])


def short_site_path(K=6, x0=0.40, y=0.0):
    return np.array([[x0 + 0.008 * i, y, 0.45] for i in range(K)])           # 4 cm: start and end zones overlap


# ======================================================================================= 1-8: StepGuard (F8.1)
def test_f8_off_step_guard_is_v8(block):
    """1: align=None is v8: check(q) and check(q, k) return v8's exact dicts (verbatim reference) on a grid of poses in
    the start zone, the end zone, both and mid-path; the guard is not index-aware and holds no F8 state."""
    long_ = timed_of(block_path(block, [0.002] + [0.006] * 29 + [0.001]))
    short = timed_of(block_path(block, [0.002, 0.001, 0.0, 0.002, 0.003]))
    seen = {"start": 0, "end": 0, "both": 0, "mid": 0}
    stops = 0
    for timed in (long_, short):
        g = make_guard(block, timed, align=None)
        assert g.index_aware is False and g.align is None and not hasattr(g, "f8_events")
        K = len(timed.p)
        for i in range(K):
            for dz in (-0.004, -0.0015, 0.0, 0.003):
                q = qv(timed.p[i] + [0.0, 0.0, dz])
                ref = v8_check(g, q)
                assert g.check(q) == ref and g.check(q, i) == ref and g.check(q, k=max(i - 1, 0)) == ref
                stops += ref is not None
                near = [np.linalg.norm(q[:3] - e) < ZONE for e in g.ends]
                seen["both" if all(near) else "start" if near[0] else "end" if near[1] else "mid"] += 1
    assert min(seen.values()) > 0 and stops > 10


# Start anchors of tests 2 and 3 (replays/f8/fixpass/test1_band.py's cases): c <= 0; 0 < c < 4 mm, where an enabled
# positive-anchor floor would bind (it is disabled by default, DECISIONS D46); c >= 4 mm
C0_CASES = (-0.002, -0.0005, 0.0001, 0.0005, 0.001, 0.002, 0.0029, 0.0031, 0.0039, 0.0041, 0.006)


@pytest.mark.parametrize("c0", C0_CASES)
def test_certified_floor_sample_with_1_and_2_mm_tracking_error_passes(block, c0):
    """2 (the user's test 1): plan sample i = 2 lies in the start zone at TRACE's in-zone floor c_start - 3 mm; the
    measured state is sample i 1.0, 1.5 and 2.0 mm deeper (2 mm minus 1 nm: the tie need = P - a is exact in
    arithmetic) with k = i - 1. v8 stops (need min(guard, c_start - 1 mm)); F8 lets it pass and records the relief.
    Anchors c_start from -2 to +6 mm, including 0 < c_start < 4 mm (DECISIONS D46: no positive-anchor floor by default,
    so the need is P - a and nothing is clamped at any anchor)."""
    cs = [c0, c0, c0 - 0.003, c0, c0] + [0.02] * 26
    timed = timed_of(block_path(block, cs))
    i = 2
    for depth in (0.001, 0.0015, 0.002 - 1e-9):
        q = qv(timed.p[i] - [0.0, 0.0, depth])
        stop = make_guard(block, timed, align=None).check(q)
        assert stop is not None and stop["group"] == "finger"
        assert stop["need"] == approx(min(LADDER["guard"]["finger"], c0 - 0.001))
        g = make_guard(block, timed)
        assert g.check(q, i - 1) is None, depth
        (rel,) = [r for r in g.f8_events if r["check"] == "finger"]
        assert rel["kind"] == "relief" and (rel["k"], rel["k1"], rel["zone"]) == (i - 1, i, "start")
        assert rel["plan_clearance"] == approx(c0 - 0.003, abs=1e-9) and rel["plan_index"] == i
        assert rel["need"] == approx(c0 - 0.003 - A, abs=1e-9) and rel["clearance"] == approx(c0 - 0.003 - depth)
        assert rel["anchor_c"] == approx(c0, abs=1e-9) and rel["anchor_clamped"] is False
        assert g.f8_stats["relieved_steps"] == 1 and g.f8_stats["zone_steps"] == 1


@pytest.mark.parametrize("c0", C0_CASES)
def test_divergence_below_plan_minus_allowance_stops(block, c0):
    """3 (the user's test 2), at test 2's anchors: 2.5 mm deeper than the plan sample stops with need = P - a, and the
    stop carries zone, need_v8, plan_clearance and allowance (the same numbers in a zone_stop record); with the plan
    window 5 mm above the start, a step 1.5 mm below the start stops at v8's need (Zc binds)."""
    cs = [c0, c0, c0 - 0.003, c0, c0] + [0.02] * 26
    timed = timed_of(block_path(block, cs))
    g = make_guard(block, timed)
    stop = g.check(qv(timed.p[2] - [0.0, 0.0, 0.0025]), 1)
    assert stop["group"] == "finger" and stop["zone"] == "start" and stop["allowance"] == A
    assert stop["need"] == approx(c0 - 0.003 - A, abs=1e-9) and stop["clearance"] == approx(c0 - 0.0055, abs=1e-9)
    assert stop["plan_clearance"] == approx(c0 - 0.003, abs=1e-9)
    assert stop["need_v8"] == approx(min(LADDER["guard"]["finger"], c0 - 0.001))
    rec = g.f8_events[-1]
    assert rec["kind"] == "zone_stop" and {k: rec[k] for k in stop if k != "group"} == \
        {k: v for k, v in stop.items() if k != "group"} and rec["check"] == "finger"
    cs2 = [c0] + [c0 + 0.005] * 4 + [0.02] * 26
    timed2 = timed_of(block_path(block, cs2))
    stop = make_guard(block, timed2).check(qv(at_clear(block, timed2.p[2][0], c0 - 0.0015)), 1)
    assert stop["need"] == approx(stop["need_v8"]) and stop["need"] == approx(min(0.005, c0 - 0.001))
    assert stop["plan_clearance"] == approx(c0 + 0.005, abs=1e-9)


def test_bound_stops_below_zone_contract_minus_b(block):
    """4: a plan 10 mm under Zc (monkeypatched _plan_clear): a step at Zc - 3.5 mm passes, one at Zc - 4.5 mm stops
    with need = Zc - b, and its record says bound=True."""
    c0 = -0.002
    timed = timed_of(block_path(block, [c0] * 5 + [0.02] * 26))
    g = make_guard(block, timed)
    zc = c0 - 0.001
    real = g._plan_clear

    def low(i):
        out = dict(real(i))
        out["finger"] = (zc - 0.010, out["finger"][1])
        return out

    g._plan_clear = low
    x = timed.p[2][0]
    assert g.check(qv(at_clear(block, x, zc - 0.0035)), 1) is None
    assert g.f8_events[-1]["bound"] is True and g.f8_events[-1]["need"] == approx(zc - B)
    stop = g.check(qv(at_clear(block, x, zc - 0.0045)), 1)
    assert stop["need"] == approx(zc - B) and stop["plan_clearance"] == approx(zc - 0.010)
    rec = g.f8_events[-1]
    assert rec["kind"] == "zone_stop" and rec["bound"] is True and rec["zone_need"] == approx(zc)
    assert g.f8_stats["bound_binds"] >= 2


def test_f8_need_never_exceeds_v8_need(block):
    """5: 500 random measured poses near the block on a long path (start and end zones) and a short one (both): every
    evaluated check (hand groups, arm, scene and plane) has need_f8 <= need_v8 and need_f8 >= Zc - b with Zc <= need_v8;
    every F8 stop is a v8 stop; mid-path the result is v8's exactly."""
    rng = np.random.default_rng(5)
    paths = [[0.003] + list(rng.uniform(-0.006, 0.012, 29)) + [0.001], list(rng.uniform(-0.006, 0.012, 5))]
    n_checks = n_mid = n_stop = n_rel = 0
    for cs in paths:
        timed = timed_of(block_path(block, cs))
        g8, ref = make_guard(block, timed), make_guard(block, timed, align=None)
        seen = capture_needs(g8)
        K = len(timed.p)
        for _ in range(250):
            k = int(rng.integers(0, K))
            p = timed.p[min(k + 1, K - 1)] + [rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01),
                                              rng.uniform(-0.008, 0.004)]
            q = qv(p)
            r8, r0 = g8.check(q, k), ref.check(q)
            if r8 is not None:
                assert r0 is not None
                n_stop += 1
            if not any(np.linalg.norm(p - e) < ZONE for e in ref.ends):
                assert r8 == r0
                n_mid += 1
        for s in seen:
            assert s.need <= s.need_v8 + 1e-12 and s.need >= s.zc - B - 1e-12 and s.zc <= s.need_v8 + 1e-12, s
        n_checks += len(seen)
        n_rel += sum(r["kind"] == "relief" for r in g8.f8_events)
        assert {s.nj[1] for s in seen} == {0, 1} and {"arm", "finger", "palm"} <= {s.nj[0] for s in seen}
    assert n_checks > 1000 and n_mid > 20 and n_stop > 20 and n_rel >= 5


def test_window_is_k1_plus_minus_one(block):
    """6: the plan dips only at sample 3. At k = 1 (k1 = 2, window 1..3) a state 1 mm below the dip is released and
    the record says plan_ahead; at k = 0 (window 0..2) the same state stops; at k = K-1 and K-2, k1 is clipped at K-1
    (window K-2..K-1), as in run_timed."""
    c0 = -0.002
    cs = [c0, c0, c0, c0 - 0.003, c0] + [0.02] * 21 + [c0] * 5
    timed = timed_of(block_path(block, cs))
    K = len(cs)
    q = qv(at_clear(block, timed.p[2][0], c0 - 0.004))
    g = make_guard(block, timed)
    assert g.check(q, 1) is None
    (rec,) = [r for r in g.f8_events if r["check"] == "finger"]
    assert rec["plan_index"] == 3 and rec["plan_ahead"] is True and rec["need"] == approx(c0 - 0.003 - A, abs=1e-9)
    stop = make_guard(block, timed).check(q, 0)
    assert stop is not None and stop["need"] == approx(c0 - A, abs=1e-9) and stop["plan_clearance"] == approx(c0)
    q_end = qv(at_clear(block, timed.p[-1][0], c0 - 0.0015))
    for k in (K - 1, K - 2):
        g = make_guard(block, timed)
        assert make_guard(block, timed, align=None).check(q_end) is not None
        assert g.check(q_end, k) is None
        (rec,) = [r for r in g.f8_events if r["check"] == "finger"]
        assert rec["k1"] == K - 1 and rec["zone"] == "end" and rec["plan_index"] in (K - 2, K - 1)
        assert rec["plan_ahead"] is False


def test_arm_overlap_start_relief_until_the_destination():
    """7: a 4 cm path (zones overlap) with the arm starting 6 mm under its guard. v8 stops at k1 = 1 (arm need =
    guard). F8 passes while the plan stays low and k1 < K - 1 (Zc = min(guard, at0 - 1 mm, at1 - 1 mm)); at k1 = K - 1
    (plan at the guard on K-2..K-1; + 1 nm, so the SDF's rounding cannot put the plan under it) an arm at guard - 3 mm
    stops with need = guard - a."""
    snap = S.box_scene(boxes=[WALL])
    P = short_site_path()
    arm = np.array([arm_at(c) for c in [GUARD_ARM - 0.006] * 4 + [GUARD_ARM + 1e-9] * 2])
    timed = timed_of(P, arm)
    stop = make_guard(snap, timed, align=None).check(timed.q[1])
    assert stop == {"group": "arm", "clearance": approx(GUARD_ARM - 0.006), "need": approx(GUARD_ARM)}
    g = make_guard(snap, timed)
    for k in range(5):
        assert g.check(timed.q[k + 1], k) is None, k
    rel = [r for r in g.f8_events if r["check"] == "arm"]
    assert [r["k"] for r in rel] == [0, 1, 2] and all(r["kind"] == "relief" and r["zone"] == "both" for r in rel)
    assert rel[0]["zone_need"] == approx(GUARD_ARM - 0.007) and rel[0]["need"] == approx(GUARD_ARM - 0.006 - A)
    stop = g.check(qv(P[-1], arm_at(GUARD_ARM - 0.003)), 5)
    assert stop["group"] == "arm" and stop["need"] == approx(GUARD_ARM - A) and stop["zone"] == "both"
    assert stop["need_v8"] == approx(GUARD_ARM) and g.f8_events[-1]["zone_need"] == approx(GUARD_ARM)


# contact rig (test_trace_end_zone_and_arm_slack): a target between the open fingers, a neighbour beside the right one
PE = np.array([0.5, 0.0, 0.10])
TARGET = {"id": "target", "center": [0.5, 0.0, 0.06], "half": [0.042, 0.03, 0.05]}
NEIGHBOUR = {"id": "neighbour", "center": [0.556, -0.03325, 0.104], "half": [0.012, 0.01675, 0.014]}


def test_contact_companion_and_plane_follow_the_same_rule():
    """8: contact="target": the finger_except_target check gets the F8 need (a step v8 stops on it is relieved by the
    contract computed from its own plan values); a plane_finger check gets the F8 need; finger_except's infinite plane
    value is skipped (no record)."""
    snap = S.box_scene(boxes=[TARGET, NEIGHBOUR])
    timed = timed_of(np.array([PE + [0.0, 0.0, 0.01 * (7 - i)] for i in range(8)]))
    K = len(timed.p)
    ref = make_guard(snap, timed, align=None, contact="target")
    end_c = ref.at_ends[1]["finger_except_target"][0]
    found = None
    for dy in np.linspace(0.0, 0.004, 81):                             # toward the neighbour (-y)
        q = qv(PE - [0.0, dy, 0.0])
        g = make_guard(snap, timed, contact="target")
        seen = capture_needs(g)
        out = g.check(q, K - 1)
        fe = [s for s in seen if s.nj == ("finger_except_target", 0)]
        stop0 = ref.check(q)
        if out is None and fe and fe[0].val < fe[0].need_v8 and stop0 is not None \
                and stop0["group"] == "finger_except_target":
            found = (g, fe[0], stop0)
            break
    assert found is not None
    g, fe, stop0 = found
    assert stop0["need"] == approx(min(LADDER["guard"]["finger"], end_c - 0.001))
    assert fe.zc == approx(stop0["need"]) and fe.need <= fe.val < fe.need_v8
    assert fe.need == approx(min(fe.zc, max(fe.P - A, fe.zc - B))) and not fe.clamped      # D46: no floor by default
    assert any(r["check"] == "finger_except_target" and r["kind"] == "relief" for r in g.f8_events)
    assert not any(r["check"] == "plane_finger_except_target" for r in g.f8_events)
    assert all(s.nj != ("finger_except_target", 1) for s in seen)
    # plane_finger near the table, in the start zone (no boxes: the scene check is open air)
    empty = S.box_scene(boxes=[])
    zf = float(-(-HAND.centers[FINGER][:, 2] - HAND.radii[FINGER]).min())        # site height of plane clearance 0
    c0 = 0.006
    zs = [zf + c for c in [c0, c0, c0 - 0.003, c0, c0] + [0.03] * 26]
    timed = timed_of(np.array([[0.30 + 0.01 * i, 0.0, z] for i, z in enumerate(zs)]))
    q = qv(timed.p[2] - [0.0, 0.0, 0.001])
    stop = make_guard(empty, timed, align=None).check(q)
    assert stop["group"] == "plane_finger" and stop["need"] == approx(LADDER["guard_plane"]["finger"])
    g = make_guard(empty, timed)
    assert g.check(q, 1) is None
    (rec,) = [r for r in g.f8_events if r["check"] == "plane_finger"]
    assert rec["kind"] == "relief" and rec["need"] == approx(c0 - 0.003 - A, abs=1e-9)


# ============================================================================================ 9: run_timed
class _Bot:
    """Joint-PD robot whose joints follow the posture target (plus a scripted offset); q[:3] is the grip site."""
    sensorless = True

    def __init__(self, q0, offset=None):
        self.qv, self.steps, self.offset = np.r_[np.asarray(q0, float), 0.0, 0.0], 0, offset

    def step_joints(self, q_cmd, posture=None):
        self.qv[:7] = np.asarray(posture, float)[:7]
        if self.offset is not None:
            self.qv[:7] += self.offset(self.steps)
        self.steps += 1

    def q(self):
        return self.qv.copy()

    def eef_pose(self):
        return S.R_DOWN.copy(), self.qv[:3].copy()

    def joint_vel(self):
        return np.zeros(9)


class _RecGuard:
    def __init__(self, log, aware):
        self.log = log
        if aware:
            self.index_aware = True

    def check(self, *args):
        self.log.append(("guard", len(args), args[1] if len(args) > 1 else None))
        return None


@pytest.mark.parametrize("aware", [False, True])
def test_run_timed_passes_k_only_to_index_aware_guards(aware):
    """9: run_timed calls check(q) on a guard without index_aware (v8 StepGuard, fakes, lambdas) and check(q, k) for
    k = 0..K-1 on an index-aware one; per step the tube check comes first, then the guard, then the detector, and a
    tube exit still ends the run before the guard of that step."""
    timed = timed_of(np.array([[0.4 + 0.01 * i, 0.0, 0.3] for i in range(6)]))
    cm = SimpleNamespace(joint_feedforward=lambda q, qd, qdd: q)
    for exit_at in (None, 3):
        log = []
        offset = None if exit_at is None else \
            (lambda n, e=exit_at: np.r_[0.05, np.zeros(6)] if n == e else np.zeros(7))
        ex = Executor(_Bot(timed.q[0], offset), _PointArm())

        def det(robot, F, F0, step):
            log.append(("detector", step))
            return False

        res = ex.run_timed(timed, cm=cm, guard=_RecGuard(log, aware), detector=det, settle=False)
        K = len(timed.p)
        n = K if exit_at is None else exit_at
        want = []
        for k in range(n):
            want += [("guard", 2, k) if aware else ("guard", 1, None), ("detector", k + 1)]
        if exit_at is not None:
            want.append(("detector", exit_at + 1))
            assert res.status == "tube_exit" and res.info["step"] == exit_at + 1
        assert log == want


# ======================================================================================= 10: execute() logging
F8_EVENT_FIELDS = {
    "v9_f8_relief": {"decision", "v8_would_stop", "request_id", "first_step", "at_step", "k", "k1", "check", "zone",
                     "clearance", "need_v8", "need", "zone_need", "plan_clearance", "plan_index", "bound",
                     "anchor_c", "anchor_clamped", "plan_ahead"},
    "v9_f8_zone_stop": {"decision", "request_id", "first_step", "at_step", "k", "k1", "check", "zone", "clearance",
                        "need_v8", "need", "zone_need", "plan_clearance", "plan_index", "bound", "anchor_c",
                        "anchor_clamped", "plan_ahead", "allowance"},
    "v9_f8_zone_summary": {"decision", "request_id", "first_step", "status", "zone_steps", "relieved_steps",
                           "bound_binds", "min_margin_f8_m", "min_margin_v8_m", "max_deficit_m"},
    "v9_f8_look_rule": {"decision", "id", "mode", "held", "v8_entity", "v8_term", "entity", "result"},
    "v9_f8_arm_end_floor": {"decision", "v8_would_stop", "id", "mode", "calls", "result", "v8_at_t",
                            "out_of_map_kept"},
}
F8_DECISIONS = {"v9_f8_relief": "relieved", "v9_f8_zone_stop": "stopped", "v9_f8_zone_summary": "info",
                "v9_f8_look_rule": "relabelled", "v9_f8_arm_end_floor": "relieved"}
F8_M_FIELDS = {"clearance", "need_v8", "need", "zone_need", "plan_clearance", "anchor_c", "allowance",
               "min_margin_f8_m", "min_margin_v8_m", "max_deficit_m"}


class Log(list):
    def __call__(self, event, **fields):
        self.append((event, fields))

    def of(self, event):
        return [fields for name, fields in self if name == event]


def _rec(kind, k, **kw):
    r = {"kind": kind, "k": k, "k1": k + 1, "check": "finger", "zone": "start", "clearance": -0.0041234567,
         "need_v8": -0.003, "need": -0.007, "zone_need": -0.003, "plan_clearance": -0.005, "plan_index": k + 1,
         "bound": False, "anchor_c": -0.002, "anchor_clamped": False, "plan_ahead": False}
    r.update(kw)
    return r


class _FakeGuard:
    def __init__(self, align):
        self.align = align
        self.f8_events = [_rec("relief", 0), _rec("zone_stop", 4, clearance=-0.0081, need=-0.007, allowance=A)]
        self.f8_stats = {"zone_steps": 5, "relieved_steps": 1, "bound_binds": 0, "min_margin_f8_m": -0.0011,
                         "min_margin_v8_m": -0.0051, "max_deficit_m": 0.0031, "out_of_map_kept": 0}


def _exec_rig(monkeypatch, run, h_log=None):
    """TraceMotion.execute around a fake executor (test_reham_logging's _trace_rig) with a fake F8 guard."""
    monkeypatch.setattr(TM, "StepGuard", lambda *args, **kwargs: _FakeGuard(kwargs.get("align")))
    rb = SimpleNamespace(steps=40)
    h = SimpleNamespace(rb=rb, ex=SimpleNamespace(robot=rb, run_timed=lambda *args, **kwargs: run(rb)), cm=None,
                        held=None, _drop_check=None, detector=SimpleNamespace(guard=lambda kind: None, last={}),
                        log=Log() if h_log is None else h_log, _rec=lambda *args: None, _tick=lambda *args: None,
                        carve_robot=lambda *args: None, last_move=None)
    tm = TM.TraceMotion.__new__(TM.TraceMotion)
    tm.h, tm.counts, tm.defect = h, {"executions": 0}, (lambda *args: None)
    req = SimpleNamespace(request_id="0003_v3_transit", meta={"tag": "v3_transit"})
    resp = SimpleNamespace(timed=SimpleNamespace(q=np.zeros((3, 7))), stats={"stage": "fast_path"})
    return tm, req, resp, h


def _returning(rb):
    rb.steps += 5
    return ExecResult("guard_stop", 5, {"first_step": 41, "last_step": 45, "group": "finger"})


def _raising(n, exc):
    def run(rb):
        rb.steps += n
        raise exc
    return run


def _check_exec_records(h, status):
    rel, stop, summ = h.log.of("v9_f8_relief"), h.log.of("v9_f8_zone_stop"), h.log.of("v9_f8_zone_summary")
    assert len(rel) == len(stop) == len(summ) == 1
    assert (rel[0]["at_step"], rel[0]["first_step"], rel[0]["k"]) == (41, 41, 0)
    assert (stop[0]["at_step"], stop[0]["k"], stop[0]["k1"]) == (45, 4, 5)
    assert rel[0]["decision"] == "relieved" and rel[0]["v8_would_stop"] is True and stop[0]["decision"] == "stopped"
    assert rel[0]["clearance"] == -0.00412 and stop[0]["allowance"] == A
    assert summ[0]["status"] == status and summ[0]["zone_steps"] == 5 and summ[0]["decision"] == "info"
    names = [e for e, _ in h.log]
    assert names.index("exec_timed") < names.index("v9_f8_relief")            # after exec_timed
    for e, f in h.log:
        if e.startswith("v9_f8"):
            assert set(f) == F8_EVENT_FIELDS[e] and f["request_id"] == "0003_v3_transit"
    assert getattr(h, "switch_log_errors", None) is None


def test_execute_logs_f8_records(monkeypatch):
    """10: v9_f8_relief / v9_f8_zone_stop / v9_f8_zone_summary after exec_timed, at_step = first_step + k; also when
    run_timed raises StageFailure (status = its reason) or EpisodeStopped (episode_end), which still propagate as the
    same objects; nothing under config.reset() (no align: StepGuard is v8's); a raising _log_f8 is swallowed by
    switch_safe (recorded) and the exception in flight still propagates."""
    _f8_on()
    tm, req, resp, h = _exec_rig(monkeypatch, _returning)
    assert tm.execute(req, resp, None, 1.0, 0.0).status == "guard_stop"
    _check_exec_records(h, "guard_stop")
    for exc, status in ((StageFailure("grip_lost", measured_gap_mm=1.6), "grip_lost"),
                        (EpisodeStopped("environment_terminated"), "episode_end")):
        tm, req, resp, h = _exec_rig(monkeypatch, _raising(7, exc))
        with pytest.raises(type(exc)) as got:
            tm.execute(req, resp, None, 1.0, 0.0)
        assert got.value is exc
        _check_exec_records(h, status)
    config.reset()
    tm, req, resp, h = _exec_rig(monkeypatch, _returning)
    tm.execute(req, resp, None, 1.0, 0.0)
    assert [e for e, _ in h.log] == ["exec_timed"]
    _f8_on()

    def boom(self, *args):
        raise RuntimeError("forced")

    monkeypatch.setattr(TM.TraceMotion, "_log_f8", boom)
    stop = EpisodeStopped("environment_terminated")
    tm, req, resp, h = _exec_rig(monkeypatch, _raising(3, stop))
    with pytest.raises(EpisodeStopped) as got:
        tm.execute(req, resp, None, 1.0, 0.0)
    assert got.value is stop and h.switch_log_errors == [{"name": "boom", "error": "RuntimeError: forced"}]


# ================================================================================ 11-13: PE-14 (F8.2)
def _ent(eid, pts, sd):
    return SimpleNamespace(id=eid, points=np.atleast_2d(np.asarray(pts, float)), cov=np.eye(3) * sd ** 2)


AT = np.array([0.5, 0.0, 0.2])


def _rows(term="clear_payload"):
    return [{"role": "safety", "prim": "clearance", "max_violation": 1.4, "r_max": 0.004, "sigma": 0.002,
             "at_x": AT.copy(), "term": term}]


def _snap(*ents):
    return SimpleNamespace(entities={e.id: e for e in ents})


def test_look_rule_skips_the_held_entity():
    """11: a held entity next to the binding point (sd 8 mm): v8 names it; exclude=(held,) answers None (no_path); an
    uncertain neighbour 3 cm away is named instead; a neighbour at sd 3 mm (look_sd 5 mm) gives None."""
    held = _ent("mug", AT + [0.01, 0.0, 0.0], 0.008)
    assert look_rule(_rows(), _snap(held), LADDER)["entity"] == "mug"
    assert nearest_entity(_snap(held), AT) == ("mug", approx(0.01))
    assert look_rule(_rows(), _snap(held), LADDER, ("mug",)) is None
    assert nearest_entity(_snap(held), AT, ("mug",)) == (None, np.inf)
    nb = _ent("bowl", AT + [0.0, 0.03, 0.0], 0.008)
    assert look_rule(_rows(), _snap(held, nb), LADDER)["entity"] == "mug"
    out = look_rule(_rows(), _snap(held, nb), LADDER, ("mug",))
    assert out["entity"] == "bowl" and out["term"] == "clear_payload"
    assert look_rule(_rows(), _snap(held, _ent("bowl", AT + [0.0, 0.03, 0.0], 0.003)), LADDER, ("mug",)) is None


def _plan(meta, holding="mug", ents=None):
    pl = _Plan.__new__(_Plan)
    pl.stats = {"budget_exhausted": False}
    pl.req = SimpleNamespace(request_id="0007_v3_transit", holding=holding, meta=meta, margins=LADDER)
    pl.snap = _snap(*(ents or [_ent("mug", AT + [0.01, 0.0, 0.0], 0.008)]))
    return pl


def test_service_relabels_only_with_the_meta_key():
    """12: _Plan.diagnose without look_exclude_held answers not_certifiable naming the held entity, with no
    look_rule_f8 stat; with the key it answers no_path and records {held, v8_entity, v8_term, entity, result}; the key
    without a held entity, or an answer that does not change, records nothing."""
    best = (SimpleNamespace(index=0), None, None, None, _rows())
    resp = _plan({}).diagnose(best, False)
    assert resp.result == "not_certifiable" and resp.look_at["entity"] == "mug" and "look_rule_f8" not in resp.stats
    resp = _plan({"look_exclude_held": True}).diagnose(best, False)
    assert resp.result == "no_path" and resp.look_at is None
    assert resp.stats["look_rule_f8"] == {"held": "mug", "v8_entity": "mug", "v8_term": "clear_payload",
                                          "entity": None, "result": "no_path"}
    resp = _plan({"look_exclude_held": True}, holding=None).diagnose(best, False)
    assert resp.result == "not_certifiable" and "look_rule_f8" not in resp.stats
    far = [_ent("mug", AT + [0.3, 0.0, 0.0], 0.008), _ent("bowl", AT + [0.0, 0.02, 0.0], 0.008)]
    resp = _plan({"look_exclude_held": True}, ents=far).diagnose(best, False)
    assert resp.result == "not_certifiable" and resp.look_at["entity"] == "bowl" and "look_rule_f8" not in resp.stats


def _request_stub(monkeypatch, holding):
    """test_trace_margins._stub: TraceMotion.request on a stub harness."""
    from reham_robolab import body as BD

    monkeypatch.setattr(TM, "safety_terms", lambda *a, **k: [])
    monkeypatch.setattr(TM, "compile_terms", lambda *a, **k: [])
    monkeypatch.setattr(TM, "hand_spheres", lambda rm, finger: BD.Spheres(np.zeros((1, 3)), np.full(1, 0.01),
                                                                            np.full(1, GROUPS.index("palm"))))
    monkeypatch.setattr(TM, "payload_spheres", lambda att, cfg=None: BD.Spheres(
        np.zeros((1, 3)), np.full(1, 0.01), np.full(1, GROUPS.index("payload"))))
    monkeypatch.setattr(TM, "entity_of", lambda h, held: "mug")
    h = SimpleNamespace(held="mug" if holding else None, cur_stage=None, checker=SimpleNamespace(attached=object()),
                        rm=None, rb=SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3)), q=lambda: np.zeros(9)))
    return TM.TraceMotion(h, device="cpu")


@pytest.mark.parametrize("holding", [False, True])
@pytest.mark.parametrize("setting", ["off", "full", "f7", "f8", "full_f8"])
def test_request_meta_key_only_when_on(monkeypatch, holding, setting):
    """13: TraceMotion.request's meta has look_exclude_held = True exactly when F8 is on (holding or not: the service
    uses it only with a held entity)."""
    {"off": config.reset, "full": lambda: config.configure("full"), "f7": lambda: config.configure("v9", ("F7",)),
     "f8": _f8_on, "full_f8": lambda: config.configure("v9", config.MODES["full"][1] + ("F8",))}[setting]()
    req = _request_stub(monkeypatch, holding).request(SimpleNamespace(version=3), [], "transit", 0.04, None, None,
                                                      False, "trace")
    assert ("look_exclude_held" in req.meta) is setting.endswith("f8")
    if setting.endswith("f8"):
        assert req.meta["look_exclude_held"] is True


# ======================================================================================= 14-15, 17, 20: F8.3
def _v8_zone_need(margin, c, p, zone, end_floor=None):
    """body._zone_need of v8 (5f476d5, body.py 153-163), verbatim."""
    need = np.full(len(c), margin, dtype=float)
    near0 = np.linalg.norm(p - p[0], axis=1) < zone
    need[near0] = np.minimum(need[near0], c[0] - 0.001)
    near1 = np.linalg.norm(p - p[-1], axis=1) < zone
    need[near1] = np.minimum(need[near1], c[-1] - 0.001)
    if end_floor is not None:
        need[near1] = np.maximum(need[near1], end_floor)
    return need


def test_arm_end_floor_on_the_destination_only():
    """14: with final_only, overlap samples keep min(m, c0 - 1 mm, c_end - 1 mm) and the last sample and end-zone-only
    samples get max(., end_floor); final_only=False is byte-equal to v8's function; new <= old elementwise on random
    inputs."""
    m, ef = 0.02425, GUARD_ARM
    p = np.array([[0.4 + 0.004 * i, 0.0, 0.3] for i in range(11)])               # 4 cm: all samples in both zones
    c = np.linspace(-0.006, 0.012, 11)
    new = _zone_need(m, c, p, ZONE, end_floor=ef, final_only=True)
    assert new[:-1] == approx(np.full(10, min(m, c[0] - 0.001, c[-1] - 0.001)))
    assert new[-1] == approx(ef)
    long_p = np.array([[0.3 + 0.01 * i, 0.0, 0.3] for i in range(21)])           # 20 cm: separate zones
    cl = np.linspace(0.0, 0.004, 21)
    new = _zone_need(m, cl, long_p, ZONE, end_floor=ef, final_only=True)
    end_only = np.linalg.norm(long_p - long_p[-1], axis=1) < ZONE
    assert (new[end_only] >= ef).all() and new[-1] == ef
    rng = np.random.default_rng(14)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        p = np.cumsum(rng.normal(0.0, 0.006, (n, 3)), 0)
        c = rng.uniform(-0.02, 0.03, n)
        ef_r = None if rng.random() < 0.2 else float(rng.uniform(0.0, 0.02))
        old = _zone_need(m, c, p, ZONE, end_floor=ef_r)
        ref = _v8_zone_need(m, c, p, ZONE, end_floor=ef_r)
        assert old.dtype == ref.dtype and old.tobytes() == ref.tobytes()
        new = _zone_need(m, c, p, ZONE, end_floor=ef_r, final_only=True)
        assert (new <= old).all()
        if ef_r is not None:
            assert new[-1] >= ef_r


class _ArmRm:
    """rm stand-in for make_arm_check: arm points from the rolled-out joints, Q[:, 3:6] and (two=True) Q[:, 0:3]."""
    limits = np.tile([-10.0, 10.0], (9, 1))

    def __init__(self, two=False):
        self.two = two
        self.points = SimpleNamespace(group=np.zeros(2 if two else 1, int))

    def full_q(self, Q, finger=None):
        return np.atleast_2d(np.asarray(Q, float))

    def points_world(self, Q, groups=None, fk=None):
        Q = np.atleast_2d(np.asarray(Q, float))
        return np.stack([Q[:, 3:6], Q[:, 0:3]], 1) if self.two else Q[:, None, 3:6].copy()


OBST = {"id": "obst", "center": [0.30, 0.0, 0.30], "half": [0.05, 0.05, 0.05]}       # +x face at x = 0.35
SIDE = {"id": "side", "center": [-0.02, 0.33, 0.30], "half": [0.05, 0.015, 0.05]}     # -y face at y = 0.315
MAP = (np.array([0.0, -0.5, 0.0]), np.array([1.0, 0.5, 1.0]))


def _arm_harness(Q0, two=False, box=MAP, boxes=(OBST, SIDE)):
    """make_arm_check's harness (trace_replay.StubHarness pattern): rollout = the reference joints, the analytic
    clearance to `boxes`, table plane z = 0, the map box `box` (None: no lo/hi)."""
    rm = _ArmRm(two)
    cm = SimpleNamespace(rollout=lambda q0, R, p, q_ref: (np.asarray(q_ref, float).copy(), np.zeros(len(q_ref)),
                                                           np.zeros(len(q_ref))),
                         cfg={"limit_margin": 0.0}, lo=np.full(7, -10.0), hi=np.full(7, 10.0))

    def clearance(W, held=(), unknown=True):
        W = np.asarray(W, float)
        return np.min([S._sdf_box(W, b) for b in boxes], axis=0)

    checker = SimpleNamespace(pr=np.full(2 if two else 1, 0.01), attached=None, point_clearance=clearance)
    scene = SimpleNamespace(plane_distance=lambda W: np.asarray(W, float)[..., 2])
    if box is not None:
        scene.lo, scene.hi = box
    q9 = np.r_[np.asarray(Q0, float), 0.0, 0.0]
    return SimpleNamespace(rm=rm, cm=cm, checker=checker, scene=scene, rb=SimpleNamespace(q=lambda: q9.copy()))


def _escape(c_end=0.012, n=11, b_rows=None):
    """A 4 cm grip path (both zones everywhere) whose arm point A leaves OBST: clearance -6 mm (6 mm inside) to c_end;
    b_rows: the second arm point per sample (Q[:, 0:3])."""
    p = np.array([[0.5 + 0.004 * i, 0.0, 0.3] for i in range(n)])
    cA = np.linspace(-0.006, c_end, n)
    A_pts = np.c_[0.35 + 0.01 + cA, np.zeros(n), np.full(n, 0.30)]
    first = np.zeros((n, 3)) if b_rows is None else np.asarray(b_rows, float)
    Q = np.c_[first, A_pts, np.zeros(n)]
    return p, np.repeat(np.eye(3)[None], n, 0), np.linspace(0.0, 1.0, n), Q


def _arm_answer(h, path):
    p, R, s, Q = path
    arm = make_arm_check(h, LADDER, ZONE, 0.04)
    return arm, arm(R, p, s, Q)


def test_make_arm_check_f8_accepts_a_short_escape_and_annotates_it():
    """15: the elbow starts 6 mm inside a box on a 4 cm path: v8 refuses arm_clearance at t 0 (the end floor, the guard,
    holds every overlap sample); F8 accepts, with detail["f8_end_floor"] = {samples v8 refused, v8_at_t 0} and
    f8_stats; a path whose destination is below the guard is refused by both, F8 at the destination with v8's detail
    format; the v8 run has no f8_stats."""
    path = _escape()
    h = _arm_harness(path[3][0])
    config.reset()
    arm, out = _arm_answer(h, path)
    assert not out.ok and out.reason == "arm_clearance" and out.at_t == 0.0 and not hasattr(arm, "f8_stats")
    _f8_on()
    arm, out8 = _arm_answer(h, path)
    c = np.linspace(-0.006, 0.012, 11)
    assert out8.ok and out8.detail == {"f8_end_floor": {"samples": int((c < GUARD_ARM).sum()), "v8_at_t": 0.0}}
    assert out8.q.tolist() == path[3].tolist() and out8.min_clearance == approx(-0.006)
    assert arm.f8_stats == {"calls": 1, "relieved": 1, "v8_at_t": [0.0], "out_of_map_kept": 0}
    bad = _escape(c_end=0.008)
    config.reset()
    _, o_v8 = _arm_answer(h, bad)
    _f8_on()
    arm, o_f8 = _arm_answer(h, bad)
    assert not o_v8.ok and o_v8.at_t == 0.0 and not o_f8.ok and o_f8.at_t == 1.0
    assert o_f8.reason == o_v8.reason == "arm_clearance" and set(o_f8.detail) == set(o_v8.detail) == \
        {"at", "clearance", "plane"} and o_f8.detail["clearance"] == approx(0.008, abs=1e-4)
    assert arm.f8_stats["relieved"] == 0 and arm.f8_stats["calls"] == 1


def test_f8_arm_end_floor_toggle(block, monkeypatch):
    """17: with arm_end_floor_final_only=False, make_arm_check answers v8's (refusal, detail, no f8_stats) and
    StepGuard's arm need equals v8's (rig of test 7: stops at k1 = 1 with need = guard), while the hand groups keep
    F8.1 (rig of test 2: released) and the request still gets the F8.2 meta key."""
    off = replace(P8, arm_end_floor_final_only=False)
    monkeypatch.setattr(config, "P_ZONE_GUARD_ALIGN", off)
    path = _escape()
    h = _arm_harness(path[3][0])
    config.reset()
    _, o_v8 = _arm_answer(h, path)
    _f8_on()
    arm, o_f8 = _arm_answer(h, path)
    assert (o_f8.ok, o_f8.reason, o_f8.at_t, o_f8.detail) == (o_v8.ok, o_v8.reason, o_v8.at_t, o_v8.detail)
    assert not hasattr(arm, "f8_stats")
    snap = S.box_scene(boxes=[WALL])
    timed = timed_of(short_site_path(), np.array([arm_at(c) for c in [GUARD_ARM - 0.006] * 4 + [GUARD_ARM] * 2]))
    g = make_guard(snap, timed, align=off)
    stop = g.check(timed.q[1], 0)
    ref = make_guard(snap, timed, align=None).check(timed.q[1])
    assert stop["group"] == ref["group"] == "arm" and stop["need"] == approx(ref["need"]) == approx(GUARD_ARM)
    assert stop["need_v8"] == approx(GUARD_ARM)
    c0 = -0.002
    timed = timed_of(block_path(block, [c0, c0, c0 - 0.003, c0, c0] + [0.02] * 26))
    assert make_guard(block, timed, align=off).check(qv(timed.p[2] - [0.0, 0.0, 0.0015]), 1) is None


def test_out_of_map_rule():
    """20 (D21): body.py: a second arm point outside the map box, 1 cm deep at the start and under the guard in the
    overlap zone; at one sample it is 2 cm deeper than at the start, which keeps v8's need there (refused), while 2 mm
    deeper (<= start + 5 mm) gets F8.3's need (accepted); "as_designed" accepts both, "in_map_only" refuses both; with
    no map box known every arm point keeps v8's rule. StepGuard: an arm point 2 cm deeper outside the snapshot's box
    than at the start keeps v8's need (stop at the guard), one no deeper gets F8.3's; "as_designed" relieves both."""
    n = 11

    def b_rows(deep_x):
        rows = np.tile([-0.01, 0.30, 0.30], (n, 1))                    # 1 cm outside x = 0; 5 mm from SIDE
        rows[5, 0] = deep_x
        rows[-1] = [-0.01, 0.29, 0.30]                                 # 15 mm at the destination
        return rows

    _f8_on()
    for deep_x, rule, ok in ((-0.03, "no_deeper", False), (-0.012, "no_deeper", True), (-0.03, "as_designed", True),
                             (-0.012, "in_map_only", False)):
        path = _escape(b_rows=b_rows(deep_x))
        P = replace(P8, out_of_map=rule)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(config, "P_ZONE_GUARD_ALIGN", P)
            arm, out = _arm_answer(_arm_harness(path[3][0], two=True), path)
        assert out.ok is ok, (deep_x, rule)
        if not ok:
            assert out.reason == "arm_clearance" and arm.f8_stats["out_of_map_kept"] >= 1
            if rule == "no_deeper":
                assert out.at_t == approx(0.5)
        else:
            assert out.detail["f8_end_floor"]["v8_at_t"] == 0.0
    path = _escape(b_rows=b_rows(-0.012))
    arm, out = _arm_answer(_arm_harness(path[3][0], two=True, box=None), path)
    assert not out.ok and out.at_t == 0.0                                # no box: v8's rule for every arm point
    config.reset()
    _, o_v8 = _arm_answer(_arm_harness(path[3][0], two=True), path)
    assert not o_v8.ok and o_v8.at_t == 0.0
    # StepGuard: box_scene's map box starts at x = 0.05; the arm point beside SIDE2 is 1 cm outside at the start
    SIDE2 = {"id": "side2", "center": [0.0, 0.30, 0.20], "half": [0.06, 0.02, 0.10]}    # -y face at y = 0.28
    snap = S.box_scene(boxes=[SIDE2])
    arm = np.array([arm_at(c, x=0.04) for c in [GUARD_ARM - 0.006] * 4 + [GUARD_ARM] * 2])
    timed = timed_of(short_site_path(), arm)
    for x, rule, stops in ((0.02, "no_deeper", True), (0.037, "no_deeper", False), (0.02, "as_designed", False)):
        q = qv(timed.p[1], arm_at(GUARD_ARM - 0.006, x=x))
        g = make_guard(snap, timed, align=replace(P8, out_of_map=rule))
        stop = g.check(q, 0)
        assert (stop is not None) is stops, (x, rule)
        if stops:
            assert stop["group"] == "arm" and stop["need"] == approx(GUARD_ARM) and g.f8_stats["out_of_map_kept"] == 1
        else:
            (rec,) = [r for r in g.f8_events if r["check"] == "arm"]
            assert rec["kind"] == "relief" and rec["need"] == approx(GUARD_ARM - 0.006 - A)


# ================================================================================ 16, 18, 19: config, events, floor
ANCHORS = {
    ("baseline", ()): "32bbca9e",
    ("execution", ()): "32bbca9e",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1")): "32bbca9e",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1", "T1")): "befbab08",
    ("full", ()): "a02301a8",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1")): "23653576",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1", "T2")): "b0ddd5a3",
}


def test_f8_params_enter_only_when_on():
    """16a: the seven hash anchors hold with F8 built; F8's params enter params() only under zone_guard_align, with the
    step-2 table's defaults as amended by DECISIONS D46 (positive_anchor_floor_m None: disabled); F8 lands after F7 in
    FLAGS."""
    for (mode, flags), h in ANCHORS.items():
        config.configure(mode, flags)
        assert config.params_hash()[:8] == h, (mode, flags)
        assert "F8" not in config.params() and not config.on("zone_guard_align")
    # F8 landed right after F7 (step 2); F9 lands after it (step 3, PLAN 1.8), so FLAGS[-1] is no longer F8
    assert config.FLAGS[config.FLAGS.index("F7") + 1] == "F8" and config.FEATURE_NAMES["F8"] == "zone_guard_align"
    config.configure(*config.resolve_cli(features="zone_guard_align"))
    assert config.on("zone_guard_align") and config.params()["F8"] == asdict(config.P_ZONE_GUARD_ALIGN)
    assert asdict(config.P_F8) == {"tracking_allowance_m": 0.002, "max_relax_m": 0.004, "window": 1,
                                   "arm_end_floor_final_only": True, "positive_anchor_floor_m": None,
                                   "out_of_map": "no_deeper", "map_excursion_tol_m": 0.005}
    assert config.F8Params is config.ZoneGuardAlignParams and config.P_F8 is config.P_ZONE_GUARD_ALIGN
    config.configure("v9", config.MODES["full"][1] + ("F8",))
    assert config.params_hash()[:8] not in set(ANCHORS.values())
    config.reset()
    assert config.params_hash()[:8] == "32bbca9e"


def test_f8_parse():
    """16b: both zone_guard_align and F8 parse; F8 is in no MODES preset and implemented."""
    assert config.parse_flags("zone_guard_align") == {"F8"} == config.parse_flags("F8")
    assert not any("F8" in flags for _, flags in config.MODES.values()) and "F8" in config.IMPLEMENTED
    assert config.resolve_cli(features="zone_guard_align, self_collision_escape") == ("v9", frozenset({"F7", "F8"}))


def _check_f8_record(rec):
    name = rec["event"]
    f = {k: v for k, v in rec.items() if k not in ("t", "step", "event")}
    assert set(f) == F8_EVENT_FIELDS[name], (name, set(f) ^ F8_EVENT_FIELDS[name])
    assert f["decision"] == F8_DECISIONS[name] and not any(k.endswith("_kw") for k in f)
    if "v8_would_stop" in f:
        assert f["v8_would_stop"] is True
    for k in F8_M_FIELDS & set(f):
        assert isinstance(f[k], float) and round(f[k], 5) == f[k], (k, f[k])
    json.dumps(f, allow_nan=False)


def f8_exec(monkeypatch, snap, exc=None):
    """Test 18's rig (also test_chassis_combined's F8 rows): TraceMotion.execute over a scripted run_timed that checks
    a real StepGuard on the block (F8 on: two relieved steps, then a zone stop at k = 2; off: v8 stops at k = 0),
    logged through the real ReHAMHarness.log with a spy keeping rb.steps at each log call. exc: raised by the run at
    the stop instead of returning. -> namespace(tm, req, resp, hh, at, timed, rb); the caller runs
    tm.execute(req, resp, None, 1.0, 0.04)."""
    from reham_robolab.reham import ReHAMHarness

    c0 = -0.002
    timed = timed_of(block_path(snap, [c0] * 5 + [0.02] * 26))
    states = [qv(at_clear(snap, timed.p[k + 1][0], c)) for k, c in enumerate([-0.0035, -0.0035, -0.006])]
    monkeypatch.setattr(TM, "StepGuard", lambda h, sn, req, T, ladder, zone, contact=None, align=None:
                        make_guard(snap, timed, align=align, contact=contact))    # align only when execute passes it
    rb = SimpleNamespace(steps=40)

    def run(T, guard=None, **kwargs):
        first = rb.steps + 1
        info = {"first_step": first}
        for k, q in enumerate(states):
            rb.steps += 1
            bad = guard.check(q, k) if getattr(guard, "index_aware", False) else guard.check(q)
            if bad is not None:
                if exc is not None:
                    raise exc
                info.update(step=min(k + 1, len(timed.p) - 1), last_step=rb.steps, **bad)
                return ExecResult("guard_stop", rb.steps - first + 1, info)
        info.update(last_step=rb.steps)
        return ExecResult("done", rb.steps - first + 1, info)

    hh = ReHAMHarness.__new__(ReHAMHarness)
    hh.t0, hh.rb, hh._events = time.time(), rb, io.StringIO()
    hh.ex = SimpleNamespace(robot=rb, run_timed=run)
    hh.cm, hh.held, hh._drop_check, hh.last_move = None, None, None, None
    hh.detector = SimpleNamespace(guard=lambda kind: None, last={})
    hh._rec = hh._tick = hh.carve_robot = (lambda *args: None)
    at, log = [], hh.log

    def spy(event, **fields):
        at.append(int(rb.steps))
        return log(event, **fields)

    hh.log = spy
    tm = TM.TraceMotion.__new__(TM.TraceMotion)
    tm.h, tm.counts, tm.defect = hh, {"executions": 0}, (lambda *args: None)
    req = SimpleNamespace(request_id="0009_v3_transit", meta={"tag": "v3_transit"}, mode="trace")
    return SimpleNamespace(tm=tm, req=req, resp=SimpleNamespace(timed=timed, stats={"stage": "search"}), hh=hh, at=at,
                           timed=timed, rb=rb)


def f8_records(hh):
    return [json.loads(line) for line in hh._events.getvalue().splitlines()]


def test_f8_event_schema(block, monkeypatch):
    """18: every F8 event, logged through the real ReHAMHarness.log from a real StepGuard (TraceMotion.execute over a
    scripted run) and from _f8_plan_log, has exactly PLAN's fields plus decision (and v8_would_stop on relieved), the
    listed decision, m rounded to 1e-5, JSON-native values, no reserved key; `step` = rb.steps at log time; buffered
    records carry at_step = first_step + k; no switch-log error."""
    _f8_on()
    r = f8_exec(monkeypatch, block)
    res = r.tm.execute(r.req, r.resp, None, 1.0, 0.04)
    assert res.status == "guard_stop" and res.info["zone"] == "start" and res.info["allowance"] == A
    resp = SimpleNamespace(result="no_path", stats={"look_rule_f8": {"held": "mug", "v8_entity": "mug",
                                                                     "v8_term": "clear_payload", "entity": None,
                                                                     "result": "no_path"}})
    r.rb.steps = 57
    r.tm._f8_plan_log(r.req, resp, SimpleNamespace(f8_stats={"calls": 3, "relieved": 2,
                                                             "v8_at_t": [0.0, 0.123456789], "out_of_map_kept": 1}))
    recs = f8_records(r.hh)
    assert [rec["step"] for rec in recs] == r.at
    f8 = [rec for rec in recs if rec["event"].startswith("v9_f8")]
    assert {rec["event"] for rec in f8} == set(F8_EVENT_FIELDS) and getattr(r.hh, "switch_log_errors", None) is None
    for rec in f8:
        _check_f8_record(rec)
        if rec["event"] in ("v9_f8_relief", "v9_f8_zone_stop"):
            assert rec["step"] == 43 and rec["at_step"] == rec["first_step"] + rec["k"] == 41 + rec["k"]
        elif rec["event"] == "v9_f8_zone_summary":
            assert rec["step"] == 43 and rec["status"] == "guard_stop" and rec["zone_steps"] == 3
        else:
            assert rec["step"] == 57
    (stop,) = [rec for rec in f8 if rec["event"] == "v9_f8_zone_stop"]
    assert stop["k"] == 2 and stop["need"] == round(res.info["need"], 5)
    (fl,) = [rec for rec in f8 if rec["event"] == "v9_f8_arm_end_floor"]
    assert fl["calls"] == 2 and fl["v8_at_t"] == [0.0, 0.123457] and fl["out_of_map_kept"] == 1


def test_positive_anchor_floor(block):
    """19 (physics m8, DECISIONS D46): the floor is disabled by default (positive_anchor_floor_m None). With the
    default, at every start anchor (c = +3, -0.5, -2 mm) each need is F8_DESIGN 2.2's contract
    min(Zc, max(P - a, Zc - b)) and nothing is clamped, so at c = +3 mm a step at -1.5 mm under a plan at the in-zone
    floor is released (need -2 mm). With an explicit -1 mm floor (PLAN's row): at c = +3 mm no need falls below
    min(Zc, -1 mm) = -1 mm (that step stops at need -1 mm, anchor_clamped); with c <= 0 the contract is unchanged."""
    assert P8.positive_anchor_floor_m is None and config.ZoneGuardAlignParams().positive_anchor_floor_m is None
    explicit = replace(P8, positive_anchor_floor_m=-0.001)
    rng = np.random.default_rng(19)
    for align in (P8, explicit):
        for c0 in (0.003, -0.0005, -0.002):          # c <= 0 away from 0 itself (the float tie at c = 0)
            floor_on = align.positive_anchor_floor_m is not None and c0 > 0
            cs = [c0, c0, c0 - 0.003, c0 - 0.005, c0] + [0.02] * 26
            timed = timed_of(block_path(block, cs))
            g = make_guard(block, timed, align=align)
            seen = capture_needs(g)
            for _ in range(60):
                k = int(rng.integers(0, 4))
                g.check(qv(at_clear(block, timed.p[k + 1][0], float(rng.uniform(-0.009, 0.004)))), k)
            fin = [s for s in seen if s.nj == ("finger", 0)]
            assert len(fin) >= 30
            for s in fin:
                contract = min(s.zc, max(s.P - A, s.zc - B))
                if floor_on:
                    assert s.need >= -0.001 - 1e-12 and s.need == approx(max(contract, min(s.zc, -0.001)))
                else:
                    assert s.need == contract and not s.clamped
            assert any(s.clamped for s in fin) is floor_on
            if c0 > 0:
                g = make_guard(block, timed, align=align)
                stop = g.check(qv(at_clear(block, timed.p[3][0], -0.0015)), 2)
                (rec,) = [r for r in g.f8_events if r["check"] == "finger"]
                assert rec["anchor_c"] == approx(c0, abs=1e-9) and rec["anchor_clamped"] is floor_on
                if floor_on:
                    assert stop["need"] == approx(-0.001) and rec["kind"] == "zone_stop"
                else:
                    assert stop is None and rec["kind"] == "relief" and rec["need"] == approx(c0 - 0.005, abs=1e-9)
