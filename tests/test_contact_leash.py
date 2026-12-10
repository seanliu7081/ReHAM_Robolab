"""v9 F2 contact_setpoint (plan Rev 6.1 §2.2, §2.7 F2 row, §3 M0; M0 round 2 law, notes2/f2isaac.md): rotation-free
stiffness, two-phase leash with v8's 5 mm free floor, the progress touch test and v8 equivalence.

No GPU and no Isaac. Closed-loop tests drive the real ReHAMMotion._contact, DroidSimRobot actuator and force observer
inside tests/contact_plant.py (the review's contact_sim plant: force-only contact at the grip site, i.e. rotation-free).
Peak / steady forces there are the Python model's, not Isaac's; the M0 gate itself is the Isaac rigid-face rig.
"""
import functools
import json
import os
from pathlib import Path

import numpy as np
import pytest

import contact_plant
from reham_robolab import contact_leash, config
from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel
from reham_robolab.geometry import rotvec_to_mat

P = config.P_F2
REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs" / "robolab120_baseline_seed0"
ROWS = (Path(os.environ["REHAM_CONTACT_LEASH_ROWS"]) if os.environ.get("REHAM_CONTACT_LEASH_ROWS")
        else REPO / "analysis" / "f2_leash_rows.json")
GOLDEN = Path(__file__).resolve().parent / "data" / "contact_baseline_golden.json"
F2 = ("F2",)


@functools.lru_cache(maxsize=None)
def _models():
    rm = DroidRobotModel()
    return rm, DroidControllerModel(rm)


@functools.lru_cache(maxsize=None)
def _scenarios():
    return contact_plant.scenarios(_models()[0])


@functools.lru_cache(maxsize=None)
def _run(name, flags):
    rm, cm = _models()
    q0, goal, wall, sticky = _scenarios()[name]
    return contact_plant.run_segment(rm, cm, q0, goal, wall, sticky, flags)


def _rows(segment):
    return [dict(zip(segment._ROW, row)) for row in segment.trace]


# ---------------------------------------------------------------- (a) stiffness


def test_k_force_is_the_rotation_free_stiffness():
    rm, cm = _models()
    J = rm.jacobian(rm.full_q(contact_plant.start_pose(rm, contact_plant.P_A)[None]))[0]
    u = np.array([0.3, -0.2, -0.93])
    u /= np.linalg.norm(u)
    # K = |[C6]_tt^-1 u| = kp |(J_t J_t^T + lam^2 I3)^-1 u|, C6 = (J J^T + lam^2 I6) / kp: the contact pushes on the hand
    # and leaves its rotation free (M0 round 2 Isaac presses: 0.66-1.09 x K at eight configurations).
    C6 = (J @ J.T + 0.025 ** 2 * np.eye(6)) / 400.0
    K = contact_leash.k_force(J, u)
    assert K == pytest.approx(np.linalg.norm(np.linalg.solve(C6[:3, :3], u)), rel=1e-12)
    # Rev 6's 6D lock (kept as k_force_6d): locking the rotation too can only stiffen the hand along u.
    K6 = np.linalg.inv(C6)[:3, :3]
    assert contact_leash.k_force_6d(J, u) == pytest.approx(np.linalg.norm(K6 @ u), rel=1e-12)
    assert u @ K6 @ u >= u @ np.linalg.inv(C6[:3, :3]) @ u - 1e-6
    Rw = rotvec_to_mat([0.3, -0.5, 0.8])
    J_rot = np.block([[Rw, np.zeros((3, 3))], [np.zeros((3, 3)), Rw]]) @ J
    assert contact_leash.k_force(J_rot, Rw @ u) == pytest.approx(K, rel=1e-9)  # frame-independent
    # The plan's kp, lam and tau_lead are the live controller's.
    assert (P.kp, P.lam) == (cm.kp_q, cm.lam) and P.tau_lead_s == pytest.approx(cm.tau_lead)
    L_free, L_contact = contact_leash.leash_lengths(J, u)
    # M0 round 2 constants (notes2/f2isaac.md): free lead 5-6 mm, contact leash <= v8's 5 mm base, 40 N / 22 N budgets
    assert (P.L_floor_m, P.L_cap_m, P.F_impact_N, P.L_contact_cap_m, P.F_steady_N) == (0.005, 0.006, 40.0, 0.005, 22.0)
    assert L_free == pytest.approx(min(0.006, max(0.005, 40.0 / K))) and L_contact == pytest.approx(min(0.005, 22.0 / K))


# TakeMugs integration run, segment at step 2571: a folded elbow (q4 near its lower limit) pushing along u. M0 round 2
# Isaac press there: 11,424 N/m = 0.90 x K (K_F 6D lock 99k at the contact q, 175k at this entry q).
FOLDED_Q = np.array([0.11, -0.68, -0.64, -3.03, -1.28, 3.43, 0.6])
FOLDED_U = np.array([0.874, 0.125, -0.47])


def test_free_leash_floor_at_a_folded_elbow():
    """Where 40 N / K < 5 mm the free leash is v8's 5 mm (never slower than v8, no harder than v8); Rev 6's K_F put it
    at 0.2 mm here (0.1 cm/s)."""
    rm, _ = _models()
    J = rm.jacobian(rm.full_q(FOLDED_Q[None]))[0]
    u = FOLDED_U / np.linalg.norm(FOLDED_U)
    K, K6 = contact_leash.k_force(J, u), contact_leash.k_force_6d(J, u)
    assert K6 > 8.0 * K and 40.0 / K < P.L_floor_m
    L_free, L_contact = contact_leash.leash_lengths(J, u)
    assert L_free == P.L_floor_m == 0.005 and 40.0 / K6 < 0.0003
    assert L_contact == pytest.approx(22.0 / K) and L_contact > 0.001


def _rebuild_rows(rm, task):
    """f2_leash_kcart.py for one task: q at every 3rd step of v8 contact moves, u = measured grip-site step direction."""
    h5py = pytest.importorskip("h5py")
    segments = []
    for line in open(RUN / "slots" / task / task / "v3_trace_ep0" / "events.jsonl"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") != "v3_segment_end":
            continue
        result = event["result"]
        n = result.get("actions") or 0
        if n < 3:
            continue
        candidates = event["segment"]["candidates"]
        c = candidates[min(result.get("candidate") or 0, len(candidates) - 1)]
        if c.get("profile") == "contact" and c.get("skill") not in ("set_gripper", "wait"):
            segments.append((event["step"] - n, event["step"] - 1))
    with h5py.File(RUN / "slots" / task / task / "run_0.hdf5", "r") as f:
        Q = f["data/demo_0/states/articulation/robot/joint_position"][:, :7].astype(float)
    idx = np.array([k for k0, k1 in segments for k in range(max(k0, 0), min(k1, len(Q) - 1), 3)])
    qf0, qf1 = rm.full_q(Q[idx]), rm.full_q(Q[idx + 1])
    p0, p1 = rm.site_pose(qf0)[1], rm.site_pose(qf1)[1]
    d = p1 - p0
    dn = np.linalg.norm(d, axis=1)
    keep = np.flatnonzero(dn > 3e-4)
    return qf0[keep], d[keep] / dn[keep, None], 15.0 * dn[keep], p0[keep, 2]


@pytest.mark.skipif(not (ROWS.exists() and RUN.exists()), reason="v8 run or review evidence not available")
def test_leash_on_the_reviewed_v8_contact_rows():
    """Same q and u as the review's 22,182 rows (first two tasks, 298 rows): k_force_6d == blk_force_per_m (Rev 6's
    K_F) and u^T K u == stk_dir; the free leash is never below v8's 5 mm and holds <= F_impact wherever above it."""
    rm, _ = _models()
    rows = json.loads(ROWS.read_text())
    start = 0
    for task in ("AnimalsInBinTask", "AppleAndYogurtInBowlTask"):
        q, u, speed, z = _rebuild_rows(rm, task)
        ref = rows[start:start + len(q)]
        assert [r["task"] for r in ref] == [task] * len(q) and rows[start + len(q)]["task"] != task
        np.testing.assert_allclose(speed, [r["speed"] for r in ref], rtol=1e-12)
        np.testing.assert_allclose(z, [r["z"] for r in ref], rtol=1e-12)
        J = rm.jacobian(q)
        K6 = np.array([contact_leash.k_force_6d(J[i], u[i]) for i in range(len(q))])
        np.testing.assert_allclose(K6, [r["blk_force_per_m"] for r in ref], rtol=1e-9)
        C3 = [(J[i, :3] @ J[i, :3].T + P.lam ** 2 * np.eye(3)) / P.kp for i in range(len(q))]
        np.testing.assert_allclose([u[i] @ np.linalg.solve(C3[i], u[i]) for i in range(len(q))],
                                   [r["stk_dir"] for r in ref], rtol=1e-9)
        K = np.array([contact_leash.k_force(J[i], u[i]) for i in range(len(q))])
        L_free, L_contact = np.array([contact_leash.leash_lengths(J[i], u[i]) for i in range(len(q))]).T
        assert np.all(L_free >= P.L_floor_m) and np.all(L_free <= P.L_cap_m)
        above = L_free > P.L_floor_m + 1e-12
        assert np.all(K[above] * L_free[above] <= P.F_impact_N + 1e-9)
        assert np.all(K[~above] * P.L_floor_m >= P.F_impact_N - 1e-9)
        assert np.all(K * L_contact <= P.F_steady_N + 1e-9)
        start += len(q)


# ------------------------------------------------------- force observer model


def test_observer_mirror_matches_droid_sim():
    """contact_leash mirrors DroidSimRobot._update_torque_observers (EMA 0.25, 15 Hz, 20 rad/s^2 clip, DLS 0.20)."""
    rm, cm = _models()
    plant = contact_plant.WallPlant(rm, contact_plant.start_pose(rm, contact_plant.P_A))
    rb = contact_plant.make_robot(rm, plant)
    rng = np.random.default_rng(3)
    ema = np.zeros(7)
    for k in range(6):
        qd0 = rng.normal(0.0, 0.3, 7)
        qd1 = qd0 + rng.normal(0.0, 0.5 if k < 3 else 3.0, 7)  # later samples exceed the acceleration clip
        tau = rng.normal(0.0, 5.0, 7)
        plant.data.joint_vel[0, :7], plant.data.applied_torque[0, :7] = qd1, tau
        rb._update_torque_observers(qd0)
        ema = contact_leash.OBS_EMA_NEW * contact_leash.observer_raw(tau, qd0, qd1, rm._eff_inertia) \
            + (1.0 - contact_leash.OBS_EMA_NEW) * ema
        np.testing.assert_allclose(rb._tau_ext_ema, ema, rtol=1e-12, atol=1e-12)
        J = rm.jacobian(rb.q()[None])[0]
        np.testing.assert_allclose(rb.wrench()[0], contact_leash.observer_force(J, ema), rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(not (RUN / "merged").exists(), reason="v8 run not available")
def test_physics_substeps_is_the_official_decimation():
    cfg = json.loads(next((RUN / "merged").glob("*/env_cfg.json")).read_text())
    assert cfg["decimation"] == P.physics_substeps
    assert cfg["sim"]["dt"] * cfg["decimation"] == pytest.approx(1.0 / 15.0)
    assert cfg["scene"]["robot"]["spawn"]["rigid_props"]["disable_gravity"] is True


def test_observer_bias_model_removes_the_free_motion_reading():
    """In free motion the observer reads ~40 N per m/s against the motion (torque sampled at 7/8 of the step);
    the controller model predicts it, so the f_corr diagnostic stays near zero. The touch test itself is kinematic:
    in this plant the hand makes the predicted progress (ratio 1), so free motion never counts as touch. Only led
    steps (command == L_free) decide; the settling steps at the end carry the decision."""
    run = _run("B_free_100mm", F2)
    rows = _rows(run["f2"])
    assert max(r["f_bias_N"] for r in rows) > 0.5  # ~40 N per m/s at 2.5 cm/s
    assert max(r["f_corr_N"] for r in rows) < 0.15
    led = [r for r in rows if r["led"]]
    assert all(r["lead_m"] == pytest.approx(r["L_free_m"], rel=1e-6) for r in led)
    assert all(r["lead_m"] < r["L_free_m"] for r in rows if not r["led"])
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    assert len(ratios) >= len(led) - 2 and min(ratios) > 0.98 and max(ratios) < 1.02
    assert not any(r["touch"] for r in rows)


# ------------------------------------------------------- (b) contact_sim walls

# Peak / steady force of this plant under the M0 round 2 law (Rev 6 in the review's f2_sim_fnorm.txt: 18.7 / 4.7,
# 45.4 / 20.7, 32.5 / 19.8 N). The plant's sticky face locks the grip site's translation and leaves its rotation free,
# so K is its exact static stiffness: steady = K * L_contact = F_steady (+ the in-step ripple of a per-step maximum).
WALLS = {"A_wall_slide": (17.6, 5.5), "A_wall_stick": (42.5, 22.3), "B_wall_stick": (28.1, 19.4)}


@pytest.mark.parametrize("name", sorted(WALLS))
def test_contact_sim_rigid_wall_peak_and_steady_force(name):
    run = _run(name, F2)
    print(f"{name}: peak {run['peak']:.1f} N, steady {run['steady']:.1f} N, {run['steps']} steps")
    assert (run["ok"], run["reason"]) == (False, "segment_stall")
    assert run["peak"] <= 50.0  # plan §3 M0 gate, here in the Python model
    assert run["steady"] <= 1.02 * P.F_steady_N
    peak, steady = WALLS[name]
    assert run["peak"] == pytest.approx(peak, abs=3.0) and run["steady"] == pytest.approx(steady, abs=1.0)
    assert run["accepted"] == []  # _contact never commits a payload-load sample


@pytest.mark.parametrize("name, v_ref", [("A_free_30mm", 23.9), ("B_free_100mm", 25.1)])
def test_free_approach_speed_matches_the_reference_law(name, v_ref):
    run = _run(name, F2)
    assert (run["ok"], run["reason"]) == (True, "arrived")
    chord = np.linalg.norm(_scenarios()[name][1] - run["entry"])
    assert 1e3 * chord / (run["steps"] * contact_plant.DT) == pytest.approx(v_ref, abs=1.0)  # v8: 21 mm/s (5 mm lead)
    rows = _rows(run["f2"])
    assert all(r["mode"] == "free" and r["lead_m"] <= r["L_free_m"] + 1e-12 for r in rows)
    assert np.linalg.norm(run["end"] - _scenarios()[name][1]) <= 0.002


def test_free_setpoint_ramp_feed_forward_and_clamp():
    dt, goal, p = 1.0 / 15.0, np.array([0.1, 0.0, 0.0]), np.zeros(3)
    p_set, v_set, lead = contact_leash.free_setpoint_step(p.copy(), np.zeros(3), goal, p, 0.011, dt)
    assert np.linalg.norm(v_set) == pytest.approx(P.v_free)  # far from the goal: v_free
    assert lead == pytest.approx(0.011)  # 5.3 mm setpoint + 16 mm feed-forward, clipped to L_free
    for _ in range(10):  # hand held still: the setpoint never leaves the leash
        p_set, v_set, lead = contact_leash.free_setpoint_step(p_set, v_set, goal, p, 0.011, dt)
        assert np.linalg.norm(p_set - p) <= 0.011 + 1e-12 and lead <= 0.011 + 1e-12
    near = goal - [0.008, 0.0, 0.0]  # 8 mm left: sqrt(2 a_dec d) = 6.3 cm/s < v_free
    _, v_set, lead = contact_leash.free_setpoint_step(near, np.zeros(3), goal, near, 0.011, dt)
    assert np.linalg.norm(v_set) == pytest.approx(np.sqrt(2 * P.a_dec * 0.008))
    assert lead == pytest.approx(min(0.011, np.linalg.norm(v_set) * (dt + P.tau_lead_s)))
    _, v_set, _ = contact_leash.free_setpoint_step(goal, np.zeros(3), goal, near, 0.011, dt)
    assert not v_set.any()  # setpoint at the goal stops


# ------------------------------------------------------- (c) short moves


def test_short_moves_use_the_contact_leash_from_the_first_step():
    run = _run("A_short_6mm", F2)
    rows = _rows(run["f2"])
    assert (run["ok"], run["reason"]) == (True, "arrived") and run["f2"].short
    assert rows and all(r["mode"] == "short" and not r["touch"] for r in rows)
    assert all(r["lead_m"] <= r["L_contact_m"] + 1e-12 for r in rows)
    assert rows[0]["lead_m"] == pytest.approx(rows[0]["L_contact_m"], rel=1e-6) and rows[0]["L_contact_m"] < 0.005
    longer = _rows(_run("A_free_30mm", F2)["f2"])
    assert longer[0]["mode"] == "free" and longer[0]["lead_m"] > longer[0]["L_contact_m"] + 1e-3
    # Blocked 8 mm move (sticky face 4 mm below): it never tests touch, yet holds no more than F_steady.
    blocked = _run("A_short_8mm_wall", F2)
    assert blocked["reason"] == "segment_stall" and blocked["steady"] <= P.F_steady_N
    assert all(r["mode"] == "short" for r in _rows(blocked["f2"]))


# ------------------------------------------------------- (d) touch and constrained


def test_touch_collapses_the_leash_on_the_same_step_and_constrains_after_two():
    rows = _rows(_run("A_wall_stick", F2)["f2"])
    t = next(i for i, r in enumerate(rows) if r["touch"])
    assert t > 0 and all(r["mode"] == "free" for r in rows[:t])
    assert rows[t - 1]["lead_m"] > rows[t]["L_contact_m"] + 1e-3
    assert rows[t]["mode"] == "contact" and rows[t]["lead_m"] <= rows[t]["L_contact_m"] + 1e-9
    assert not rows[t]["constrained"] and rows[t + 1]["constrained"]
    assert all(r["touch"] and r["mode"] == "contact" for r in rows[t:])  # a held contact keeps touch every step


def test_touch_is_the_progress_test():
    """Touch: along the step's commanded direction the hand made <= touch_ratio of the controller-predicted progress,
    decided once >= touch_min_pred_m of predicted progress has accumulated on led steps (command == the leash); the
    decision is carried in between and through steps that command less than the leash (settling onto the goal).
    Sideways prediction errors and a force reading alone never touch."""
    rm, cm = _models()
    q = np.r_[contact_plant.start_pose(rm, contact_plant.P_A), 0.0, 0.0]
    J = rm.jacobian(q[None])[0]
    Jp = np.linalg.pinv(J[:3])
    u, side = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])

    def step(seg, pred_mm, moved_mm, force=0.0, pred_side_mm=0.0, settle=False):
        # one control step from q commanding along u (the full leash, or 40% of it when settling): the prediction
        # moves the grip site pred_mm along u (and pred_side_mm sideways), the hand moved moved_mm along u
        lead = seg.free_lead(np.zeros(3), 0.05 * u, 0.05 * u, 0.05, u)
        seg.commanded(np.zeros(3), (0.4 if settle else 1.0) * lead * u, False)
        seg.after_step(q[:7], q[:7] + Jp @ (1e-3 * (pred_mm * u + pred_side_mm * side)))
        q_now = q.copy()
        q_now[:7] += Jp @ (1e-3 * moved_mm * u)
        return seg.sense(q_now, np.zeros(9), J, np.array([0.0, 0.0, force]))

    seg = contact_leash.F2Contact(cm, np.zeros(3), 0.05)
    assert seg.sense(q, np.zeros(9), J, np.array([0.0, 0.0, 60.0])) == 0  # no prediction yet; 60 N alone is not touch
    assert step(seg, 2.0, 1.9, force=60.0) == 0 and seg.ratio == pytest.approx(0.95, abs=0.02)
    assert step(seg, 2.0, 0.6) == 1 and seg.ratio == pytest.approx(0.3, abs=0.02)  # blocked: touch on this step
    assert step(seg, 0.2, 0.0) == 2 and step(seg, 0.2, 0.2) == 3  # < 0.5 mm predicted so far: touch carried
    assert step(seg, 0.2, 0.2) == 0 and seg.ratio == pytest.approx(0.4 / 0.6, abs=0.02)  # decided: moving again
    assert step(seg, 2.0, -0.5) == 1 and seg.ratio < 0.0  # pushed back counts as blocked
    assert step(seg, 1.0, 1.0, pred_side_mm=0.8) == 0  # a sideways prediction error is not a shortfall
    # settling (command shorter than the leash): a stalled hand neither decides nor accumulates
    assert step(seg, 2.0, 0.0, settle=True) == 0 and step(seg, 2.0, 0.0, settle=True) == 0
    assert seg.ratio == pytest.approx(1.0, abs=0.02) and seg.pred == pytest.approx(0.002, abs=1e-4)
    assert step(seg, 0.3, 0.3) == 0 and seg._pred_sum == pytest.approx(0.0003, abs=2e-5)  # only the led 0.3 mm
    rows = [dict(zip(seg._ROW, r)) for r in seg.trace]
    assert [r["led"] for r in rows] == [True] * 7 + [False, False, True]
    short = contact_leash.F2Contact(cm, np.zeros(3), 0.009)
    short.sense(q, np.zeros(9), J, np.zeros(3))
    assert step(short, 2.0, 0.0) == 0 and short.ratio == pytest.approx(0.0, abs=0.02)  # chord < 10 mm never touches


@pytest.mark.parametrize("mass", [0.1, 0.2])
def test_a_constant_load_on_the_empty_hand_is_not_a_touch(mass):
    """A constant load at the grip site of the empty hand (dragging or pushing something along; droid_sim learns
    payloads on certified transit steps only, never in _contact) leaves the hand short of the goal by its static sag.
    While the hand settles the command is the remaining distance, and measured / predicted progress falls below
    touch_ratio once that distance is under twice the sag: those steps are not led, so they decide nothing. v8's force
    band, kept under F2 on the velocity-compensated reading, marks the hand constrained (v8's arrival tolerance takes
    the sag sideways of the chord) without changing the command. Lifting 50 mm at pose A: no touch, F2 arrives in fewer
    steps than v8; 0.2 kg sags 2.3 mm > the 2 mm free arrival tolerance and v8, whose raw band reading drops out once
    the hand slows, stalls there."""
    rm, cm = _models()
    q0 = _scenarios()["A_free_30mm"][0]
    goal = contact_plant.P_A + np.array([0.0, 0.0, 0.05])
    load = np.array([0.0, 0.0, -9.81 * mass])
    v8 = contact_plant.run_segment(rm, cm, q0, goal, flags=(), load=load)
    run = contact_plant.run_segment(rm, cm, q0, goal, flags=F2, load=load)
    rows = _rows(run["f2"])
    assert run["reason"] == "arrived" and v8["reason"] == ("arrived" if mass < 0.15 else "segment_stall")
    assert run["steps"] < v8["steps"]
    assert not any(r["touch"] for r in rows)
    assert (run["f2"].summary()["band_steps"] > 0) == (mass > 0.15)
    assert {r["mode"] for r in rows} == {"free"}  # the band changes no command
    led = [r for r in rows if r["led"]]
    assert min(r["ratio"] for r in led if r["ratio"] is not None) > 0.6
    settle = [r["along_m"] / r["pred_m"] for r in rows if not r["led"] and r["pred_m"] > 1e-5]
    assert min(settle) < (0.65 if mass < 0.15 else P.touch_ratio)  # these steps would have read as touch (0.2 kg)


@pytest.mark.parametrize("mass", [0.0, 0.5])
def test_a_holding_hand_keeps_v8(mass):
    """Fingers closed but stopped above v8's 2 mm shut gap (an object in the hand): F2 stays off for the segment and
    the commands are v8's, whatever the payload (0.5 kg sags 5.8 mm at pose A, beyond F2's progress test and free
    arrival tolerance)."""
    rm, cm = _models()
    q0 = _scenarios()["A_free_30mm"][0]
    goal = contact_plant.P_A + np.array([0.0, 0.0, 0.05])
    load = np.array([0.0, 0.0, -9.81 * mass])
    v8 = contact_plant.run_segment(rm, cm, q0, goal, flags=(), load=load, gripper="close")
    run = contact_plant.run_segment(rm, cm, q0, goal, flags=F2, load=load, gripper="close")
    assert run["f2"] is None
    assert (run["reason"], run["steps"]) == (v8["reason"], v8["steps"])
    np.testing.assert_array_equal(np.array(run["actions"]), np.array(v8["actions"]))


# ------------------------------------------------------- (e) switch off == v8


@pytest.mark.parametrize("name", ["A_free_30mm", "A_wall_stick", "A_short_6mm", "A_short_8mm_wall"])
def test_switch_off_reproduces_v8_commands(name):
    """tests/data/contact_baseline_golden.json was recorded with the untouched base0 copy (v8 + switch plumbing).
    Bitwise equal on the recording machine; 1e-6 rad leaves room for other BLAS builds."""
    golden = json.loads(GOLDEN.read_text())["scenarios"][name]
    run = _run(name, ())
    assert (run["ok"], run["reason"], run["steps"]) == (golden["ok"], golden["reason"], golden["steps"])
    np.testing.assert_allclose(np.array(run["actions"], np.float32), np.array(golden["actions"], np.float32),
                               rtol=0.0, atol=1e-6)
    assert run["f2"] is None and run["accepted"] == []


def test_f2_logs_to_events_only_and_keeps_the_agent_visible_result():
    rm, cm = _models()
    q0, goal, _, _ = _scenarios()["A_free_30mm"]
    segment = {"object": "obj", "candidates": [
        {"skill": "move_to_pose", "profile": "contact", "xyz_m": goal.tolist(), "quaternion_wxyz": None}]}
    results, events = {}, []
    for flags in ((), F2):
        config.configure("v9", flags) if flags else config.configure("v8")
        rb = contact_plant.make_robot(rm, contact_plant.WallPlant(rm, q0))
        motion = contact_plant.make_motion(rm, cm, rb, log=lambda event, **kw: events.append((flags, event, kw)))
        results[flags] = motion.execute(segment)
    assert results[()]["reason"] == results[F2]["reason"] == "arrived"
    assert set(results[()]) == set(results[F2])  # no new keys reach the agent (M1: zero schema change)
    assert results[F2]["actions"] < results[()]["actions"]
    logged = [(flags, kw) for flags, event, kw in events if event == "v9_f2_contact"]
    assert len(logged) == 1 and logged[0][0] == F2
    kw = logged[0][1]
    assert kw["reason"] == "arrived" and kw["first_touch_step"] is None and kw["free_steps"] == kw["steps"] > 0
    assert kw["L_free_med_m"] > kw["L_contact_med_m"] > 0.0 and kw["touch_drops"] == 0
