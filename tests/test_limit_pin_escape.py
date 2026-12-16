"""v9 F9 limit_pin_escape (PLAN rev 2 step 3; F9_DESIGN.md 2.4-2.7 and 5; DECISIONS D7, D8, D11). CPU only, no
simulator, no model calls.

Two parts, one switch:
- PE-12: StepGuard gives a pinned-start joint (start margin < 10 mrad; a type-b start only with a non-closing plan, O1)
  up to grace_steps checks inside the start zone above its floor min(m0, 0) - 0.6 mrad, unless the check's self
  distance fell into the 14 mm band below the start's; the ContactDetector holds those joints in its prediction;
- PE-13: in a contact segment a load-held wrist joint (v8 blocked it; pushed >= 2 mrad inward, did not move) gets an
  inward bias of 30, 60, 90 mrad, one step each, each step previewed (joint_preview, G0 = check_obstacle against
  q_zero_home, G1 one step, G2 settle, the self band, O2 unknown space, O5 payload vs links 0-5); freed, the bias
  decays (hold); wait / set_gripper get the static waiver.

The user's required test is test 7 (self clearance into the band: one step, level 60, settle, StepGuard grace; the
controls; F7 off). Rigs: contact_rig / ScriptedArm (test_standoff_and_limits) with PullPlant, a first-order PD joint
held at its upper stop by a load (limit_plant's physics, any joint), the StepGuard rig _JointRm (DROID limits, the grip
site moves with J1/J2), the real DroidSimRobot on StaticPlant, the real ContactDetector. Test numbers follow PLAN step
3's list.
"""
from __future__ import annotations

import io
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

import limit_plant
from test_standoff_and_limits import LIMITS, MID, STRICT_F5, Log, ScriptedArm, StaticPlant, contact_rig, gap, use
from reham_robolab import config, limit_escape, limit_pin
from reham_robolab import contact_leash
from reham_robolab.droid_model import JOINT_STIFFNESS, DroidControllerModel, DroidRobotModel, DroidSelfCollisionCheck
from reham_robolab.droid_sim import DroidSimRobot
from reham_robolab.guard import ContactDetector, StepGuard
from reham_robolab.levels import LADDER
from reham_robolab.motion import Attached, Executor
from reham_robolab.reham import ReHAMMotion, _promote_pin_fields, _stop_details
from traceplan import synthetic as S

P9 = config.P_LIMIT_PIN_ESCAPE
J5 = 4
UPPER5 = float(LIMITS[J5, 1])
KP, KD, STEP_S, SUBSTEPS = limit_plant.KP, limit_plant.KD, limit_plant.STEP_S, limit_plant.SUBSTEPS
ALPHA = 1.0 - np.exp(-KP * STEP_S / KD)          # one 15 Hz step of the joint PD (0.283)
ZONE = 0.05
approx = pytest.approx
EVENTS = ("v9_f9_start_relief", "v9_f9_start_freed", "v9_f9_start_stop", "v9_f9_pin", "v9_f9_bias",
          "v9_f9_escalate", "v9_f9_freed", "v9_f9_hold", "v9_f9_released", "v9_f9_waiver", "v9_f9_gate_refused",
          "v9_f9_stop", "v9_f9_segment")


def f9_events(log):
    return [(name, f) for name, f in log if name.startswith("v9_f9_")]


def names(log):
    return [name for name, _ in f9_events(log)]


# ============================================================================================ rigs
class PullPlant:
    """limit_plant.J5Plant generalised to joint j at its upper hard stop (`past` beyond the model limit): first-order
    overdamped PD (kp 400, kd 80, 8 substeps per 15 Hz step), an outward `load` torque, a `creep` of the stop per step
    (negative: deeper), and the harness's command: the DLS hold (min(q, upper - 1 mrad)) pulled inward by `pull` (a move
    that needs the joint inward) plus the bias. applied() is that target (rb.last_q_applied); model() is the controller
    model's view (the same PD and command, no load or stop, clipped to the limits)."""

    def __init__(self, q0, j=J5, pull=0.0, load=0.0, past=0.0003, creep=0.0, limits=LIMITS):
        self.lim, self.j = np.asarray(limits, float), j
        self.upper = float(self.lim[j, 1])
        self.stop = self.upper + past
        self.q = np.asarray(q0, float).copy()
        self.q[j] = min(self.q[j], self.stop)
        self.pull, self.load, self.creep = pull, load, creep

    def command(self, q_read, bias):
        return min(float(q_read[self.j]), self.upper - 0.001) - self.pull + (0.0 if bias is None else float(bias[self.j]))

    def applied(self, q_read, bias):
        a = np.asarray(q_read, float)[:7].copy()
        a[self.j] = self.command(q_read, bias)
        return a

    def reading(self):
        return self.q.copy()

    def advance(self, q_read, bias):
        c = self.command(q_read, bias)
        self.stop -= self.creep
        x, dt = self.q[self.j], STEP_S / SUBSTEPS
        for _ in range(SUBSTEPS):
            x_eq = c + self.load / KP
            x = x_eq + (x - x_eq) * np.exp(-KP * dt / KD)
            x = min(x, self.stop)
        self.q[self.j] = x
        return self.reading()

    def model(self, q7, bias):
        q = np.asarray(q7, float)[:7].copy()
        q[self.j] += ALPHA * (self.command(q, bias) - q[self.j])
        return np.clip(q, self.lim[:, 0], self.lim[:, 1])


class PinArm(ScriptedArm):
    """ScriptedArm with the plant's applied target as last_q_applied and an optional wrench(arm) -> force (3,)."""

    def __init__(self, plant, wrench=None):
        self.plant, self.wrench_fn = plant, wrench
        super().__init__(plant.reading(), self._advance)
        self.last_q_applied = plant.applied(plant.reading(), None)
        self.states, self.postures = [self.q7.copy()], []

    def _advance(self, q7, bias):
        self.last_q_applied = self.plant.applied(q7, bias)
        out = self.plant.advance(q7, bias)
        self.states.append(np.asarray(out, float).copy())
        return out

    def wrench(self):
        f = np.zeros(3) if self.wrench_fn is None else np.asarray(self.wrench_fn(self), float)
        return f, np.zeros(3)

    def step(self, R, p, grip=None, posture=None, **kwargs):
        self.postures.append(None if posture is None else np.asarray(posture, float).copy())
        super().step(R, p, grip=grip, posture=posture, **kwargs)


class _Frame:
    """frames[0] whose step is always the robot's (check_obstacle returns its detail without a refresh)."""

    def __init__(self, arm):
        self.arm = arm

    @property
    def step(self):
        return self.arm.steps


def _obstacle(checker, exclude, measured, initial, previous, p):
    """_contact_obstacle's rule without the scene witness."""
    for body, (clearance, point, threshold) in measured.items():
        if clearance >= threshold or clearance >= min(initial[body][0], previous[body][0]) - 0.0005:
            continue
        return {"body": body, "clearance_m": round(float(clearance), 4)}
    return None


def pin_rig(plant, flags=("F9",), v_j=0.02, clear=None, self_d=None, jac=None, wrench=None, arm_clear=None,
            predictor=None):
    """The real _contact on PullPlant with F9's stubbable previews: v_j (rad/step, or v_j(q_full)), the settle rollout
    (the model's one-step response, the same at every sample), _pin_clearances clear(Q, unknown) -> {group: (len(Q),)},
    _pin_self_distance self_d(q7) (25 mm by default), _pin_jacobian jac(q) (None: no O3/O4 numbers), the arm's
    wrench(arm), and the contact obstacle check on arm_clear(q7) (m; 1 m by default, threshold 5 mm)."""
    use(*flags)
    arm = PinArm(plant, wrench)
    m = contact_rig(arm, plant.model)
    if predictor is not None:
        m._contact_predictor = predictor
    m._pin_joint_rate = lambda J, q, j, s, cmd: float(v_j(q) if callable(v_j) else v_j)
    m._pin_settle = lambda q_full, Rc, pc, posture, bias, P: [plant.model(q_full[:7], bias)] * len(P.settle_samples)
    m._pin_clearances = (lambda checker, exclude, Q, finger, unknown: {}) if clear is None else \
        (lambda checker, exclude, Q, finger, unknown: clear(np.asarray(Q, float), unknown))
    m._pin_self_distance = (lambda q7, q_full: 0.025) if self_d is None else (lambda q7, q_full: self_d(q7))
    m._pin_jacobian = (lambda q: None) if jac is None else jac
    if arm_clear is not None:
        m._contact_clearances = lambda checker, exclude, q, finger: {
            "arm": (float(arm_clear(np.asarray(q, float)[:7])), np.zeros(3), 0.005),
            "palm": (1.0, np.zeros(3), 0.003)}
        m._contact_obstacle = _obstacle
        m.frames = (_Frame(arm),)
    return arm, m


def _push(arm, m, skill="move_to_pose", dx=0.02):
    R, p = arm.eef_pose()
    return m._contact({"skill": skill}, R, p + [dx, 0.0, 0.0], None)


def _pinned():
    q = MID.copy()
    q[J5] = UPPER5 + 0.0003                     # 0.3 mrad past its limit, as in the v8 deadlocks
    return q


def biases(arm):
    """The F9-relevant bias of each sent command (J5, inward positive), None for a command without q_bias."""
    return [None if "q_bias" not in s else round(-float(s["q_bias"][J5]), 6) for s in arm.sent]


def inward5(q7, ref=UPPER5 + 0.0003):
    return ref - float(np.asarray(q7)[J5])


# ---------------------------------------------------------------------------------------- StepGuard rig (PE-12)
class _JointRm:
    """rm stand-in with the DROID arm limits: the grip site is (q1, q2, 0.3) with orientation R_DOWN; the one arm point
    is far from everything."""
    limits = np.r_[LIMITS, [[-0.01, 0.05], [-0.05, 0.01]]]
    points = SimpleNamespace(group=np.array([0]))

    def full_q(self, Q, finger=None):
        return np.asarray(Q, float)

    def site_pose(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float))
        return np.repeat(S.R_DOWN[None], len(Q), 0), np.c_[Q[:, 0], Q[:, 1], np.full(len(Q), 0.3)]

    def points_world(self, Q, groups=None, fk=None):
        return np.tile([5.0, 5.0, 5.0], (len(np.atleast_2d(Q)), 1, 1))


class _SelfStub:
    """self_check with distance(q, cap) -> .d from a function of the full reading (or a fixed value)."""

    def __init__(self, fn=0.025):
        self.fn, self.calls = fn, []

    def distance(self, q, cap=0.06):
        self.calls.append(np.asarray(q, float).copy())
        d = self.fn(np.asarray(q, float)) if callable(self.fn) else self.fn
        return SimpleNamespace(d=min(float(d), cap), pair=None)


def q9(q7, f=0.04):
    return np.r_[np.asarray(q7, float)[:7], f, -f]


def plan_of(Q):
    Q = np.asarray(Q, float)
    K = len(Q)
    P = np.c_[Q[:, 0], Q[:, 1], np.full(K, 0.3)]
    return SimpleNamespace(p=P, R=np.repeat(S.R_DOWN[None], K, 0), q=Q.copy(), t=np.arange(K) / 15.0,
                           tube=np.full(K, 0.004))


def guard_rig(q_start, Q, pin=P9, self_check=None, align=None):
    log = Log()
    h = SimpleNamespace(rm=_JointRm(), checker=SimpleNamespace(pr=np.array([0.01])),
                        rb=SimpleNamespace(q=lambda: q9(q_start)), log=log)
    timed = plan_of(Q)
    req = SimpleNamespace(bodies=S.default_hand(0.08), start_q=timed.q[0].copy(), request_id="0007_v3_transit")
    kw = {} if pin is None else {"pin": pin, "self_check": self_check or _SelfStub()}
    if align is not None:
        kw["align"] = align
    g = StepGuard(h, S.box_scene(boxes=[]), req, timed, LADDER, ZONE, **kw)
    return g, log


def pinned_plan(m0, K=8, step=0.02, j=J5):
    """A plan with joint j starting m0 from its upper limit and moving inward by `step` per sample; J1/J2 fixed (the
    grip site stays in the start zone)."""
    Q = np.tile(MID, (K, 1))
    Q[:, j] = LIMITS[j, 1] - m0 - step * np.arange(K)
    return Q


def at_margin(m, j=J5, base=MID):
    q = np.asarray(base, float).copy()
    q[j] = LIMITS[j, 1] - m
    return q


def v8_joint(g, q):
    """v8's StepGuard joint rule (guard.py 157-167 at 5f476d5), verbatim."""
    q = np.asarray(q, float)[:7]
    Rs, ps = g.rm.site_pose(g.rm.full_q(q[None]))
    near = [np.linalg.norm(ps[0] - e) < g.zone for e in g.ends]
    jgap = float(np.minimum(q - g.lim[:, 0], g.lim[:, 1] - q).min())
    jneed = g.cfg["joint_margin"]
    if near[0]:
        jneed = min(jneed, max(0.001, g.j0 - 0.001))
    if jgap < jneed:
        return {"group": "joint_limit", "clearance": float(jgap - jneed), "need": 0.0}
    return None


# ============================================================================================ 1, 3
ANCHORS = {
    ("baseline", ()): "32bbca9e",
    ("execution", ()): "32bbca9e",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1")): "32bbca9e",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "P1", "T1")): "befbab08",
    ("full", ()): "a02301a8",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1")): "23653576",
    ("v9", ("F0", "F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2", "T1", "T2")): "b0ddd5a3",
}


def test_f9_switch_and_hashes():
    """1: F9 / limit_pin_escape parse, F9 is in no MODES preset and lands after F8; the seven hash anchors hold; F9's
    params (the PLAN step-3 table, + rows included) enter params() only when F9 is on, and the hash then differs."""
    assert config.parse_flags("limit_pin_escape") == {"F9"} == config.parse_flags("F9")
    assert config.FLAGS[config.FLAGS.index("F8") + 1] == "F9" and config.FEATURE_NAMES["F9"] == "limit_pin_escape"
    assert not any("F9" in flags for _, flags in config.MODES.values()) and "F9" in config.IMPLEMENTED
    for (mode, flags), h in ANCHORS.items():
        config.configure(mode, flags)
        assert config.params_hash()[:8] == h and "F9" not in config.params() and not config.on("limit_pin_escape")
    assert asdict(P9) == {
        "grace_steps": 4, "grace_start_margin_rad": 0.010, "pin_slack_rad": 0.0006, "pinned_rad": 0.001,
        "wrist_joints": (5, 6, 7), "trigger_margin_rad": 0.010, "load_demand_rad": 0.002, "moved_rad": 1e-4,
        "noise_rad": 1e-4, "intent_tol_rad": 0.005, "levels_rad": (0.030, 0.060, 0.090), "hold_gain": 0.1,
        "hold_residual": True, "hold_residual_gain": 1.0,       # DECISIONS D47 (the residual hold law, k derived)
        "release_bias_rad": 0.001, "max_episodes": 2, "nonmoving_waiver_steps": 30, "settle_steps": 15,
        "settle_samples": (5, 15), "self_band_m": 0.014, "self_tol_m": 0.0003, "self_cap_m": 0.030,
        "payload_self_need_m": 0.005,
        "scene_needs_m": (("arm", 0.005), ("palm", 0.003), ("finger", 0.005), ("payload", 0.005),
                          ("plane_arm", 0.008), ("plane_palm", 0.005), ("plane_finger", 0.005),
                          ("plane_payload", 0.005)),
        "scene_tol_m": 0.0005, "prompt_addendum": False}
    assert config.F9Params is config.LimitPinEscapeParams and config.P_F9 is config.P_LIMIT_PIN_ESCAPE
    config.configure(*config.resolve_cli(features="limit_pin_escape"))
    assert config.on("limit_pin_escape") and config.params()["F9"] == asdict(P9)
    config.configure("v9", config.MODES["full"][1] + ("F9",))
    full_f9 = config.params_hash()[:8]
    config.configure("v9", config.MODES["full"][1] + ("F7", "F8", "F9"))
    assert len({full_f9, config.params_hash()[:8]} | set(ANCHORS.values())) == len(set(ANCHORS.values())) + 2


PUSHES = [dict(dead_zone=dz) for dz in (0.0, 0.0026, 0.006, 0.0075, 0.0085, 0.009)] + [
    dict(load=12.0, jitter=2.5e-5), dict(load=12.0, creep=1e-5), dict(load=12.0, creep=5e-5)]


def _plain(x):
    """JSON-able copy (arrays -> lists) for exact comparisons of results, sent kwargs and log events."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _j5_push(monkeypatch, flags, strict, plant, poison):
    """test_standoff_and_limits._plant_push (J5Plant pinned 0.3 mrad past its stop, a 2 cm move); poison: every F9
    entry point raises."""
    use(*flags)
    monkeypatch.setattr(limit_escape.released, "__defaults__", (STRICT_F5 if strict else config.P_F5,))
    pl = limit_plant.J5Plant(LIMITS, _pinned(), **plant)
    arm = ScriptedArm(pl.reading(), pl.advance)
    m = contact_rig(arm, limit_plant.model(LIMITS))
    if poison:
        def boom(*a, **k):
            raise AssertionError("F9 code ran with F9 off")
        for name in ("_pin_joint_rate", "_pin_gates", "_pin_settle", "_pin_self_distance", "_pin_clearances",
                     "_pin_jacobian", "_pin_detail", "_f9_log", "_f9_segment_log"):
            setattr(m, name, boom)
        monkeypatch.setattr(limit_pin, "ContactPin", boom)
    out = _push(arm, m)
    monkeypatch.undo()
    return _plain([out, arm.sent, arm.margins, list(m.h.log), m.biases])


def test_f9_off_is_byte_identical(monkeypatch):
    """3: with F9 off nothing of F9 runs. StepGuard without pin returns v8's exact dict at a pinned start (k1 = 1) and
    logs nothing; ContactDetector.update with hold=None gives the same verdicts and `last` as without the argument; the
    F5 tests' pin pushes (J5Plant: every dead zone, load, jitter and creep, v8 / F5 / strict F5) give identical results,
    sent kwargs, margins, log events and predictor biases with every F9 entry point poisoned, and no F9 event."""
    start = _pinned()
    g, log = guard_rig(start, pinned_plan(-0.0003), pin=None)
    for q in (start, at_margin(-0.0002), at_margin(0.0005), at_margin(0.02)):
        assert g.check(q9(q)) == v8_joint(g, q)
    assert g.check(q9(start)) == {"group": "joint_limit", "clearance": approx(-0.0013), "need": 0.0}
    assert not log and not hasattr(g, "f9_P0")
    for plant in PUSHES:
        for flags, strict in (((), False), (("F5",), False), (("F5",), True)):
            clean = _j5_push(monkeypatch, flags, strict, plant, poison=False)
            assert clean == _j5_push(monkeypatch, flags, strict, plant, poison=True), (plant, flags, strict)
            assert not any(name.startswith("v9_f9_") for name, _ in clean[3])
    for flags in ((), ("F3",), ("F5",), ("F3", "F5")):
        for plant_kw in ({}, {"pull": 0.01, "load": 20.0}, {"pull": 0.01}):
            arm, m = pin_rig(PullPlant(_pinned(), **plant_kw), flags)
            out = _push(arm, m)
            assert out[1] in ("joint_limit", "arrived") and not f9_events(m.h.log)
            assert all("pin" not in k for k in out[2])
    rm = DroidRobotModel()
    cm = DroidControllerModel(rm)
    q0 = rm.init_q7.copy()
    det_a, det_b = ContactDetector(cm), ContactDetector(cm)
    qd = np.zeros(7)
    for k in range(4):
        q = q0 + 0.002 * k
        cmd = q0 + 0.003 * (k + 1)
        a = det_a.update(q9(q), np.r_[qd, 0, 0], None, None, None, q_cmd=cmd)
        b = det_b.update(q9(q), np.r_[qd, 0, 0], None, None, None, q_cmd=cmd, hold=None)
        assert a == b and det_a.last == det_b.last


# ============================================================================================ 4-6, 7(d), 23: PE-12
def _run_checks(g, states):
    return [g.check(q9(q)) for q in states]


def test_f9_stepguard_grace_type_a():
    """4: J5 starts 0.3 mrad past its limit (type a). Checks 1-4 at -0.3 mrad pass with 4 v9_f9_start_relief (v8 need
    1 mrad, floor -0.9 mrad, n 1-4); check 5 stops: joint 5, pinned_start, pin_reason grace_expired, v8's clearance and
    need. Under run_timed the F9 counter equals k + 1, with F8 (index-aware: check(q, k)) and without."""
    start = _pinned()
    g, log = guard_rig(start, pinned_plan(-0.0003))
    out = _run_checks(g, [start] * 5)
    assert out[:4] == [None] * 4
    stop = out[4]
    assert stop == {"group": "joint_limit", "clearance": approx(-0.0003 - 0.001), "need": 0.0, "joint": 5,
                    "pinned_start": True, "start_margin_rad": approx(-0.0003), "pin_reason": "grace_expired",
                    "grace_steps": 4}
    rel = log.of("v9_f9_start_relief")
    assert [e["n"] for e in rel] == [1, 2, 3, 4]
    assert all(e["joints"] == [5] and e["v8_need_rad"] == approx(0.001) and e["floor_rad"] == approx([-0.0009])
               and e["margin_rad"] == approx([-0.0003]) and e["decision"] == "allowed" and e["v8_would_stop"]
               and e["request_id"] == "0007_v3_transit" for e in rel)
    (st,) = log.of("v9_f9_start_stop")
    assert st["reason"] == "grace_expired" and st["n"] == 5 and st["joint"] == 5 and st["decision"] == "stopped"
    for align in (None, config.P_ZONE_GUARD_ALIGN):
        Q = pinned_plan(-0.0003, K=7)
        g, log = guard_rig(start, Q, align=align)
        seen = []
        check = g.check

        def spy(q, k=None):
            out = check(q, k) if k is not None else check(q)
            seen.append((k, g.f9_n))
            return out

        g.check = spy
        hold = lambda n: np.r_[np.zeros(4), [UPPER5 + 0.0003 - Q[min(n + 1, len(Q) - 1), J5]], np.zeros(2)] \
            if n < 3 else np.zeros(7)
        bot = _Bot(Q[0], hold)
        res = Executor(bot, _JointRm()).run_timed(g_plan := plan_of(Q), cm=SimpleNamespace(
            joint_feedforward=lambda q, qd, qdd: q), guard=g, settle=False)
        assert res.status == "done"
        assert [n for _, n in seen] == list(range(1, len(Q) + 1))
        if align is not None:
            assert [k for k, _ in seen] == list(range(len(Q)))
        assert [e["n"] for e in log.of("v9_f9_start_relief")] == [1, 2, 3]
        assert [e["n"] for e in log.of("v9_f9_start_freed")] == [4]


class _Bot:
    """Joint-PD robot whose joints follow the posture target plus a scripted offset (test_zone_guard_align's)."""
    sensorless = True

    def __init__(self, q0, offset=None):
        self.qv, self.steps, self.offset = np.r_[np.asarray(q0, float), 0.04, -0.04], 0, offset

    def step_joints(self, q_cmd, posture=None):
        self.qv[:7] = np.asarray(posture, float)[:7]
        if self.offset is not None:
            self.qv[:7] += self.offset(self.steps)
        self.steps += 1

    def q(self):
        return self.qv.copy()

    def eef_pose(self):
        return S.R_DOWN.copy(), np.r_[self.qv[:2], 0.3]

    def joint_vel(self):
        return np.zeros(9)


def test_f9_stepguard_grace_type_b_and_freed():
    """5: J5 starts 2.4 mrad from its limit (type b, the plan moves it inward: O1-eligible), lands at -0.2 mrad (v8 need
    1.4 mrad: relieved), frees to +6 mrad at check 3 (v9_f9_start_freed, v8_would_stop false); checks 4+ follow v8's
    rule and pass."""
    start = at_margin(0.0024)
    g, log = guard_rig(start, pinned_plan(0.0024))
    assert g.f9_P0.tolist() == [False] * 4 + [True, False, False] and g.f9_floor[J5] == approx(-0.0006)
    out = _run_checks(g, [at_margin(-0.0002), at_margin(-0.0002), at_margin(0.006), at_margin(0.03), at_margin(0.06)])
    assert out == [None] * 5
    assert [e["n"] for e in log.of("v9_f9_start_relief")] == [1, 2]
    assert log.of("v9_f9_start_relief")[0]["v8_need_rad"] == approx(0.0014)
    (fr,) = log.of("v9_f9_start_freed")
    assert fr["n"] == 3 and fr["joint"] == 5 and fr["margin_rad"] == approx(0.006) and fr["v8_would_stop"] is False
    assert fr["decision"] == "relieved" and fr["start_margin_rad"] == approx(0.0024)


def test_f9_stepguard_relief_only():
    """6: below its floor (-0.95 vs -0.9 mrad) a pinned joint stops (below_floor); a non-pinned-start joint (m0 30
    mrad) violating v8's need stops as v8 would (v8's fields plus the binding joint, no event); a start with every m0 >=
    10 mrad is v8's rule with no event; leaving the start zone during the grace stops (outside_start_zone)."""
    start = _pinned()
    g, log = guard_rig(start, pinned_plan(-0.0003))
    stop = g.check(q9(at_margin(-0.00095)))
    assert stop["pin_reason"] == "below_floor" and stop["joint"] == 5 and log.of("v9_f9_start_stop")[0]["n"] == 1
    q = MID.copy()
    q[5] = LIMITS[5, 1] - 0.03                  # J6 starts 30 mrad from its limit ...
    g, log = guard_rig(q, np.tile(q, (8, 1)))
    q_bad = q.copy()
    q_bad[5] = LIMITS[5, 1] - 0.0005            # ... and reads 0.5 mrad below v8's 1 mrad need
    stop = g.check(q9(q_bad))
    v8 = v8_joint(g, q_bad)
    assert {k: stop[k] for k in v8} == v8 and stop["joint"] == 6 and set(stop) == set(v8) | {"joint"}
    assert not log.of("v9_f9_start_stop") and not log.of("v9_f9_start_relief")
    far = at_margin(0.0163, j=6)                 # PutMugs 0005-like: every start margin >= 10 mrad
    g, log = guard_rig(far, pinned_plan(0.0163, j=6))
    for m in (0.016, 0.009, 0.0005):
        q = at_margin(m, j=6)
        out, v8 = g.check(q9(q)), v8_joint(g, q)
        assert (out is None) == (v8 is None) and (v8 is None or {k: out[k] for k in v8} == v8)
    assert not f9_events(log)
    g, log = guard_rig(start, pinned_plan(-0.0003))
    assert g.check(q9(start)) is None
    away = start.copy()
    away[0] += 0.06                              # the grip site 6 cm from the start: outside the 5 cm zone
    stop = g.check(q9(away))
    assert stop["pin_reason"] == "outside_start_zone" and stop["need"] == 0.0


def test_f9_type_b_requires_a_non_closing_plan():
    """23 (O1): a type-b start whose plan moves J5 2 mrad toward its limit within the grace horizon keeps v8's need
    (not a pinned start: v8's stop at k1 = 1, no F9 event); the census's seven type-b pinned starts (PE-12 census,
    f9_scratch/pe12_replay.json plan margins, mrad) are all eligible."""
    Q = pinned_plan(0.004, step=0.0)
    Q[1:, J5] = LIMITS[J5, 1] - 0.002          # the plan closes 2 mrad on J5 (> pin_slack 0.6 mrad)
    g, log = guard_rig(at_margin(0.004), Q)
    assert not g.f9_P0[J5]
    q = at_margin(-0.0002)
    stop = g.check(q9(q))
    assert {k: stop[k] for k in v8_joint(g, q)} == v8_joint(g, q) and "pinned_start" not in stop
    assert not f9_events(log)
    census = {"WoodSp 0019": [2.7, 5.3, 13.2, 26.0, 41.4, 56.9], "WoodSp 0023": [1.6, 2.1, 3.8, 6.6, 10.4, 14.4],
              "WoodSp 0029": [8.3, 10.2, 15.8, 25.2, 37.2, 49.3], "Smartphone 0040": [3.4, 5.1, 10.3, 18.9, 31.0, 45.5],
              "full WhiteMugs 0005": [5.7, 7.1, 11.4, 18.6, 27.7, 36.7],
              "T1 WhiteMugs 0045": [2.4, 3.8, 8.2, 15.6, 25.9, 38.6], "T1 WhiteMugs 0059": [2.4, 2.3, 2.3, 2.3, 2.3, 2.3]}
    for name, plan_mrad in census.items():
        Qc = np.tile(MID, (len(plan_mrad), 1))
        Qc[:, J5] = LIMITS[J5, 1] - 1e-3 * np.asarray(plan_mrad)
        m0 = np.full(7, 1.0)
        m0[J5] = 1e-3 * plan_mrad[0]
        assert limit_pin.o1_eligible(P9, m0, Qc, LIMITS)[J5], name


# ============================================================================================ 7: the required test
def _self_band(fn, flags=("F9",), plant=None, settle=None):
    """A load-pinned J5 (pull 10 mrad, load 20 N*m: 30 mrad does not free it, 60 does) with _pin_self_distance =
    fn(inward J5 motion, mrad) in m; settle: an override of the settle rollout (the bias-held equilibrium)."""
    plant = plant or PullPlant(_pinned(), pull=0.010, load=20.0)
    arm, m = pin_rig(plant, flags, self_d=lambda q7: fn(1e3 * inward5(q7)))
    if settle is not None:
        m._pin_settle = settle(plant)
    return arm, m


def _equilibrium(plant):
    def settle(q_full, Rc, pc, posture, bias, P):
        q = np.asarray(q_full, float)[:7].copy()
        q[J5] = plant.command(q, bias)              # the bias-held target itself (the excess load vanishes)
        return [q] * len(P.settle_samples)
    return settle


@pytest.mark.parametrize("case", ["a_one_step", "b_level_60", "c_settle"])
def test_f9_refuses_breakaway_worsening_self_clearance_into_band(case):
    """7 (REQUIRED, contact part). (a) self distance 15.5 mm at the pin, falling 0.3 mm per mrad of inward J5 motion:
    the one-step preview at 30 mrad (11.7 mrad inward) reads 12.0 mm < band 14 mm and < 15.5 - 0.3 -> v9_f9_gate_refused
    (gate self, horizon one_step), the result (False, joint_limit, pin_refused_by self_clearance, pin_escape refused),
    one robot step (v8's), no command with an F9 bias sent. (b) level 30 passes (the distance falls only beyond 15
    mrad), level 60 (20.2 mrad inward) is refused and never sent. (c) the one step stays outside the band (14.3 mm), the
    settle preview (the bias-held equilibrium, 41.3 mrad inward) enters it (11.4 mm): refused at horizon settle. F7 is
    off in all three: the gate is F9's own (distance(), not F7's preview)."""
    if case == "a_one_step":
        arm, m = _self_band(lambda x: 0.0155 - 0.0003 * x)
        want_bias, horizon = [None], "one_step"
    elif case == "b_level_60":
        arm, m = _self_band(lambda x: 0.0155 if x <= 15.0 else 0.012)
        want_bias, horizon = [None, 0.03], "one_step"
    else:
        arm, m = _self_band(lambda x: 0.0155 - 0.0001 * x, settle=_equilibrium)
        want_bias, horizon = [None], "settle"
    assert not config.on("self_collision_escape")
    ok, why, detail = _push(arm, m)
    assert (ok, why, detail["joint"]) == (False, "joint_limit", 5)
    assert detail["pin_refused_by"] == "self_clearance" and detail["pin_escape"] == "refused"
    assert biases(arm) == want_bias and arm.steps == len(want_bias)
    (ref,) = m.h.log.of("v9_f9_gate_refused")
    assert ref["gate"] == "self" and ref["horizon"] == horizon and ref["value_m"] < 0.014
    assert ref["need_m"] == 0.014 and ref["refused_by"] == "self_clearance"
    if case == "a_one_step":
        assert ref["reference_m"] == approx(0.0155) and ref["value_m"] == approx(0.0155 - 0.0003 * 11.69, abs=2e-5)
    if case == "b_level_60":
        assert ref["level_rad"] == approx(0.06) and len(m.h.log.of("v9_f9_escalate")) == 1
    assert len(m.h.log.of("v9_f9_bias")) == len(want_bias) - 1
    (st,) = m.h.log.of("v9_f9_stop")
    assert st["reason"] == "refused"


@pytest.mark.parametrize("fn, allowed", [(lambda x: 0.025 - 0.0003 * x, "25 -> 22 mm"),
                                         (lambda x: 0.012 + 0.0001 * x, "12 -> 13 mm")])
def test_f9_self_band_controls(fn, allowed):
    """7, controls: a self distance falling 25 -> 22 mm (outside the band) and one rising 12 -> 13 mm (in the band,
    escaping) let the biases through (F7 off: F9's gate ran on every biased step)."""
    calls = []
    arm, m = _self_band(lambda x: (calls.append(x), fn(x))[1])
    _push(arm, m)
    assert not m.h.log.of("v9_f9_gate_refused") and m.h.log.of("v9_f9_bias") and calls, allowed
    assert biases(arm)[1:3] == [0.03, 0.06] and m.h.log.of("v9_f9_freed")


def test_f9_stepguard_grace_refuses_self_clearance_into_band():
    """7 (d), StepGuard grace: distance() reads 20 mm at the start and 12 mm at check 2 -> stop self_clearance
    (pinned_start, v9_f9_start_stop with both distances); a 12 -> 13 mm reading (escaping) is relieved."""
    start = _pinned()
    seq = iter([0.020, 0.0195, 0.012])
    g, log = guard_rig(start, pinned_plan(-0.0003), self_check=_SelfStub(lambda q: next(seq)))
    assert g.check(q9(start)) is None
    stop = g.check(q9(start))
    assert stop["pin_reason"] == "self_clearance" and stop["joint"] == 5
    (st,) = log.of("v9_f9_start_stop")
    assert st["self_distance_m"] == approx(0.012) and st["self_distance_start_m"] == approx(0.020) and st["n"] == 2
    seq2 = iter([0.012, 0.013, 0.0131])
    g, log = guard_rig(start, pinned_plan(-0.0003), self_check=_SelfStub(lambda q: next(seq2)))
    assert _run_checks(g, [start, start]) == [None, None] and len(log.of("v9_f9_start_relief")) == 2


# ============================================================================================ 8-14: PE-13 sequences
def test_f9_escalation_frees_load_pinned_wrist():
    """8: PullPlant, load 20 N*m (sag 50 mrad), pinned. v8 and F5 alone: (False, joint_limit, joint 5) after 1 step.
    F9: v9_f9_pin (pinned; applied inward 11.3 mrad from a 10 mrad pull, or 9.3 mrad from the hold clip plus F5's 8
    mrad with no pull), a 30 mrad bias (no gain), v9_f9_escalate 30 -> 60, a step that frees J5 (margin > 1 mrad),
    v9_f9_freed; the sent q_bias is nonzero on J5 only, inward, and equals F5 + F9 (F5 fires on every pinned step: its
    nominal step frees nothing)."""
    for flags in ((), ("F5",)):
        for pull in (0.0, 0.010):
            arm, m = pin_rig(PullPlant(_pinned(), pull=pull, load=20.0), flags)
            out = _push(arm, m)
            assert out[:2] == (False, "joint_limit") and out[2]["joint"] == 5 and arm.steps == 1
    f5_bias = config.P_F5.inward_bias_rad
    for flags, pull, f5, inward in ((("F9",), 0.010, 0.0, 0.0113), (("F5", "F9"), 0.0, f5_bias, 0.0093)):
        arm, m = pin_rig(PullPlant(_pinned(), pull=pull, load=20.0), flags)
        ok, why, detail = _push(arm, m)
        seq = names(m.h.log)
        assert seq[:6] == ["v9_f9_pin", "v9_f9_waiver", "v9_f9_bias", "v9_f9_escalate", "v9_f9_waiver", "v9_f9_bias"]
        assert "v9_f9_freed" in seq and seq.index("v9_f9_freed") == 6
        pin = m.h.log.of("v9_f9_pin")[0]
        assert pin["kind"] == "pinned" and pin["applied_inward_rad"] == approx(inward) and pin["phase"] == "armed"
        fr = m.h.log.of("v9_f9_freed")[0]
        assert fr["bias_rad"] == approx(0.06) and fr["margin_rad"] > 0.001 and fr["v8_would_stop"] is False
        sent = [s.get("q_bias") for s in arm.sent]
        assert all(np.flatnonzero(b).tolist() == [J5] and b[J5] < 0 for b in sent if b is not None)
        assert (sent[0] is None) if f5 == 0.0 else (-sent[0][J5] == approx(f5))
        assert -sent[1][J5] == approx(0.03 + f5) and -sent[2][J5] == approx(0.06 + f5)
        assert [e["bias_rad"] for e in m.h.log.of("v9_f9_bias")][:2] == [0.03, 0.06]
        assert detail["pin_escape"] == "freed" and detail["pin_max_bias_rad"] == approx(0.06)
        assert (ok, why) == (True, "arrived")


class LeverPlant:
    """The hold tests' closed loop (replays/f9/r3_pullplant.py's WindowPlant + HandArm): wrist joint j at its upper
    stop, inward coordinate x = distance inside the model limit (the stop `past` beyond it). The harness's command on j
    is target = max(x, 1 mrad) + clip(G - x, -cap, cap) + b: the DLS hold clip, the joint's share of the goal-directed
    step (the travel demand, at most cap per step) and the sent F9 bias. The joint: limit_plant's first-order PD
    settling at target - sag; at rest on the stop it breaks away only when that equilibrium is > stiction inside.
    model() is the controller model's view: the same command without the load or the stop, so the whole sag is the
    load the model misses. The hand: p = goal - lever (G - x) x_hat, so _contact's 2 mm arrival and its stall rule act
    on the joint's error."""

    def __init__(self, j=5, sag=0.075, G=0.4, cap=0.04, stiction=0.010, lever=0.27, past=0.0003, x0=None):
        self.j, self.sag, self.G, self.cap, self.stiction, self.lever = j, sag, G, cap, stiction, lever
        self.edge, self.stop = float(LIMITS[j, 1]), -past
        self.x = self.stop if x0 is None else float(x0)
        self.rest = self.x <= self.stop + 1e-9
        self.goal = np.array([0.5, 0.0, 0.3])
        self.q7 = MID.copy()
        self.q7[j] = self.q_of(self.x)

    def q_of(self, x):
        return self.edge - x

    def x_of(self, q7):
        return self.edge - float(np.asarray(q7)[self.j])

    def demand(self, x):
        return float(np.clip(self.G - x, -self.cap, self.cap))

    def target(self, q7, bias):
        x = self.x_of(q7)
        return max(x, 0.001) + self.demand(x) + (0.0 if bias is None else -float(bias[self.j]))

    def applied(self, q7, bias):
        a = np.asarray(q7, float)[:7].copy()
        a[self.j] = self.q_of(self.target(q7, bias))
        return a

    def advance(self, q7, bias):
        x_eq = self.target(q7, bias) - self.sag
        if not (self.rest and x_eq - self.x < self.stiction):
            x, dt = self.x, STEP_S / SUBSTEPS
            for _ in range(SUBSTEPS):
                x = max(x_eq + (x - x_eq) * np.exp(-KP * dt / KD), self.stop)
            self.x = x
        self.rest = self.x <= self.stop + 1e-9
        self.q7[self.j] = self.q_of(self.x)
        return self.q7.copy()

    def model(self, q7, bias):
        q = np.asarray(q7, float)[:7].copy()
        x = self.x_of(q)
        q[self.j] = self.q_of(x + ALPHA * (self.target(q, bias) - x))
        return np.clip(q, LIMITS[:, 0], LIMITS[:, 1])


class LeverArm(ScriptedArm):
    """ScriptedArm on LeverPlant: the hand is the plant's, last_q_applied the plant's target; hook(arm) runs before each
    step (a load change); states[k] is the joint state after k steps."""

    def __init__(self, plant, hook=None):
        self.plant, self.hook = plant, hook
        super().__init__(plant.q7.copy(), self._advance)
        self.last_q_applied = plant.applied(plant.q7, None)
        self.states = [plant.q7.copy()]

    def _advance(self, q7, bias):
        if self.hook is not None:
            self.hook(self)
        self.last_q_applied = self.plant.applied(q7, bias)
        out = self.plant.advance(q7, bias)
        self.states.append(np.asarray(out, float).copy())
        return out

    def eef_pose(self):
        return np.eye(3), self.plant.goal - np.array([self.plant.lever * (self.plant.G - self.plant.x), 0.0, 0.0])


def lever_run(plant, monkeypatch=None, hook=None, **params):
    """The real _contact (F9 on, pin_rig's stubs: v_j = the plant's demand, settle = the model's one-step response, an
    empty scene, 25 mm self distance) on LeverPlant, with F9 params replaced by **params. -> (result, arm, m, hold
    biases (rad, per hold step), pose error (m))."""
    if params:
        monkeypatch.setattr(config, "P_LIMIT_PIN_ESCAPE", replace(P9, **params))
    use("F9")
    arm = LeverArm(plant, hook)
    m = contact_rig(arm, plant.model)
    m._pin_joint_rate = lambda J, q, j, s, cmd: plant.demand(plant.x_of(q))
    m._pin_settle = lambda q_full, Rc, pc, posture, bias, P: [plant.model(q_full[:7], bias)] * len(P.settle_samples)
    m._pin_clearances = lambda checker, exclude, Q, finger, unknown: {}
    m._pin_self_distance = lambda q7, q_full: 0.025
    m._pin_jacobian = lambda q: None
    out = m._contact({"skill": "move_to_pose"}, np.eye(3), plant.goal, None)
    hold = [f["bias_rad"] for f in m.h.log.of("v9_f9_bias") if f["phase"] == "hold"]
    return out, arm, m, hold, float(np.linalg.norm(arm.eef_pose()[1] - plant.goal))


def test_f9_hold_bias_decays_and_releases(monkeypatch):
    """9 (DECISIONS D47): in hold, b <- clip(b + k r, 0, levels_rad[-1]) with r = inward(q_pred_nobias - q_meas), the
    residual of the last step (sent with b) against the contact predictor of the same command without F9's bias, and
    k = hold_residual_gain = 1: in F9_DESIGN 2.2's two-state model (e' = 0.717 e - 0.283 x, x = b - missed sag) the
    poles are 0.717 and 1 - 0.283 k, k = 1 the double root (fastest non-oscillating; 0.1 gives 0.972). The hold
    releases below 1 mrad (decayed) or on a command into the limit (v < -5 mrad/step: command_toward_limit). Closed loop
    through the real _contact (LeverPlant, missed sag 75 mrad, frees at 60): b converges to the missed sag without
    oscillation (monotone, never past it) and the hand arrives; the logged residual is the plant's one-step residual of
    the unbiased prediction; when the load is removed mid-hold, b decays monotonically and the hold releases (decayed).
    F9_DESIGN 2.5's law (hold_residual False: clip(b + 0.1 v, 0, L)) stays selectable and keeps its semantics."""
    k = P9.hold_residual_gain
    assert P9.hold_residual and k == 1.0
    pin = limit_pin.ContactPin(P9, LIMITS, "move_to_pose", True, None, lambda q, j: {})
    pin.phase, pin.level, pin.b, pin.j, pin.s = "hold", 1, 0.03, J5, -1.0
    pin.resid = 0.004
    assert pin.next_bias(0.01) == ("bias", approx(0.034))
    pin.resid = 0.5                                                 # clamp at the top level, not at L
    assert pin.next_bias(0.01) == ("bias", approx(P9.levels_rad[-1]))
    pin.resid = None                                                # no measurement: b kept
    assert pin.next_bias(0.5) == ("bias", approx(0.03))
    pin.resid = -0.0295
    assert pin.next_bias(0.01) == ("release", "decayed")
    pin.resid = 0.01
    assert pin.next_bias(-0.006) == ("release", "command_toward_limit")
    pin.phase = "armed"
    assert pin.next_bias(-0.006) == ("decline", None) and pin.next_bias(-0.004) == ("bias", 0.06)
    # the residual: measured after a biased step, inward(q_pred0 - q_meas) on the F9 joint; None after any other step
    pin.phase = "hold"
    q0 = MID.copy()
    q0[J5] = UPPER5 - 0.020
    pred0, after = q0.copy(), q0.copy()
    pred0[J5], after[J5] = UPPER5 - 0.025, UPPER5 - 0.021        # the model expected 5 mrad inward, the joint made 1
    pin.begin_step()
    pin.stage(0.03, {})
    pin.sent(0.02, q_pred0=pred0)
    pin.post_step(after, gap(after), gap(q0), np.zeros(7, bool), q0)
    assert pin.resid == approx(0.004)
    pin.begin_step()
    pin.post_step(after, gap(after), gap(after), np.zeros(7, bool), q0)
    assert pin.resid is None
    # F9_DESIGN 2.5's law, kept behind hold_residual False
    old = limit_pin.ContactPin(replace(P9, hold_residual=False), LIMITS, "move_to_pose", True, None,
                               lambda q, j: {})
    old.phase, old.level, old.b, old.j, old.resid = "hold", 1, 0.03, J5, 0.5
    assert old.next_bias(0.01) == ("bias", approx(0.031)) and old.next_bias(0.5) == ("bias", approx(0.06))
    old.b = 0.0012
    assert old.next_bias(-0.004) == ("release", "decayed")
    # the two-state model of the derivation: poles 1 - alpha (the joint) and 1 - k alpha (the bias error)
    lam = np.linalg.eigvals(np.array([[1.0 - ALPHA, -ALPHA], [0.0, 1.0 - k * ALPHA]]))
    assert np.allclose(np.sort(lam.real), [1.0 - ALPHA] * 2) and np.abs(lam.imag).max() == 0.0
    assert 1.0 - 0.1 * ALPHA == approx(0.972, abs=0.001)
    # closed loop, constant missed sag 75 mrad: freed at 60, b rises monotonically to 75 and never past it, arrives
    plant = LeverPlant(sag=0.075, cap=0.04)
    (ok, why, detail), arm, m, hold, err = lever_run(plant)
    assert (ok, why) == (True, "arrived") and err <= 0.002
    assert m.h.log.of("v9_f9_freed")[0]["bias_rad"] == approx(0.06)
    assert all(b1 >= b0 - 1e-9 for b0, b1 in zip(hold, hold[1:])) and max(hold) <= 0.075 + 1e-4
    assert hold[-1] == approx(0.075, abs=5e-4) and not m.h.log.of("v9_f9_released")
    # the logged residual is the plant's one-step residual of the unbiased prediction of the step before
    j, steps = plant.j, [k_ for k_, s in enumerate(arm.sent) if "q_bias" in s]
    ev = m.h.log.of("v9_f9_bias")
    assert len(ev) == len(steps)
    for i in range(1, len(ev)):
        k0 = steps[i - 1]
        want = -(plant.model(arm.states[k0], None)[j] - arm.states[k0 + 1][j])
        assert ev[i]["residual_rad"] == approx(round(want, 6), abs=2e-6) if ev[i]["phase"] == "hold" else \
            ev[i]["residual_rad"] is None
    # the load is removed three hold steps in: b decays monotonically from there and the hold releases (decayed)
    def unload(arm_):
        if len(arm_.states) > 1 and arm_.plant.x > 0.001:
            arm_.n_free = getattr(arm_, "n_free", 0) + 1
            if arm_.n_free > 3:
                arm_.plant.sag = 0.0

    plant = LeverPlant(sag=0.075, cap=0.04, G=0.8)
    (ok, why, detail), arm, m, hold, err = lever_run(plant, hook=unload)
    peak = hold.index(max(hold))
    assert peak <= 3 and all(b1 <= b0 + 1e-9 for b0, b1 in zip(hold[peak:], hold[peak + 1:]))
    rel = m.h.log.of("v9_f9_released")
    assert [r["reason"] for r in rel] == ["decayed"] and rel[0]["bias_rad"] < 2 * P9.release_bias_rad
    assert (ok, why) == (True, "arrived") and err <= 0.002


def test_f9_hold_residual_anti_windup(monkeypatch):
    """D47 (new): pure travel with no missed load keeps the hold bias near 0. ContactPin in hold on J6 (upper limit)
    with b = 2 mrad, the joint 50 mrad inside, a goal-directed travel demand of 30 mrad/step, the controller model
    exact (no missed load): the travel is in both terms of the residual, which is -0.283 b, so b only decays (never
    above its start) and the hold releases (decayed) by the fourth step. F9_DESIGN 2.5's command law (hold_residual
    False) integrates the same travel demand and b winds up to its clamp: the defect D47 removes."""
    j = 5

    def loop(P, level):
        plant = LeverPlant(j=j, sag=0.0, G=0.6, cap=0.03, stiction=0.0, x0=0.05)
        pin = limit_pin.ContactPin(P, LIMITS, "move_to_pose", True, None, lambda q, j_: {})
        pin.phase, pin.level, pin.j, pin.s, pin.b, pin.engaged = "hold", level, j, -1.0, 0.002, True
        pin.gap_j, pin.q_last = 0.05, plant.q7.copy()
        bs = []
        for _ in range(30):
            q = plant.q7.copy()
            prev = gap(q)
            pin.begin_step()
            act, b = pin.next_bias(plant.demand(plant.x))
            if act != "bias":
                return bs, (act, b)
            pin.stage(b, {})
            bias = np.zeros(7)
            bias[j] = pin.s * b
            pin.sent(prev[j], q_pred0=plant.model(q, None))
            applied = plant.applied(q, bias)
            after = plant.advance(q, bias)
            pin.post_step(after, gap(after), prev, np.zeros(7, bool), applied)
            assert pin.resid == approx(-ALPHA * b, abs=1e-9)
            bs.append(b)
        return bs, None

    bs, end = loop(P9, 2)
    assert end == ("release", "decayed") and len(bs) <= 3 and max(bs) <= 0.002 + 1e-12
    assert all(b1 < b0 for b0, b1 in zip(bs, bs[1:]))
    bs, end = loop(replace(P9, hold_residual=False), 0)                     # the command law: wind-up to L = 30
    assert end is None and max(bs) == approx(P9.levels_rad[0]) and bs.index(max(bs)) <= 10


def test_f9_hold_missed_sag_80_at_level_60_arrives(monkeypatch):
    """D47 (new): a missed sag of 80 mrad that the joint breaks away from at level 60 (J6, lever 0.27 m/rad): the
    residual hold carries b past the freeing level toward 80 mrad (clamped at 90) and the hand arrives within 2 mm.
    F9_DESIGN 2.5's law clamps the hold at L = 60 and stalls about lever x 20 mrad = 5.4 mm short (r3's 13 rows)."""
    (ok, why, detail), arm, m, hold, err = lever_run(LeverPlant(sag=0.080, cap=0.04))
    assert m.h.log.of("v9_f9_freed")[0]["bias_rad"] == approx(0.06)
    assert (ok, why) == (True, "arrived") and err <= 0.002 and detail["pin_escape"] == "freed"
    assert 0.06 < max(hold) <= P9.levels_rad[-1] and hold[-1] == approx(0.080, abs=1e-3)
    assert all(b1 >= b0 - 1e-9 for b0, b1 in zip(hold, hold[1:]))
    (ok, why, detail), arm, m, hold, err = lever_run(LeverPlant(sag=0.080, cap=0.04), monkeypatch, hold_residual=False)
    assert (ok, why) == (False, "segment_stall") and max(hold) == approx(0.06)
    assert err == approx(0.27 * 0.020, abs=3e-4)


def _gates(rows):
    """_pin_clearances stub: {group: values} for the 7 gate rows (now, one-step, settle x2, settle-nobias x2,
    one-step without F9's bias), the same with unknown space counted unless rows carries 'unknown'."""
    def clear(Q, unknown):
        src = rows.get("unknown", rows) if unknown else rows
        return {g: np.asarray(v, float) for g, v in src.items() if g != "unknown"}
    return clear


MM = 1e-3


@pytest.mark.parametrize("rows, refused, horizon", [
    ({"payload": MM * np.array([5.9, 3.8, 3.8, 3.8, 5.9, 5.9, 5.9])}, "payload", "one_step"),     # WoodSp 480-like
    ({"payload": MM * np.array([9.5, 6.2, 4.1, 4.1, 9.0, 9.0, 9.3])}, "payload", "settle"),       # WoodSp 584-like
    ({"payload": MM * np.array([-14.0, -17.6, -17.6, -17.6, -14.0, -14.0, -14.0])}, "payload", "one_step"),
    ({"payload": MM * np.full(7, -14.0)}, None, None),                       # apparent penetration, not deepened
    ({"arm": MM * np.full(7, -16.0)}, None, None),                           # elbow -16 mm, unchanged by J5
])
def test_f9_scene_gates(rows, refused, horizon):
    """10 (G1/G2): payload 5.9 -> 3.8 mm one step (refused, payload); one step 6.2 mm passes and the settle 4.1 mm is
    refused; a -14 mm apparent penetration deepened by 3.6 mm is refused; the same penetration without deepening and an
    unchanged -16 mm arm clearance pass."""
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0), clear=_gates(rows))
    ok, why, detail = _push(arm, m)
    if refused is None:
        assert not m.h.log.of("v9_f9_gate_refused") and m.h.log.of("v9_f9_bias")
    else:
        assert (ok, why, detail["pin_refused_by"], detail["pin_escape"]) == (False, "joint_limit", refused, "refused")
        (ref,) = m.h.log.of("v9_f9_gate_refused")
        assert ref["gate"] == refused and ref["horizon"] == horizon and biases(arm) == [None]


def _g0_rig(phase, flags=("F9",), coast_hides=False):
    """G0 rigs. armed: pull 10 mrad, load 20 N*m; the arm clearance falls with inward J5 motion (0.128 mm per mrad
    from 6.0 mm) and rises 0.15 mm with the hand command, so the biased step (4.65 mm) beats its own biased coast
    (4.5 mm) but not q_zero_home (5.59 mm). hold: pull 2 mrad, load 8 N*m (30 mrad frees J5); the arm clearance drops
    to 3.5 mm once J5 is >= 12 mrad inward, which only the first hold step's biased prediction reaches."""
    if phase == "armed":
        plant = PullPlant(_pinned(), pull=0.010, load=20.0)
        q_ref = _pinned()

        def predictor(q, posture, bias=None):
            def predict(displacement):
                out = plant.model(q, bias)
                out[0] += 0.03 * float(np.asarray(displacement)[0])
                return out
            predict.posture_gain = np.zeros((7, 7))
            return predict

        clear = lambda q7: 0.006 - 0.1283 * inward5(q7) + 1.0 * (q7[0] - q_ref[0])
        arm, m = pin_rig(plant, flags, arm_clear=clear, predictor=predictor)
    else:
        plant = PullPlant(_pinned(), pull=0.002, load=8.0)
        arm, m = pin_rig(plant, flags, arm_clear=lambda q7: 0.006 if inward5(q7) < 0.012 else 0.0035)
    calls = {"recovery": 0, "legacy": 0}
    real_brake = m._brake_posture

    def brake_spy(*a, **k):
        if "moving" not in k:
            calls["legacy"] += 1
        return real_brake(*a, **k)

    def recovery(*a, **k):
        calls["recovery"] += 1
        return None

    m._brake_posture, m._recovery_step = brake_spy, recovery
    if coast_hides:
        def biased_coast(q_full, limits, prev_gap, base, q_bias, moving):
            pin = m._f9_pin                  # the coast with this step's F9 bias: what O8 rules out
            b = np.zeros(7) if q_bias is None else np.array(q_bias, float)
            b[pin.j] += pin.s * pin.P.levels_rad[pin.level]
            return {"q_zero": m._contact_predictor(q_full, base, b)(np.zeros(6))}
        m._f7_compose = biased_coast
    return arm, m, calls


def test_f9_g0_refuses_without_retry_or_recovery():
    """10 (G0): check_obstacle's detail on a biased step: armed -> the deferred stop (joint_limit, pin_refused_by
    obstacle, no biased step sent); hold -> obstacle_clearance with the pin fields after the freeing step. Neither
    _recovery_step nor v8's legacy brake retry runs on a biased step."""
    arm, m, calls = _g0_rig("armed")
    ok, why, detail = _push(arm, m)
    assert (ok, why, detail["pin_refused_by"], detail["pin_escape"]) == (False, "joint_limit", "obstacle", "refused")
    assert biases(arm) == [None] and calls == {"recovery": 0, "legacy": 0}
    (ref,) = m.h.log.of("v9_f9_gate_refused")
    assert ref["gate"] == "obstacle_preview" and ref["refused_by"] == "obstacle" and not m.h.log.of("v9_f9_bias")
    arm, m, calls = _g0_rig("hold")
    ok, why, detail = _push(arm, m)
    assert (ok, why) == (False, "obstacle_clearance") and detail["body"] == "arm"
    assert detail["pin_escape"] == "freed" and detail["pinned_joint"] == 5
    assert biases(arm) == [None, 0.03] and calls == {"recovery": 0, "legacy": 0}
    assert m.h.log.of("v9_f9_gate_refused")[-1]["refused_by"] == "obstacle"


def test_f9_g0_uses_home_coast():
    """29 (O8): the biased step's own J5 motion lowers the arm clearance to 4.65 mm, 0.15 mm better than its biased
    coast (4.5 mm): judged against q_zero_home (5.59 mm, the coast without F9's bias) it is refused; judged against the
    biased coast (what _coast_baseline would hide it behind) the same bias would have been sent."""
    arm, m, _ = _g0_rig("armed")
    assert _push(arm, m)[2]["pin_refused_by"] == "obstacle" and biases(arm) == [None]
    arm, m, _ = _g0_rig("armed", coast_hides=True)
    _push(arm, m)
    assert biases(arm)[:2] == [None, 0.03] and m.h.log.of("v9_f9_bias")


def test_f9_bias_logged_only_when_sent():
    """27 (O7): a bias refused at L15 logs v9_f9_gate_refused (refused_by obstacle) and no v9_f9_bias; every
    v9_f9_bias is followed by a step carrying that bias."""
    arm, m, _ = _g0_rig("armed")
    _push(arm, m)
    assert m.h.log.of("v9_f9_gate_refused") and not m.h.log.of("v9_f9_bias")
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0))
    steps, log = [], m.h.log
    rec = log.__class__.__call__

    def logged(self, event, **fields):
        steps.append((event, arm.steps))
        rec(self, event, **fields)

    m.h.log = type("L", (Log,), {"__call__": logged})(log)
    _push(arm, m)
    for event, s in steps:
        if event == "v9_f9_bias":
            assert "q_bias" in arm.sent[s]


def test_f9_declines_command_driving_into_limit():
    """11: v_j = -6 mrad/step at the pin: pin_escape declined, the robot steps of v8 (1), v8's detail plus the pin
    fields, v9_f9_stop reason declined; v_j = -2 mrad/step: the escalation proceeds."""
    arm8, m8 = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0), ())
    v8 = _push(arm8, m8)
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0), v_j=-0.006)
    ok, why, detail = _push(arm, m)
    assert (ok, why) == v8[:2] and arm.steps == arm8.steps == 1
    assert {k: detail[k] for k in v8[2]} == v8[2] and detail["pin_escape"] == "declined"
    (st,) = m.h.log.of("v9_f9_stop")
    assert st["reason"] == "declined" and st["v_j_rad"] == approx(-0.006) and st["decision"] == "stopped"
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0), v_j=-0.002)
    _push(arm, m)
    assert biases(arm)[1] == 0.03


def test_f9_exhausted_and_worsened():
    """12: load 60 N*m (sag 150 mrad): 30, 60 and 90 mrad all fail -> after 4 steps not_freed, pin_max_bias_rad 0.09,
    2 escalate events, v9_f9_stop exhausted; a stop that creeps 0.2 mrad/step deeper stops with worsened."""
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=60.0))
    ok, why, detail = _push(arm, m)
    assert (ok, why, arm.steps) == (False, "joint_limit", 4) and biases(arm) == [None, 0.03, 0.06, 0.09]
    assert detail["pin_escape"] == "not_freed" and detail["pin_max_bias_rad"] == approx(0.09)
    assert len(m.h.log.of("v9_f9_escalate")) == 2 and m.h.log.of("v9_f9_stop")[0]["reason"] == "exhausted"
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=60.0, creep=-0.0002))
    ok, why, detail = _push(arm, m)
    assert (ok, why, arm.steps) == (False, "joint_limit", 2) and m.h.log.of("v9_f9_stop")[0]["reason"] == "worsened"


def test_f9_sag_trigger():
    """13 (D7): J5 at 4 mrad moving outward (load 8 N*m against a 10 mrad inward pull: 2.8 mrad/step) is armed (kind
    sag) with trigger_margin_rad 0.010 and is v8's stop with 0.001; without evidence (applied 0.1 mrad inward, T1
    487-like) it is v8's stop."""
    q = MID.copy()
    q[J5] = UPPER5 - 0.004
    arm, m = pin_rig(PullPlant(q, pull=0.010, load=8.0))
    _push(arm, m)
    pin = m.h.log.of("v9_f9_pin")[0]
    assert pin["kind"] == "sag" and pin["margin_rad"] == approx(0.004 - 0.0028, abs=2e-4) and biases(arm)[1] == 0.03
    saved = config.P_LIMIT_PIN_ESCAPE
    try:
        config.P_LIMIT_PIN_ESCAPE = replace(saved, trigger_margin_rad=0.001)
        arm, m = pin_rig(PullPlant(q, pull=0.010, load=8.0))
        assert _push(arm, m)[:2] == (False, "joint_limit") and arm.steps == 1 and not f9_events(m.h.log)
    finally:
        config.P_LIMIT_PIN_ESCAPE = saved
    plant = PullPlant(q, pull=0.010, load=8.0)
    arm, m = pin_rig(plant)
    arm._advance = lambda q7, bias: (setattr(arm, "last_q_applied", plant.advance(q7, bias) + np.r_[
        0, 0, 0, 0, -0.0001, 0, 0]), arm.last_q_applied - np.r_[0, 0, 0, 0, -0.0001, 0, 0])[1]
    arm.advance = arm._advance
    assert _push(arm, m)[:2] == (False, "joint_limit") and arm.steps == 1 and not f9_events(m.h.log)


def _wait(arm, m, steps, skill="wait"):
    R, p = arm.eef_pose()
    cand = {"skill": "wait", "max_steps": steps} if skill == "wait" else {"skill": "set_gripper", "gripper": "open"}
    return m._contact(cand, R, p, None)


def test_f9_nonmoving_static_waiver():
    """14: a wait at -0.3 mrad: v8 stops after 1 step; F9 reaches wait_elapsed with static waivers; creeping deeper by
    0.08 mrad/step (> 0.6 mrad in total) or more than 30 steps gives waiver_expired; a set_gripper open at the pin runs
    to stable_gap."""
    arm, m = pin_rig(PullPlant(_pinned(), load=20.0), ())
    assert _wait(arm, m, 10)[:2] == (False, "joint_limit") and arm.steps == 1
    arm, m = pin_rig(PullPlant(_pinned(), load=20.0))
    ok, why, detail = _wait(arm, m, 10)
    assert (ok, why, arm.steps) == (True, "wait_elapsed", 10) and detail["pin_escape"] == "waived"
    w = m.h.log.of("v9_f9_waiver")
    assert len(w) == 10 and all(e["kind"] == "static" and e["v8_would_stop"] for e in w)
    assert m.h.log.of("v9_f9_pin")[0]["phase"] == "static" and not m.h.log.of("v9_f9_bias")
    arm, m = pin_rig(PullPlant(_pinned(), load=20.0, creep=-0.00008))
    ok, why, detail = _wait(arm, m, 40)
    assert (ok, why) == (False, "joint_limit") and m.h.log.of("v9_f9_stop")[0]["reason"] == "waiver_expired"
    assert 8 <= arm.steps <= 10
    arm, m = pin_rig(PullPlant(_pinned(), load=20.0))
    ok, why, _ = _wait(arm, m, 40)
    assert (ok, why, arm.steps) == (False, "joint_limit", 31) and len(m.h.log.of("v9_f9_waiver")) == 30
    arm, m = pin_rig(PullPlant(_pinned(), load=20.0))
    m._gap_event = lambda opening: m.gaps.append(opening) or None
    ok, why, _ = _wait(arm, m, 0, skill="set_gripper")
    assert (ok, why) == (True, "stable_gap") and m.h.log.of("v9_f9_waiver")


# ============================================================================================ 15-18: real-robot parts
def _static_robot(q7):
    rm = DroidRobotModel()
    plant = StaticPlant(q7)
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.model, rb.env, rb.robot = rm, plant, plant
    rb._arm_jidx, rb._finger_jidx = list(range(7)), 7
    rb.device, rb.grip_cmd, rb.steps, rb.on_step = "cpu", -1.0, 0, None
    rb._init_controller()
    cm = DroidControllerModel(rm)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb, m.h = rb, SimpleNamespace(cm=cm, rm=rm)
    return rm, cm, rb, plant, m


# T1 WhiteMugsInBin step 478 (robolab120_full_t1_seed0; REPLAY_MAP: HDF5 row 476 is the state before the action of step
# 478, actions row 475 the previous applied target): J5 0.24 mrad past its upper limit, the only braking joint
T1_478_Q7 = [0.05161358416080475, -0.17072193324565887, 0.2696114778518677, -2.403566598892212, 2.897542953491211,
             2.2105212211608887, -1.0196151733398438]
T1_478_QD = [0.030932866036891937, 0.017552001401782036, -0.03528990224003792, -0.01583724282681942,
             0.051583897322416306, -0.1995268315076828, -0.18460457026958466]
T1_478_POSTURE = [0.055675655603408813, -0.17124702036380768, 0.2668185830116272, -2.399746894836426,
                  2.8567514419555664, 2.233062744140625, -0.9954593181610107]


def test_f9_excludes_pinned_joint_from_brake_posture():
    """15: the brake_swing.py setup (StaticPlant, the real DroidSimRobot, _contact_predictor and _brake_posture) at T1
    WhiteMugsInBin step 478: v8's brake posture swings J1/J3 by > 0.1 rad (posture) and commands them ~0.35 rad (the
    logged +349 / -344 mrad); with F9 active L6 empties the brake mask, so _contact_run's posture_step is posture_base
    and the command moves J1/J3 by < 2 mrad. L6's flag is v8's emergency term on the full mask."""
    use("F0", "F1", "F2", "F3", "F4", "F5", "P1", "T1", "F9")      # brake_swing.py ran with T1's flags
    rm, cm, rb, plant, m = _static_robot(np.asarray(T1_478_Q7))
    rb.max_steps = None
    plant.data.joint_vel[0, :7] = T1_478_QD
    rb.posture = np.asarray(T1_478_POSTURE).copy()
    lim = rm.limits[:7]
    q_full = rb.q()
    q_before = q_full[:7]
    prev_gap = gap(q_before)
    assert prev_gap[J5] == approx(-0.00024, abs=1e-5)
    posture_base = np.clip(rb.posture, lim[:, 0] + 0.15, lim[:, 1] - 0.15)
    predict = m._contact_predictor(q_full, posture_base)
    q_zero = predict(np.zeros(6))
    zero_gap = np.minimum(q_zero - lim[:, 0], lim[:, 1] - q_zero)
    brake = (prev_gap < 0.04) | (zero_gap < 0.015)
    assert np.flatnonzero(brake).tolist() == [J5]
    v8_step = m._brake_posture(q_before, lim, posture_base, brake, predict, q_zero, moving=True)
    assert np.abs(v8_step - posture_base)[[0, 2]].min() > 0.1
    pin = limit_pin.ContactPin(P9, lim, "move_to_pose", True, None, lambda q, j: {})
    pin.phase, pin.j = "armed", J5
    flag, brake9 = pin.l6(brake, prev_gap, zero_gap)
    assert not brake9.any() and flag == bool(((prev_gap < 0.010) & (zero_gap < 0.0)).any())
    R, p = rb.eef_pose()
    moved = {}
    for name, posture in (("f9", posture_base), ("v8", v8_step)):   # brake_swing.py's order
        plant.actions.clear()
        rb.step(R, p, posture=posture)
        moved[name] = plant.actions[-1][:7] - q_before
    assert np.abs(moved["v8"][[0, 2]]).min() > 0.3 and np.abs(moved["f9"][[0, 2]]).max() < 0.002


def test_f9_bias_reaches_the_real_command():
    """16: DroidSimRobot.step(q_bias = F5 + F9) sends the unbiased action plus the bias on J5 only; the contact predictor
    with that bias equals predict_joint_step on the sent action."""
    rm, cm, rb, plant, m = _static_robot(DroidRobotModel().init_q7.copy())
    lim = rm.limits[:7]
    q7 = rb.q()[:7].copy()
    q7[J5] = lim[J5, 1] + 0.00025
    plant.data.joint_pos[0, :7] = q7
    q, posture = rb.q(), rb.posture.copy()
    R0, p0 = rb.eef_pose()
    bias = np.zeros(7)
    bias[J5] = -(config.P_F5.inward_bias_rad + 0.03)
    biased = m._contact_predictor(q, posture, bias)(np.zeros(6))
    rb.step(R0, p0, posture=posture)
    rb.step(R0, p0, posture=posture, q_bias=bias)
    plain, sent = plant.actions[0][:7], plant.actions[1][:7]
    np.testing.assert_allclose(sent - plain, bias, atol=1e-6)
    np.testing.assert_allclose(cm.predict_joint_step(q[:7], np.zeros(7), sent)[0], biased, atol=1e-6)


class _DetRobot:
    """ContactDetector robot: the joints follow the controller model's one-step prediction of the applied target,
    except `stuck` joints, which stay where they are (a pinned J5 at its stop, a blocked J2)."""

    def __init__(self, cm, q7, cmd_offset, stuck):
        self.cm, self.qv, self.qd = cm, np.r_[q7, 0.04, -0.04], np.zeros(7)
        self.cmd_offset, self.stuck, self.accepted = np.asarray(cmd_offset, float), list(stuck), 0
        self.last_goal = (np.eye(3), np.zeros(3))
        self.last_q_applied = self.qv[:7].copy()
        self.last_tau_load = None

    def q(self):
        return self.qv.copy()

    def joint_vel(self):
        return np.r_[self.qd, 0.0, 0.0]

    def step(self):
        self.last_q_applied = self.qv[:7] + self.cmd_offset
        q1, qd1 = self.cm.predict_joint_step(self.qv[:7], self.qd, self.last_q_applied)
        for j in self.stuck:
            q1[j], qd1[j] = self.qv[j], 0.0
        self.qv[:7], self.qd = q1, qd1

    def accept_free_motion_step(self):
        self.accepted += 1


def test_f9_detector_holds_pinned_joints():
    """17: a pinned J5 under an inward command (the plan's feed-forward, 60 mrad) while the other joints track: with
    hold_pinned the residual stays ~0 and nothing hits in 4 steps (no load sample is committed while J5 is held);
    without the hold the detector hits within 3 steps. A blocked J2 still hits with the hold."""
    rm = DroidRobotModel()
    cm = DroidControllerModel(rm)
    lim = rm.limits[:7]
    q0 = rm.init_q7.copy()
    q0[J5] = lim[J5, 1] + 0.0003
    off = np.zeros(7)
    off[J5] = -0.06
    off[0] = 0.004
    P0 = np.zeros(7, bool)
    P0[J5] = True
    for hold, stuck, want_hit in ((True, [J5], False), (False, [J5], True), (True, [J5, 1], True)):
        det = ContactDetector(cm)
        g = det.guard("contact", hold_pinned=(P0, P9.pinned_rad)) if hold else det.guard("contact")
        off_j = off.copy()
        if 1 in stuck:
            off_j[1] = 0.03
        robot = _DetRobot(cm, q0, off_j, stuck)
        hits = []
        g(robot, None, None, 0)
        for k in range(4):
            robot.step()
            hits.append(g(robot, None, None, k + 1))
        if want_hit:
            assert "contact" in hits[:3], (hold, stuck, hits)
        else:
            assert hits == [None] * 4 and abs(det.last["err"]) < 2e-4 and robot.accepted == 0


class _F2Spy:
    """contact_leash.F2Contact stand-in recording the (step, df) of every sense() call; free motion otherwise."""
    log = []

    def __init__(self, cm, entry_p, chord_len, arm=None):
        self.touch, self.f_corr = False, 0.0

    def sense(self, q, qd, J, df):
        _F2Spy.log.append(np.asarray(df, float).copy())
        return 0

    def band(self, on):
        pass

    def free_lead(self, p, pg, dp, ep, direction):
        return 0.005

    def commanded(self, *a):
        pass

    def after_step(self, *a):
        pass


def _drive_rig(monkeypatch, extra=None, **plant):
    """F2 + F9 on a load-pinned J5 whose wrist force is the observer's reading of the drive torques kp (applied - q)
    through a fixed well-conditioned Jacobian (O3/O4's map), plus extra(arm) N."""
    rng = np.random.default_rng(3)
    J = 3.0 * np.linalg.qr(rng.normal(size=(7, 7)))[0][:6]

    def wrench(arm):
        tau = JOINT_STIFFNESS * (np.asarray(arm.last_q_applied) - arm.q7)
        f = np.linalg.solve(J @ J.T + limit_pin.OBSERVER_LAM ** 2 * np.eye(6), J @ tau)[:3]
        return f + (np.zeros(3) if extra is None else extra(arm))

    _F2Spy.log = []
    monkeypatch.setattr(contact_leash, "F2Contact", _F2Spy)
    arm, m = pin_rig(PullPlant(_pinned(), **plant), ("F2", "F9"), jac=lambda q: J, wrench=wrench)
    return arm, m, J


def test_f9_contact_band_frozen_while_armed(monkeypatch):
    """18: the drive torque of each escalation reads as a hand force (the observer's map of kp x the applied offset:
    several N per 10 mrad); while armed the contact sensing block (F2's sense / v8's band count) does not run, so
    contact_steps keeps its value; after freeing the force reference is re-referenced (df ~ 0)."""
    arm, m, _ = _drive_rig(monkeypatch, pull=0.010, load=20.0)
    _push(arm, m)
    armed = sum(1 for f in m.h.log.of("v9_f9_bias") if f["phase"] == "armed")   # loop heads with the pin armed
    assert armed == 2 and len(_F2Spy.log) == arm.steps + 1 - armed
    assert np.linalg.norm(_F2Spy.log[0]) < 1e-9 and np.linalg.norm(_F2Spy.log[1]) < 0.5


def test_f9_narrow_rebase(monkeypatch):
    """25 (O4): freeing in free space leaves force0 within 0.5 N of the measured force (the freed joint's own
    drive-torque wrench change is added); a 5 N external force present from the freeing step on is not absorbed (df
    keeps it); O3's drive_wrench_N is logged on v9_f9_pin."""
    arm, m, J = _drive_rig(monkeypatch, pull=0.010, load=20.0)
    _push(arm, m)
    assert np.linalg.norm(_F2Spy.log[1]) < 0.5
    pin = m.h.log.of("v9_f9_pin")[0]
    want = np.linalg.norm(limit_pin.drive_wrench(J, J5, JOINT_STIFFNESS * 0.0113)[:3])
    assert pin["drive_wrench_N"] == approx(want, abs=2e-3) and pin["onset_dforce_N"] is not None
    ext = np.array([5.0, 0.0, 0.0])
    arm, m, J = _drive_rig(monkeypatch, extra=lambda a: ext if a.steps >= 3 else np.zeros(3), pull=0.010, load=20.0)
    _push(arm, m)
    assert names(m.h.log).count("v9_f9_freed") == 1
    np.testing.assert_allclose(_F2Spy.log[1], ext, atol=0.5)


# ============================================================================================ 19, 20, 22, 24, 26, 28
def test_f9_feedback_fields():
    """19: contact fields are top-level scalars that survive _stop_details; a transit StageFailure promotes exactly the
    PLAN 1.6 keys from shape 1, shapes 2 and 3 come back as copies and exc.info is never mutated; StepGuard's transit
    feedback names a pinned-start joint still at its stop; instructions() and _capabilities() are unchanged with F9 on
    (prompt_addendum False), and the addendum is appended last only with prompt_addendum True, with the params'
    numbers."""
    from reham_robolab.protocol import (CHASSIS_FEEDBACK_FIELDS, LIMIT_PIN_ESCAPE_ADDENDUM, ReHAMProtocol,
                                        _limit_pin_escape_addendum, instructions)
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=60.0))
    _, _, detail = _push(arm, m)
    keys = ("pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape", "pin_max_bias_rad")
    stop = _stop_details(detail)
    assert all(k in stop and stop[k] == detail[k] for k in keys) and detail["pinned_limit"] == "upper"
    assert all(k in CHASSIS_FEEDBACK_FIELDS and CHASSIS_FEEDBACK_FIELDS[k][0] == "limit_pin_escape"
               for k in keys + ("pin_refused_by", "pinned_start", "start_margin_rad", "pin_reason", "joint"))
    shape1 = {"request": "0007", "detail": {"group": "joint_limit", "joint": 5, "pinned_start": True,
                                            "start_margin_rad": -0.0003, "pin_reason": "grace_expired",
                                            "pin": "joint 5 pinned", "pinned_joint": 5, "pinned_limit": "upper",
                                            "pinned_margin_rad": -0.0003, "pin_escape": "still_pinned",
                                            "clearance": -0.0013}}
    frozen = json.dumps(shape1, sort_keys=True)
    out = _promote_pin_fields(shape1)
    assert json.dumps(shape1, sort_keys=True) == frozen
    assert set(out) - set(shape1) == {"pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape",
                                      "joint", "pinned_start", "start_margin_rad", "pin_reason"}
    for shape in ({"quote": "q", "segment": 2, "terms": ["arm"]}, {"measured_gap_mm": 3.1}):
        res = _promote_pin_fields(shape)
        assert res == shape and res is not shape
    start = _pinned()
    g, _ = guard_rig(start, pinned_plan(-0.0003))
    _run_checks(g, [start] * 5)
    assert g.f9_feedback() == {"pin": "joint 5 pinned", "pinned_joint": 5, "pinned_limit": "upper",
                               "pinned_margin_rad": approx(-0.0003), "pin_escape": "still_pinned"}
    proto = ReHAMProtocol.__new__(ReHAMProtocol)
    config.configure("full")
    base = instructions(), json.dumps(proto._capabilities(), sort_keys=True)
    for extra in (("F9",), ("F7", "F8", "F9")):
        config.configure("v9", config.MODES["full"][1] + extra)
        assert (instructions(), json.dumps(proto._capabilities(), sort_keys=True)) == base
    saved = config.P_LIMIT_PIN_ESCAPE
    try:
        config.P_LIMIT_PIN_ESCAPE = replace(saved, prompt_addendum=True)
        assert instructions() == base[0] + LIMIT_PIN_ESCAPE_ADDENDUM
        config.P_LIMIT_PIN_ESCAPE = replace(saved, prompt_addendum=True, levels_rad=(0.02, 0.04, 0.05), grace_steps=3)
        text = instructions()
        assert text.endswith(_limit_pin_escape_addendum(config.P_LIMIT_PIN_ESCAPE))
        assert "0.020, then 0.040, then 0.050 rad" in text and "up to 3 steps" in text and "not_freed (0.050" in text
        config.configure("full")
        assert instructions() == base[0]
    finally:
        config.P_LIMIT_PIN_ESCAPE = saved


SCHEMA = {  # F9_DESIGN 2.6 + PLAN step 3 (decision, v8_would_stop on allowed / relieved, n, O3, O2/O5/O7 refused_by)
    "v9_f9_start_relief": ("allowed", {"request_id", "n", "joints", "margin_rad", "v8_need_rad", "floor_rad",
                                       "start_margin_rad", "self_distance_m", "self_distance_start_m", "v8_would_stop"}),
    "v9_f9_start_freed": ("relieved", {"request_id", "n", "joint", "margin_rad", "start_margin_rad", "v8_would_stop"}),
    "v9_f9_start_stop": ("stopped", {"request_id", "n", "joint", "reason", "margin_rad", "floor_rad", "v8_need_rad",
                                     "start_margin_rad", "self_distance_m", "self_distance_start_m"}),
    "v9_f9_pin": ("info", {"skill", "joint", "kind", "margin_rad", "previous_margin_rad", "applied_inward_rad",
                           "gain_rad", "episode", "phase", "onset_dforce_N", "drive_wrench_N"}),
    "v9_f9_bias": ("allowed", {"skill", "joint", "phase", "level_rad", "bias_rad", "v_j_rad",
                               "nominal_pred_margin_rad", "pred_margin_rad", "clear_now_m", "clear_one_step_m",
                               "clear_settle_m", "clear_settle_nobias_m", "self_now_m", "self_one_step_m",
                               "self_settle_m", "hand_shift_settle_m", "v8_would_stop"}),
    "v9_f9_escalate": ("escalated", {"joint", "from_rad", "to_rad", "margin_rad", "previous_margin_rad", "gain_rad"}),
    "v9_f9_freed": ("relieved", {"joint", "bias_rad", "margin_rad", "gain_rad", "biased_steps", "episode",
                                 "v8_would_stop"}),
    "v9_f9_hold": ("scaled", {"joint", "bias_from_rad", "bias_to_rad", "v_j_rad", "margin_rad"}),
    "v9_f9_released": ("relieved", {"joint", "reason", "bias_rad", "margin_rad", "v8_would_stop"}),
    "v9_f9_waiver": ("allowed", {"skill", "joint", "kind", "margin_rad", "previous_margin_rad", "v8_would_stop"}),
    "v9_f9_gate_refused": ("stopped", {"joint", "gate", "horizon", "value_m", "need_m", "reference_m", "level_rad",
                                       "bias_rad", "phase", "refused_by"}),
    "v9_f9_stop": ("stopped", {"skill", "joint", "reason", "margin_rad", "max_bias_rad", "biased_steps", "episode",
                               "v_j_rad"}),
    "v9_f9_segment": ("info", {"joint", "outcome", "reason", "max_bias_rad", "biased_steps", "episodes"}),
}
PRE = {"v9_f9_bias", "v9_f9_gate_refused", "v9_f9_hold", "v9_f9_released", "v9_f9_escalate"}


def _harness_log(arm):
    from reham_robolab.reham import ReHAMHarness
    h = ReHAMHarness.__new__(ReHAMHarness)
    h.t0, h.rb, h._events = 0.0, arm, io.StringIO()
    return h


def test_f9_event_schema():
    """20: every F9 event of the rig runs (PE-12 relief / freed / stop; pin, bias, escalate, freed, hold, released,
    waiver, gate_refused, stop, segment) carries its schema fields and its decision, v8_would_stop on allowed and
    relieved events (true on start_relief, bias and waiver), no reserved key replaced (h.switch_log_errors empty), and
    rec["step"] == rb.steps at log time; contact margins are signed (negative past the limit) and margin_rad is the
    margin of the state q9(step) of the event's joint (pre- and post-step alike)."""
    seen = {}
    start = _pinned()
    g, log = guard_rig(start, pinned_plan(-0.0003))
    _run_checks(g, [start, start, at_margin(0.006), at_margin(0.0005)])
    g2, log2 = guard_rig(start, pinned_plan(-0.0003))
    _run_checks(g2, [start] * 5)
    for name, f in list(log) + list(log2):
        seen.setdefault(name, []).append(f)
    runs = [dict(plant=dict(pull=0.010, load=20.0)), dict(plant=dict(pull=0.010, load=60.0)),
            dict(plant=dict(pull=0.010, load=20.0), v_j=-0.006),
            dict(plant=dict(pull=0.010, load=20.0), v_j=lambda q: 0.02 if inward5(q) < 0.015 else -0.03, dx=0.06),
            dict(plant=dict(pull=0.010, load=20.0), v_j=lambda q: 0.02 if inward5(q) < 0.004 else -0.004, dx=0.06),
            dict(plant=dict(pull=0.010, load=20.0), self_d=lambda q7: 0.0155 - 0.3 * inward5(q7))]
    for run in runs:
        plant = PullPlant(_pinned(), **run["plant"])
        arm, m = pin_rig(plant, v_j=run.get("v_j", 0.02), self_d=run.get("self_d"))
        h = _harness_log(arm)
        h.rm, h.cm, h.held = m.h.rm, m.h.cm, None
        m.h = h
        _push(arm, m, dx=run.get("dx", 0.02))
        assert getattr(h, "switch_log_errors", None) is None
        states = arm.states
        for rec in map(json.loads, h._events.getvalue().splitlines()):
            name = rec["event"]
            if not name.startswith("v9_f9_"):
                continue
            seen.setdefault(name, []).append(rec)
            s = rec["step"]
            if "margin_rad" in rec and rec.get("joint") and isinstance(rec["margin_rad"], float):
                assert rec["margin_rad"] == approx(gap(states[s])[rec["joint"] - 1], abs=2e-6), rec
            if "previous_margin_rad" in rec and name not in PRE:
                assert rec["previous_margin_rad"] == approx(gap(states[s - 1])[rec["joint"] - 1], abs=2e-6), rec
    arm, m = pin_rig(PullPlant(_pinned(), load=20.0))
    _wait(arm, m, 3)
    for name, f in m.h.log:
        seen.setdefault(name, []).append(f)
    for name, (decision, fields) in SCHEMA.items():
        assert name in seen, name
        for f in seen[name]:
            assert f["decision"] == decision and fields <= set(f), (name, fields - set(f))
            assert not {"t_kw", "step_kw", "event_kw"} & set(f)
            if decision in ("allowed", "relieved"):
                assert isinstance(f["v8_would_stop"], bool)
            if name in ("v9_f9_start_relief", "v9_f9_bias", "v9_f9_waiver"):
                assert f["v8_would_stop"] is True
    assert any(f["margin_rad"] < 0 for f in seen["v9_f9_pin"])
    assert {f["refused_by"] for f in seen["v9_f9_gate_refused"]} == {"self_clearance"}


class _FakeF7:
    """SegmentGuard stand-in: start() allows, preview() returns the scripted verdicts and records (q_pred, coast),
    stop() logs v9_f7_stopped with f9_biased, measured() allows."""

    def __init__(self, verdicts, log):
        self.P = SimpleNamespace(relief_rad=0.0, min_scale=0.25)
        self.verdicts, self.log, self.calls = list(verdicts), log, []
        self.d_pred, self.d_plain, self.last, self.relief_skip = 0.003, 0.004, {}, None

    def start(self, q, finger):
        return None

    def preview(self, q_full, q_pred, coast, relief_rad=0.0):
        self.calls.append((np.asarray(q_pred, float).copy(), np.asarray(coast, float).copy()))
        return self.verdicts.pop(0) if self.verdicts else "clear"

    def keep(self):
        return None

    def put(self, x):
        pass

    def stop(self, verdict, f9_biased=False):
        self.log("v9_f7_stopped", decision="stopped", kind=verdict, f9_biased=bool(f9_biased))
        return verdict

    def measured(self, q):
        return None


def _f7_rig(flags, verdicts, plant_kw, gain=True):
    plant = PullPlant(_pinned(), **plant_kw)
    arm, m = pin_rig(plant, flags)
    f7 = _FakeF7(verdicts, m.h.log)
    m._f7_guard = lambda skill: f7
    m._f7_feedback = lambda f, q, stop, d_pred=None: {"self_stop": stop}
    m._f7_resid = SimpleNamespace(update=lambda *a, **k: None)
    seen = {"search": 0, "brakes": []}
    if gain:
        base_pred = m._contact_predictor

        def predictor(q, posture, bias=None):
            p = base_pred(q, posture, bias)
            G = np.zeros((7, 7))
            G[J5, 0] = G[J5, 2] = 0.1               # J5's coast moves with the J1/J3 posture: v8's brake swings them
            p.posture_gain = G
            return p

        m._contact_predictor = predictor
    real_brake = m._brake_posture

    def brake_spy(*a, **k):
        seen["brakes"].append(np.asarray(a[3], bool).copy())
        return real_brake(*a, **k)

    def search(*a, **k):
        seen["search"] += 1
        raise RuntimeError("D32 brake search reached")

    m._brake_posture, m._f7_brake_search = brake_spy, search
    return arm, m, f7, seen


def test_f7_stops_f9_biased_step():
    """22 (R2, F7 and F9 on): a biased step with an enter_zone verdict stops (robot_self_collision, v9_f7_stopped
    f9_biased true) and F9 logs v9_f9_gate_refused refused_by f7; no v9_f9_bias, no biased command sent, no scaling."""
    arm, m, f7, seen = _f7_rig(("F7", "F9"), ["clear", "enter_zone"], dict(pull=0.010, load=20.0), gain=False)
    ok, why, detail = _push(arm, m)
    assert (ok, why) == (False, "robot_self_collision") and detail["pin_refused_by"] == "f7"
    (st,) = m.h.log.of("v9_f7_stopped")
    assert st["f9_biased"] is True and st["kind"] == "enter_zone"
    (ref,) = m.h.log.of("v9_f9_gate_refused")
    assert ref["refused_by"] == "f7" and not m.h.log.of("v9_f9_bias") and biases(arm) == [None]
    assert seen["search"] == 0


def test_f9_composes_with_f7_brake_scaling():
    """F7 + F9 composition (task; PLAN R1, R2, R5, R8, DECISIONS D27, D32): the pinned J5 is v8's braking joint and its
    brake posture differs from posture_base, so with F7 alone an enter_zone verdict reaches D32's brake search. With F7
    and F9 on: before F9 arms (step 1) F7 behaves as alone (D32 reached); once armed, L6 drops J5 from the brake mask,
    the biased step is sent with posture_base (nothing for D32 to scale), F7 judges it against the plain coast
    (posture_home, no brake, no F9 bias: D27.1), and an enter_zone verdict on it stops (R2: no D32 search, no hand
    scaling, refused_by f7); q_zero_home (R8) alone composes v8's brake with J5 in the mask."""
    arm, m, f7, seen = _f7_rig(("F7",), ["enter_zone"], dict(pull=0.010, load=20.0))
    with pytest.raises(RuntimeError, match="D32"):
        _push(arm, m)
    assert seen["search"] == 1 and seen["brakes"][0][J5] and arm.steps == 0
    arm, m, f7, seen = _f7_rig(("F7", "F9"), ["enter_zone"], dict(pull=0.010, load=20.0))
    with pytest.raises(RuntimeError, match="D32"):
        _push(arm, m)
    assert seen["search"] == 1 and arm.steps == 0 and not f9_events(m.h.log)
    arm, m, f7, seen = _f7_rig(("F7", "F9"), ["clear", "enter_zone"], dict(pull=0.010, load=20.0))
    ok, why, detail = _push(arm, m)
    assert (ok, why, detail["pin_refused_by"], arm.steps, seen["search"]) == (
        False, "robot_self_collision", "f7", 1, 0)
    assert m.h.log.of("v9_f7_stopped")[0]["f9_biased"] is True and not m.h.log.of("v9_f9_bias")
    arm, m, f7, seen = _f7_rig(("F7", "F9"), ["clear"] * 8, dict(pull=0.010, load=20.0))
    _push(arm, m)
    assert seen["search"] == 0 and biases(arm)[:3] == [None, 0.03, 0.06]
    base = np.clip(arm.states[0], LIMITS[:, 0] + 0.15, LIMITS[:, 1] - 0.15)    # posture_home (rb.posture = q0)
    assert not np.allclose(arm.postures[0], base)                              # step 1: v8's brake posture
    for k in (1, 2):                                                           # the armed, biased steps
        np.testing.assert_allclose(arm.postures[k], base)
        q_pred, coast = f7.calls[k]
        bias = np.zeros(7)
        bias[J5] = -biases(arm)[k]
        np.testing.assert_allclose(coast, arm.plant.model(arm.states[k], None))
        np.testing.assert_allclose(q_pred, arm.plant.model(arm.states[k], bias))
    assert all(b[J5] for b in seen["brakes"][1:])      # only q_zero_home's composition brakes J5 after step 1


def test_f9_unknown_space_gate():
    """24 (O2): a payload bias toward an unknown-only region (observed free: 0.2 m everywhere; unknown counted: 8 ->
    3 mm one step, 7 mm without F9's bias) is refused with unknown_payload; the same bias in observed free space
    (unknown counted gives the observed values) is allowed."""
    free = MM * np.full(7, 200.0)
    rows = {"payload": free, "unknown": {"payload": MM * np.array([8.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0])}}
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0), clear=_gates(rows))
    _, _, detail = _push(arm, m)
    assert detail["pin_refused_by"] == "unknown_payload"
    (ref,) = m.h.log.of("v9_f9_gate_refused")
    assert ref["gate"] == "payload" and ref["reference_m"] == approx(0.007) and ref["value_m"] == approx(0.003)
    arm, m = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0), clear=_gates({"payload": free}))
    _push(arm, m)
    assert not m.h.log.of("v9_f9_gate_refused") and m.h.log.of("v9_f9_bias")


def test_f9_payload_self_gate():
    """26 (O5): the held payload's points against the 12 mm samples of links 0-5 (real robot model): a payload point
    placed on a link-3 sample reads 0; a bias that swings a long held tool toward link 3 below 5 mm (one step 3 mm from
    8 mm) is refused with payload_self."""
    rm = DroidRobotModel()
    sg = DroidSelfCollisionCheck(rm)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.h, m.self_guard = SimpleNamespace(rm=rm), sg
    q7 = rm.init_q7.copy()
    Qf = rm.full_q(q7[None], 0.04)
    R, P = rm.fk(Qf)
    Rs, ps = rm.site_pose(Qf, R, P)
    b3 = rm.body_names.index("panda_link3")
    w = P[0, b3] + R[0, b3] @ sg.samples[b3][0]
    pts_site = np.vstack([(w - ps[0]) @ Rs[0], [[0.0, 0.0, 0.3]]])
    checker = SimpleNamespace(attached=Attached(oid=7, pts_site=pts_site, bottom_site=0.0))
    d = m._pin_payload_self(checker, np.vstack([q7, q7]), np.r_[q7, 0.04, -0.04])
    assert d == approx([0.0, 0.0], abs=1e-9)
    assert m._pin_payload_self(SimpleNamespace(attached=None), q7[None], np.r_[q7, 0.04, -0.04]) is None
    arm, mm = pin_rig(PullPlant(_pinned(), pull=0.010, load=20.0))
    mm._pin_payload_self = lambda checker, Q, q_full: MM * np.array([8.0, 3.0, 3.0, 3.0, 8.0, 8.0, 8.0])
    _, _, detail = _push(arm, mm)
    assert detail["pin_refused_by"] == "payload_self" and biases(arm) == [None]
    (ref,) = mm.h.log.of("v9_f9_gate_refused")
    assert ref["gate"] == "payload_self" and ref["need_m"] == approx(P9.payload_self_need_m)


def test_f9_unbrake_keeps_emergency_flag(monkeypatch):
    """28 (L6): when only the pinned joint was braking with prev_gap < 0.010 and zero_gap < 0, the step's emergency
    term is v8's own expression on the full mask (true), taken before the unbrake that empties the mask; _contact_run
    ORs it into emergency_braking at every active step."""
    pin = limit_pin.ContactPin(P9, LIMITS, "move_to_pose", True, None, lambda q, j: {})
    pin.phase, pin.j = "armed", J5
    prev, zero = np.full(7, 0.5), np.full(7, 0.5)
    prev[J5], zero[J5] = -0.0003, -0.0001
    brake = (prev < 0.04) | (zero < 0.015)
    flag, b = pin.l6(brake, prev, zero)
    assert flag is True and not b.any() and brake[J5]
    zero[J5] = 0.0001
    assert pin.l6(brake, prev, zero)[0] is False
    calls = []
    real = limit_pin.ContactPin.l6

    def spy(self, brake, prev_gap, zero_gap):
        out = real(self, brake, prev_gap, zero_gap)
        calls.append((out[0], bool(((prev_gap < 0.010) & (zero_gap < 0.0)).any()), brake.copy(), out[1].copy()))
        return out

    monkeypatch.setattr(limit_pin.ContactPin, "l6", spy)
    plant = PullPlant(_pinned(), pull=0.010, load=20.0)

    def predictor(q, posture, bias=None):
        def predict(displacement):           # the unbiased coast gains 0.05 mrad: still past the limit, not blocked
            out = np.asarray(q, float)[:7].copy()
            out[J5] -= 0.00005 - (0.0 if bias is None else ALPHA * float(bias[J5]))
            return out
        predict.posture_gain = np.zeros((7, 7))
        return predict

    arm, m = pin_rig(plant, predictor=predictor)
    _push(arm, m)
    assert calls and all(c[0] == c[1] for c in calls) and calls[0][0] is True and not calls[0][3][J5]
