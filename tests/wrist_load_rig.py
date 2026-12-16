"""Independent CPU contact rigs for wrist recovery. No evaluation logs or simulator.

LocalServo supplies an explicit reduced Cartesian drive with a cross-coupled brake.
Its linear projection and finite command can disagree, allowing a controlled exercise
of the first-step refusal branch. The DROID geometry rig below instead uses the real
kinematics, DLS, collision samples, settle rollouts and an analytic distance field.
Both feed the real contact loop. Neither pre-populates the load estimator.
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from reham_robolab import config
from reham_robolab.droid_model import (
    DroidControllerModel, DroidRobotModel, DroidSelfCollisionCheck, SelfDistance, dls_joint_target,
)
from reham_robolab.exceptions import StageFailure
from reham_robolab.geometry import rot_err
from reham_robolab.motion import Attached, Checker
from reham_robolab.reham import ReHAMMotion


EXTRAS = {"C": (), "O": ("WO",), "P": ("WP",), "R": ("WR",), "PR": ("WP", "WR")}
POS = np.array([0.42, 0., 0.36])
LEVER = 0.25
POSE_B = np.array([0.1, -0.35, -0.15, -1.8, 0., 1.5, 0.])
DT = 1 / 15


@dataclass(frozen=True)
class Case:
    family: str
    j: int = 4                        # zero based
    side: int = -1                    # −1 upper, +1 lower
    variant: str = "steady"
    pose: int = 0
    gap: float | None = None
    load: float | None = None
    stationary: bool = False
    settled: bool = False

    @property
    def tag(self):
        suffix = ""
        if self.family == "P" and not self.stationary:
            suffix = "_moving" if self.settled else f"_sag{self.defaults()[1]*1000:g}"
        return f"{self.family}_J{self.j+1}_{'hi' if self.side < 0 else 'lo'}_{self.variant}_{self.pose}{suffix}"

    def defaults(self):
        start = 0.008 if self.stationary else 0.005
        x = self.gap if self.gap is not None else (start if self.family == "P" else 0.062)
        active_load = 0.005 if self.stationary or self.settled else 0.006
        load = self.load if self.load is not None else (active_load if self.family == "P" else 0.053)
        return x, load


@lru_cache(None)
def model():
    return DroidRobotModel()


@lru_cache(None)
def guard():
    return DroidSelfCollisionCheck(model())


class Events(list):
    def __init__(self, robot):
        super().__init__()
        self.robot = robot

    def __call__(self, event, **data):
        self.append((event, self.robot.steps, data))

    def of(self, name):
        return [data for event, _, data in self if event == name]

    def legacy(self):
        return [e for e in self if not e[0].startswith("v9_wrist_")]


class Servo:
    """Independent substep spring-damper plant with gravity-equivalent torque.

    Semi-implicit updates with implicit damping, 128 substeps. Inertia and PD gains
    are nominal except in the perturbation case. No controller phi coefficients enter
    the plant. Forces at hard stops are clipped, the hidden disturbance is a test input
    and is never used by the predictor. Output wrench is an independent test channel.
    """
    def __init__(self, case):
        self.case, self.steps, self.grip_cmd = case, 0, 1.
        self.pose = (POSE_B if case.pose else model().init_q7).copy()
        self.limits = model().limits[:7]
        self.edge = self.limits[case.j, int(case.side < 0)]
        x, self.load = case.defaults()
        self.pose[case.j] = self.edge + case.side * x
        if case.variant == "flat":
            # A free wrist in exact equilibrium after float32 target transport.
            self.load = abs(float(np.float32(self.pose[case.j] + case.side * .005)) - self.pose[case.j])
        if case.variant == "clamp":
            self.load = 0.
        self.posture = self.pose.copy()
        self.speed = np.zeros(7)
        self.tau = np.zeros(7)
        self.noise = np.zeros(7)
        self.opening = 0.031
        self.mass = np.asarray(model()._eff_inertia, float).copy()
        if case.variant == "perturb":
            self.speed[case.j] = -0.016 * case.side
            self.mass[case.j] *= 1.07
        if case.variant == "feedforward":
            self.tau[case.j] = 0.003 * case.side * 400.
            self.load += 0.003
        if case.variant == "other_joint":
            self.pose[0] = self.limits[0, 1] - 0.006
        self.last_tau_load = self.tau.copy()
        self.last_q_applied = self.pose.copy()
        self.actions, self.biases, self.readings = [], [], [self.pose.copy()]
        self.force = np.zeros(3)
        self.interrupt = None
        self.rm = model()

    def q(self):
        return self.rm.full_q(self.pose + self.noise, self.opening / 2)[0]

    def joint_vel(self):
        return np.r_[self.speed, 0., 0.]

    def eef_pose(self):
        R, p = self.rm.site_pose(self.q()[None])
        return R[0], p[0]

    def finger_opening(self):
        return self.opening

    def wrench(self):
        return self.force.copy(), np.zeros(3)

    @property
    def payload_torque(self):
        return self.tau.copy()

    def actuator_target(self, q, tau):
        lo, hi = self.limits.T
        return np.clip(np.clip(q, lo, hi) + tau / 400., lo, hi)

    def target(self, R, p, posture, bias):
        q = dls_joint_target(self.rm, self.q()[:7], R, p, posture)
        return self.actuator_target(q if bias is None else q + bias, self.tau)

    def step(self, R, p, grip=None, posture=None, q_bias=None):
        self.grip_cmd, self.posture = grip, posture.copy()
        applied = self.target(R, p, posture, q_bias).astype(np.float32).astype(float)
        self.last_q_applied, self.last_tau_load = applied, self.tau.copy()
        self.actions.append(applied)
        self.biases.append(np.zeros(7) if q_bias is None else q_bias.copy())
        c = self.case
        load = self.load
        if c.variant == "ramp":
            load += min(self.steps, 10) * 0.00015
        if c.variant == "unload" and self.steps >= 9:
            load = 0.
        if c.variant == "reverse" and self.steps >= 6:
            load = -0.010
        eq = applied.copy()
        eq[c.j] -= c.side * load
        q, v, h = self.pose, self.speed, DT / 128.
        damp = 80.2 if c.variant == "perturb" else 80.
        inv = 1. / (self.mass + h * damp)
        for _ in range(128):
            drive = 400. * (eq - q)
            if c.variant == "perturb":
                drive[c.j] -= 0.035 * np.sign(v[c.j])
            v = (self.mass * v + h * drive) * inv
            q = q + h * v
        lo, hi = self.limits.T
        self.speed = np.where((q <= lo) | (q >= hi), 0., v)
        if c.variant == "clamp":
            q[c.j], self.speed[c.j] = self.pose[c.j], 0.
        self.pose = np.clip(q, lo, hi)
        self.steps += 1
        if c.variant == "perturb":
            self.noise[c.j] = 0.000022 * (-1) ** self.steps
        if c.variant == "missing" and self.steps == 5:
            self.last_q_applied = None
        if c.variant == "force_jump" and self.steps == 5:
            self.force[1] = 28.
        self.readings.append(self.q()[:7])
        if self.steps == self.interrupt:
            raise StageFailure("rig_cut")
        if self.steps > 180:
            raise RuntimeError("rig budget exceeded")


class LocalServo(Servo):
    def __init__(self, case):
        super().__init__(case)
        self.rm = copy(model())
        self.J = np.zeros((6, 7))
        self.J[0, case.j] = case.side * LEVER
        self.J[1, 2] = LEVER
        self.J[2, 0] = LEVER
        self.J[3:, [1, 3, 6 if case.j != 6 else 4]] = np.eye(3)
        self.rm.jacobian = lambda Q: np.broadcast_to(self.J, (len(Q), 6, 7))
        self.rm.site_pose = self.site_pose
        self.origin = self.pose.copy()
        self.origin[case.j] = self.edge

    def site_pose(self, Q):
        return np.broadcast_to(np.eye(3), (len(Q), 3, 3)), POS + (Q[:, :7] - self.origin) @ self.J[:3].T

    def command(self, displacement, posture, bias):
        c = self.case
        braked = np.abs(posture[c.j] - self.origin[c.j]) > 1.
        dx, dy = displacement[:2] / LEVER
        q = self.q()[:7]
        q[c.j] += c.side * (dx - 2.2 * dy if braked else dx)
        q[2] += dy
        q[0] += displacement[2] / LEVER
        if c.variant == "other_joint" and dy > 0:
            q[0] += 0.002
        if bias is not None:
            q += bias
        return self.actuator_target(q, self.tau)

    def target(self, R, p, posture, bias):
        return self.command(p - self.eef_pose()[1], posture, bias)

    def predictor(self, q, posture, bias=None):
        def predict(displacement):
            return self.cm.predict_joint_step(q[:7], self.speed, predict.applied(displacement), self.tau)[0]
        predict.applied = lambda displacement: self.command(displacement, posture, bias)
        predict.posture_gain = np.zeros((7, 7))
        return predict


class Field:
    """Analytic spherical obstacle, optionally present only in the unknown-space channel."""
    table_z = None

    def __init__(self, obstacle=None, unknown=False):
        self.obstacle, self.unknown = obstacle, unknown

    def clearance(self, W, exclude, include_unknown=True):
        if self.obstacle is None or (self.unknown and not include_unknown):
            return np.ones(len(W))
        return np.linalg.norm(W - self.obstacle, axis=-1)

    def index(self, W):
        return W

    def inside(self, W):
        return np.ones(len(W), dtype=bool)


class Rig:
    """A fresh contact controller for each paired run."""
    def __init__(self, case, group, *, obstacle=None, unknown=False, point=None):
        config.configure("v9", config.MODES["full"][1] + ("F7", "F8", "F9") + EXTRAS[group])
        self.case, self.group = case, group
        local = case.family != "DROID"
        rb = self.rb = LocalServo(case) if local else Servo(case)
        rm, rb.cm = rb.rm, DroidControllerModel(rb.rm)
        self.log = Events(rb)
        scene = Field(obstacle, unknown)
        ck = Checker(rm, scene)
        ck.near.distance = lambda W, *a, unknown=True, **kw: scene.clearance(W, (), include_unknown=unknown)
        pay = np.array([[0.04, 0.01, 0.10]]) if point is None else np.asarray(point).reshape(-1, 3)
        ck.attached = Attached(1, pay, 0.)
        self.m = m = ReHAMMotion.__new__(ReHAMMotion)
        m.h = SimpleNamespace(rm=rm, cm=rb.cm, held=1, held_width=rb.opening, checker=ck, scene=scene,
                              log=self.log, rb=rb, objects={}, id_map={}, motion_v3=m, _forget_free=lambda p: None)
        m.rb, m.gripper_command, m._contact_model = rb, "close", rm
        m.gaps, m.frames = deque([rb.opening]*5, maxlen=5), ()
        m._obstacle_stop, m.gap_floor, m.box_revision = None, rb.opening, 0
        self.previews, self.gate_inputs = [], []
        self.block = None
        if local:
            m._contact_predictor = rb.predictor
            m.self_guard = SimpleNamespace(distance=lambda q, cap=0.06: SelfDistance(cap, None, None, None))
            m._contact_clearances = lambda *a: {k: (1., np.zeros(3), 0.005) for k in ("arm", "palm")}
            m._pin_clearances = self.clearance
            m._pin_payload_self = lambda *a: None
            m._pin_settle = lambda q, R, p, posture, b, P: [rb.target(R, p, posture, b)] * len(P.settle_samples)
        else:
            m.self_guard = guard()
            # Record the actual one-step FK geometry for deterministic counterexamples.
            run_gates = m._pin_gates
            def gates(*args, **kwargs):
                self.gate_inputs.append((rb.steps, args[4].copy(), args[5].copy(), args[6].copy()))
                return run_gates(*args, **kwargs)
            m._pin_gates = gates
        segment_guard = m._f7_guard

        def make_guard(skill):
            g = segment_guard(skill)
            preview = g.preview

            def checked(*args, **kwargs):
                result = preview(*args, **kwargs)
                self.previews.append((rb.steps, result))
                return result

            g.preview = checked
            return g

        m._f7_guard = make_guard

    def clearance(self, checker, exclude, Q, finger, unknown):
        d = {name: np.ones(len(Q)) for name in ("arm", "palm", "finger", "payload")}
        if self.block == "support" or (self.block == "unknown" and unknown):
            d["payload"][:] = 0.0005
        if self.block == "lateral":
            d["finger"] = 0.006 - LEVER * (Q[:, 2] - self.rb.origin[2])
        return d

    def run(self, R, p, skill="move_to_pose", **kw):
        return self.m._contact(dict(skill=skill, **kw), R, p, None)

    def warm(self):
        """Drive the arm, then reduce the last offset. Keep the original two controls."""
        results = []
        offsets = [5] * 5 if self.case.stationary else [7, 7, 7, 5, 5 if self.case.settled else 4.5]
        if not self.case.stationary and not self.case.settled and self.case.defaults()[1] == .006:
            offsets = [7.75, 7.75, 7.75, 6, 5.5]
        for offset in offsets:
            R, p = self.rb.eef_pose()
            results.append(self.run(R, p + [offset * .001 * LEVER, 0., 0.]))
        return results

    def goal(self):
        c = self.case
        if c.family == "DROID":
            q = self.rb.q()
            q[c.j] += 0.10 * c.side
            R, p = self.rb.rm.site_pose(q[None])
            return R[0], p[0]
        x = -0.04 if c.variant == "infeasible" else 0.260
        dy = 0.5 * (x - 0.008) if c.family == "P" else 0.
        return np.eye(3), POS + LEVER * np.array([x, dy, 0.])

    def prepare(self):
        if self.case.family != "P":
            return
        v, rb, m = self.case.variant, self.rb, self.m
        if v in ("support", "ambiguous", "unknown"):
            self.block = "unknown" if v == "unknown" else "support"
        if v != "cold":
            self.warm()
        if v == "expired":
            rb.steps += 1   # untracked step by a different loop, identical encoder pose
        if v == "slip":
            rb.opening += 0.009
        if v == "empty":
            m._detach()
            rb.opening = 0.08
            rb.grip_cmd = -1.
            m.gripper_command = "open"
        if v == "retries":
            R, p = rb.eef_pose()
            for _ in range(3):
                start = rb.steps
                self.run(R, p + [-0.012, 0., 0.])
                assert rb.steps == start

    def finish(self):
        R, p = self.goal()
        start = self.rb.steps
        first = len(self.rb.actions)
        ok, reason, details = self.run(R, p)
        assert not getattr(self.m.h, "switch_log_errors", None)
        path = np.asarray(self.rb.readings[first:])
        Rs, ps = self.rb.rm.site_pose(path)
        err = np.linalg.norm(ps - p, axis=1)
        orient = float(np.linalg.norm(rot_err(R, Rs[-1])))
        return dict(ok=bool(ok), reason=reason, steps=self.rb.steps-start, start=start,
                    end_mm=float(1e3*err[-1]), end_rad=orient,
                    integrated_mm_s=float(1e3*DT*np.sum(err[1:])), details=details)


@lru_cache(None)
def conflicts():
    """Construct a witness using the *predicted* carried point sweep of the first DROID case.

    Put a point obstacle at the first biased pose. For payload vs arm, attach a probe
    ending on a link at that predicted pose, with a measurable drop from current distance.
    The third fixture is adversarial. This does not model how a payload was grasped.
    """
    from scipy.spatial import cKDTree
    rig = Rig(Case("DROID", gap=0.0003, load=0.045), "C")
    rig.finish()
    step, q, qp, _ = rig.gate_inputs[0]
    assert step in [k for e, k, _ in rig.log if e == "v9_f9_bias"]
    rm, sg = model(), guard()
    Q = rm.full_q(np.array([q[:7], qp]), q[7])
    R, p = rm.site_pose(Q)
    obstacle = R[1] @ rig.m.h.checker.attached.pts_site[0] + p[1]
    rot, trans = rm.fk(Q)
    links = [rm.body_names.index(f"panda_link{k}") for k in range(6)]

    def points(i):
        return np.concatenate([trans[i, b] + sg.samples[b] @ rot[i, b].T for b in links if b in sg.samples])

    local = (points(1) - p[1]) @ R[1]
    now = cKDTree(points(0)).query(local @ R[0].T + p[0])[0]
    assert np.any(now > 0.0005)
    point = local[np.argmin(np.where(now > 0.0005, np.linalg.norm(local, axis=1), np.inf))]
    return {"payload": dict(obstacle=obstacle), "unknown_payload": dict(obstacle=obstacle, unknown=True),
            "payload_self": dict(point=point)}
