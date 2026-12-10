"""CPU plant for the F2 contact tests: the review's contact_sim model driven through the real DroidSimRobot I/O.

Plant (evidence/moduleA/contact_sim.py physics_step and rev6_update/f2_sim_fnorm.py physics_step_stick): 7 decoupled
joints with the harness's diagonal inertia, gravity off, joint PD kp 400 / kd 80 with effort limits 87 / 12 N*m,
8 physics substeps of 16 integration steps per 1/15 s control step, and Isaac Lab's applied_torque = the PD torque at
the start of the last substep. Optional rigid plane z = wall_z under the grip site (penalty 1e5 N/m, damping 200 N*s/m):
frictionless (normal force only) or sticky (3D spring to the first touch point, no pull in z). Optional constant
world-frame force `load` at the grip site (a carried object's weight; not a contact, not in `peaks`).

The grip-site position is linearised between the Jacobian refreshes contact_sim already makes (every 8 integration
steps); rerunning the review's sim_f2 law in this plant reproduces f2_sim_fnorm.txt to 0.1 N at a quarter of the cost.
The evidence module is not imported: it puts the main repo's src first on sys.path.

Uses only v8 modules, so it also runs against the base0 copy (tests/data/contact_baseline_golden.json).
"""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np

from reham_robolab import config
from reham_robolab.droid_sim import DroidSimRobot
from reham_robolab.reham import ReHAMMotion

KP, KD = 400.0, 80.0
EFF = np.array([87.0] * 4 + [12.0] * 3)
DT, SUB, FINE = 1.0 / 15.0, 8, 16
P_A = np.array([0.45, 0.0, 0.15])  # f2_sim_fnorm.py pose A
P_B = np.array([0.55, 0.15, 0.13])  # pose B


class WallPlant:
    def __init__(self, rm, q0, wall_z=None, sticky=False, load=None):
        self.rm, self.M = rm, np.asarray(rm._eff_inertia, float)
        self.load = np.zeros(3) if load is None else np.asarray(load, float)
        self.data = SimpleNamespace(joint_pos=np.r_[q0, 0.0][None].astype(float), joint_vel=np.zeros((1, 8)),
                                    applied_torque=np.zeros((1, 8)))
        self.wall_z, self.sticky, self.anchor = wall_z, sticky, None
        self.peaks = []  # per control step, max |contact force| over the integration steps (N)

    def step(self, action):
        rm, M = self.rm, self.M
        q_cmd = np.asarray(action[0, :7].numpy(), float)
        q, qd = self.data.joint_pos[0, :7].copy(), self.data.joint_vel[0, :7].copy()
        h, fpk, tau_report = DT / SUB / FINE, 0.0, None
        for s in range(SUB):
            if s == SUB - 1:
                tau_report = np.clip(KP * (q_cmd - q) - KD * qd, -EFF, EFF)
            for k in range(FINE):
                if k % 8 == 0:
                    qf = rm.full_q(q[None])
                    Rb, Pb = rm.fk(qf)
                    J = rm.jacobian(qf, Rb, Pb)[0]
                    q_ref, p_ref = q.copy(), rm.site_pose(qf, Rb, Pb)[1][0]
                F = np.zeros(3)
                if self.wall_z is not None:
                    p = p_ref + J[:3] @ (q - q_ref)
                    if p[2] < self.wall_z:
                        v = J[:3] @ qd
                        if self.sticky:
                            if self.anchor is None:
                                self.anchor = np.array([p[0], p[1], self.wall_z])
                            F = 1e5 * (self.anchor - p) - 200.0 * v
                            F[2] = max(0.0, F[2])
                        else:
                            F = np.array([0.0, 0.0, 1e5 * (self.wall_z - p[2]) - 200.0 * min(v[2], 0.0)])
                fpk = max(fpk, float(np.linalg.norm(F)))
                tau = np.clip(KP * (q_cmd - q) - KD * qd, -EFF, EFF) + J[:3].T @ (F + self.load)
                qd = (qd + h * (tau + KD * qd) / M) / (1.0 + h * KD / M)
                q = q + h * qd
        self.data.joint_pos[0, :7], self.data.joint_vel[0, :7] = q, qd
        self.data.applied_torque[0, :7] = tau_report
        self.peaks.append(fpk)
        return None, None, False, False, {}


def start_pose(rm, p):
    """contact_sim.start_pose: the IK solution closest to the init posture with its grip-site rotation."""
    q0 = rm.init_q7.copy()
    R0, _ = rm.site_pose(rm.full_q(q0[None]))
    return rm.solve_ik(R0[0], np.asarray(p, float), q0, n_random=16)[0]


def make_robot(rm, plant):
    """Real DroidSimRobot actuator, observer and kinematics around the plant (as tests/test_payload_dynamics.py)."""
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.model, rb.env, rb.robot = rm, plant, plant
    rb._arm_jidx, rb._finger_jidx = list(range(7)), 7
    rb.device, rb.grip_cmd, rb.steps, rb.on_step, rb.max_steps = "cpu", -1.0, 0, None, None
    rb._init_controller()
    return rb


def make_motion(rm, cm, rb, log=None):
    """ReHAMMotion around the robot with an empty scene: obstacle clearances are always 1 m."""
    motion = ReHAMMotion.__new__(ReHAMMotion)
    motion.rb = rb
    motion.h = SimpleNamespace(rm=rm, cm=cm, held=None, held_width=None, checker=SimpleNamespace(attached=None))
    if log is not None:
        motion.h.log = log
    motion.gripper_command = "open"
    motion._obstacle_stop = motion.gap_floor = None
    motion.gaps, motion.frames = deque(maxlen=5), ()
    motion._self_collision = lambda: None
    motion._contact_checker = lambda: None
    far = {"arm": (1.0, np.zeros(3), 0.005), "palm": (1.0, np.zeros(3), 0.003)}
    motion._contact_clearances = lambda checker, exclude, q, finger: dict(far)
    return motion


def run_segment(rm, cm, q0, goal, wall_z=None, sticky=False, flags=(), skill="move_to_pose", load=None,
                gripper="open"):
    """One _contact segment from rest at q0 toward goal (entry orientation kept). flags=() runs v8. gripper="close"
    leaves the plant's (unsimulated) fingers open: closed but stopped above 2 mm, the harness's sign of a held object."""
    config.configure("v9", flags) if flags else config.configure("v8")
    try:
        plant = WallPlant(rm, q0, wall_z, sticky, load)
        rb = make_robot(rm, plant)
        actions = []
        rb.on_step = lambda robot, *args: actions.append(robot.last_q_applied.astype(np.float32).tolist())
        accepted = []
        rb.accept_free_motion_step = lambda: accepted.append(rb.steps)
        motion = make_motion(rm, cm, rb)
        motion.gripper_command = gripper
        R0, p0 = rb.eef_pose()
        ok, reason, detail = motion._contact({"skill": skill}, R0, np.asarray(goal, float), "obj")
        peaks = np.array(plant.peaks)
        return dict(ok=ok, reason=reason, detail=detail, steps=rb.steps, actions=actions, peaks=peaks,
                    peak=float(peaks.max()) if len(peaks) else 0.0,
                    steady=float(np.median(peaks[-5:])) if len(peaks) else 0.0,
                    entry=p0, end=rb.eef_pose()[1], accepted=accepted,
                    f2=getattr(motion, "_f2_segment", None))
    finally:
        config.reset()


def scenarios(rm):
    """The review's poses and walls (f2_sim_fnorm.py), plus short moves."""
    qA, qB = start_pose(rm, P_A), start_pose(rm, P_B)
    down = np.array([0.0, 0.0, -1.0])
    return {
        "A_free_30mm": (qA, P_A + 0.03 * down, None, False),
        "B_free_100mm": (qB, P_B + 0.10 * down, None, False),
        "A_wall_slide": (qA, P_A + 0.10 * down, P_A[2] - 0.075, False),
        "A_wall_stick": (qA, P_A + 0.10 * down, P_A[2] - 0.075, True),
        "B_wall_stick": (qB, P_B + 0.10 * down, P_B[2] - 0.095, True),
        "A_short_6mm": (qA, P_A + 0.006 * down, None, False),
        "A_short_8mm_wall": (qA, P_A + 0.008 * down, P_A[2] - 0.004, True),
    }
