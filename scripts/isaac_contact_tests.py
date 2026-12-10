#!/usr/bin/env python3
"""Isaac Sim rigid-face and gripper contact verification testbench for ReHAM.

Phases (all motion through the harness's own code: DroidSimRobot, ReHAMHarness, ReHAMMotion.execute):
  readout   validate Isaac's contact-force readout: free motion reads ~0 N, a fingertip pressing still on the table
            reads the arm's push (checked against the PhysX joint forces)
  observer  free-space calibration (synthetic, no contact): harness observer rb.wrench() against end-effector velocity,
            and the one-step free-motion prediction lag |p_meas - p(q_pred)| of the harness's joint-PD predictor
  rigid     open hand driven straight down onto the table by a contact move_to_pose whose target puts the open
            fingertips 3 cm below the surface (F2 gate: dynamic peak <= 50 N, sticky steady <= 22 N)
  f0        the same stall, then set_gripper close in place (F0 gate: no stable_gap with unmoved fingers), the v8
            lift, an emulated F0 back-off sweep, a light press and a fingertip stall on an object top

Forces are Isaac's own, read at physics-step rate (8 substeps per 15 Hz control step) and never from the harness's EMA
observer: per-body ContactSensors on the 9 gripper bodies filtered against the table and the scene objects
(normal + friction; Isaac Lab's net_forces_w is normal force only), an unfiltered sensor (normal only, flags unfiltered
contact partners) and the PhysX incoming joint force at the gripper mount (cross-check). Simulator truth (table height,
object placement, contact forces) is used only inside this test, never by the harness.

Run from the repo root (GPU pinned the way scripts/launch_robolab_eval.py pins it):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<GPU uuid> OMNI_KIT_ACCEPT_EULA=YES \
  .venv/bin/python scripts/isaac_contact_tests.py --device cuda:0 --kit_args=--/renderer/activeGpu=<index> \
      --phases readout,observer,rigid,f0 --out <dir> [--harness-version v9 --v9-flags F0,F2]
Phases may be split over processes (one GPU each) and combined afterwards without Isaac:
  .venv/bin/python scripts/isaac_contact_tests.py --merge <dir1>,<dir2> --out <dir>

This module imports no Isaac code at import time, so tests/test_v9_isaac.py can unit-test the pure helpers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOLAB = ROOT / "third_party" / "RoboLab"

DECIMATION = 8                     # RoboLab DROID: 8 physics steps of 1/120 s per 15 Hz control step
CONTROL_DT = 1.0 / 15.0
TIP_AHEAD_OPEN_M = 0.0190          # v3_protocol.DROID_GRIPPER_METADATA["open_tip_ahead_of_grip_site_m"]
DG_MOVE_M = 0.0015                 # plan 2.0: a close counts as moving once the gap dropped this much (config.P_CLOSE_GATE.dg_move_m)
F2_PEAK_GATE_N = 50.0              # plan 3, M0 gate 3: Isaac rigid-face dynamic peak
F2_STEADY_GATE_N = 22.0            # plan 3, M0 gate 3: sticky steady contact force
F_TOUCH_N = 2.0                    # plan 2.2 / config.P_CONTACT_LEASH.F_touch_N: velocity-compensated force residual marking touch
EPS_TRACK_M = 0.0012               # plan 2.2 / config.P_CONTACT_LEASH.eps_track_m: one-step free-prediction lag marking touch
FINGER_RAD_UNMOVED = 0.02          # plan 3, M1 HDF5 criterion: q_finger < 0.02 rad at return ...
FINGER_RAD_MOVED_AFTER = 0.05      # ... and the finger moves > 0.05 rad afterwards
CONTACT_ON_N = 0.5                 # Isaac contact force above this marks contact onset (sensor noise is 0 N in free air)
GRIPPER_BODIES = ("base_link", "left_outer_knuckle", "left_outer_finger", "left_inner_finger", "left_inner_knuckle",
                  "right_outer_knuckle", "right_outer_finger", "right_inner_finger", "right_inner_knuckle")
GRIPPER_ROOT = "{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85"
# Grip-site xy (m, robot base frame) over the task table, at increasing reach. A matches contact_sim config A (plan 2.2).
CONFIGS = {"A": (0.45, 0.00), "B": (0.60, 0.22), "C": (0.72, -0.22)}


# ----------------------------------------------------------------------------------------------- pure helpers
def _f(x, nd=5):
    """JSON-friendly rounding of floats, arrays and nested containers."""
    if isinstance(x, dict):
        return {k: _f(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_f(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return _f(x.tolist(), nd)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else round(float(x), nd)
    return x


def substep_stats(F) -> dict:
    """F: (S, 3) total contact force on the gripper per physics substep, oldest first.

    Returns the per-substep maximum, mean and last magnitudes (N), the substep index of the maximum, and its vector."""
    F = np.asarray(F, dtype=float).reshape(-1, 3)
    if not len(F):
        return {"max_N": 0.0, "mean_N": 0.0, "last_N": 0.0, "argmax": -1, "max_vec": [0.0, 0.0, 0.0]}
    m = np.linalg.norm(F, axis=1)
    i = int(np.argmax(m))
    return {"max_N": float(m[i]), "mean_N": float(m.mean()), "last_N": float(m[-1]), "argmax": i,
            "max_vec": F[i].tolist()}


def segment_force_summary(step_max, step_mean, steady_steps: int = 10, on_N: float = CONTACT_ON_N) -> dict:
    """Peak and steady contact force of one segment from per-control-step substep statistics.

    peak   = max over control steps of the per-substep maximum (the plan's dynamic peak, physics-step rate)
    steady = median over the last `steady_steps` control steps of the per-step substep mean (the stalled hand at rest)
    onset  = first control step whose substep maximum exceeds `on_N`."""
    step_max = np.asarray(step_max, dtype=float)
    step_mean = np.asarray(step_mean, dtype=float)
    if not len(step_max):
        return {"peak_N": 0.0, "peak_step": None, "steady_N": 0.0, "onset_step": None, "steps": 0}
    on = np.flatnonzero(step_max > on_N)
    tail = step_mean[-steady_steps:] if len(step_mean) else step_mean
    return {"peak_N": float(step_max.max()), "peak_step": int(np.argmax(step_max)),
            "steady_N": float(np.median(tail)) if len(tail) else 0.0,
            "onset_step": int(on[0]) if len(on) else None, "steps": int(len(step_max))}


def percentiles(x, ps=(50, 90, 95, 99, 100)) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {f"p{p}": None for p in ps} | {"n": 0}
    return {f"p{p}": float(np.percentile(x, p)) for p in ps} | {"n": int(len(x))}


def fit_velocity_bias(V, F) -> dict:
    """Regress the observer force F (n, 3) on the measured end-effector velocity V (n, 3), both world frame.

    Returns
      magnitude   |F| = b |v| through the origin, and |F| = b |v| + a with Pearson r (the review's 34-43 N/(m/s) form)
      along       F . v_hat = b |v| (+ a): the signed bias along the motion direction
      matrix      F = B v + c (3x3 least squares) with R^2
      residual_*  percentiles of |F - B v - c| and |F - b_along v| (N): the noise floor of a velocity-compensated
                  force residual, to compare with F_touch = 2.0 N."""
    V = np.asarray(V, dtype=float).reshape(-1, 3)
    F = np.asarray(F, dtype=float).reshape(-1, 3)
    n = len(V)
    out = {"n": int(n)}
    if n < 4:
        return out
    speed = np.linalg.norm(V, axis=1)
    fmag = np.linalg.norm(F, axis=1)
    ok = speed > 1e-6
    vhat = np.zeros_like(V)
    vhat[ok] = V[ok] / speed[ok, None]
    along = np.einsum("ij,ij->i", F, vhat)

    def line(x, y):
        b0 = float(x @ y / max(x @ x, 1e-12))
        A = np.c_[x, np.ones_like(x)]
        (b, a), *_ = np.linalg.lstsq(A, y, rcond=None)
        r = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")
        return {"slope_origin": b0, "slope": float(b), "intercept": float(a), "r": r}

    out["magnitude"] = line(speed, fmag)
    out["along"] = line(speed, along)
    A = np.c_[V, np.ones(n)]
    coef, *_ = np.linalg.lstsq(A, F, rcond=None)
    B, c = coef[:3].T, coef[3]
    pred = V @ B.T + c
    ss_res = float(((F - pred) ** 2).sum())
    ss_tot = float(((F - F.mean(0)) ** 2).sum())
    out["matrix"] = {"B": B.tolist(), "c": c.tolist(), "r2": 1.0 - ss_res / max(ss_tot, 1e-12)}
    out["residual_matrix_N"] = percentiles(np.linalg.norm(F - pred, axis=1))
    out["residual_along_N"] = percentiles(np.linalg.norm(F - out["along"]["slope_origin"] * V, axis=1))
    out["raw_N"] = percentiles(fmag)
    out["speed_m_s"] = percentiles(speed)
    return out


def first_onset(gaps_m, entry_gap_m: float, dg_m: float = DG_MOVE_M):
    """Index of the first sample whose gap has dropped at least dg_m below the entry gap, else None."""
    drop = float(entry_gap_m) - np.asarray(gaps_m, dtype=float)
    hit = np.flatnonzero(drop >= dg_m - 1e-12)
    return int(hit[0]) if len(hit) else None


def close_outcome(reason: str, entry_gap_m: float, gaps_m, finger_rad_at_return: float,
                  finger_rad_after=(), dg_m: float = DG_MOVE_M) -> dict:
    """Classify one set_gripper close.

    unmoved_plan  the gap never dropped dg_m below its entry value during the close (plan 2.0, rule 5)
    unmoved_hdf5  q_finger < 0.02 rad at return and the finger moved > 0.05 rad afterwards (plan 3, M1 criterion);
                  None when nothing after the return was recorded
    premature     stable_gap returned with unmoved fingers (what the F0 gate counts; v8 had 39 / 362)"""
    gaps = np.asarray(gaps_m, dtype=float)
    drop = float(entry_gap_m - gaps.min()) if len(gaps) else 0.0
    unmoved_plan = drop < dg_m
    after = np.asarray(finger_rad_after, dtype=float)
    unmoved_hdf5 = None
    if len(after):
        unmoved_hdf5 = bool(finger_rad_at_return < FINGER_RAD_UNMOVED
                            and after.max() - finger_rad_at_return > FINGER_RAD_MOVED_AFTER)
    return {"reason": reason, "gap_drop_mm": 1e3 * drop, "unmoved_plan": bool(unmoved_plan),
            "unmoved_hdf5": unmoved_hdf5, "premature_stable_gap": bool(reason == "stable_gap" and unmoved_plan)}


def grip_site_z_for_tips(table_z: float, tip_depth_m: float) -> float:
    """Grip-site height that puts the open fingertips tip_depth_m below the table top (negative = above)."""
    return float(table_z) + TIP_AHEAD_OPEN_M - float(tip_depth_m)


def force_stiffness_KF(J: np.ndarray, u, kp: float = 400.0, lam: float = 0.025) -> float:
    """Plan 2.2: K_F(q, u) = |[C6^-1]_tt u| with C6 = (J J^T + lam^2 I6) / kp (6D-locked force per metre of lead)."""
    C6 = (J @ J.T + lam ** 2 * np.eye(6)) / kp
    u = np.asarray(u, dtype=float)
    return float(np.linalg.norm(np.linalg.inv(C6)[:3, :3] @ (u / max(np.linalg.norm(u), 1e-12))))


def touch_trigger_steps(records, F0_obs, bias_B=None, F_touch: float = F_TOUCH_N, eps_track: float = EPS_TRACK_M):
    """Offline replay of the F2 touch test (plan 2.2) on recorded steps: f_corr = |(F_obs - F0) - B v| >= F_touch or
    one-step prediction lag >= eps_track. Returns the first step index for each criterion (None if never)."""
    B = np.zeros((3, 3)) if bias_B is None else np.asarray(bias_B, dtype=float)
    f_hit = lag_hit = None
    for i, r in enumerate(records):
        f_corr = np.linalg.norm(np.asarray(r["F_obs"]) - np.asarray(F0_obs) - B @ np.asarray(r["v"]))
        if f_hit is None and f_corr >= F_touch:
            f_hit = i
        lag = r.get("lag_m")
        if lag_hit is None and lag is not None and lag >= eps_track:
            lag_hit = i
    return {"f_corr": f_hit, "lag": lag_hit}


# ----------------------------------------------------------------------------------------------- Isaac rig
class _NoModel:
    """Stands in for the Astra client: the rig never calls a model."""
    calls = []

    def stats(self):
        return {"calls": 0}


def build_env(task: str, out_dir: Path, device: str, seed: int):
    """Create the task env with the rig's extra sensors (test only) and the evaluator's terminations removed.

    RoboLab freezes a terminated env and zeroes its joint actions, so time_out/success must not fire mid-test."""
    import gymnasium as gym
    from isaaclab.sensors import ContactSensorCfg
    from robolab.constants import set_output_dir
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.core.task.instruction import primary_instruction
    from reham_robolab.env_builder import register_robolab_droid_envs

    internal = out_dir / "robolab_internal"
    internal.mkdir(parents=True, exist_ok=True)
    set_output_dir(str(internal))
    register_robolab_droid_envs(task=task)
    info = {}

    def wrap(entry):
        def build():
            cfg = entry()
            partners = [getattr(cfg.scene, n).prim_path for n in (cfg.contact_object_list or [])
                        if getattr(cfg.scene, n, None) is not None and n != "robot"]
            info["partners"] = partners
            cfg.scene.v9_rig_hand = ContactSensorCfg(prim_path=f"{GRIPPER_ROOT}/.*", update_period=0.0,
                                                     history_length=DECIMATION)
            for body in GRIPPER_BODIES:
                setattr(cfg.scene, f"v9_rig_b_{body}", ContactSensorCfg(
                    prim_path=f"{GRIPPER_ROOT}/{body}", update_period=0.0, history_length=DECIMATION,
                    filter_prim_paths_expr=partners, track_friction_forces=True, max_contact_data_count_per_prim=32))
            for name in list(vars(cfg.terminations)):
                if not name.startswith("_"):
                    setattr(cfg.terminations, name, None)
            cfg.episode_length_s = 3600.0
            return cfg
        return build

    scenes = get_envs(task=task)
    if len(scenes) != 1:
        raise ValueError(f"expected one DROID env for {task}, got {scenes}")
    kwargs = gym.spec(scenes[0]).kwargs
    kwargs["env_cfg_entry_point"] = wrap(kwargs["env_cfg_entry_point"])
    env, cfg = create_env(scenes[0], device=device, seed=seed, num_envs=1, instruction_type="default")
    return env, cfg, primary_instruction(cfg.instruction)[1], info


def _np(x):
    import torch
    import warp as wp
    if isinstance(x, wp.array):
        x = wp.to_torch(x)
    if hasattr(x, "torch"):
        x = x.torch
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class ContactRig:
    """Per-physics-step Isaac force readout plus one record per 15 Hz control step (test instrumentation only).

    Hooks env.scene.update (called once per physics substep inside env.step) and rb.on_step (once per control step)."""

    def __init__(self, env, rb):
        import torch
        import warp as wp
        self.torch, self.wp = torch, wp
        self.env, self.rb = env, rb
        self.robot = env.scene["robot"]
        self.view = self.robot.root_physx_view
        self.mount = list(self.robot.body_names).index("base_link")
        self.net = env.scene.sensors["v9_rig_hand"]
        self.bodies = [(b, env.scene.sensors[f"v9_rig_b_{b}"]) for b in GRIPPER_BODIES]
        self.cm = None                  # DroidControllerModel for the prediction lag (attach_model)
        self._sub = []
        self.records = []
        self.label = ""
        self._prev = None
        self._prev_p = None
        self._orig_update = env.scene.update
        env.scene.update = self._scene_update
        rb.on_step = self._on_step

    # -- physics substep
    def _scene_update(self, dt):
        self._orig_update(dt)
        torch = self.torch
        rows = []
        for _, s in self.bodies:
            d = s.data
            rows.append(d.force_matrix_w.torch[0, 0].sum(0))
            rows.append(d.friction_forces_w.torch[0, 0].sum(0))
        normal = torch.stack(rows[0::2]).sum(0)
        friction = torch.stack(rows[1::2]).sum(0)
        net = self.net.data.net_forces_w.torch[0].sum(0)
        inc = self.view.get_link_incoming_joint_force()
        inc = self.wp.to_torch(inc) if isinstance(inc, self.wp.array) else inc
        inc = inc.reshape(-1, 6)[self.mount, :3].to(normal.device, normal.dtype)
        self._sub.append(torch.cat([normal, friction, net, inc]))

    # -- control step
    def _on_step(self, rb, *_):
        S = self.torch.stack(self._sub).cpu().numpy() if self._sub else np.zeros((0, 12))
        self._sub = []
        normal, friction, net, mount = S[:, 0:3], S[:, 3:6], S[:, 6:9], S[:, 9:12]
        total = normal + friction
        rm = rb.model
        q = rb.q()
        qd = rb.joint_vel()
        R, p = rb.eef_pose()
        J = rm.jacobian(q[None])[0]
        v = J[:3] @ qd[:7]
        F_obs, M_obs = rb.wrench()
        tau_proj = _np(self.view.get_dof_projected_joint_forces()).reshape(-1)[:7].astype(float)
        w_proj = -np.linalg.solve(J @ J.T, J @ tau_proj)
        jp = _np(self.robot.data.joint_pos)[0]
        lag = None
        if self._prev is not None and self.cm is not None:
            # One-step free-motion prediction of this step, made as ReHAMMotion._contact_predictor makes it: the joint-PD
            # transition DroidControllerModel.predict_joint_step from the pre-step state under the actuator target
            # actually applied this step (rb.last_q_applied = actuator_target(dls_joint_target(..), tau_load)).
            q0, qd0 = self._prev
            q_pred, _ = self.cm.predict_joint_step(q0[:7], qd0[:7], np.asarray(rb.last_q_applied, float),
                                                   rb.last_tau_load)
            _, p_pred = rm.site_pose(rm.full_q(q_pred[None], 0.5 * (q[7] - q[8])))
            lag = float(np.linalg.norm(p - p_pred[0]))
        self._prev = (q.copy(), qd.copy())
        # Finite-difference hand velocity over this control step. Under a stalled contact PhysX reports joint
        # velocities that do not match the motion (J qd ~ 2 cm/s with the hand static), so both are recorded.
        v_fd = None if self._prev_p is None else (p - self._prev_p) / CONTROL_DT
        self._prev_p = p.copy()
        st = substep_stats(total)
        rec = {
            "step": rb.steps, "label": self.label, "p": p, "z_axis": R[:, 2], "v": v, "v_fd": v_fd, "q": q[:7],
            "gap_mm": 1e3 * rb.finger_opening(), "finger_rad": rb.finger_joint_rad(), "gripper_joints": jp[7:],
            "grip_cmd": rb.grip_cmd, "F_max_N": st["max_N"], "F_mean_N": st["mean_N"], "F_last_N": st["last_N"],
            "F_max_vec": st["max_vec"], "F_sub_N": np.linalg.norm(total, axis=1),
            "Fn_max_N": float(np.linalg.norm(normal, axis=1).max()) if len(S) else 0.0,
            "Fnet_normal_max_N": float(np.linalg.norm(net, axis=1).max()) if len(S) else 0.0,
            "Fmount_max_N": float(np.linalg.norm(mount, axis=1).max()) if len(S) else 0.0,
            "Fmount_mean_N": float(np.linalg.norm(mount, axis=1).mean()) if len(S) else 0.0,
            "F_jproj": w_proj[:3], "F_obs": F_obs, "M_obs": M_obs, "lag_m": lag,
            "q_cmd": rb.last_q_cmd, "p_goal": rb.last_goal[1],
        }
        self.records.append(rec)

    def attach_model(self, cm):
        self.cm = cm


    def take(self, start: int = 0):
        return self.records[start:]


# ----------------------------------------------------------------------------------------------- harness plumbing
def make_bundle(rb, instruction, run_dir: Path, device: str):
    """ReHAMHarness + ReHAMProtocol + ReHAMMotion built as the smoke test builds them (no model, no SAM)."""
    from reham_robolab.protocol import ReHAMProtocol
    from reham_robolab.reham import ReHAMHarness, ReHAMMotion

    h = ReHAMHarness(rb, instruction=instruction, run_dir=run_dir, astra=_NoModel(), segmenter=None,
                     log_images=False, trace_device=device)
    frames = h.capture_triplet()
    h.build_scene(frames[:2])
    protocol = ReHAMProtocol(h)
    motion = ReHAMMotion(h, protocol)
    motion.observe(*frames)
    return h, protocol, motion


def run_candidate(motion, candidate: dict, frame_id: int) -> dict:
    """One segment through the real protocol validation and ReHAMMotion.execute."""
    from reham_robolab.protocol import validate_contract

    contract = validate_contract(
        {"status": "execute", "why": "v9 M0 Isaac contact rig", "obstacle_map": None, "measurements": [],
         "segments": [{"object": None, "checkpoint": None, "candidates": [candidate]}]},
        frame_id=frame_id, image_shape=(360, 640))
    return motion.execute(contract["segments"][0])


def contact_move(xyz, relative=False):
    return {"skill": "move_relative" if relative else "move_to_pose", "xyz_m": [float(v) for v in xyz],
            "quaternion_wxyz": None, "profile": "contact"}


def ik_near(rm, R, p, q_ref):
    sols = rm.solve_ik(R, p, q_ref, n_random=24)
    if not len(sols):
        raise RuntimeError(f"no IK solution for {np.round(p, 3)}")
    lim = rm.limits[:7]
    margin = np.minimum(sols - lim[:, 0], lim[:, 1] - sols).min(1)
    ok = sols[margin > 0.08] if (margin > 0.08).any() else sols
    return ok[np.argmin(np.abs(ok - q_ref[:7]).max(axis=1))]


def goto(rb, R, p, steps: int = 40, grip: float = -1.0, settle: int = 15):
    """Test-only positioning: joint-space interpolation to an IK solution, then a settle hold."""
    q0 = rb.q()[:7]
    q1 = ik_near(rb.model, R, p, q0)
    n = max(1, int(steps))
    for k in range(1, n + 1):
        rb.step_joints(q0 + (q1 - q0) * k / n, grip=grip)
    for _ in range(settle):
        rb.step_joints(q1, grip=grip)
        if np.abs(rb.joint_vel()[:7]).max() < 0.005:
            break
    return q1


def leash_move(rb, R_goal, target, leash_m: float, max_steps: int, grip: float = -1.0, posture=None,
               stop_m: float = 0.002):
    """Synthetic constant-leash motion, the v8 _contact free-mode law with a chosen leash (observer calibration and
    the emulated F0 back-off). No obstacle or joint-limit logic: free space and fixed short holds only."""
    from reham_robolab.geometry import rot_err, rotvec_to_mat
    posture = rb.posture.copy() if posture is None else posture
    for _ in range(int(max_steps)):
        R, p = rb.eef_pose()
        dp, dr = np.asarray(target) - p, rot_err(R_goal, R)
        ep, er = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
        if stop_m is not None and ep <= stop_m:
            return True
        frac = min(1.0, leash_m / max(ep, 1e-10), 0.1 / max(er, 1e-10))
        rb.step(rotvec_to_mat(frac * dr) @ R, p + frac * dp, grip=grip, posture=posture)
    return False


def clear_table(env, keep: dict, park_xy=(0.5, 1.6)):
    """Move every scene object off the table onto the ground (test-only simulator write); `keep` maps object name to
    an env-local xyz to place it at instead. The task table itself never moves. Every object gets its spawn
    orientation back (v9 Rev 6.3 rig fix: before, only the position was reset, so an object turned by one case kept its
    yaw in the next; M0_REPORT.md, the marker at 47 deg)."""
    placed = {}
    origin = _np(env.scene.env_origins)[0]
    k = 0
    for name, obj in env.scene.rigid_objects.items():
        if name == "table":
            continue
        st = obj.data.root_state_w.torch.clone()
        if name in keep:
            xyz = np.asarray(keep[name], float)
        else:
            xyz = np.array([park_xy[0] + 0.3 * k, park_xy[1], -0.55])
            k += 1
        st[0, :3] = _tensor_like(xyz + origin, st)
        from robolab.core.utils.isaaclab_compat import as_torch
        default = as_torch(obj.data.default_root_state)  # spawn orientation (same convention as root_state_w)
        st[0, 3:7] = default[0, 3:7].to(st.device, st.dtype)
        st[0, 7:] = 0.0
        obj.write_root_state_to_sim(st)
        placed[name] = xyz.tolist()
    return placed


def _tensor_like(x, like):
    import torch
    return torch.as_tensor(np.asarray(x, dtype=float), device=like.device, dtype=like.dtype)


def table_top_z(env) -> dict:
    """Simulator truth (test only): the task table's top surface and extent from its USD collider bounds."""
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    path = env.scene["table"].cfg.prim_path.replace("env_.*", "env_0")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    best = None
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
            area = (hi[0] - lo[0]) * (hi[1] - lo[1])
            if best is None or area > best[0]:
                best = (area, lo, hi)
    origin = _np(env.scene.env_origins)[0]
    _, lo, hi = best
    return {"z": float(hi[2] - origin[2]), "lo": (lo - origin).tolist(), "hi": (hi - origin).tolist()}


def object_bounds(env, name) -> dict:
    """Simulator truth (test only): env-local axis-aligned bounds of a rigid object at its live pose.

    The USD stage keeps the spawn transform (PhysX state lives in Fabric), so the USD bounds are shifted by the live
    root displacement. Valid while the object keeps its spawn orientation (it is placed upright by clear_table)."""
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    obj = env.scene[name]
    prim = stage.GetPrimAtPath(obj.cfg.prim_path.replace("env_.*", "env_0"))
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim).ComputeAlignedRange()
    usd_root = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    shift = _np(obj.data.root_pos_w)[0].astype(float) - usd_root
    origin = _np(env.scene.env_origins)[0]
    return {"lo": (np.array(r.GetMin()) + shift - origin).tolist(), "hi": (np.array(r.GetMax()) + shift - origin).tolist(),
            "usd_shift": shift.tolist()}


# ----------------------------------------------------------------------------------------------- analysis
def _steps(recs, key):
    return np.array([r[key] for r in recs], dtype=float)


def _leads(recs, p_before):
    """Commanded lead |p_goal(k) - p(k-1)| per control step (the leash the harness actually used)."""
    out, prev = [], np.asarray(p_before, dtype=float)
    for r in recs:
        out.append(float(np.linalg.norm(np.asarray(r["p_goal"]) - prev)))
        prev = np.asarray(r["p"], dtype=float)
    return np.array(out)


def analyze_contact_segment(recs, result, p_before, F0_obs, rm=None, bias_B=None, steady_steps=10) -> dict:
    """Peak/steady Isaac contact force of one contact segment, with the observer, the mount cross-check, the commanded
    lead, the K_F model force and an offline replay of the F2 touch test on this (v8 or v9) trajectory."""
    if not recs:
        return {"result": result, "steps": 0}
    F = segment_force_summary(_steps(recs, "F_max_N"), _steps(recs, "F_mean_N"), steady_steps)
    Fm = segment_force_summary(_steps(recs, "Fmount_max_N"), _steps(recs, "Fmount_mean_N"), steady_steps)
    Fn = float(_steps(recs, "Fn_max_N").max())
    obs = np.array([np.asarray(r["F_obs"]) - np.asarray(F0_obs) for r in recs])
    obs_mag = np.linalg.norm(obs, axis=1)
    jproj = np.linalg.norm(np.array([r["F_jproj"] for r in recs]), axis=1)
    leads = _leads(recs, p_before)
    z = np.array([r["p"][2] for r in recs])
    speed = np.linalg.norm(np.array([r["v"] for r in recs]), axis=1)
    on = F["onset_step"]
    out = {
        "result": {k: v for k, v in result.items() if k in ("ok", "reason", "actions", "position_error_m",
                                                             "progress_along_target_m", "force_change_world_N",
                                                             "lateral_deflection_m", "candidate")},
        "steps": len(recs),
        "isaac_total": F,                     # normal + friction, per-body sensors, physics-step max per control step
        "isaac_mount": Fm,                    # PhysX incoming joint force at the gripper mount (cross-check)
        "isaac_normal_only_peak_N": Fn,       # what ContactSensor.net_forces_w alone would report
        "peak_vector_N": recs[F["peak_step"]]["F_max_vec"] if F["peak_step"] is not None else None,
        "observer_change_at_peak_N": float(obs_mag[F["peak_step"]]) if F["peak_step"] is not None else None,
        "observer_change_max_N": float(obs_mag.max()),
        "observer_change_steady_N": float(np.median(obs_mag[-steady_steps:])),
        "jproj_steady_N": float(np.median(jproj[-steady_steps:])),
        "lead_steady_m": float(np.median(leads[-steady_steps:])),
        "stall_speed_reported_m_s": float(np.median(speed[-steady_steps:])),
        "stall_speed_fd_m_s": float(np.median([np.linalg.norm(r["v_fd"]) for r in recs[-steady_steps:]
                                               if r.get("v_fd") is not None] or [np.nan])),
        "lag_stall_mm": float(np.median([1e3 * r["lag_m"] for r in recs[-steady_steps:] if r["lag_m"] is not None]
                                        or [np.nan])),
        "lag_max_mm": float(max([1e3 * r["lag_m"] for r in recs if r["lag_m"] is not None], default=np.nan)),
        "lead_max_m": float(leads.max()),
        "approach_speed_m_s": float(np.median(speed[max(0, on - 6):on])) if on else None,
        "hand_z_start": float(recs[0]["p"][2]), "hand_z_end": float(z[-1]),
        "hand_z_at_onset": float(z[on]) if on is not None else None,
        "gate_peak_le_50N": bool(F["peak_N"] <= F2_PEAK_GATE_N),
        "gate_steady_le_22N": bool(F["steady_N"] <= F2_STEADY_GATE_N),
    }
    if rm is not None:
        q_end = np.asarray(recs[-1]["q"], dtype=float)
        J = rm.jacobian(rm.full_q(q_end[None], 0.04))[0]
        kf = force_stiffness_KF(J, [0.0, 0.0, -1.0])
        out["K_F_down_N_per_m"] = kf
        out["model_static_force_N"] = kf * out["lead_steady_m"]
    trig = touch_trigger_steps(recs, F0_obs, bias_B)
    out["f2_touch_replay"] = {
        "first_step_f_corr": trig["f_corr"], "first_step_lag": trig["lag"], "contact_onset_step": on,
        "f_corr_before_contact": bool(trig["f_corr"] is not None and on is not None and trig["f_corr"] < on),
        "lag_before_contact": bool(trig["lag"] is not None and on is not None and trig["lag"] < on),
        "bias_B_used": bias_B is not None,
    }
    return out


def _gap_series(recs):
    return np.array([r["gap_mm"] / 1e3 for r in recs])


def analyze_close(recs_close, recs_after, result, entry_gap_m, entry_p, entry_z_axis) -> dict:
    gaps = _gap_series(recs_close)
    after_rad = [r["finger_rad"] for r in recs_after]
    oc = close_outcome(result["reason"], entry_gap_m, gaps, recs_close[-1]["finger_rad"] if recs_close else 0.0,
                       after_rad)
    seq = list(recs_close) + list(recs_after)
    onset = first_onset(_gap_series(seq), entry_gap_m)
    approach = np.asarray(entry_z_axis, dtype=float)
    rise = None
    if onset is not None:
        # Hand displacement along -approach (back-off direction) when the fingers started.
        rise = float((np.asarray(seq[onset]["p"]) - np.asarray(entry_p)) @ (-approach))
    oc.update({
        "steps": len(recs_close), "entry_gap_mm": 1e3 * entry_gap_m,
        "gap_at_return_mm": float(recs_close[-1]["gap_mm"]) if recs_close else None,
        "finger_rad_at_return": float(recs_close[-1]["finger_rad"]) if recs_close else None,
        "onset_step_from_close_start": onset, "onset_in_close": bool(onset is not None and onset < len(recs_close)),
        "hand_backoff_at_onset_mm": None if rise is None else 1e3 * rise,
        "contact_force_during_close_N": percentiles(_steps(recs_close, "F_mean_N")) if recs_close else None,
        "result": {k: v for k, v in result.items() if k in ("ok", "reason", "actions", "position_error_m",
                                                             "orientation_error_rad")},
    })
    return oc


def compact(recs, keys=("step", "label", "p", "v", "v_fd", "gap_mm", "finger_rad", "gripper_joints", "grip_cmd", "F_max_N",
                         "F_mean_N", "F_sub_N", "F_max_vec", "Fn_max_N", "Fnet_normal_max_N", "Fmount_max_N",
                         "Fmount_mean_N", "F_jproj", "F_obs", "lag_m", "p_goal")):
    return [_f({k: r.get(k) for k in keys}) for r in recs]


# ----------------------------------------------------------------------------------------------- phases
class Ctx:
    """State shared by the phases of one rig process."""

    def __init__(self, args, env, rb, rig, instruction, table, out: Path, placed: dict):
        self.args, self.env, self.rb, self.rig = args, env, rb, rig
        self.instruction, self.table, self.out, self.placed = instruction, table, out, placed
        self.table_z = table["z"]
        self.device = str(args.device or "cuda:0")
        self.R_down = rb.eef_pose()[0].copy()
        self.n_bundle = 0
        self.bias_B = None

    def bundle(self, tag):
        self.n_bundle += 1
        run_dir = self.out / "harness_runs" / f"{self.n_bundle:03d}_{tag}"
        h, protocol, motion = make_bundle(self.rb, self.instruction, run_dir, self.device)
        self.rig.attach_model(h.cm)
        return h, protocol, motion

    def seg(self, label, motion, candidate):
        start = len(self.rig.records)
        self.rig.label = label
        res = run_candidate(motion, candidate, self.rb.steps)
        print(f"[rig] {label}: {res.get('reason')} in {res.get('actions')} steps", flush=True)
        return res, self.rig.take(start)

    def place(self, xy, tip_height, steps=40, label="position"):
        """Hand pointing straight down over xy, open fingertips tip_height above the table (via a high waypoint)."""
        rb = self.rb
        self.rig.label = label
        z_hi = grip_site_z_for_tips(self.table_z, -0.15)
        _, p = rb.eef_pose()
        if p[2] < z_hi - 0.01:
            goto(rb, self.R_down, [p[0], p[1], z_hi], steps=20)
        goto(rb, self.R_down, [xy[0], xy[1], z_hi], steps=steps)
        goto(rb, self.R_down, [xy[0], xy[1], grip_site_z_for_tips(self.table_z, -tip_height)], steps=25)


def phase_readout(ctx, configs=("A", "C"), press_steps=30) -> dict:
    """Validate the readout. A fingertip pressing still on the table must read the arm's push (PhysX joint forces and
    the mount force agree with the contact sensors); free motion must read ~0 N."""
    rb, out = ctx.rb, {}
    for name in configs:
        xy = CONFIGS[name]
        ctx.place(xy, 0.03)
        target = np.array([xy[0], xy[1], grip_site_z_for_tips(ctx.table_z, 0.03)])
        start = len(ctx.rig.records)
        ctx.rig.label = f"readout/{name}/descend"
        leash_move(rb, ctx.R_down, target, 0.005, max_steps=40, stop_m=None)
        mid = len(ctx.rig.records)
        ctx.rig.label = f"readout/{name}/press"
        leash_move(rb, ctx.R_down, target, 0.005, max_steps=press_steps, stop_m=None)
        recs = ctx.rig.take(start)
        press = ctx.rig.take(mid)
        free = [r for r in recs if r["F_max_N"] <= CONTACT_ON_N]
        free = free[: max(0, next((i for i, r in enumerate(recs) if r["F_max_N"] > CONTACT_ON_N), len(recs)))]
        q_end = np.asarray(press[-1]["q"], dtype=float)
        J = rb.model.jacobian(rb.model.full_q(q_end[None], 0.04))[0]
        kf = force_stiffness_KF(J, [0.0, 0.0, -1.0])
        lead = float(np.median(_leads(press, recs[len(recs) - len(press) - 1]["p"])))
        sensor = _steps(press, "F_mean_N")
        mount = _steps(press, "Fmount_mean_N")
        jproj = np.linalg.norm(np.array([r["F_jproj"] for r in press]), axis=1)
        vec = np.array([r["F_max_vec"] for r in press])
        out[name] = {
            "free_steps": len(free),
            "free_contact_max_N": float(max([r["F_max_N"] for r in free], default=0.0)),
            "free_mount_max_N": float(max([r["Fmount_max_N"] for r in free], default=0.0)),
            "free_speed_m_s": percentiles(np.linalg.norm(np.array([r["v"] for r in free]), axis=1)) if free else None,
            "press_sensor_total_N": percentiles(sensor),
            "press_sensor_normal_only_N": percentiles(_steps(press, "Fn_max_N")),
            "press_mount_N": percentiles(mount),
            "press_jproj_N": percentiles(jproj),
            "press_vector_N_median": np.median(vec, axis=0).tolist(),
            "press_observer_N": np.median(np.array([r["F_obs"] for r in press]), axis=0).tolist(),
            "press_speed_reported_m_s": float(np.median(np.linalg.norm(np.array([r["v"] for r in press]), axis=1))),
            "press_speed_fd_m_s": float(np.median([np.linalg.norm(r["v_fd"]) for r in press if r.get("v_fd") is not None])),
            "press_lag_mm": percentiles([1e3 * r["lag_m"] for r in press if r["lag_m"] is not None]),
            "press_lead_m": lead, "K_F_down_N_per_m": kf, "model_K_F_times_lead_N": kf * lead,
            "sensor_over_mount": float(np.median(sensor) / max(np.median(mount), 1e-9)),
            "sensor_over_jproj": float(np.median(sensor) / max(np.median(jproj), 1e-9)),
        }
        print(f"[rig] readout {name}: {json.dumps(_f(out[name], 3))}", flush=True)
    return {"summary": out}


OBSERVER_CENTERS = {"near": ((0.45, 0.00), 0.25), "far": ((0.65, -0.20), 0.15)}  # grip-site xy, tip height above table


def _observer_fit(ctx, legs) -> dict:
    """Observer-vs-velocity fits and prediction-lag statistics over a set of constant-leash legs.

    Steady samples drop the first 10 and last 6 steps of each leg (acceleration, the observer EMA transient, the stop)."""
    records = ctx.rig.records
    steady, all_recs, per_leash = [], [], {}
    for _, L, s, e in legs:
        recs = records[s:e]
        all_recs += recs
        mid = recs[10:-6] if len(recs) > 22 else []
        steady += mid
        per_leash.setdefault(L, []).extend(mid)
    ema_of = {}
    for _, _, s, e in legs:
        # The observer is an EMA (0.25 new sample); compare also against the same EMA of the velocity.
        ema = None
        for i in range(s, e):
            v = np.asarray(records[i]["v"], dtype=float)
            ema = v if ema is None else 0.25 * v + 0.75 * ema
            ema_of[i] = ema
    idx = {id(r): i for i, r in enumerate(records)}
    F = [r["F_obs"] for r in steady]
    fd = [r for r in steady if r.get("v_fd") is not None]
    lags = np.array([r["lag_m"] for r in all_recs if r["lag_m"] is not None])
    first = [records[s]["lag_m"] for _, _, s, e in legs if e > s and records[s]["lag_m"] is not None]
    per = {}
    for L, recs in sorted(per_leash.items()):
        if not recs:
            continue
        legs_L = [records[s:e] for _, LL, s, e in legs if LL == L]
        per[f"L{L:g}mm"] = {
            "speed_m_s": percentiles(np.linalg.norm(np.array([r["v"] for r in recs]), axis=1)),
            "observer_N": percentiles(np.linalg.norm(np.array([r["F_obs"] for r in recs]), axis=1)),
            "lag_steady_mm": percentiles([1e3 * r["lag_m"] for r in recs if r["lag_m"] is not None]),
            "lag_whole_legs_mm": percentiles([1e3 * r["lag_m"] for g in legs_L for r in g if r["lag_m"] is not None])}
    return {"fit_v": fit_velocity_bias([r["v"] for r in steady], F),
            "fit_v_ema": fit_velocity_bias([ema_of[idx[id(r)]] for r in steady], F),
            "fit_v_fd": fit_velocity_bias([r["v_fd"] for r in fd], [r["F_obs"] for r in fd]),
            "lag_all_mm": percentiles(1e3 * lags), "lag_first_step_of_leg_mm": percentiles(1e3 * np.asarray(first)),
            "eps_track_mm": 1e3 * EPS_TRACK_M, "lag_ge_eps_track_steps": int((lags >= EPS_TRACK_M).sum()),
            "per_leash": per,
            "contact_max_N_in_free_space": float(max([r["F_max_N"] for r in all_recs], default=0.0))}


def phase_observer(ctx, leashes_mm=(3, 7, 11, 14), half=0.05, centers=("near", "far"), real_moves=True) -> dict:
    """Free-space calibration: observer force vs end-effector velocity, and the one-step prediction lag.

    Constant-leash legs along +-x, +-y, +-z (10 cm) at each centre with the posture fixed; leashes 3-14 mm give
    1.3-6 cm/s. Then four real v8/v9 contact move_relative segments (7 cm) in free space."""
    rb = ctx.rb
    legs_by_center, out = {}, {"centers": {}}
    for cname in centers:
        xy, height = OBSERVER_CENTERS[cname]
        ctx.place(xy, height)
        c = np.array([xy[0], xy[1], grip_site_z_for_tips(ctx.table_z, -height)])
        posture = rb.posture.copy()
        legs = legs_by_center.setdefault(cname, [])
        for L in leashes_mm:
            for ax, u in zip("xyz", np.eye(3)):
                a, b = c - half * u, c + half * u
                ctx.rig.label = "observer/reposition"
                leash_move(rb, ctx.R_down, a, 0.010, 200, posture=posture)
                ctx.rig.label = "observer/settle"
                rb.hold(4)
                for tag, tgt in (("+", b), ("-", a)):
                    start = len(ctx.rig.records)
                    label = f"observer/{cname}/L{L:g}/{ax}{tag}"
                    ctx.rig.label = label
                    leash_move(rb, ctx.R_down, tgt, L / 1000.0, 400, posture=posture)
                    legs.append((label, L, start, len(ctx.rig.records)))
            ctx.rig.label = "observer/reposition"
            leash_move(rb, ctx.R_down, c, 0.010, 200, posture=posture)
        out["centers"][cname] = {"xy": xy, "tip_height_m": height, **_observer_fit(ctx, legs)}
    pooled = [leg for legs in legs_by_center.values() for leg in legs]
    out["pooled"] = _observer_fit(ctx, pooled)
    out["legs"] = pooled
    fit = out["pooled"]["fit_v"]
    ctx.bias_B = fit["matrix"]["B"] if "matrix" in fit else None
    if real_moves:
        # The real _contact free-space law (contact move_relative), nothing near the hand.
        xy, height = OBSERVER_CENTERS[centers[0]]
        ctx.place(xy, height)
        h, protocol, motion = ctx.bundle("observer_real")
        real = {}
        for tag, d in (("down", (0, 0, -0.07)), ("up", (0, 0, 0.07)), ("left", (0, 0.07, 0)), ("right", (0, -0.07, 0))):
            F0 = rb.wrench()[0]
            res, recs = ctx.seg(f"observer/real/{tag}", motion, contact_move(d, relative=True))
            sp = np.linalg.norm(np.array([r["v"] for r in recs]), axis=1)
            obs = np.linalg.norm(np.array([np.asarray(r["F_obs"]) - F0 for r in recs]), axis=1)
            B = np.zeros((3, 3)) if ctx.bias_B is None else np.asarray(ctx.bias_B)
            fcorr = [np.linalg.norm(np.asarray(r["F_obs"]) - F0 - B @ np.asarray(r["v"])) for r in recs]
            real[tag] = {"result": res.get("reason"), "steps": len(recs), "speed_m_s": percentiles(sp),
                         "observer_change_N": percentiles(obs), "f_corr_N": percentiles(fcorr),
                         "lag_mm": percentiles([1e3 * r["lag_m"] for r in recs if r["lag_m"] is not None]),
                         "contact_max_N": float(max([r["F_max_N"] for r in recs], default=0.0))}
        h.close()
        out["real_contact_moves"] = real
    print(f"[rig] observer fit: {json.dumps(_f({k: fit.get(k) for k in ('magnitude', 'along')}, 3))}", flush=True)
    return out


def phase_rigid(ctx, configs=("A", "B", "C"), depth=0.03, start_height=0.04) -> dict:
    """Open hand straight down onto the table through a contact move_to_pose (target: fingertips `depth` below)."""
    rb, out = ctx.rb, {}
    for name in configs:
        try:
            xy = CONFIGS[name]
            ctx.place(xy, start_height)
            h, protocol, motion = ctx.bundle(f"rigid_{name}")
            F0 = rb.wrench()[0].copy()
            p_before = rb.eef_pose()[1].copy()
            target = [xy[0], xy[1], grip_site_z_for_tips(ctx.table_z, depth)]
            res, recs = ctx.seg(f"rigid/{name}/descend", motion, contact_move(target))
            out[name] = analyze_contact_segment(recs, res, p_before, F0, rb.model, ctx.bias_B)
            out[name].update(target_xyz=target, visual_table_z=h.visual_table_z, true_table_z=ctx.table_z,
                             start_xyz=p_before.tolist())
            h.close()
            print(f"[rig] rigid {name}: peak {out[name]['isaac_total']['peak_N']:.1f} N, steady "
                  f"{out[name]['isaac_total']['steady_N']:.1f} N, {res.get('reason')}", flush=True)
        except Exception as exc:          # keep the other configurations; the failure is reported
            traceback.print_exc()
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[rig] rigid {name}: ERROR {out[name]['error']}", flush=True)
    return {"summary": out}


def phase_f0(ctx, configs=("A", "B", "C"), backoffs_mm=(0, 1, 2, 3, 5, 8, 12, 15), light=True, cube=True) -> dict:
    """Stall the open hand on a surface, then set_gripper close in place (plan 2.0 mechanism and the F0 gate)."""
    scenarios = [("strong", n, 0.03, None) for n in configs]
    if light:
        scenarios.append(("light", configs[0], 0.002, None))   # 2 mm lead at the stall instead of v8's 5 mm leash
    scenarios += [("backoff", configs[0], 0.03, d) for d in backoffs_mm]
    if cube and "rubiks_cube" in ctx.placed:
        scenarios.append(("cube", "cube", 0.03, None))
    out = {}
    for kind, name, depth, d in scenarios:
        key = f"{kind}_{name}" + ("" if d is None else f"_{d}mm")
        try:
            out[key] = f0_scenario(ctx, kind, name, depth, d)
        except Exception as exc:          # keep the other scenarios; the failure is reported
            traceback.print_exc()
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[rig] f0 {key}: {json.dumps(_f(out[key].get('close', out[key]), 3))}", flush=True)
    return {"summary": out}


def f0_scenario(ctx, kind, name, depth, backoff_mm):
    rb = ctx.rb
    surface_z = ctx.table_z
    if name == "cube":
        b = object_bounds(ctx.env, "rubiks_cube")
        cx, cy = 0.5 * (b["lo"][0] + b["hi"][0]), 0.5 * (b["lo"][1] + b["hi"][1])
        surface_z = b["hi"][2]
        # One fingertip over the cube's top centre: the jaw axis (site x) is world +y with the hand pointing down;
        # the pad centres sit about half the open inner gap plus half a pad (42.3 + 3.0 mm) from the grip site.
        xy = (cx, cy + 0.0453)
    else:
        xy = CONFIGS[name]
    ctx.place(xy, (surface_z - ctx.table_z) + 0.04)
    h, protocol, motion = ctx.bundle(f"f0_{kind}_{name}")
    F0 = rb.wrench()[0].copy()
    p_before = rb.eef_pose()[1].copy()
    tip_z = surface_z - depth
    target = [xy[0], xy[1], tip_z + TIP_AHEAD_OPEN_M]
    res_d, recs_d = ctx.seg(f"f0/{kind}/{name}/descend", motion, contact_move(target))
    out = {"surface_z": surface_z, "target_xyz": target,
           "descend": analyze_contact_segment(recs_d, res_d, p_before, F0, rb.model, ctx.bias_B)}
    # The stall interrupts the queue; the next model call re-observes before it sends close (run_reham).
    motion.observe(*h.capture_triplet())
    entry_R, entry_p = rb.eef_pose()
    entry_R, entry_p = entry_R.copy(), entry_p.copy()
    entry_gap = rb.finger_opening()
    res_c, recs_c = ctx.seg(f"f0/{kind}/{name}/close", motion, {"skill": "close"})
    if kind == "backoff":
        # Emulate the F0 relief (plan 2.0 rule 3) on top of whatever the close returned: hold the closing gripper at
        # entry_p - d * entry_R[:, 2] with the v8 5 mm leash for N_relief = 10 steps (+10 to see where it settles).
        start = len(ctx.rig.records)
        ctx.rig.label = f"f0/{kind}/{name}/backoff"
        tgt = entry_p - (backoff_mm / 1000.0) * entry_R[:, 2]
        leash_move(rb, entry_R, tgt, 0.005, 20, grip=1.0, stop_m=None)
        recs_a = ctx.rig.take(start)
        res_a = {"reason": "emulated_backoff", "actions": len(recs_a)}
    else:
        res_a, recs_a = ctx.seg(f"f0/{kind}/{name}/lift", motion, contact_move((0.0, 0.0, 0.05), relative=True))
    close = analyze_close(recs_c, recs_a, res_c, entry_gap, entry_p, entry_R[:, 2])
    after_gaps = _gap_series(recs_a)
    on_after = first_onset(after_gaps, entry_gap)
    out.update({
        "close": close,
        "after": {"kind": "emulated_backoff" if kind == "backoff" else "v8_lift_move_relative_+5cm",
                  "backoff_mm": backoff_mm, "result": {k: v for k, v in res_a.items() if k in ("ok", "reason", "actions")},
                  "onset_step": on_after, "fingers_started_within_10": bool(on_after is not None and on_after < 10),
                  "gap_after_10_mm": float(after_gaps[min(9, len(after_gaps) - 1)] * 1e3) if len(after_gaps) else None,
                  "min_gap_mm": float(after_gaps.min() * 1e3) if len(after_gaps) else None,
                  "hand_rise_at_onset_mm": None if on_after is None else
                  1e3 * float((np.asarray(recs_a[on_after]["p"]) - entry_p) @ (-entry_R[:, 2])),
                  "contact_force_at_onset_N": None if on_after is None else float(recs_a[on_after]["F_mean_N"]),
                  "gap_end_mm": float(recs_a[-1]["gap_mm"]) if recs_a else None,
                  "contact_force_end_N": float(recs_a[-1]["F_mean_N"]) if recs_a else None,
                  "hand_rise_end_mm": 1e3 * float((np.asarray(recs_a[-1]["p"]) - entry_p) @ (-entry_R[:, 2]))
                  if recs_a else None,
                  "fully_closed": bool(recs_a and recs_a[-1]["gap_mm"] < 3.0)},
    })
    res_o, recs_o = ctx.seg(f"f0/{kind}/{name}/open", motion, {"skill": "open"})
    out["open"] = {"reason": res_o.get("reason"), "gap_mm": float(recs_o[-1]["gap_mm"]) if recs_o else None}
    h.close()
    return out


# ----------------------------------------------------------------------------------------------- main
def _summary_md(meta, results) -> str:
    L = [f"# v9 M0 Isaac contact rig: {meta['harness']['harness_version']} {','.join(meta['harness']['v9_flags'])}",
         "", f"task {meta['task']}, table top z {meta['table']['z']:.4f} m, started {meta['started']}", ""]
    if "readout" in results:
        L.append("## readout (static fingertip press, 5 mm leash; medians)")
        for k, r in results["readout"]["summary"].items():
            L.append(f"- {k}: sensor total {r['press_sensor_total_N']['p50']:.1f} N (normal only "
                     f"{r['press_sensor_normal_only_N']['p50']:.1f}), mount {r['press_mount_N']['p50']:.1f} N, "
                     f"J*tau_projected {r['press_jproj_N']['p50']:.1f} N, K_F*lead {r['model_K_F_times_lead_N']:.1f} N, "
                     f"observer {np.linalg.norm(r['press_observer_N']):.1f} N; free-air max {r['free_contact_max_N']:.2f} N")
    if "observer" in results:
        L += ["", "## observer (free space, constant-leash legs; observer = rb.wrench() force)"]
        for cname, o in list(results["observer"].get("centers", {}).items()) + [("pooled", results["observer"]["pooled"])]:
            fm, fa = o["fit_v"].get("magnitude", {}), o["fit_v"].get("along", {})
            mt = o["fit_v"].get("matrix", {})
            diag = [mt["B"][i][i] for i in range(3)] if mt else [float("nan")] * 3
            L.append(f"- {cname}: |F| = {fm.get('slope_origin', float('nan')):.1f} |v| N/(m/s) (line {fm.get('slope', float('nan')):.1f}"
                     f" + {fm.get('intercept', float('nan')):.2f} N, r {fm.get('r', float('nan')):.2f}); along -v "
                     f"{-fa.get('slope_origin', float('nan')):.1f}; B diag {diag[0]:.1f}/{diag[1]:.1f}/{diag[2]:.1f}, R^2 "
                     f"{mt.get('r2', float('nan')):.3f}; |F-Bv-c| p99 {o['fit_v'].get('residual_matrix_N', {}).get('p99', float('nan')):.2f} N; "
                     f"raw |F| max {o['fit_v'].get('raw_N', {}).get('p100', float('nan')):.2f} N at <= "
                     f"{o['fit_v'].get('speed_m_s', {}).get('p100', float('nan')):.3f} m/s; lag p50/p99/max "
                     f"{o['lag_all_mm']['p50'] or 0:.3f}/{o['lag_all_mm']['p99'] or 0:.3f}/{o['lag_all_mm']['p100'] or 0:.3f} mm "
                     f"(first step of a leg max {o['lag_first_step_of_leg_mm']['p100'] or 0:.3f}); steps >= eps_track "
                     f"{o['lag_ge_eps_track_steps']}; Isaac contact max {o['contact_max_N_in_free_space']:.2f} N")
        for tag, r in results["observer"].get("real_contact_moves", {}).items():
            L.append(f"- real contact move_relative {tag}: {r['result']}, speed {r['speed_m_s']['p50']:.3f} m/s, observer change "
                     f"max {r['observer_change_N']['p100']:.2f} N, f_corr max {r['f_corr_N']['p100']:.2f} N, lag max "
                     f"{r['lag_mm']['p100']:.3f} mm")
    if "rigid" in results:
        L += ["", "## rigid face (Isaac total force, physics-step max)"]
        for k, r in results["rigid"]["summary"].items():
            if "error" in r:
                L.append(f"- {k}: ERROR {r['error']}")
                continue
            t = r["isaac_total"]
            L.append(f"- {k}: {r['result'].get('reason')} after {r['steps']} steps; peak {t['peak_N']:.1f} N, steady "
                     f"{t['steady_N']:.1f} N (gates <=50: {r['gate_peak_le_50N']}, <=22: {r['gate_steady_le_22N']}); "
                     f"normal-only peak {r['isaac_normal_only_peak_N']:.1f} N; mount peak {r['isaac_mount']['peak_N']:.1f} N; "
                     f"observer change steady {r['observer_change_steady_N']:.1f} N; lead {1e3 * r['lead_steady_m']:.1f} mm, "
                     f"K_F {r.get('K_F_down_N_per_m', float('nan')):.0f} N/m")
    if "f0" in results:
        L += ["", "## F0 (stall, then close in place)"]
        for k, r in results["f0"]["summary"].items():
            if "error" in r:
                L.append(f"- {k}: ERROR {r['error']}")
                continue
            c, a = r["close"], r["after"]
            L.append(f"- {k}: descend {r['descend']['result'].get('reason')} (peak {r['descend']['isaac_total']['peak_N']:.1f} N); "
                     f"close -> {c['reason']} in {c['steps']} steps, gap drop {c['gap_drop_mm']:.2f} mm, "
                     f"premature stable_gap {c['premature_stable_gap']}; after ({a['kind']}"
                     f"{'' if a['backoff_mm'] is None else ' %g mm' % a['backoff_mm']}): onset step {a['onset_step']}, "
                     f"hand rise at onset {_f(a['hand_rise_at_onset_mm'], 2)} mm, gap at end {_f(a['gap_end_mm'], 2)} mm "
                     f"(min {_f(a['min_gap_mm'], 2)}), contact at end {_f(a['contact_force_end_N'], 1)} N, "
                     f"{a['result'].get('reason')}")
    return "\n".join(L) + "\n"


def setup_rig(args, out: Path, phases=(), configs=()):
    """Build the env, the robot and the rig; clear the table (cube kept for the object-top stall). Returns (ctx, meta)."""
    from reham_robolab import config
    from reham_robolab.droid_model import DroidControllerModel
    from reham_robolab.droid_sim import DroidSimRobot

    t0 = time.time()
    device = str(args.device or "cuda:0")
    env, cfg, instruction, info = build_env(args.task, out, device, args.seed)
    env.reset()
    env.reset()
    rb = DroidSimRobot(env, downsample_2x=True, fixed_base_from_config=True)
    rig = ContactRig(env, rb)
    rig.attach_model(DroidControllerModel(rb.model))
    table = table_top_z(env)
    keep = {}
    if "rubiks_cube" in env.scene.rigid_objects.keys():
        keep["rubiks_cube"] = [0.40, -0.32, table["z"] + 0.031]
    placed = clear_table(env, keep)
    rig.label = "settle"
    rb.hold(20, grip=-1.0)
    ctx = Ctx(args, env, rb, rig, instruction, table, out, placed)
    meta = {"task": args.task, "harness": config.describe(), "table": table, "placed": placed,
            "contact_partners": info.get("partners"), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "startup_s": round(time.time() - t0, 1), "phases": list(phases), "configs": list(configs),
            "argv": sys.argv, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    return ctx, meta


def merge_runs(dirs, out: Path) -> dict:
    """Combine the summary.json of rig runs that covered disjoint phases with one harness setting (no Isaac)."""
    results, metas = {}, []
    for d in dirs:
        js = json.loads((Path(d) / "summary.json").read_text())
        metas.append(js["meta"])
        for k, v in js["results"].items():
            if k in results:
                raise ValueError(f"phase {k} appears in more than one run")
            results[k] = v
    if len({json.dumps(m["harness"], sort_keys=True) for m in metas}) != 1:
        raise ValueError("the runs used different harness settings")
    meta = {**metas[0], "phases": list(results), "merged_from": [str(Path(d).resolve()) for d in dirs],
            "runs": [{k: m.get(k) for k in ("started", "phases", "configs", "argv", "cuda_visible_devices")}
                     for m in metas]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(_f({"meta": meta, "results": results}), indent=1))
    (out / "summary.md").write_text(_summary_md(meta, results))
    return {"meta": meta, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="RubiksCubeBehindBowlTask")
    parser.add_argument("--phases", default="readout,observer,rigid,f0")
    parser.add_argument("--configs", default="A,B,C")
    parser.add_argument("--backoff-mm", default="0,1,2,3,5,8,12,15")
    parser.add_argument("--observer-leash-mm", default="3,7,11,14")
    parser.add_argument("--observer-centers", default="near,far", help=f"subset of {sorted(OBSERVER_CENTERS)}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--harness-version", choices=["v8", "v9"], default="v8")
    parser.add_argument("--v9-flags", default="", help="Comma-separated v9 switches (F0..F5); needs --harness-version v9")
    parser.add_argument("--merge", default="", help="Comma-separated finished run dirs: write their combined summary "
                                                     "to --out and exit (no Isaac)")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.merge:
        merged = merge_runs([d.strip() for d in args.merge.split(",") if d.strip()], args.out.resolve())
        print(f"[rig] merged {merged['meta']['merged_from']} -> {args.out}")
        return
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    if set(phases) - {"readout", "observer", "rigid", "f0"}:
        parser.error(f"unknown phase in {args.phases}")
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    if set(configs) - set(CONFIGS):
        parser.error(f"unknown config in {args.configs}; expected {sorted(CONFIGS)}")
    from reham_robolab import config
    try:
        config.configure(args.harness_version, args.v9_flags)
    except ValueError as exc:
        parser.error(str(exc))
    args.headless = True
    args.enable_cameras = True
    args.multi_gpu = False
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = None
    try:
        ctx, meta = setup_rig(args, out, phases, configs)
        env, rig = ctx.env, ctx.rig
        (out / "meta.json").write_text(json.dumps(_f(meta), indent=1))
        results = {}
        for phase in phases:
            t1 = time.time()
            start = len(rig.records)
            if phase == "readout":
                res = phase_readout(ctx, [c for c in configs if c in ("A", "C")] or configs[:1])
            elif phase == "observer":
                res = phase_observer(ctx, [float(x) for x in args.observer_leash_mm.split(",")],
                                     centers=[c.strip() for c in args.observer_centers.split(",") if c.strip()])
            elif phase == "rigid":
                res = phase_rigid(ctx, configs)
            else:
                res = phase_f0(ctx, configs, [float(x) for x in args.backoff_mm.split(",")])
            res["wall_s"] = round(time.time() - t1, 1)
            results[phase] = res
            (out / f"{phase}.json").write_text(json.dumps(_f(res), indent=1))
            (out / f"records_{phase}.json").write_text(json.dumps(compact(rig.take(start))))
            (out / "summary.md").write_text(_summary_md(meta, results))
            print(f"[rig] phase {phase} done in {res['wall_s']} s", flush=True)
        (out / "summary.json").write_text(json.dumps(_f({"meta": meta, "results": {
            k: {kk: vv for kk, vv in v.items() if kk != "legs"} for k, v in results.items()}}), indent=1))
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


sys.path[:0] = [p for p in (str(ROOT / "src"), str(ROBOLAB)) if p not in sys.path]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

if __name__ == "__main__":
    import cv2  # noqa: F401 -- must be loaded before Isaac Lab (as scripts/eval_robolab.py does)
    main()
