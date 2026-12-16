"""contact_leash: rotation-free stiffness and two-phase contact setpoint helpers for ReHAMMotion._contact.

Stiffness. K(q, u) = |[C6(q)]_tt^-1 u| = kp |(J_t J_t^T + lam^2 I3)^-1 u| with C6 = (J J^T + lam^2 I6) / kp (J: 6x7
grip-site Jacobian, J_t its translational rows) is the contact-force magnitude per metre of commanded offset along u
when the contact pushes on the hand but leaves its rotation free (rotation-free model). M0 round 2 Isaac presses on a
rigid face measured 0.66-1.09 x this K at eight configurations. Rev 6's 6D-lock K_F = |[C6^-1]_tt u| (k_force_6d,
kept for diagnostics) over-predicted 2.2-8.7 x at folded-elbow configurations: a fingertip contact does not lock the
hand's rotation (it turned 5-112 mrad under load), so K_F made the leash 2-9 x too short there.

Leash for a moving contact segment:
  free phase   : a setpoint advances at min(v_free, sqrt(2 a_dec d_rem)) plus a feed-forward lead tau_lead * v_set;
                 the command lead is clipped to L_free = clip(F_impact / K, L_floor, L_cap). L_floor is v8's 5 mm
                 free lead: F2 is never slower than v8 and, where F_impact / K < 5 mm, pushes no harder than v8.
  contact phase: while touched (blocked) the lead collapses to L_contact = min(L_contact_cap, F_steady / K).
  v8's band    : 1.5 <= f_corr <= 18 N on 2 steps (v8's numbers, on the velocity-compensated reading) still marks the
                 hand constrained for v8's arrival tolerance and stall test (an empty hand pushing or dragging
                 something may end deflected sideways), but never sets the command. M0 Isaac: as a command law (v8's
                 contact law, 5 -> 9 mm) it engaged in a free reversal and ran 29 steps of the 9 mm leash at 3.1 cm/s.
  short moves  : chord < 10 mm use L_contact from the first step (they never test touch).
Holding hand: a segment that starts with an object in the hand (attached payload, or fingers closed but stopped above
v8's 2 mm shut gap) runs v8's law throughout (ReHAMMotion._contact builds no F2Contact). The payload is outside the
one-step prediction and its sag |C F| (5.8 mm for 0.5 kg at pose A) exceeds half the lead and the 2 mm free arrival
tolerance. M0 Isaac: without this, post-grasp moves that v8 completes (its force band reads the payload, its
constrained arrival absorbs the sag) stalled under F2 (0.2 kg lift / retreats 40-66 steps vs v8's 20-29).
Touch (progress test). Along the step's commanded direction c (the position command, unit), the harness's own
one-step controller prediction says how far the grip site should move, (p_pred - p_prev).c, and the measured
progress is (p_now - p_prev).c. Both add up until the predicted sum reaches touch_min_pred_m; then
touch = measured <= touch_ratio * predicted and the sums restart. Until then the previous decision stands (a held
contact stays touched at any leash, a free move from rest starts untouched). Projecting on c keeps the prediction's
sideways errors out (at a folded elbow the one-step model is off by ~0.7 mm sideways while the progress along c is
right). No force threshold for touch: the observer's free-motion residual reached 2-6 N with the hand moving as
predicted (folded-elbow configurations, just-grasped and dragged loads), and a carried load is not a block. f_corr
feeds only v8's band (arrival and stall tests) and the logs.
Only led steps count: steps whose position command is the full leash in use (L_free, or L_contact while touched).
On the other steps (settling onto the goal, rotation-capped or joint-limit-scaled commands, F0's back-off hold) the
command is shorter than the leash and the decision is carried. Reason: an unmodelled static load F (a carried
object) leaves the hand short of any setpoint by its sag s = |C F| (C = J_t J_t^T / kp), so with c the remaining
distance r the measured / predicted progress tends to (r - s) / r, below touch_ratio once r < 2 s however light the
load; on a led step r is the leash, and a blocked hand still reads ~0. A face met while settling is pushed with K * r,
less than the free leash's own bound.

Nothing here reads simulator state: inputs are joint states, the harness's own commands and the observer's wrench.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from . import config
# The v8 force observer (droid_sim.DroidSimRobot._update_torque_observers). Mirrored to predict its free-motion
# reading; tests/test_v9_f2.py checks the mirror against the real method.
OBS_EMA_NEW = 0.25  # droid_sim.py:278, weight of the new sample
OBS_RATE_HZ = 15.0  # droid_sim.py:276, qdd_est = (qd1 - qd0) * 15
OBS_QDD_CLIP = 20.0  # droid_sim.py:276, rad/s^2
OBS_LAM = 0.20  # droid_sim.py:295, damping of the wrench least squares


def observer_raw(tau_applied, qd0, qd1, m):
    """droid_sim's per-step observer sample: applied torque minus diagonal inertia times the finite-difference
    acceleration over the control step."""
    qdd = np.clip((np.asarray(qd1, float) - qd0) * OBS_RATE_HZ, -OBS_QDD_CLIP, OBS_QDD_CLIP)
    return np.asarray(tau_applied, float) - np.asarray(m, float) * qdd


def observer_force(J, tau_ema):
    """droid_sim's wrench map: world-frame force (3,) of a joint-torque EMA at the grip-site Jacobian J."""
    J = np.asarray(J, float)
    return np.linalg.solve(J @ J.T + OBS_LAM ** 2 * np.eye(6), J @ tau_ema)[:3]


LED_TOL = 1e-6  # relative rounding allowance for "the command is the full leash" (not a tuned threshold)


def _unit(v, fallback):
    n = float(np.linalg.norm(v))
    return np.asarray(v, float) / n if n > 1e-12 else np.asarray(fallback, float)


def k_force(J, u, kp=None, lam=None) -> float:
    """K(q, u) = kp |(J_t J_t^T + lam^2 I3)^-1 u| in N/m: rotation-free stiffness, [C6]_tt^-1 applied to u."""
    P = config.P_CONTACT_LEASH
    kp = P.kp if kp is None else kp
    lam = P.lam if lam is None else lam
    J_t = np.asarray(J, float)[:3]
    C3 = (J_t @ J_t.T + lam ** 2 * np.eye(3)) / kp
    return float(np.linalg.norm(np.linalg.solve(C3, np.asarray(u, float))))


def k_force_6d(J, u, kp=None, lam=None) -> float:
    """Rev 6's 6D-lock K_F(q, u) = |[C6^-1]_tt u| in N/m (diagnostics and M0 comparisons only)."""
    P = config.P_CONTACT_LEASH
    kp = P.kp if kp is None else kp
    lam = P.lam if lam is None else lam
    J = np.asarray(J, float)
    C6 = (J @ J.T + lam ** 2 * np.eye(6)) / kp
    return float(np.linalg.norm(np.linalg.solve(C6, np.r_[np.asarray(u, float), 0.0, 0.0, 0.0])[:3]))


def leash_lengths(J, u, P=None) -> tuple[float, float]:
    """(L_free, L_contact) in metres for the motion direction u."""
    P = config.P_CONTACT_LEASH if P is None else P
    k = max(k_force(J, u, P.kp, P.lam), 1e-9)
    L_free = min(P.L_cap_m, max(P.L_floor_m, P.F_impact_N / k))
    return L_free, min(P.L_contact_cap_m, P.F_steady_N / k)


def free_setpoint_step(p_set, v_set, goal, p, L_free, dt, P=None):
    """One free-phase step. Returns (p_set, v_set, lead): the advanced setpoint (kept within L_free of p), its velocity,
    and the command lead |p_set + tau_lead * v_set - p| clipped to L_free."""
    P = config.P_CONTACT_LEASH if P is None else P
    rem = np.asarray(goal, float) - p_set
    d_rem = float(np.linalg.norm(rem))
    if d_rem > 1e-12:
        advance = min(min(P.v_free, np.sqrt(2.0 * P.a_dec * d_rem)) * dt, d_rem)
        new = p_set + (advance / d_rem) * rem
        v_set = (new - p_set) / dt
    else:
        new, v_set = p_set.copy(), np.zeros(3)
    lead = min(float(np.linalg.norm(new + P.tau_lead_s * v_set - p)), L_free)
    offset = new - p
    distance = float(np.linalg.norm(offset))
    if distance > L_free:
        new = p + offset * (L_free / distance)
    return new, v_set, lead


def progress_touch(pred_sum, along_sum, P=None):
    """Touch decision once the accumulated predicted progress reaches touch_min_pred_m: None (not yet decided) or
    measured <= touch_ratio * predicted."""
    P = config.P_CONTACT_LEASH if P is None else P
    if pred_sum < P.touch_min_pred_m:
        return None
    return along_sum <= P.touch_ratio * pred_sum


class ObserverBias:
    """The force observer's reading in free motion, predicted by the joint-PD controller model (f_corr: v8's force band
    under F2, and a diagnostic).

    Isaac Lab reports the PD torque computed at the start of the last physics substep (t_s = (n-1)/n * dt for n
    substeps), while the observer subtracts M * qdd averaged over the whole control step. In free motion the two
    differ by a deterministic, pose- and speed-dependent term (about 20-50 N per m/s of hand speed, opposite to the
    motion). Per joint, from the measured start state and the applied target, relative to the equilibrium
    q_act - tau_load / kp as in DroidControllerModel.predict_joint_step:
        b = -kp e(t_s) - kd v(t_s) - m * clip((v(dt) - v0) * 15, +-20)
    The constant load torque is left out: it is already in the segment-entry reading the residual subtracts.
    Effort limits are not modelled (linear, like predict_joint_step).
    """

    def __init__(self, cm, substeps=None):
        n = config.P_CONTACT_LEASH.physics_substeps if substeps is None else int(substeps)
        self.kp, self.kd, self.dt = float(cm.kp_q), float(cm.kd_q), float(cm.dt)
        self.m = np.asarray(cm.rm._eff_inertia, float)[:7]
        t_s = self.dt * (n - 1) / n
        phi_s = np.array([expm(np.array([[0.0, 1.0], [-self.kp / m, -self.kd / m]]) * t_s) for m in self.m])
        phi_1 = np.array([expm(np.array([[0.0, 1.0], [-self.kp / m, -self.kd / m]]) * self.dt) for m in self.m])
        self._phi_s, self._phi_1 = phi_s, phi_1
        self.ema = np.zeros(7)

    def raw(self, q0, qd0, q_act, tau_load=None) -> np.ndarray:
        """Predicted free-motion observer torque (7,) for one step, without the static load term."""
        q_eq = np.asarray(q_act, float)[:7]
        if tau_load is not None:
            q_eq = q_eq - np.asarray(tau_load, float)[:7] / self.kp
        e0 = np.asarray(q0, float)[:7] - q_eq
        v0 = np.asarray(qd0, float)[:7]
        ps, p1 = self._phi_s, self._phi_1
        e_s = ps[:, 0, 0] * e0 + ps[:, 0, 1] * v0
        v_s = ps[:, 1, 0] * e0 + ps[:, 1, 1] * v0
        v_1 = p1[:, 1, 0] * e0 + p1[:, 1, 1] * v0
        return observer_raw(-self.kp * e_s - self.kd * v_s, v0, v_1, self.m)

    def push(self, q0, qd0, q_act, tau_load=None) -> None:
        self.ema = OBS_EMA_NEW * self.raw(q0, qd0, q_act, tau_load) + (1.0 - OBS_EMA_NEW) * self.ema

    def force(self, J) -> np.ndarray:
        """World-frame force (3,) the observer reports for the accumulated free-motion term at Jacobian J."""
        return observer_force(J, self.ema)


class F2Contact:
    """State of one moving contact segment under F2. ReHAMMotion._contact calls, once per control step:
      sense()       at the loop top: folds the last step in, decides touch, returns the consecutive touch count;
      free_lead()   in the free branch: the lead that replaces v8's 5 mm (L_contact for short moves);
      contact_leash() in the contact branch when touched (blocked): the leash that replaces v8's 5 -> 9 mm;
      band()        v8's force band on f_corr held for 2 steps (recorded; ReHAMMotion uses it as `constrained`);
      commanded()   once the command is final; after_step() right after rb.step().
    """

    def __init__(self, cm, entry_p, chord_len, params=None):
        self.cm, self.rm = cm, cm.rm
        self.P = config.P_CONTACT_LEASH if params is None else params
        self.chord_len = float(chord_len)
        self.short = self.chord_len < self.P.chord_gate_m
        self.p_set = np.array(entry_p, float)
        self.v_set = np.zeros(3)
        self.bias = ObserverBias(cm, self.P.physics_substeps)
        self.touch, self.touch_steps = False, 0
        self.pred = self.along = 0.0  # last step: predicted and measured progress along its command direction (m)
        self.ratio = None  # measured / predicted progress of the last decision
        self._pred_sum = self._along_sum = 0.0
        self.f_corr = 0.0
        self._q0 = self._q_pred = self._qd0 = None
        self._c = self._c_step = None  # unit position command of the current / the last executed step
        self._leash = None  # the leash this step's command was clipped to (free_lead / contact_leash)
        self._led = self._led_step = False  # current / last executed step commanded the full leash
        self._J = None
        self._row = None
        self.trace = []  # one tuple per step, see _ROW

    _ROW = ("mode", "touch", "constrained", "lead_m", "L_free_m", "L_contact_m", "pred_m", "along_m", "ratio",
            "f_corr_N", "f_bias_N", "led", "band")

    def sense(self, q_full, qd_full, J, df) -> int:
        q_full = np.asarray(q_full, float)
        self._J = self.rm.jacobian(q_full[None])[0] if J is None else np.asarray(J, float)
        self._qd0 = np.asarray(qd_full, float)[:7].copy()
        self.pred = self.along = 0.0
        decided = None
        if self._q_pred is not None and self._c_step is not None:
            tail = q_full[7:]
            _, p = self.rm.site_pose(np.stack([np.r_[self._q0, tail], np.r_[self._q_pred, tail], q_full]))
            self.pred = float((p[1] - p[0]) @ self._c_step)
            self.along = float((p[2] - p[0]) @ self._c_step)
        if self._led_step and self._q_pred is not None and self._c_step is not None:
            self._pred_sum += self.pred
            self._along_sum += self.along
            hit = progress_touch(self._pred_sum, self._along_sum, self.P)
            if hit is not None:
                decided = self._along_sum / self._pred_sum
                self.ratio = decided
                self.touch = bool(hit) and not self.short
                self._pred_sum = self._along_sum = 0.0
        f_bias = self.bias.force(self._J)
        self.f_corr = float(np.linalg.norm(np.asarray(df, float) - f_bias))
        self.touch_steps = self.touch_steps + 1 if self.touch else 0
        self._row = dict(touch=self.touch, constrained=self.touch_steps >= self.P.constrained_steps,
                         pred_m=self.pred, along_m=self.along, ratio=decided, f_corr_N=self.f_corr,
                         f_bias_N=float(np.linalg.norm(f_bias)))
        self._leash = None
        return self.touch_steps

    def free_lead(self, p, goal, dp, ep, direction) -> float:
        u = _unit(dp, direction)
        L_free, L_contact = leash_lengths(self._J, u, self.P)
        if self.short:
            lead, mode = L_contact, "short"
        else:
            self.p_set, self.v_set, lead = free_setpoint_step(self.p_set, self.v_set, goal, p, L_free, self.cm.dt, self.P)
            mode = "free"
        self._leash = L_contact if self.short else L_free
        if self._row is not None:   # v9 F9 (PLAN 1.5 L2): no row on a step whose sensing is frozen (pin armed)
            self._row.update(mode=mode, L_free_m=L_free, L_contact_m=L_contact)
        return lead

    def contact_leash(self, lead, direction) -> float:
        L_free, L_contact = leash_lengths(self._J, _unit(lead, direction), self.P)
        self._leash = L_contact
        if self._row is not None:   # v9 F9 (PLAN 1.5 L2): as free_lead
            self._row.update(mode="contact", L_free_m=L_free, L_contact_m=L_contact)
        return L_contact

    def band(self, on) -> None:
        """Record v8's force band (f_corr 1.5-18 N for 2 steps) for this step; it marks the hand constrained in
        ReHAMMotion._contact (arrival tolerance, stall test) and changes no command."""
        if self._row is not None:
            self._row["band"] = bool(on)

    def commanded(self, p, command_p, contact) -> None:
        """Record the final position command (its direction is the next progress test's; the step is led when the
        command is the full leash, LED_TOL for rounding). During touch the free setpoint follows it (the reference
        law)."""
        n = float(np.linalg.norm(command_p))
        self._c = np.asarray(command_p, float) / n if n > 1e-9 else None
        self._led = self._leash is not None and n >= self._leash * (1.0 - LED_TOL)
        if contact:
            self.p_set = np.asarray(p, float) + np.asarray(command_p, float)
            self.v_set = np.zeros(3)
        if self._row is not None:
            self._row.update(lead_m=n, led=self._led)

    def after_step(self, q0, q_pred, q_act=None, tau_load=None) -> None:
        """Right after rb.step(): keep the step's start, command direction and one-step prediction for the progress
        test, and fold the step into the observer-bias model. Without the applied target (fake robots) the bias model
        stays at zero."""
        self._q0 = np.asarray(q0, float)[:7].copy()
        self._q_pred = np.asarray(q_pred, float)[:7].copy()
        self._c_step, self._c = self._c, None
        self._led_step, self._led = self._led, False
        if q_act is not None:
            self.bias.push(q0, self._qd0, q_act, tau_load)
        if self._row is not None:
            self.trace.append(tuple(self._row.get(k) for k in self._ROW))
            self._row = None

    def summary(self) -> dict:
        """Per-segment diagnostics for events.jsonl (never sent to the agent)."""
        rows = [dict(zip(self._ROW, r)) for r in self.trace]
        modes = [r["mode"] for r in rows]
        touches = [bool(r["touch"]) for r in rows]
        first = next((i for i, t in enumerate(touches) if t), None)
        free = [r for r in rows if r["mode"] == "free"]

        def med(key, sel):
            vals = [r[key] for r in sel if r[key] is not None]
            return round(float(np.median(vals)), 5) if vals else None

        free_ratios = [r["ratio"] for r in free if r["ratio"] is not None]
        return dict(
            chord_m=round(self.chord_len, 4),
            short=self.short,
            steps=len(rows),
            free_steps=modes.count("free"),
            contact_steps=modes.count("contact"),
            band_steps=sum(1 for r in rows if r["band"]),
            short_steps=modes.count("short"),
            first_touch_step=first,
            first_touch_ratio=None if first is None else rows[first]["ratio"],
            touch_drops=sum(1 for a, b in zip(touches, touches[1:]) if a and not b),
            free_lead_med_m=med("lead_m", free),
            L_free_med_m=med("L_free_m", rows),
            L_contact_med_m=med("L_contact_m", rows),
            free_ratio_min=round(min(free_ratios), 3) if free_ratios else None,
            free_f_corr_max_N=round(max((r["f_corr_N"] for r in free), default=0.0), 3),
        )
