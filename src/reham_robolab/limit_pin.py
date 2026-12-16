"""v9 F9 limit_pin_escape (PLAN rev 2 step 3; F9_DESIGN 2.4-2.7; DECISIONS D7, D8, D11).

Pure helpers of both parts and ContactPin, the state machine of one contact segment's load-held wrist joint (PE-13).
No simulator access: every input is a joint encoder reading, the robot model (limits, Jacobian), the harness's own
applied joint target or a gate value the caller computed from its RGB-D geometry. Nothing here reads simulator truth,
task state or object poses. Events go through the caller's `log` (reham.switch_log: never raises).

PE-13 phases (F9_DESIGN 2.5): idle | armed (escalating 30 -> 60 -> 90 mrad at a load-held wrist joint) | hold (freed,
the bias follows the load the controller model misses: DECISIONS D47, the integral of the one-step load residual
clamped at the top level; with hold_residual False, F9_DESIGN 2.5's clamped integral of the commanded rate) | static
(wait / set_gripper: v8's stop waived while the joint stays at its limit). Pre-step: next_bias / stage / refuse /
deferred / release / sent; post-step: post_step.
"""
from __future__ import annotations

import numpy as np

from .droid_model import JOINT_STIFFNESS

# Damping of the joint-torque observer's wrench map: DroidSimRobot._update_torque_observers computes the hand wrench as
# solve(J J^T + 0.20^2 I, J tau_ext). O3 (drive_wrench_N) and O4 (narrow rebase) map one joint's drive torque through
# the same map (tests/test_limit_pin_escape.py ties the two).
OBSERVER_LAM = 0.20


def margins(q, limits):
    """Joint margins to the nearer limit (negative past it); q (..., >= 7)."""
    q = np.asarray(q, float)[..., :7]
    lim = np.asarray(limits, float)[:7]
    return np.minimum(q - lim[:, 0], lim[:, 1] - q)


def inward_sign(q_j, lo, hi) -> float:
    """+1 when the nearer limit of the joint is its lower one (inward = increasing q), else -1."""
    return 1.0 if float(q_j) - float(lo) <= float(hi) - float(q_j) else -1.0


def rad(x):
    """Event angle in rad rounded to 1e-6 (PLAN 1.7); arrays -> lists; None stays None."""
    if x is None:
        return None
    a = np.asarray(x, float)
    return [round(float(v), 6) + 0.0 for v in a.reshape(-1)] if a.ndim else round(float(a), 6) + 0.0


def m5(x):
    """Event distance in m rounded to 1e-5 (PLAN 1.7); None (or non-finite) stays None."""
    if x is None or not np.isfinite(float(x)):
        return None
    return round(float(x), 5) + 0.0


def newton(x):
    """Event force in N rounded to 1e-3 (PLAN 1.7 gives no N rounding; NOTES step 3)."""
    return None if x is None else round(float(x), 3) + 0.0


# ------------------------------------------------------------------------------------------ PE-12 (StepGuard grace)

def start_margins(q_plan0, q_init, limits):
    """PE-12 start margin per joint, m0 = min(margin(T.q[0]), margin(q_init)) (F9_DESIGN 2.4)."""
    return np.minimum(margins(q_plan0, limits), margins(q_init, limits))


def o1_eligible(P, m0, plan_q, limits):
    """PLAN O1 (physics m4): per joint, False for a type-b start (0 < m0 < grace_start_margin_rad) whose certified plan
    drives the joint toward its limit over the grace horizon, min_{k <= grace_steps + 1} margin_j(T.q[k]) <
    margin_j(T.q[0]) - pin_slack_rad (that joint keeps v8's need); True otherwise."""
    Q = np.atleast_2d(np.asarray(plan_q, float))[:int(P.grace_steps) + 2, :7]
    M = margins(Q, limits)
    closes = M.min(axis=0) < M[0] - P.pin_slack_rad
    m0 = np.asarray(m0, float)
    type_b = (m0 > 0.0) & (m0 < P.grace_start_margin_rad)
    return ~(type_b & closes)


def drive_wrench(J, j, torque, lam=OBSERVER_LAM):
    """The hand wrench (6,) the joint-torque observer reads for a drive torque `torque` (N*m) on joint j alone:
    solve(J J^T + lam^2 I, J[:, j]) * torque (PLAN O3, O4)."""
    J = np.asarray(J, float)
    return np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), J[:, j]) * float(torque)


def joint_rate(J, lam, j, s, command):
    """F9 intent v_j: row j of the damped pseudo-inverse J^T (J J^T + lam^2 I)^-1 applied to the step command, signed
    inward (s), i.e. the commanded inward rate of joint j in rad/step (P1's _limit_direction row)."""
    J = np.asarray(J, float)
    Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
    return float(s * (Jp[j] @ np.asarray(command, float)))


# ------------------------------------------------------------------------------------------ PE-13 (contact segments)

class ContactPin:
    """F9 PE-13 state of one contact segment (F9_DESIGN 2.5 as amended by PLAN step 3 O3/O4/O7 and DECISIONS D47's
    hold law).

    P: config.LimitPinEscapeParams; limits (7, 2); skill / moving: the segment's skill; log(name, **fields): the
    harness's never-raising switch log; detail_fn(q7, j): v8's joint_limit stop fields at q7 for joint j (P1's
    direction included when on); jac_fn(q): the grip-site Jacobian (6, 7) at q, or None (O3 / O4 need it);
    offset0: applied - measured joint targets (7,) when the segment's force0 was taken (O4), None if unknown."""

    def __init__(self, P, limits, skill, moving, log, detail_fn, jac_fn=None, offset0=None, kp=JOINT_STIFFNESS):
        self.P, self.lim = P, np.asarray(limits, float)[:7]
        self.skill, self.moving = str(skill), bool(moving)
        self.log, self.detail_fn, self.jac_fn, self.kp = log, detail_fn, jac_fn, float(kp)
        self.offset_ref = None if offset0 is None else np.asarray(offset0, float)[:7].copy()
        self.wrist = np.zeros(7, bool)
        self.wrist[[int(j) - 1 for j in P.wrist_joints]] = True
        self.phase, self.j, self.s, self.level, self.b, self.episodes = "idle", None, 0.0, -1, 0.0, 0
        self.pending, self.biased, self.max_b, self.outcome, self.refused_by = None, False, 0.0, None, None
        self.steps, self.first_gap, self.rebase, self.engaged, self.biased_steps = 0, None, False, False, 0
        self.static_waivers, self.v_j, self.gap_j, self.q_last, self.reason = 0, None, None, None, None
        self.step_bias, self.gate, self.hold_from = None, {}, 0.0
        # D47: q_pred0, the controller model's one-step prediction of the sent command without F9's bias (sent());
        # resid, inward(q_pred0 - q_meas) of the last step, measured in post_step (None unless that step was biased)
        self.q_pred0, self.resid = None, None
        self.retry_worsened = False

    # ------------------------------------------------------------------ state
    def active(self) -> bool:
        return self.phase in ("armed", "hold")

    def armed(self) -> bool:
        return self.phase == "armed"

    def unbrake(self, brake):
        """L6: the F9 joint leaves v8's brake mask while F9 drives it (no J1/J3 swing through the null space)."""
        b = np.asarray(brake, bool).copy()
        b[self.j] = False
        return b

    def l6(self, brake, prev_gap, zero_gap):
        """PLAN 1.5 L6 (hygiene m1): (v8's segment-sticky emergency term on the full brake mask's step, the brake mask
        without the F9 joint). The flag is v8's own expression, taken before the unbrake."""
        flag = bool(((np.asarray(prev_gap) < 0.010) & (np.asarray(zero_gap) < 0.0)).any())
        return flag, self.unbrake(brake)

    def arm_recovery(self, q, j, level):
        """A new pre-step proposal. Never transfer force reference, bias or gate state from another segment."""
        self.j, self.s = j, inward_sign(q[j], *self.lim[j])
        self.engaged, self.phase, self.level = True, "armed", level
        self.q_last = np.asarray(q[:7]).copy()
        self.gap_j = float(margins(q, self.lim)[j])
        if not self.retry_worsened:
            self.first_gap, self.episodes = self.gap_j, self.episodes + 1
        self.pending = self.detail_fn(q, j)

    def begin_step(self):
        """Loop head: a step carries no F9 bias until the pre-step stages one (resid, the last step's measurement, is
        kept for this step's hold update)."""
        self.biased, self.step_bias, self.gate, self.q_pred0 = False, None, {}, None

    def label(self) -> str:
        """pin_escape (F9_DESIGN 2.7): freed | not_freed | refused | declined | waived."""
        if self.outcome is not None:
            return self.outcome
        return {"static": "waived", "hold": "freed"}.get(self.phase, "not_freed")

    def fields(self) -> dict:
        """Agent-visible scalars (top level of the contact result; F9_DESIGN 2.7); {} when F9 never engaged."""
        if not self.engaged:
            return {}
        j, q = self.j, self.q_last
        upper = self.lim[j, 1] - q[j] < q[j] - self.lim[j, 0]
        out = {"pin": f"joint {j + 1} pinned", "pinned_joint": j + 1, "pinned_limit": "upper" if upper else "lower",
               "pinned_margin_rad": round(float(self.gap_j), 5) + 0.0, "pin_escape": self.label(),
               "pin_max_bias_rad": round(float(self.max_b), 5) + 0.0}
        if out["pin_escape"] == "refused" and self.refused_by:
            out["pin_refused_by"] = self.refused_by
        return out

    def segment_fields(self) -> dict:
        """v9_f9_segment fields (without reason)."""
        return {"joint": self.j + 1, "outcome": self.label(), "max_bias_rad": rad(self.max_b),
                "biased_steps": int(self.biased_steps), "episodes": int(self.episodes)}

    def _log(self, name, **fields):
        if self.log is not None:
            self.log(name, **fields)

    # ------------------------------------------------------------------ O3 / O4
    def _jac(self, q):
        return None if self.jac_fn is None else self.jac_fn(np.asarray(q, float))

    def rebased_force0(self, force0, q_full, applied):
        """PLAN 1.5 L1, O4 (physics M1 (d)): after freeing, force0 takes only the freed joint's own drive-torque wrench
        change since force0 was taken, force0 + (solve(J J^T + lam^2 I, J[:, j]) * kp * delta_offset_j)[:3], so a
        contact force present now is not absorbed. Unchanged when the applied target or the Jacobian is unknown."""
        self.rebase = False
        if applied is None or self.offset_ref is None:
            return force0
        J = self._jac(q_full)
        if J is None:
            return force0
        j = self.j
        offset = float(np.asarray(applied, float)[j] - np.asarray(q_full, float)[j])
        delta = offset - float(self.offset_ref[j])
        self.offset_ref[j] = offset
        return np.asarray(force0, float) + drive_wrench(J, j, self.kp * delta)[:3]

    # ------------------------------------------------------------------ pre-step
    def next_bias(self, v_j):
        """-> ("bias", b) | ("decline", None) | ("release", reason) (F9_DESIGN 2.5; the hold law of DECISIONS D47).

        Hold, hold_residual (D47): b <- clip(b + hold_residual_gain * r, 0, levels_rad[-1]), r = inward(q_pred0 -
        q_meas) of the last step (it carried the bias b): the part of the load the controller model misses minus what
        b supplies, so b converges to the missed sag and decays when the load goes; the travel demand is in both terms
        and cancels (no wind-up). No measurement (None) leaves b. hold_residual False: F9_DESIGN 2.5's clamped integral
        clip(b + hold_gain * v_j, 0, L) of the commanded rate at the freeing level L."""
        P = self.P
        self.v_j = float(v_j)
        if v_j < -P.intent_tol_rad:
            return ("decline", None) if self.phase == "armed" else ("release", "command_toward_limit")
        if self.phase == "armed":
            return "bias", float(P.levels_rad[self.level])
        if P.hold_residual:
            r = 0.0 if self.resid is None else float(self.resid)
            b = float(np.clip(self.b + P.hold_residual_gain * r, 0.0, P.levels_rad[-1]))    # hold: load residual
        else:
            b = float(np.clip(self.b + P.hold_gain * v_j, 0.0, P.levels_rad[self.level]))   # hold: clamped integral
        return ("release", "decayed") if b < P.release_bias_rad else ("bias", b)

    def stage(self, b, gate):
        """The bias b passed joint_preview, G1 and G2: this step carries it. G0 (L15) and F7's preview (L16) may still
        refuse it; v9_f9_bias is logged by sent() right before rb.step (O7)."""
        self.biased, self.step_bias, self.gate = True, float(b), dict(gate)

    def refuse(self, gate, horizon, value, need, reference, refused_by=None, bias=None):
        """A preview refused this step's bias (bias: the candidate, default the staged one): v9_f9_gate_refused
        (stopped). Returns refused_by (the gate's group name; "self_clearance" for the self band; unknown_<group> (O2),
        payload_self (O5), obstacle, f7 (O7))."""
        by = refused_by or ("self_clearance" if gate == "self" else str(gate))
        if bias is None:
            bias = self.step_bias if self.step_bias is not None else (
                float(self.P.levels_rad[self.level]) if self.phase == "armed" else self.b)
        self._log("v9_f9_gate_refused", decision="stopped", joint=self.j + 1, gate=str(gate), horizon=horizon,
                  value_m=m5(value), need_m=m5(need), reference_m=m5(reference),
                  level_rad=rad(self.P.levels_rad[self.level]), bias_rad=rad(bias), phase=self.phase, refused_by=by)
        if self.phase == "armed":
            self.outcome, self.refused_by = "refused", by
        self.biased, self.step_bias = False, None
        return by

    def deferred(self, reason, v_j=None, refused_by=None):
        """A pre-step F9 stop (declined, or a refusal while armed): no step is taken, the robot is where v8 stopped (or
        where the last F9 step left it), so this is v8's joint_limit stop with the pin fields. Returned directly, not
        through _guard_stop (PLAN R6)."""
        self.outcome = "declined" if reason == "declined" else "refused"
        if refused_by:
            self.refused_by = refused_by
        self.reason = reason
        detail = dict(self.pending or {})
        detail.update(self.fields())
        self._log("v9_f9_stop", decision="stopped", skill=self.skill, joint=self.j + 1, reason=reason,
                  margin_rad=rad(self.gap_j), max_bias_rad=rad(self.max_b), biased_steps=int(self.biased_steps),
                  episode=int(self.episodes), v_j_rad=rad(self.v_j if v_j is None else v_j))
        return False, "joint_limit", detail

    def release(self, reason, margin):
        """Pre-step: the hold ends (decayed, command toward the limit, gate:<refused_by>); this step carries no F9
        bias. v9_f9_released (relieved; v8 would not have stopped here)."""
        self._log("v9_f9_released", decision="relieved", joint=self.j + 1, reason=str(reason), bias_rad=rad(self.b),
                  margin_rad=rad(margin), v8_would_stop=False)
        self.phase, self.b, self.biased, self.step_bias = "idle", 0.0, False, None

    def sent(self, margin, q_pred0=None):
        """L18 (O7): the staged bias is sent with this step (every gate passed): v9_f9_bias (allowed), and v9_f9_hold
        (scaled) when the hold bias moved >= 1 mrad since the last hold record. q_pred0 (D47): the controller model's
        one-step prediction of this step's command without F9's bias (post_step measures the residual against it).
        With hold_residual on, both events also carry residual_rad, the residual that set a hold step's bias (None
        while armed)."""
        P, b = self.P, float(self.step_bias)
        g = self.gate
        self.q_pred0 = None if q_pred0 is None else np.asarray(q_pred0, float)[:7].copy()
        extra = {}
        if P.hold_residual:
            extra["residual_rad"] = rad(self.resid) if self.phase == "hold" else None
        self._log("v9_f9_bias", decision="allowed", skill=self.skill, joint=self.j + 1, phase=self.phase,
                  level_rad=rad(P.levels_rad[self.level]), bias_rad=rad(b), v_j_rad=rad(self.v_j),
                  nominal_pred_margin_rad=rad(g.get("nominal_pred_margin_rad")),
                  pred_margin_rad=rad(g.get("pred_margin_rad")), clear_now_m=g.get("clear_now_m"),
                  clear_one_step_m=g.get("clear_one_step_m"), clear_settle_m=g.get("clear_settle_m"),
                  clear_settle_nobias_m=g.get("clear_settle_nobias_m"), self_now_m=g.get("self_now_m"),
                  self_one_step_m=g.get("self_one_step_m"), self_settle_m=g.get("self_settle_m"),
                  hand_shift_settle_m=g.get("hand_shift_settle_m"), v8_would_stop=True, **extra)
        if self.phase == "hold" and abs(b - self.hold_from) >= P.release_bias_rad:
            self._log("v9_f9_hold", decision="scaled", joint=self.j + 1, bias_from_rad=rad(self.hold_from),
                      bias_to_rad=rad(b), v_j_rad=rad(self.v_j), margin_rad=rad(margin), **extra)
            self.hold_from = b
        self.b, self.max_b, self.biased_steps = b, max(self.max_b, b), self.biased_steps + 1

    # ------------------------------------------------------------------ post-step
    def _evidence(self, q_after, gap, prev_gap, applied):
        """Load evidence per joint (F9_DESIGN 1.3): the applied target stood >= load_demand_rad inward of the measured
        joint and the step raised its margin by <= moved_rad. Returns (evidence, applied inward)."""
        if applied is None:
            return np.zeros(7, bool), np.full(7, np.nan)
        lo, hi = self.lim[:, 0], self.lim[:, 1]
        s = np.where(q_after - lo <= hi - q_after, 1.0, -1.0)
        inward = s * (applied - q_after)
        return (inward >= self.P.load_demand_rad) & (gap - prev_gap <= self.P.moved_rad), inward

    def _waive(self, blocked, gap, prev_gap, kind):
        """v8's post-step stop of the F9 joint is waived (v9_f9_waiver, allowed; logged only where v8 stopped)."""
        j = self.j
        if not blocked[j]:
            return
        blocked[j] = False
        if kind == "static":
            self.static_waivers += 1
        self._log("v9_f9_waiver", decision="allowed", skill=self.skill, joint=j + 1, kind=kind, margin_rad=rad(gap[j]),
                  previous_margin_rad=rad(prev_gap[j]), v8_would_stop=True)

    def _stop(self, reason, q_after):
        """A post-step F9 stop (exhausted, worsened, waiver_expired): v8's joint_limit fields at the measured state plus
        the pin fields; the caller returns it through _guard_stop like v8's stop."""
        if reason in ("exhausted", "worsened"):
            self.outcome = "not_freed"
        self.reason = reason
        detail = dict(self.detail_fn(q_after, self.j))
        detail.update(self.fields())
        self._log("v9_f9_stop", decision="stopped", skill=self.skill, joint=self.j + 1, reason=reason,
                  margin_rad=rad(self.gap_j), max_bias_rad=rad(self.max_b), biased_steps=int(self.biased_steps),
                  episode=int(self.episodes), v_j_rad=rad(self.v_j))
        return detail

    def _log_pin(self, kind, q_after, gap, prev_gap, inward, onset):
        j = self.j
        onset_n = drive_n = None
        try:
            if onset is not None:
                onset_n = float(np.linalg.norm(np.asarray(onset(), float)[:3]))
            J = self._jac(q_after)
            if J is not None and np.isfinite(inward[j]):
                drive_n = float(np.linalg.norm(drive_wrench(J, j, self.kp * inward[j])[:3]))
        except Exception:                       # report-only numbers (O3) never change a decision
            pass
        self._log("v9_f9_pin", decision="info", skill=self.skill, joint=j + 1, kind=kind, margin_rad=rad(gap[j]),
                  previous_margin_rad=rad(prev_gap[j]),
                  applied_inward_rad=rad(inward[j]) if np.isfinite(inward[j]) else None,
                  gain_rad=rad(gap[j] - prev_gap[j]), episode=int(self.episodes), phase=self.phase,
                  onset_dforce_N=newton(onset_n), drive_wrench_N=newton(drive_n))

    def post_step(self, q_after, gap, prev_gap, blocked, applied, onset=None, retry=False, extra=False, verified=False, recovering=False):
        """PLAN 1.5 L24, after v8's blocked and F5's release: (blocked with the F9 joint waived where F9 goes on,
        stop detail or None). onset(): the hand force change over this step (O3, logged on v9_f9_pin only)."""
        P = self.P
        q_after = np.asarray(q_after, float)[:7]
        gap, prev_gap = np.asarray(gap, float), np.asarray(prev_gap, float)
        blocked = np.asarray(blocked, bool).copy()
        applied = None if applied is None else np.asarray(applied, float)[:7]
        j = self.j
        # D47: the load residual of a step sent with an F9 bias, inward(q_pred0 - q_meas) on the F9 joint (the hold's
        # integrand at the next pre-step); None after any other step
        self.resid = (float(self.s * (self.q_pred0[j] - q_after[j]))
                      if self.biased and self.q_pred0 is not None and j is not None else None)
        if self.phase != "idle":
            self.steps += 1
            self.gap_j, self.q_last = float(gap[j]), q_after.copy()
        if self.phase == "armed" and self.biased:
            gain = float(gap[j] - prev_gap[j])
            # The ordinary F9 plateau rule may not promote an experimental
            # action after loss of evidence or a response outside its prior.
            if extra and (not verified or gain <= P.moved_rad or gap[j] <= P.pinned_rad):
                return blocked, self._stop("worsened", q_after)
            if gain > P.moved_rad and gap[j] > P.pinned_rad:
                self.phase, self.rebase, self.outcome, self.hold_from = "hold", True, "freed", self.b
                self._log("v9_f9_freed", decision="relieved", joint=j + 1, bias_rad=rad(self.b), margin_rad=rad(gap[j]),
                          gain_rad=rad(gain), biased_steps=int(self.biased_steps), episode=int(self.episodes),
                          v8_would_stop=bool(blocked[j]))
                self._waive(blocked, gap, prev_gap, "freed")
            elif gain > P.moved_rad:
                self._waive(blocked, gap, prev_gap, "moving")          # still in the band, moving inward
            elif gap[j] >= prev_gap[j] - P.noise_rad:
                if self.level + 1 < len(P.levels_rad):
                    self._log("v9_f9_escalate", decision="escalated", joint=j + 1,
                              from_rad=rad(P.levels_rad[self.level]), to_rad=rad(P.levels_rad[self.level + 1]),
                              margin_rad=rad(gap[j]), previous_margin_rad=rad(prev_gap[j]), gain_rad=rad(gain))
                    self.level += 1
                    self._waive(blocked, gap, prev_gap, "escalate")
                else:
                    return blocked, self._stop("exhausted", q_after)
            elif retry:
                # Provisional only. The caller must finish the current measured guards
                # and qualify the next command before it may consume this opportunity.
                self.retry_worsened = True
                blocked[j] = False
            else:
                return blocked, self._stop("worsened", q_after)
        elif self.phase == "hold":
            ev, inward = self._evidence(q_after, gap, prev_gap, applied)
            if gap[j] <= P.pinned_rad and ev[j]:                                    # re-pinned while held
                if not recovering and self.episodes < P.max_episodes and any(L > self.b for L in P.levels_rad):
                    self.episodes += 1
                    self.phase = "armed"
                    self.level = next(i for i, L in enumerate(P.levels_rad) if L > self.b)
                    self._log_pin("pinned", q_after, gap, prev_gap, inward, onset)
                    self._waive(blocked, gap, prev_gap, "re-pin")
                else:
                    return blocked, self._stop("exhausted", q_after)
            elif blocked[j] and gap[j] > P.pinned_rad and prev_gap[j] - gap[j] <= P.noise_rad:
                self._waive(blocked, gap, prev_gap, "jitter")
            # else v8's blocked stands (the joint approaches its limit beyond noise: v8's rule, with the pin fields)
        elif self.phase == "static":
            if blocked[j]:
                ok = (gap[j] >= prev_gap[j] - P.noise_rad
                      and gap[j] >= min(self.first_gap, 0.0) - P.pin_slack_rad
                      and self.static_waivers < P.nonmoving_waiver_steps)
                if not ok:
                    return blocked, self._stop("waiver_expired", q_after)
                self._waive(blocked, gap, prev_gap, "static")
        elif self.phase == "idle" and blocked.any():
            cand = blocked & self.wrist & (gap < P.trigger_margin_rad)
            ev, inward = self._evidence(q_after, gap, prev_gap, applied)
            if self.moving:
                cand &= ev                                   # load-held: pushed inward, did not move inward
            else:
                cand &= gap <= P.pinned_rad                  # the static waiver needs only "at the limit"
            if cand.any() and not (blocked & ~cand).any() and self.episodes < P.max_episodes:
                j = self.j = int(np.argmin(np.where(cand, gap, np.inf)))
                self.s = inward_sign(q_after[j], *self.lim[j])
                self.phase = "armed" if self.moving else "static"
                self.level, self.episodes, self.first_gap, self.b = 0, self.episodes + 1, float(gap[j]), 0.0
                self.engaged, self.gap_j, self.q_last = True, float(gap[j]), q_after.copy()
                self._log_pin("pinned" if gap[j] <= P.pinned_rad else "sag", q_after, gap, prev_gap, inward, onset)
                self._waive(blocked, gap, prev_gap, "armed" if self.moving else "static")
        if self.phase == "armed":
            self.pending = self.detail_fn(q_after, self.j)   # v8's stop fields at the state a deferred stop ends in
        return blocked, None
