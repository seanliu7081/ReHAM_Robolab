"""RoboLab contact adapter for the optional causal wrist observer.

The observer owns physical evidence only. A proposal must be checked against this
command, then go through the ordinary ContactPin, obstacle and F7 previews.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config, limit_pin
from .geometry import rot_err
from .wrist_load import WristLoad, WristLoadParams


@dataclass(frozen=True)
class WristChecks:
    stable_gap_m: float = 0.0008
    open_gap_m: float = 0.002
    free_force_n: float = 1.5
    jump_n: float = 25.0
    position_tol_m: float = 0.002
    rotation_tol_rad: float = 0.04
    min_jacobian: float = 0.015
    min_coupling: float = 0.02
    clip_tol_rad: float = 1e-6


CHECKS = WristChecks()
WRIST_PARAMS = WristLoadParams()


class WristRecovery:
    """One per motion/episode. Call sites do not run in any legacy setting."""

    def __init__(self, motion, mode):
        self.m = motion
        self.rb = motion.rb
        self.mode = mode
        cm = getattr(motion.h, "cm", None)
        self.limits = np.asarray(motion.h.rm.limits[:7])
        # Partial gripper-only harnesses do not have a controller model.
        # Emit segment boundaries, but never fabricate measurements for them.
        self.obs = (WristLoad(WRIST_PARAMS, mode, self.limits, cm._phi_ee, cm._phi_ev)
                    if hasattr(cm, "_phi_ee") and hasattr(cm, "_phi_ev") else None)
        self.serial = 0
        self.last_gap = None
        self.pending = None
        self.proposal = None
        self.active_extra = None
        self.tentative = False

    def log(self, event, **fields):
        self.m._f9_log("v9_wrist_" + event, decision="info", segment=self.serial, mode=self.mode,
                       generation=self.obs.generation if self.obs else 0, **fields)

    def invalidate(self, reason, new_grasp=False):
        if self.obs is None:
            return
        self.obs.invalidate(reason, step=self.rb.steps, new_grasp=new_grasp)
        self.last_gap = None
        self.pending = None
        self.log("reset", reason=reason, new_grasp=new_grasp)

    def begin(self, skill, candidate):
        self.serial += 1
        self.proposal = self.active_extra = self.pending = None
        self.tentative = False
        self.start = self.rb.steps
        if self.obs is not None:
            self.obs.begin_segment(self.rb.steps)
        self.log("begin", skill=skill, candidate=candidate, sync=self.obs.reason if self.obs else "no_model")

    def close(self, reason, pin):
        if self.pending is not None:
            self.invalidate("unconfirmed_step")
        if self.obs and pin and pin.armed() and (pin.refused_by or pin.reason or self.tentative):
            self.obs.refuse(pin.j, pin.reason or pin.refused_by or "unfinished")
        if reason in ("robot_self_collision", "wrist_force_jump", "grip_lost", "gap_rise") or (
                reason == "obstacle_clearance" and self.rb.steps != self.start):
            self.invalidate(reason)
        self.log("end", reason=reason, extra=self.active_extra, tentative=self.tentative,
                 joint=None if pin is None or pin.j is None else pin.j + 1,
                 refusal=None if pin is None else pin.refused_by)

    def holding(self):
        gap = float(self.rb.finger_opening())
        floor = getattr(self.m, "gap_floor", None)
        return bool(self.m.gripper_command == "close" and np.isfinite(gap)
                    and (gap > CHECKS.open_gap_m or getattr(self.m, "_thin_attached", False))
                    and (floor is None or gap < floor + 0.006)
                    and (self.last_gap is None or abs(gap - self.last_gap) <= CHECKS.stable_gap_m))

    def scene_clear(self, checker, exclude, q_full):
        """Require positive space around the hand and a modelled payload, even in the unknown-space check."""
        if not self.holding():
            return False
        finger = float(np.clip((q_full[7] - q_full[8]) / 2, -0.005, 0.04))
        needs = dict(config.P_LIMIT_PIN_ESCAPE.scene_needs_m)
        for unknown in (False, True):
            rows = self.m._pin_clearances(checker, exclude, np.asarray(q_full[:7])[None], finger, unknown)
            if not {"palm", "finger", "payload"} <= rows.keys():
                return False
            for k, value in rows.items():
                if k not in needs or (unknown and k not in ("palm", "finger", "payload")):
                    continue
                if np.size(value) != 1 or not np.isfinite(value).all() or np.min(value) < needs[k]:
                    return False
        return True

    def stage(self, pin, q, command, pred, without, free):
        # Read the target of the *same* final hand command without F9. The controller's
        # q_pred0 is a predicted joint reading, not an actuator target.
        j = pin.j if pin.biased else None
        attempted = pin.biased and pin.armed()
        extra = bool(self.tentative and attempted)
        u0 = without.applied(command) if attempted and hasattr(without, "applied") else None
        velocity = self.rb.joint_vel()[:7].copy()
        self.obs.stage(self.rb.steps, q, velocity, j=j, bias=pin.b if pin.biased else 0.,
                       no_bias=u0, extra=extra, attempted=attempted)
        self.pending = dict(q_before=q[:7].tolist(), qd_before=velocity.tolist(), free=bool(free and not pin.biased),
                            attempted=bool(attempted), extra=extra, joint=None if j is None else j + 1,
                            control_step=int(self.rb.steps), bias_rad=pin.b if pin.biased else 0.,
                            no_bias=None if u0 is None else np.asarray(u0).tolist())
        if extra:
            self.active_extra = self.proposal["kind"]
            self.log("send", joint=j + 1, bias_rad=pin.b, kind=self.active_extra,
                     source_step=self.proposal["source_step"], applied_pred=self.applied_pred.tolist(),
                     command=command.tolist(), rate=self.rate, gain_interval=self.gain_interval)
            self.tentative = False
        self.gap_before = float(self.rb.finger_opening())
        self.clipped = pred.clipped(command) if hasattr(pred, "clipped") else np.zeros(7, dtype=bool)

    def commit(self, pin, q_full, checker, exclude, force, blocked):
        """Validate even when the ordinary post-step joint stop would skip subsequent checks."""
        t, self.pending = self.pending, None
        now = self.rb.steps
        q = np.asarray(q_full[:7])
        gap = float(self.rb.finger_opening())
        jump = float(np.linalg.norm(self.rb.wrench()[0] - force))
        limit = CHECKS.jump_n if pin.biased else CHECKS.free_force_n
        clear = (abs(gap - self.gap_before) <= CHECKS.stable_gap_m and jump < limit
                 and np.count_nonzero(blocked) <= 1 and self.scene_clear(checker, exclude, q_full))
        self.last_gap = gap
        applied = getattr(self.rb, "last_q_applied", None)
        clipped = self.clipped
        if applied is not None:
            u = np.asarray(applied)[:7]
            clipped = clipped | (limit_pin.margins(u, self.limits) <= CHECKS.clip_tol_rad)
        # A new support can look just like sag. Compare the last ordinary stop
        # against an estimate frozen before it, never a fit to the same stop.
        if clear and not pin.biased and "P" in self.mode and np.count_nonzero(blocked) == 1:
            j = int(np.flatnonzero(blocked)[0])
            clear = self.obs.consistent(j, q, applied, clipped=clipped)
        free = clear and t["free"] and not np.any(blocked)
        report = self.obs.commit(now, q, applied, clear=clear, free=free, clipped=clipped)
        last = self.obs.last(pin.j) if pin.biased else None
        self.log("sample", transition=t, observation=report, response=last, clear=bool(clear),
                 free=bool(free), clipped=np.asarray(clipped).tolist(), measured=q.tolist(), gap_m=gap,
                 force_delta_n=jump, applied=None if applied is None else np.asarray(applied)[:7].tolist())
        verified = bool(last and last["response"] and clear)
        retry = bool(pin.armed() and pin.biased and "R" in self.mode and verified and not t["extra"]
                     and last["gain"] < -pin.P.noise_rad and np.count_nonzero(blocked) == 1
                     and blocked[pin.j] and pin.level + 1 < len(pin.P.levels_rad))
        return dict(retry=retry, extra=t["extra"], verified=verified, recovering=self.active_extra is not None)

    def propose(self, kind, j, q, J, displacement, scale, nominal, goal, clear, ordinary):
        side = limit_pin.inward_sign(q[j], *self.limits[j])

        def rate(command):
            return self.m._pin_joint_rate(J, q, j, side, command)

        proposal = self.obs.propose(self.rb.steps, q, j, kind=kind, clear=bool(clear),
                                    raw=rate(nominal * displacement), scaled=rate(scale * displacement),
                                    goal=rate(goal))
        last = self.obs.last(j)
        if kind == "start" and proposal["levels"] and not last["attempted"]:
            travel = self.obs.inward_excursion(self.rb.steps, q, j)
            proposal["inward_excursion"] = travel
            # An old excursion cannot rule out a support encountered since.
            # Require current sag, and a projected command larger than the
            # same uncertainty floor used to certify the one-step response.
            if travel <= self.obs.p.response_tol_rad or last["gain"] >= -self.obs.p.moved_rad:
                proposal.update(reason="stationary_or_supported", levels=[])
            elif min(proposal["raw"], proposal["scaled"], proposal["goal"]) <= self.obs.p.response_tol_rad:
                proposal.update(reason="unresolved_intent", levels=[])
        self.proposal = dict(kind=kind, source_step=last["step"] if last else None)
        ordinary.update(jacobian=None if J is None else J.tolist(), lam=float(self.m.h.cm.lam),
                        goal=goal.tolist(), raw_rate=float(rate(nominal * displacement)),
                        scaled_rate=float(rate(scale * displacement)), goal_rate=float(rate(goal)),
                        clear=bool(clear), limits=self.limits.tolist())
        self.log("proposal", **self.proposal, joint=j + 1, evidence=last, ordinary=ordinary,
                 estimate=self.obs.estimate(self.rb.steps, q, j), result=proposal)
        return proposal["levels"]

    def check(self, pin, q, J, goal, command, pred, q_pred, level):
        """Assess loaded progress in the worst case, in addition to F9's load-vanishing previews."""
        j, side = pin.j, pin.s
        v = self.m._pin_joint_rate(J, q, j, side, command)
        if not hasattr(pred, "applied") or not np.isfinite(v) or v <= 0:
            return False, "intent_or_target"
        u = np.asarray(pred.applied(command))[:7]
        clipped = pred.clipped(command) if hasattr(pred, "clipped") else False
        result = self.obs.candidate(self.rb.steps, q, self.rb.joint_vel(), j, level, u, clipped=clipped)
        if not result["ok"]:
            return False, result["reason"]
        self.applied_pred = u
        self.rate = float(v)
        self.gain_interval = [result["gain_lo"], result["gain_hi"]]
        # Evaluate the Cartesian effect of the two extreme projected wrist positions.
        est = self.obs.estimate(self.rb.steps, q, j)
        cm, rm = self.m.h.cm, self.m.h.rm
        poses = np.array([q[:7], q_pred, q_pred], float)
        for row, key in enumerate(("lo", "hi"), 1):
            poses[row, j] = (u[j] + cm._phi_ee[j] * (q[j] - u[j]) + cm._phi_ev[j] * self.rb.joint_vel()[j]
                             - (1 - cm._phi_ee[j]) * est[key])
        R, p = rm.site_pose(rm.full_q(poses, 0.04))
        for k in (1, 2):
            errors = np.array([np.linalg.norm(goal[:3] - (p[k] - p[0])),
                               np.linalg.norm(goal[3:] - rot_err(R[k], R[0]))])
            if (not np.isfinite(errors).all() or errors[0] > np.linalg.norm(goal[:3]) + CHECKS.position_tol_m
                    or errors[1] > np.linalg.norm(goal[3:]) + CHECKS.rotation_tol_rad):
                return False, "goal_error"
        return True, result["reason"]
