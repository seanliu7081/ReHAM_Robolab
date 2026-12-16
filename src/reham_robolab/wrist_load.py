"""Local, causal disturbance estimates for the experimental RoboLab wrist controller.

All angles are radians and joints are zero-based. This module observes *executed* contact
steps. It never sends commands or grants permission to bypass a motion check. In particular,
a blocked joint alone cannot distinguish a load from a support. Caller-supplied clear/free
evidence and the mechanical and geometry previews are independent prerequisites.

One WristLoad instance belongs to one episode. Call begin_segment even if the segment may
execute no steps, stage just before sending a command, and commit once after validating
the actual transition. Invalidate on errors or unobserved motion. Queries are read-only.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np


_WRIST = (4, 5, 6)
_MODES = ("observe", "P", "R", "PR")


@dataclass(frozen=True)
class WristLoadParams:
    """Frozen physical and estimation parameters. Half-widths are disturbance angles.

    errors_rad: four calibrated bins per joint, in J5, J6, J7 order. Within a joint,
    (fresh, near), (fresh, far), (aged, near), (aged, far). A negative bin is unsupported.
    """
    version: int = 1
    window: int = 5
    min_samples: int = 3
    max_age: int = 3
    max_pose_rad: float = 0.15
    near_pose_rad: float = 0.05
    # Development split, persistent_load/validation/calibration.json (M1).
    errors_rad: tuple[float, ...] = (0.004, 0.0043, 0.005, 0.0054,
                                     0.004, 0.0044, 0.0049, 0.0053,
                                     0.0043, 0.0043, 0.0055, 0.0057)
    mad_scale: float = 1.4826
    response_tol_rad: float = 0.0011
    trigger_rad: float = 0.010
    pin_rad: float = 0.001
    load_demand_rad: float = 0.002
    moved_rad: float = 0.0001
    max_approach_rad: float = 0.010
    levels_rad: tuple[float, ...] = (0.030, 0.060, 0.090)
    stable_steps: int = 3
    min_sensitivity: float = 0.05
    max_step_rad: float = 0.12
    velocity_slack_rad: float = 0.05
    velocity_time_s: float = 0.10
    state_tol_rad: float = 1e-5

    def __post_init__(self):
        if not (1 <= self.min_samples <= self.window and self.max_age >= 0 and self.stable_steps > 0):
            raise ValueError("invalid wrist load window")
        if not (0 < self.near_pose_rad <= self.max_pose_rad and 0 < self.min_sensitivity < 1):
            raise ValueError("invalid wrist load pose or sensitivity")
        if len(self.errors_rad) != 12 or not all(isfinite(v) for v in self.errors_rad):
            raise ValueError("need twelve finite calibration bins")
        if (not 0 < self.response_tol_rad or not 0 < self.pin_rad < self.trigger_rad
                or self.levels_rad != (0.030, 0.060, 0.090)):
            raise ValueError("invalid wrist recovery parameters")


def _vector(values):
    """Copy seven arm readings. Never let a missing/non-finite reading stand for zero."""
    if values is not None:
        v = np.asarray(values, dtype=float).ravel()[:7]
        if len(v) == 7 and np.isfinite(v).all():
            return v.copy()
    return None


def _clipped(mask, j):
    if mask is None:
        return True
    v = np.asarray(mask, dtype=bool).ravel()
    return bool(v[0]) if v.size == 1 else v.size < 7 or bool(v[j])


@dataclass(frozen=True)
class _Sample:
    end: int
    pose: np.ndarray
    disturbance: float


@dataclass(frozen=True)
class _Pending:
    step: int
    q: np.ndarray
    qd: np.ndarray
    j: int | None
    bias: float
    no_bias: np.ndarray | None
    attempted: bool
    extra: bool
    prior: dict | None


@dataclass
class _Budget:
    """Attempt history only. No prior authorization, bias command or guard mask persists."""
    tier: int = -1
    locked: str | None = None
    stable: int = 0


class WristLoad:
    """Per-episode evidence for J5-J7. Existing F9 owns the hold law and local re-entry limit."""

    def __init__(self, params, mode, limits, phi_ee, phi_ev):
        if mode not in _MODES:
            raise ValueError(f"unknown wrist load mode {mode!r}")
        self.p, self.mode = params, mode
        self.limits = np.asarray(limits, dtype=float)[:7].copy()
        if (self.limits.shape != (7, 2) or not np.isfinite(self.limits).all()
                or (self.limits[:, 1] <= self.limits[:, 0]).any()):
            raise ValueError("need seven ordered arm limits")
        self._ee, self._ev = _vector(phi_ee), _vector(phi_ev)
        if self._ee is None or self._ev is None:
            raise ValueError("need seven finite model coefficients")
        self._a = 1.0 - self._ee
        self.step = None
        self.generation = 0
        self._windows = {j: deque(maxlen=params.window) for j in _WRIST}
        self._budget = {}
        self._last = {}
        self._q = None
        self._pending = None
        self.reason = "empty"

    def _side(self, q, j):
        lo, hi = self.limits[j]
        return 1 if q[j] - lo <= hi - q[j] else -1

    def _gap(self, q, j):
        lo, hi = self.limits[j]
        return float(min(q[j] - lo, hi - q[j]))

    def _tier(self, bias):
        return next((k for k, b in enumerate(self.p.levels_rad) if abs(bias - b) < 1e-9), None)

    def _matches(self, q):
        return self._q is not None and np.max(np.abs(q - self._q)) <= self.p.state_tol_rad

    def invalidate(self, reason, *, step=None, new_grasp=False):
        """Drop all evidence. Only a proven new grasp releases an exhausted budget."""
        self._pending = self._q = None
        self._last.clear()
        for window in self._windows.values():
            window.clear()
        if new_grasp:
            self.generation += 1
            self._budget.clear()
        else:
            for budget in self._budget.values():
                budget.stable = 0
                budget.locked = budget.locked or str(reason)
        if step is not None:
            self.step = int(step)
        self.reason = str(reason)

    def _sync(self, step):
        if self.step is None:
            self.step = int(step)
        elif self.step != step:
            self.invalidate("unobserved_step", step=step)
        elif self._pending is not None:
            self.invalidate("uncommitted_step", step=step)

    def begin_segment(self, step):
        self._sync(step)
        if self.mode == "R":
            self.invalidate("segment", step=step)

    def last(self, j):
        """Snapshot of the last physical transition, never an authorization."""
        row = self._last.get(j)
        if row is None:
            return None
        copy = row.copy()
        if "prior_steps" in copy:
            copy["prior_steps"] = list(copy["prior_steps"])
        return copy

    def refuse(self, j, reason):
        """Latch a definitive mechanical/geometry rejection for this joint and limit side."""
        if self._q is not None and j in _WRIST:
            key = j, self._side(self._q, j)
            self._budget.setdefault(key, _Budget()).locked = str(reason)

    def _prune(self, step, q, j):
        """Permanently discard stale samples, including after a return to the original pose."""
        w, p = self._windows[j], self.p
        while w and step - w[0].end > p.max_age + p.window - 1:
            w.popleft()
        if w:
            side = self._side(q, j)
            self._windows[j] = deque(
                (s for s in w if self._side(s.pose, j) == side
                 and np.max(np.abs(q - s.pose)) <= p.max_pose_rad), maxlen=p.window)

    def estimate(self, step, q, j):
        """Pre-step local median and empirical absolute-error interval, or no estimate."""
        q = _vector(q)
        if j not in _WRIST or step != self.step or q is None or not self._matches(q):
            return None
        window, p = self._windows[j], self.p
        if len(window) < p.min_samples:
            return None
        age = int(step - window[-1].end)
        pose = float(max(np.max(np.abs(q - s.pose)) for s in window))
        if age > p.max_age or pose > p.max_pose_rad or self._side(q, j) != self._side(window[-1].pose, j):
            return None
        k = 4 * (j - 4) + 2 * int(age > 0) + int(pose > p.near_pose_rad)
        if p.errors_rad[k] < 0:
            return None
        values = np.array([s.disturbance for s in window])
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        half = max(float(p.errors_rad[k]), p.mad_scale * mad)
        return dict(lo=median - half, hi=median + half, median=median, mad=mad,
                    half=half, n=len(window), age=age, pose=pose, bin=k,
                    steps=[s.end for s in window])

    def inward_excursion(self, step, q, j):
        """Largest observed inward travel in the trusted local window, in rad.

        A stationary offset alone also describes a passive stop with an
        unobserved support. Do not send a first bias on that evidence.
        """
        if self.estimate(step, q, j) is None:
            return 0.
        side = self._side(q, j)
        positions = [side * sample.pose[j] for sample in self._windows[j]] + [side * q[j]]
        return float(np.max(positions - np.minimum.accumulate(positions)))

    def stage(self, step, q, qd, *, j=None, bias=0., no_bias=None, extra=False, attempted=False):
        """Snapshot the inputs and *previous* estimate. This does not consume a tier."""
        self._sync(step)
        q, qd = _vector(q), _vector(qd)
        if q is None or qd is None or not isfinite(bias) or (j is not None and j not in _WRIST):
            self.invalidate("missing_pre", step=step)
            return
        if self._q is not None and not self._matches(q):
            self.invalidate("state_discontinuity", step=step)
        prior = None if j is None else self.estimate(step, q, j)
        self._pending = _Pending(int(step), q, qd, j, float(bias), _vector(no_bias),
                                 bool(attempted), bool(extra), prior)

    def _predict(self, q, qd, u, j):
        """Position in the linear, zero-disturbance controller model, before clipping."""
        return float(u[j] + self._ee[j] * (q[j] - u[j]) + self._ev[j] * qd[j])

    def _gain_interval(self, q, qd, u, j, prior):
        """Affine one-step change in margin from the same limit side. No actuator clipping here."""
        side = self._side(q, j)
        free = self._predict(q, qd, u, j)
        gains = [float(side * (free - self._a[j] * prior[k] - q[j])) for k in ("lo", "hi")]
        return min(gains), max(gains)

    def _measurement(self, pending, q, u, j, clipped):
        p, q0, qd = self.p, pending.q, pending.qd
        a = self._a[j]
        if not p.min_sensitivity <= a <= 1:
            return None, "sensitivity"
        lo, hi = self.limits[j]
        if _clipped(clipped, j) or not lo < u[j] < hi:
            return None, "clipped"
        if min(self._gap(q0, j), self._gap(q, j)) <= p.pin_rad:
            return None, "pinned"
        if self._side(q0, j) != self._side(q, j):
            return None, "side_change"
        free = self._predict(q0, qd, u, j)
        if not lo + p.pin_rad < free < hi - p.pin_rad:
            return None, "predicted_clip"
        if abs(q[j] - q0[j]) > min(p.max_step_rad, p.velocity_slack_rad + p.velocity_time_s * abs(qd[j])):
            return None, "inconsistent_motion"
        return float((free - q[j]) / a), "observable"

    def _response(self, row, pending, u, j):
        """Compare against both counterfactuals frozen before execution. No post-step fitting."""
        if pending.no_bias is None or pending.prior is None:
            return "no_counterfactual"
        lo, hi = self.limits[j]
        if not lo < pending.no_bias[j] < hi:
            return "counterfactual_clip"
        x = pending.q
        base = self._gain_interval(x, pending.qd, pending.no_bias, j, pending.prior)
        with_bias = self._gain_interval(x, pending.qd, u, j, pending.prior)
        # The model's final position is clipped to the joint limits.  In particular a
        # nominal command predicted *past* the hard stop cannot prove extra benefit.
        gap = self._gap(x, j)
        base = tuple(min(max(gain, -gap), hi - lo - gap) for gain in base)
        improvement = row["gain"] - base[1]
        row.update(base=base, biased=with_bias, improvement=improvement,
                   prior_steps=list(pending.prior["steps"]))
        if row["side"] * (u[j] - pending.no_bias[j]) <= 0:
            return "no_applied_bias"
        if not with_bias[0] - 1e-12 <= row["gain"] <= with_bias[1] + 1e-12:
            return "inconsistent"
        if improvement <= self.p.response_tol_rad:
            return "no_improvement"
        row["response"] = True
        return "positive"

    def consistent(self, j, measured, applied, *, clipped=False):
        """Additional pre-commit check for B, on an ordinary stopped transition.

        A new opposing load, e.g. a support, can also produce positive demand and
        little motion. Require agreement with an estimate made before the stop.
        The adapter still needs independent evidence of unobstructed motion.
        """
        pending = self._pending
        q, u = _vector(measured), _vector(applied)
        if (j not in _WRIST or pending is None or pending.j is not None or pending.attempted
                or q is None or u is None):
            return False
        prior = self.estimate(pending.step, pending.q, j)
        if prior is None:
            return False
        raw, _ = self._measurement(pending, q, u, j, clipped)
        return raw is not None and prior["lo"] <= raw <= prior["hi"]

    def _attempt(self, pending):
        if pending.attempted and pending.j in _WRIST:
            j = pending.j
            budget = self._budget.setdefault((j, self._side(pending.q, j)), _Budget())
            tier = self._tier(pending.bias)
            budget.stable = 0
            if tier is None or tier != budget.tier + 1:
                budget.locked = "tier_sequence"
            else:
                budget.tier = tier

    def _release_stable(self, q, accepted):
        for (j, side), budget in list(self._budget.items()):
            if (accepted[j - 4] and self._gap(q, j) >= self.p.trigger_rad
                    and self._side(q, j) == side):
                budget.stable += 1
                if budget.stable >= self.p.stable_steps:
                    del self._budget[j, side]
            else:
                budget.stable = 0

    def commit(self, step, q, applied, *, clear, free, clipped=False):
        """Confirm a physical transition exactly once, after all caller-side checks.

        clear=False quarantines the transition. clear=True, free=False can retain evidence
        for resistance/response checks but never inserts a new free-motion sample.
        """
        step = int(step)
        report = dict(step=step, generation=self.generation, raw=[None] * 3, accepted=[False] * 3,
                      reasons=["unobserved"] * 3)
        pending = self._pending
        if pending is None and self.step == step:
            return dict(report, reason="duplicate")
        if pending is None or step != pending.step + 1:
            self.invalidate("unobserved_step", step=step)
            return dict(report, reason=self.reason)
        self._pending = None
        self.step = step
        self._attempt(pending)
        q, u = _vector(q), _vector(applied)
        if q is None or u is None or not clear:
            self.invalidate("unclear" if not clear else "missing_post", step=step)
            return dict(report, reason=self.reason)
        self._q = q
        self.reason = "observed"
        for j in _WRIST:
            side = self._side(q, j)
            delta = float(side * (q[j] - pending.q[j]))
            inward = float(side * (u[j] - q[j]))
            raw, reason = self._measurement(pending, q, u, j, clipped)
            observed = raw is not None
            attempted = pending.attempted and pending.j == j
            row = dict(step=step, j=j, side=side, gain=delta, inward=inward, valid=observed,
                       bias=pending.bias if pending.j == j else 0., attempted=attempted,
                       extra=pending.extra and pending.j == j, response=False)
            self._last[j] = row
            if attempted:
                row["response_reason"] = self._response(row, pending, u, j) if observed else reason
                if not row["response"]:
                    self.refuse(j, row["response_reason"])
            elif not observed:
                self._windows[j].clear()
            accept = bool(observed and free and not pending.attempted and not pending.extra)
            if accept:
                self._windows[j].append(_Sample(step, pending.q, raw))
                reason = "accepted"
            elif observed:
                reason = "excluded"
            self._prune(step, q, j)
            report["raw"][j - 4] = raw
            report["accepted"][j - 4] = accept
            report["reasons"][j - 4] = reason
        self._release_stable(q, report["accepted"])
        return dict(report, reason=self.reason)

    def _eligibility(self, step, q, j, kind):
        """Shared necessary conditions for an extra contact recovery (never ordinary F9)."""
        trial = dict(j=j, step=int(step), kind=kind, side=None, generation=self.generation, levels=[])
        if j not in _WRIST or q is None:
            return dict(trial, reason="missing_state")
        p, side = self.p, self._side(q, j)
        budget = self._budget.get((j, side), _Budget())
        trial.update(side=side, tier=budget.tier, locked=budget.locked, margin=self._gap(q, j))
        if self.mode == "observe":
            return dict(trial, reason="observe")
        if (kind not in ("start", "worsened") or (kind == "start" and self.mode not in ("P", "PR"))
                or (kind == "worsened" and self.mode not in ("R", "PR"))):
            return dict(trial, reason="mode")
        if step != self.step or not self._matches(q) or self._pending is not None:
            return dict(trial, reason="state_mismatch")
        if budget.locked is not None:
            return dict(trial, reason="locked")
        if not p.pin_rad < self._gap(q, j) < p.trigger_rad:
            return dict(trial, reason="outside_sag")
        evidence = self.last(j)
        if evidence is None or not evidence["valid"] or evidence["side"] != side or evidence["step"] != step:
            return dict(trial, reason="missing_evidence")
        trial.update(evidence=evidence)
        if evidence["gain"] < -p.max_approach_rad:
            return dict(trial, reason="rapid_approach")
        if kind == "start" and (evidence["inward"] < p.load_demand_rad or evidence["gain"] > p.moved_rad):
            return dict(trial, reason="no_resistance")
        prior = self.estimate(step, q, j)
        if prior is None:
            return dict(trial, reason="no_interval")
        trial["estimate"] = prior
        if min(side * prior["lo"], side * prior["hi"]) <= 0:
            return dict(trial, reason="ambiguous_load")
        if budget.tier < 0:
            if kind != "start" or evidence["attempted"]:
                return dict(trial, reason="no_attempt")
            tier = 0
        else:
            # A new segment must not restart an earlier trial or skip a failed response.
            if self.mode == "P":
                return dict(trial, reason="already_attempted")
            if (not evidence["attempted"] or not evidence["response"]
                    or evidence["gain"] >= -p.moved_rad or self._tier(evidence["bias"]) != budget.tier):
                return dict(trial, reason="no_response")
            tier = budget.tier + 1
            if tier >= len(p.levels_rad):
                return dict(trial, reason="exhausted")
        return dict(trial, reason="eligible", levels=[p.levels_rad[tier]])

    def propose(self, step, q, j, *, kind, clear, raw, scaled, goal):
        """Request a single preview, never an action. The caller checks all other joints,
        geometry, grasp and observation consistency before passing clear=True. All projections
        are local joint motions signed away from this limit. A neutral/conflicting intent is
        insufficient for the extra action even if it would pass ordinary F9's intent check.
        """
        trial = self._eligibility(step, _vector(q), j, kind)
        if not trial["levels"]:
            return trial
        if not clear:
            return dict(trial, reason="unclear", levels=[])
        if any(x is None or not isfinite(x) or x <= 0 for x in (raw, scaled, goal)):
            return dict(trial, reason="intent", levels=[])
        return dict(trial, raw=float(raw), scaled=float(scaled), goal=float(goal))

    def candidate(self, step, q, qd, j, bias, applied, *, clipped=False):
        """Conservative affine joint check for the proposed actuator target.

        Target already includes all command terms. This is an additional necessary check.
        The caller still checks current intent, EE progress and *all* geometric gates.
        """
        q, qd, u = _vector(q), _vector(qd), _vector(applied)
        kind = "worsened" if self._last.get(j, {}).get("attempted") else "start"
        trial = self._eligibility(step, q, j, kind)
        trial["ok"] = False
        if not trial["levels"]:
            return trial
        if not isfinite(bias) or self._tier(bias) != self._tier(trial["levels"][0]):
            return dict(trial, reason="wrong_tier")
        if qd is None or u is None:
            return dict(trial, reason="missing_command")
        lo, hi = self.limits[j]
        if _clipped(clipped, j) or not lo < u[j] < hi:
            return dict(trial, reason="clipped")
        lower, upper = self._gain_interval(q, qd, u, j, trial["estimate"])
        trial.update(gain_lo=lower, gain_hi=upper, applied=float(u[j]), bias=float(bias))
        if not (isfinite(lower) and isfinite(upper)) or lower <= self.p.response_tol_rad:
            return dict(trial, reason="insufficient_gain")
        if trial["margin"] + upper >= hi - lo:
            return dict(trial, reason="predicted_clip")
        return dict(trial, ok=True, reason="predicted_recovery")
