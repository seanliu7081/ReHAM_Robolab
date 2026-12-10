"""close_gate (support-pinned close detection & kinematics-guided back-off): a pure per-step rule.

Mechanism: the Robotiq 2F-85 fingertips advance along the
approach axis as the gripper closes, up to 13.7 mm (robot model: tip_max_x against the pad gap). With the open
fingertips resting on a surface the tips cannot advance, so the fingers cannot close; they close only as far as the hand
rises (the tips ride the surface). v8 then returned stable_gap with the gripper held open by the surface.

The gate watches one set_gripper(close) that starts from an open gripper. Detection (unchanged since Rev 6.2): at
n_detect steps the close is pinned if the fingers have not moved, or if they stopped with the fingertip height
h_tip = (rise of the hand along -approach) - (tip advance since entry) still at the entry height (free fingers stop with
the tips well past it); the same test runs again whenever v8 would return stable_gap. On a pin the hold target retreats
along -approach to r_model, the height that keeps the fingertips a clearance above the support while the gripper closes
(model advance at the gap predicted lag_steps ahead).

Exit (replaces the earlier fingertip-height bar, which
measured the tips against the entry height and so assumed a flat support). With the close command on, the fingers can
close further only if something under the fingertips holds them back. Raised by d, riding tips let the gap drop by the
model amount on a flat support and by d / (|dadv/dg| + tan(theta)/2) on a support that rises inward at theta (>= 1.56 mm
over 2 mm up to 60 deg, at any gap), while fingers stopped by an object between the pads keep their gap. So once the
fingers have moved and stopped after a retreat started, the gate enters probe mode: the hand keeps rising at the
retreat lead (target min(rise_cap, max(r_model, r + retreat_lead)), r = measured rise). A gap at or below v8's
empty-hand bound (2 mm) allows the exit at once (v8 returns stable_gap empty). Fails (segment_stall): unmoved (no
dg_move drop within n_relief steps of the retreat start), pinned (the probe target clamped at rise_cap for n_relief
steps) and no_rise (the measured rise grew < probe_rise over the last n_relief probe steps: the hand is held down or
blocked). The retreat is not obstacle-checked: it runs back along the approach axis, at most rise_cap.

Object stop (lag-aware cumulative drop check; no extra constants). With r[j], g[j] the measured rise and gap at step j and i the current step:
(a) lag-aware window: [k, i] qualifies once it has run lag_steps steps past the step at which it accrued probe_rise of
    measured rise, i.e. k >= the probe's (re)start and r[i - lag_steps] - r[k] >= probe_rise (k <= i - lag_steps). The
    fingers trail the hand by the arm's lag_steps PD lag, so the gap is watched that long past the rise (M1 Jugs 1143
    confirmed on a 2-step window; one step later the drop was 1.88 mm). The shortest qualifying window (largest k) is
    judged.
(b) cumulative drop: the window's drop is its start gap minus the smallest gap in it, g[k] - min(g[k..i]); the object
    stop is confirmed if it is < probe_drop. (Rev 6.3 used the window maximum minus the latest gap, which credited a
    rebound: M1 TakeMugs 1841.) On confirmation the target freezes at the current measured rise and stable_gap is allowed.
(c) re-check: until the exit, a gap change >= probe_drop from the confirmed gap in either direction (Rev 6.3: only
    further closing) withdraws the confirmation (event "withdrawn"): the target unfreezes and the probe resumes rising
    from that step as a new probe (windows start at or after it), so a withdrawn close that cannot rise another
    probe_rise below rise_cap ends in the pinned fail (M1 TakeMugs 1841: the gap rose 3.7 mm after the confirmation
    with nothing between the pads).

Run-time inputs only: the finger encoder gap (rb.finger_opening()), the hand pose from the arm encoders
(rb.eef_pose()) and the gripper model (pad gap and fingertip advance against the finger joint, from the robot asset).
ReHAMMotion._contact calls update() once per control step before the step's command, and exit_blocked() whenever v8 would
return stable_gap. The Isaac rig drives the same object.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

import numpy as np

from . import config
GAP_WINDOW = 5  # ReHAMMotion.gaps: the 5-gap window of v8's stable_gap test ...
GAP_FLAT_M = 0.0008  # ... flat within 0.8 mm (v8 set_gripper exit); reused here as "the fingers have stopped"
EMPTY_GAP_M = 0.002  # v8's empty-hand bound: a close at or below it sets no gap_floor (ReHAMMotion._contact, _gap_event)


class TipAdvance:
    """Fingertip advance along the approach axis against the pad gap, from the robot model.

    gaps, tip_x: per finger-joint sample from open to closed (DroidRobotModel.pad_gaps, .tip_max_x: forward-most pad
    vertex along base_link +X = grip-site +Z = approach). advance(gap) = tip_x(gap) - tip_x(open); swept(gap) = the largest
    advance reached while closing from open to gap (the advance peaks at 13.68 mm near 10 mm of gap)."""

    def __init__(self, gaps, tip_x):
        gaps, tip_x = np.asarray(gaps, dtype=float), np.asarray(tip_x, dtype=float)
        adv = tip_x - tip_x[0]
        order = np.argsort(gaps)
        self._g, self._adv, self._swept = gaps[order], adv[order], np.maximum.accumulate(adv)[order]
        self.open_gap, self.closed_gap = float(gaps.max()), float(gaps.min())
        self.max_advance = float(adv.max())

    def advance(self, gap) -> float:
        return float(np.interp(gap, self._g, self._adv))

    def swept(self, gap) -> float:
        return float(np.interp(gap, self._g, self._swept))

    @classmethod
    def of(cls, rm=None) -> "TipAdvance":
        """From a DroidRobotModel (h.rm); the robot asset's own arrays when the model does not carry them."""
        if rm is not None and hasattr(rm, "pad_gaps") and hasattr(rm, "tip_max_x"):
            return cls(rm.pad_gaps, rm.tip_max_x)
        return _asset_tip()


@lru_cache(maxsize=1)
def _asset_tip() -> TipAdvance:
    from .droid_model import DEFAULT_ASSET

    with np.load(str(DEFAULT_ASSET), allow_pickle=False) as z:
        return TipAdvance(z["pad_gaps"], z["tip_max_x"])


def gate_scope(previous_command: str, gap: float, tip: TipAdvance, failed_gap=None, params=None):
    """Why a set_gripper(close) is gated, or None for v8's close->close path (plan §2.0 rule scope).

    "open_command": v8's command test (previous command "open"). Two physical cases keep the command "close" while the
    gripper is still open, and a re-close there would take v8's close->close path and could return stable_gap with
    unmoved fingers (round-2 loophole): "open_fingers" = the fingers are within dg_move of fully open;
    "after_f0_fail" = the previous gated close failed, or ended unresolved after a retreat (a guard cut it before the
    gate allowed the exit or failed it; Rev 6.3.1, ReHAMMotion._contact), and the fingers have not closed dg_move since."""
    p = config.P_CLOSE_GATE if params is None else params
    if previous_command == "open":
        return "open_command"
    if gap >= tip.open_gap - p.dg_move_m:
        return "open_fingers"
    if failed_gap is not None and gap >= failed_gap - p.dg_move_m:
        return "after_f0_fail"
    return None


class CloseMotionGate:
    """Pin detection, fingertip-tracking retreat, exit probe, stable_gap eligibility and failure for one gated close.

    update(n, gap, p) once per control step (n = steps already taken, gap = finger gap in m, p = grip-site position)
    returns the step's events, a tuple of: "backoff" (retreat starts), "relieved" (first dg_move drop after a retreat
    started), "probe" (probe mode starts), "withdrawn" (Rev 6.5: a confirmation withdrawn before the exit), "fail".
    exit_blocked(n, gap, p) is asked whenever v8 would return stable_gap; it may start the retreat ("backoff"). While
    retreating, target() is the hold position; the hold orientation stays the entry orientation."""

    def __init__(self, entry_gap, entry_p, approach, tip: TipAdvance | None = None, params=None, scope=None):
        self.p = config.P_CLOSE_GATE if params is None else params
        self.tip = TipAdvance.of() if tip is None else tip
        self.scope = scope  # gate_scope() of this close (logged with every event)
        self.entry_gap = float(entry_gap)
        self.entry_p = np.array(entry_p, dtype=float)
        a = np.asarray(approach, dtype=float)
        self.approach = a / np.linalg.norm(a)
        self.adv0 = self.tip.advance(self.entry_gap)
        self.moved = False  # the gap has dropped dg_move below entry_gap at some step (plan rule 5)
        self.retreat_at = None  # n at which the retreat started
        self.cause = None  # "unmoved" | "tips_at_entry_height"
        self.h_sup = None  # fingertip height (m, relative to entry) of the support the retreat starts from
        self.r_model = None  # model retreat target (m): tips a clearance above the support at the gap ahead
        self.rise = 0.0  # current hold-target retreat along -approach from entry_p (m)
        self.h_tip = 0.0  # fingertip height at the latest reading (logged; no longer an exit test)
        self.failed = False
        self.fail_cause = None  # "unmoved" | "pinned" | "no_rise"
        self.probe_at = None  # n at which probe mode started
        self.confirmed = False  # an object stop is confirmed (target frozen, exit allowed)
        # latest probe window [k, i] (the confirming one once confirmed; Rev 6.5): its measured rise up to its lag point
        # i - lag_steps, r[i - lag_steps] - r[k] (the rise it qualifies on), its whole measured rise r[i] - r[k], its
        # cumulative gap drop g[k] - min(g[k..i]) and its span (n at k, n at i)
        self.probe_rise = None
        self.probe_rise_full = None
        self.probe_drop = None
        self.probe_window = None
        self.withdrawals = 0  # confirmations withdrawn before the exit (Rev 6.5 (c): gap change of either sign)
        self.withdrawn_dir = None  # latest withdrawal: "close" (the gap fell) | "open" (the gap rose)
        self.withdrawn_gap = None  # confirmed gap (m) of the latest withdrawn confirmation
        self.exit_kind = None  # why the exit is allowed now: "object_stop" | "empty" | None
        self._checked = False  # the n_detect test runs once
        self._gaps = deque(maxlen=GAP_WINDOW)
        self._prev_gap = self.entry_gap
        # step n, measured rise and gap, one sample per step from the retreat start on
        self._n, self._r, self._g = [], [], []
        self._rise_i = None  # sample index from which the probe has been rising (probe start, last withdrawal)
        self._g_confirm = None  # gap at the confirmation
        self._freeze = None  # frozen target rise (m): confirmed object stop, or an empty close in probe mode
        self._clamped = 0  # consecutive probe steps with the target clamped at rise_cap

    # ---------------------------------------------------------------- geometry
    def measured_rise(self, p) -> float:
        """Hand rise along -approach since the close started (m), from the arm encoders."""
        return float((np.asarray(p, dtype=float) - self.entry_p) @ -self.approach)

    def tip_height(self, gap, p) -> float:
        """Fingertip height above its entry height along -approach (m): hand rise minus the tip advance since entry."""
        return self.measured_rise(p) - (self.tip.advance(gap) - self.adv0)

    def at_entry_height(self, h) -> bool:
        """Tips not past their entry height by more than half the clearance: they may rest on the surface they
        started on (free fingers stop with the tips past it by the advance, >= 1.8 mm for anything under 80 mm)."""
        return h >= -0.5 * self.p.clearance_m

    @property
    def retreating(self) -> bool:
        return self.retreat_at is not None

    @property
    def probing(self) -> bool:
        return self.probe_at is not None

    def target(self) -> np.ndarray:
        return self.entry_p - self.rise * self.approach

    # ---------------------------------------------------------------- per step
    def update(self, n, gap, p):
        gap = float(gap)
        r = self.measured_rise(p)
        self.h_tip = r - (self.tip.advance(gap) - self.adv0)
        self._gaps.append(gap)
        events = []
        if not self.moved and self.entry_gap - gap >= self.p.dg_move_m:
            self.moved = True
            if self.retreating:
                events.append("relieved")
        if self.failed:
            return ()
        if not self.retreating:
            if not self._checked and n >= self.p.n_detect:
                self._checked = True
                if not self.moved or self.at_entry_height(self.h_tip):
                    self._start(n, gap, r, self.h_tip, "unmoved" if not self.moved else "tips_at_entry_height")
                    events.append("backoff")
        else:
            self._sample(n, gap, r)
            self._step(n, gap, r, events)
        self._prev_gap = gap
        return tuple(events)

    def exit_blocked(self, n, gap, p):
        """v8 would return stable_gap now. Returns (blocked, event): after a retreat started, blocked until the probe has
        confirmed an object stop or the fingers are closed empty; a close that never started a retreat starts one here
        if its tips are at their entry height."""
        if not self.retreating:
            h = self.tip_height(gap, p)
            if self.at_entry_height(h):
                self._start(n, float(gap), self.measured_rise(p), h, "tips_at_entry_height")
                return True, "backoff"
            return False, None
        return self.exit_kind is None, None

    # ---------------------------------------------------------------- internals
    def _start(self, n, gap, r, h, cause):
        self.retreat_at, self.cause, self.h_sup = n, cause, h
        self._sample(n, gap, r)
        self._retarget(gap)
        self.rise = min(self.p.rise_cap_m, self.r_model)

    def _sample(self, n, gap, r):
        self._n.append(n)
        self._r.append(r)
        self._g.append(gap)

    def _step(self, n, gap, r, events):
        """One retreat step: model target, probe start, object-stop confirmation (or withdrawal), empty exit, the target
        and the fails."""
        i = len(self._r) - 1
        self._retarget(gap)
        empty = gap <= EMPTY_GAP_M
        stopped = len(self._gaps) == GAP_WINDOW and np.ptp(self._gaps) <= GAP_FLAT_M
        if not self.probing and self.moved and stopped and not empty:
            self.probe_at, self._rise_i = n, i
            events.append("probe")
        if self.confirmed:
            closed = gap <= self._g_confirm - self.p.probe_drop_m
            opened = gap >= self._g_confirm + self.p.probe_drop_m
            if closed or opened:
                # Rev 6.5 (c) withdrawn: the gap moved probe_drop from its confirmed value (closing, as in Rev 6.3, or
                # opening) before the exit; the probe resumes rising here and its windows start at or after this step
                self.withdrawals, self.withdrawn_gap = self.withdrawals + 1, self._g_confirm
                self.withdrawn_dir = "close" if closed else "open"
                self.confirmed, self._g_confirm, self._freeze, self._rise_i = False, None, None, i
                events.append("withdrawn")
        if self.probing and not self.confirmed and not empty:
            self._window(i, gap, r)
        if empty and self.probing and self._freeze is None:
            self._freeze = r  # closed empty while probing: stop rising (pre-probe the target stays r_model)
        self.exit_kind = "empty" if empty else ("object_stop" if self.confirmed else None)
        # hold target
        cap = self.p.rise_cap_m
        if self._freeze is not None:
            self.rise, clamped = self._freeze, False
        elif self.probing:
            want = max(self.r_model, r + self.p.retreat_lead_m)
            self.rise, clamped = min(cap, want), want > cap
        else:
            self.rise, clamped = min(cap, self.r_model), False
        # fails
        if not self.moved and n - self.retreat_at >= self.p.n_relief:
            self._fail("unmoved", events)
        elif self.probing and self.exit_kind is None:
            self._clamped = self._clamped + 1 if clamped else 0
            k = i - self.p.n_relief
            if self._clamped >= self.p.n_relief:
                self._fail("pinned", events)
            elif k >= self._rise_i and self._r[i] - self._r[k] < self.p.probe_rise_m:
                self._fail("no_rise", events)
        else:
            self._clamped = 0

    def _window(self, i, gap, r):
        """Rev 6.5 (a), (b): the shortest window [k, i] of the probe's current rise (k >= the probe's (re)start) that had
        risen probe_rise by its lag point j = i - lag_steps (r[j] - r[k] >= probe_rise, k <= j); confirm if its
        cumulative gap drop g[k] - min(g[k..i]) is < probe_drop. Without such a window yet, report the window from the
        probe's (re)start (its rise up to the lag point is then < probe_rise)."""
        rs, gs = self._r, self._g
        j = i - self.p.lag_steps
        k = next((m for m in range(j, self._rise_i - 1, -1) if rs[j] - rs[m] >= self.p.probe_rise_m), None)
        start = self._rise_i if k is None else k
        self.probe_rise, self.probe_rise_full = rs[max(j, start)] - rs[start], r - rs[start]
        self.probe_drop = gs[start] - min(gs[start:i + 1])
        self.probe_window = (self._n[start], self._n[i])
        if k is not None and self.probe_drop < self.p.probe_drop_m:
            self.confirmed, self._g_confirm, self._freeze, self._clamped = True, gap, r, 0

    def _retarget(self, gap):
        """Tips h_sup + clearance above their entry height at the gap predicted lag_steps ahead (the arm's PD lag)."""
        rate = min(0.0, gap - self._prev_gap)
        g_ahead = max(self.tip.closed_gap, gap + self.p.lag_steps * rate)
        self.r_model = self.h_sup + self.p.clearance_m + (self.tip.swept(g_ahead) - self.adv0)

    def _fail(self, cause, events):
        self.failed, self.fail_cause = True, cause
        events.append("fail")

    def describe(self) -> dict:
        return {"scope": self.scope, "cause": self.cause, "retreat_at": self.retreat_at, "h_sup_mm": _mm(self.h_sup),
                "h_tip_mm": _mm(self.h_tip), "rise_target_mm": _mm(self.rise), "moved": self.moved,
                "probe_at": self.probe_at, "probe_rise_mm": _mm(self.probe_rise), "probe_drop_mm": _mm(self.probe_drop),
                "confirmed": self.confirmed, "exit_kind": self.exit_kind, "fail_cause": self.fail_cause,
                # Rev 6.5
                "probe_window_n": None if self.probe_window is None else list(self.probe_window),
                "probe_rise_full_mm": _mm(self.probe_rise_full), "confirm_gap_mm": _mm(self._g_confirm),
                "withdrawals": self.withdrawals, "withdrawn_dir": self.withdrawn_dir,
                "withdrawn_gap_mm": _mm(self.withdrawn_gap)}


def _mm(x):
    return None if x is None else round(1e3 * float(x), 2)
