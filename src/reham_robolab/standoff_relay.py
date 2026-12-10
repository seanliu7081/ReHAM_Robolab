"""standoff_relay (contact move_to_pose relay after a certified TRACE standoff arrival).

A TRACE transit to a contact pose may stop on a certified standoff, 0-3 cm back from the pose along its approach axis
(traceplan/contract.py EndCandidate). v8 then measures the next contact move_to_pose from where the hand actually is,
so the standoff counts against the 0.08 m contact envelope: 38 of the 46 contact move_to_pose segments that followed a
standoff arrival in the v8 RoboLab-120 run were refused with target_exceeds_profile_envelope.

The relay is what such a transit leaves for the next segment that moves the hand. It accepts a contact move_to_pose
target when the target lies within the envelope of the transit's nominal end, the whole move from the measured start is
at most the envelope plus the standoff plus eps_relay, and the measured start lies behind the nominal end on the
approach axis, no farther from the axis than the transit's own arrival tolerance GOAL_TOL[0].

Rev 6.3: segments that do not move the hand (set_gripper, wait) pass the relay on when the hand is still within v8's
arrival tolerance ARRIVAL_TOL of the certified standoff pose (TakeMugs 757/765 of the post-freeze smoke: a
set_gripper(open) between the transit and the descent used the relay up); the first motion segment consumes it.

Pure geometry: no simulator state, used only behind config.on("standoff_relay").
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import config
from .geometry import rot_err
from .levels import GOAL_TOL

# v8's free arrival tolerance (ReHAMMotion._contact free_arrived: ep <= 2 mm and er <= 0.04 rad), not a new constant.
ARRIVAL_TOL = (0.002, 0.04)


@dataclass(frozen=True)
class StandoffRelay:
    nominal_p: np.ndarray    # the transit's nominal end = its contact pose (the target_xyz_m the transit reports)
    approach: np.ndarray     # unit approach axis of that end (hand z of the requested orientation)
    standoff_m: float        # certified standoff: the path ended at nominal_p - standoff_m * approach
    R: np.ndarray | None = None  # orientation of the certified end (EndCandidate.R; the flipped wrist if one was taken)
    carried: int = 0         # segments that did not move the hand which the relay has been passed through (Rev 6.3)

    @classmethod
    def after_transit(cls, end, standoff_m):
        """The relay a certified transit end leaves behind, or None when it ended on its nominal pose (standoff 0),
        has no approach axis, or there is no certified end."""
        if end is None or end.approach is None or standoff_m is None or not float(standoff_m) > 0.0:
            return None
        approach = np.asarray(end.approach, dtype=float)
        norm = float(np.linalg.norm(approach))
        if not norm > 0.0:
            return None
        R = getattr(end, "R", None)
        return cls(np.asarray(end.p, dtype=float).copy(), approach / norm, float(standoff_m),
                   None if R is None else np.asarray(R, dtype=float).copy())

    @property
    def standoff_p(self):
        """Where the certified path ended: standoff_m back from the nominal end along the approach axis."""
        return self.nominal_p - self.standoff_m * self.approach

    def stays(self, R, p, tol=ARRIVAL_TOL):
        """(kept, position error m, rotation error rad) of the measured hand pose (R, p) against the certified standoff
        pose, after a segment that did not move the hand: kept when both are within v8's arrival tolerance (as
        free_arrived: <= 2 mm and <= 0.04 rad). A relay without the end's orientation is not kept."""
        position_error = float(np.linalg.norm(np.asarray(p, dtype=float) - self.standoff_p))
        rotation_error = None if self.R is None else float(np.linalg.norm(rot_err(self.R, np.asarray(R, dtype=float))))
        kept = rotation_error is not None and position_error <= tol[0] and rotation_error <= tol[1]
        return kept, position_error, rotation_error

    def carried_on(self):
        """The same relay, passed through one more segment that did not move the hand."""
        return replace(self, carried=self.carried + 1)

    def offset(self, p0):
        """(axial, lateral) offset of the measured start p0 from the nominal end; axial is along +approach, so a
        standoff arrival has axial ~ -standoff_m."""
        d = np.asarray(p0, dtype=float) - self.nominal_p
        axial = float(d @ self.approach)
        return axial, float(np.linalg.norm(d - axial * self.approach))

    def accepts(self, p, p0, params=config.P_STANDOFF_RELAY, lateral_tol=GOAL_TOL[0]) -> bool:
        """Translation part of the contact envelope for target p from the measured start p0 (the 0.5 rad rotation
        check stays the caller's, unchanged from v8). The 1e-9 slack on the distance bounds matches v8's envelope
        test."""
        p, p0 = np.asarray(p, dtype=float), np.asarray(p0, dtype=float)
        axial, lateral = self.offset(p0)
        return bool(
            np.linalg.norm(p - self.nominal_p) <= params.max_span_m + 1e-9
            and np.linalg.norm(p - p0) <= params.max_span_m + self.standoff_m + params.eps_relay_m + 1e-9
            and axial <= 0.0
            and lateral <= lateral_tol + 1e-9
        )

    def verdict(self, p, p0, params=config.P_STANDOFF_RELAY, lateral_tol=GOAL_TOL[0]) -> dict:
        """The four checks of accepts() one by one, for the v9_f3_relay log (same comparisons; accepted ==
        accepts(p, p0))."""
        p, p0 = np.asarray(p, dtype=float), np.asarray(p0, dtype=float)
        axial, lateral = self.offset(p0)
        span_nominal, span_total = float(np.linalg.norm(p - self.nominal_p)), float(np.linalg.norm(p - p0))
        checks = {"span_nominal_ok": span_nominal <= params.max_span_m + 1e-9,
                  "span_total_ok": span_total <= params.max_span_m + self.standoff_m + params.eps_relay_m + 1e-9,
                  "axial_ok": axial <= 0.0, "lateral_ok": lateral <= lateral_tol + 1e-9}
        return {"span_nominal_m": round(span_nominal, 5), "span_total_m": round(span_total, 5),
                "axial_m": round(axial, 5), "lateral_m": round(lateral, 5),
                **{k: bool(v) for k, v in checks.items()}, "accepted": bool(all(checks.values()))}

    def describe(self, p0) -> dict:
        """Log fields (events.jsonl only)."""
        axial, lateral = self.offset(p0)
        return {"nominal_xyz_m": self.nominal_p.tolist(), "standoff_m": self.standoff_m,
                "start_axial_m": round(axial, 5), "start_lateral_m": round(lateral, 5)}
