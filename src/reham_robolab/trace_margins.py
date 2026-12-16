"""v9 T2 (trace_margins): one near-miss retry of a failed TRACE planning flow at tighter margins.

The first attempt of every segment keeps every live value (levels.LADDER, body.BODY, LIMITS / LIMITS_HOLDING). When
its refusal binds by less than tier 2 relaxes (the binding sample would clear at tier 2), TraceMotion.move runs the
planned flow once more on the same snapshot (straight request, then the trace request with the planner seeds), with:
  - the tier-2 ladder (guard, plane, perception and tube0 from config.P_TRACE_MARGINS; the rest live). It sets the
    safety terms, the arm check and the retimed tube, so the retried path also executes in the tier-2 tube;
  - the tier-2 payload cover (smaller voxel and minimum sphere radius);
  - the slow limits (the live holding values) for holding and empty paths alike: they keep the end overshoot inside
    the 4 mm tube.
The per-step guard keeps the live ladder, so a retried path still stops at the live guard distances.

Trigger (strict near-miss), read from the typed refusal of the tier-1 flow (TraceMotion.why):
  - arm_clearance, where the clearance at the failing sample is at least the tier-2 arm margin (guard + tube(v_min)
    + perception against observed geometry, guard_plane + tube(v_min) against the table plane);
  - path_blocked by a harness safety term (clear_, plane_ or known_ of a hand or payload group) whose shortfall is at
    most that term's tier-1 -> tier-2 margin drop.
Nothing else retries: joint limits, unreachable or discontinuous postures, end tests (terminal), stage terms.
Calibration: analysis/reham_p1p2_20261211/t2_replay/RECOMMENDATION.md (offline replay of T1's 548 transit requests:
82 retries, 34 certified, 10 stable rescues, 0 lost).
"""
from __future__ import annotations

import copy

from . import config
from .body import BODY
from .levels import LADDER, LIMITS, SAFETY_SIGMA, tube

SAFETY_GROUPS = ("palm", "finger", "link", "payload")   # the body groups levels.safety_terms writes terms for
TOL_MM = 1e-6                                          # shortfalls are reported in 0.1 mm


def ladder():
    """The tier-2 margin ladder."""
    P = config.P_TRACE_MARGINS
    out = copy.deepcopy(LADDER)
    out["guard"].update(arm=P.guard_arm_m, palm=P.guard_palm_m, finger=P.guard_finger_m, link=P.guard_link_m,
                        payload=P.guard_payload_m)
    out["guard_plane"].update(arm=P.plane_arm_m, link=P.plane_link_m)
    out.update(perception=P.perception_m, tube0=P.tube0_m)
    return out


def body():
    """The tier-2 body configuration (payload cover)."""
    P = config.P_TRACE_MARGINS
    return {**BODY, "payload": P.payload_voxel_m, "payload_r": P.payload_min_radius_m}


def limits():
    """The tier-2 limits, for holding and empty paths alike."""
    P = config.P_TRACE_MARGINS
    return {**LIMITS, "v_max": P.v_max, "a_max": P.a_max}


def safety_margin(term, margins):
    """levels.safety_terms' margin of the harness safety term `term` (clear_<group>, plane_<group>, known_<group>)
    under `margins`, or None for any other term."""
    kind, _, group = str(term).partition("_")
    if group not in SAFETY_GROUPS:
        return None
    tv = tube(margins, margins["v_min"])
    if kind == "clear":
        return margins["guard"][group] + tv + margins["perception"] + SAFETY_SIGMA
    if kind == "plane":
        return margins["guard_plane"][group] + tv + SAFETY_SIGMA
    if kind == "known":
        return margins["guard"][group] + SAFETY_SIGMA
    return None


def arm_margins(margins):
    """body.make_arm_check's whole-arm margins under `margins`: (observed geometry, table plane)."""
    tv = tube(margins, margins["v_min"])
    return margins["guard"]["arm"] + tv + margins["perception"], margins["guard_plane"]["arm"] + tv


def drop_mm(term):
    """How much tier 2 lowers the margin of `term` (mm), or None for a term tier 2 does not touch."""
    m1, m2 = safety_margin(term, LADDER), safety_margin(term, ladder())
    return None if m1 is None else 1e3 * (m1 - m2)


def near_miss(why):
    """True when the tier-1 refusal `why` (TraceMotion.why) binds by less than tier 2 relaxes."""
    why = why or {}
    kind = why.get("kind")
    if kind == "arm":
        detail = why.get("detail") or {}
        c = detail.get("clearance")
        if why.get("reason") != "arm_clearance" or c is None:
            return False
        m_arm, m_plane = arm_margins(ladder())
        return float(c) >= (m_plane if detail.get("plane") else m_arm) - 1e-9
    if kind == "path_blocked":
        short, drop = why.get("short_mm"), drop_mm(why.get("term"))
        return short is not None and drop is not None and float(short) <= drop + TOL_MM
    return False
