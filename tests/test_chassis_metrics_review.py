"""Step-4 review additions to the chassis metrics (scripts/reham_metrics.py, live check of F7/F8/F9): the conservative
G5a zone count (review R4/R8) and the G4b wrist-stop supplement (review R8). The PLAN 4.2 keys stay as they were; the
new keys sit beside them. Synthetic events only; no GPU, no Isaac."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/reham_metrics.py"
spec = importlib.util.spec_from_file_location("v9_metrics_review", SCRIPT)
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)

LIM = np.array([[-1.0, 1.0]] * 7)   # synthetic joint limits: margin = 1 - |q|


def site(q7):
    return np.asarray(q7[:3], float)   # stand-in FK: the grip site is the first three joint values


def exec_timed(rid, first, last, status, **info):
    return {"event": "exec_timed", "step": last, "request_id": rid, "status": status, "steps": last - first + 1,
            "first_step": first, "last_step": last, "info": {"first_step": first, "last_step": last, **info}}


def q7_at(j=None, value=0.0):
    q = np.zeros(7)
    if j is not None:
        q[j - 1] = value
    return q


def seg_end(step, actions, reason, joint=None):
    cand = {"skill": "move_relative", "gripper": None, "profile": "contact", "xyz_m": None, "quaternion_wxyz": None}
    return {"event": "v3_segment_end", "step": step, "gap_mm": None, "gripper_command": "open",
            "segment": {"object": None, "candidates": [cand]},
            "result": {"ok": False, "reason": reason, "actions": actions, "joint": joint}}


def f7seg(first, last, actions, reason="joint_limit", skill="move_relative"):
    return {"event": "v9_f7_segment", "step": last, "decision": "info", "skill": skill, "seg_first_step": first,
            "seg_last_step": last, "actions": actions, "ok": reason == "arrived", "reason": reason}


# ============================================================================== G5a conservative zone count (R4, R8)
def zone_events():
    def stop(rid, first, last, q, group="payload"):
        return exec_timed(rid, first, last, "guard_stop", group=group, stop_q=list(q) + [0.0] * 6, step=2)

    def defect(rid, step, explanation):
        return {"event": "guard_defect", "step": step, "request_id": rid, "kind": "guard_stop",
                "explanation": explanation}
    near, far, end = (0.5, 0.0, 0.2), (0.9, 0.0, 0.2), (0.1, 0.0, 0.2)
    return [stop("a", 10, 20, near), defect("a", 20, "geometry_disagreement"),     # strict zone stop (start zone)
            stop("b", 30, 40, end), defect("b", 40, "scene_changed"),             # end zone, scene changed
            stop("c", 50, 60, near),                                              # start zone, no guard_defect
            stop("d", 70, 80, far), defect("d", 80, "geometry_disagreement"),     # no archived plan: zone unknown
            stop("e", 90, 100, far), defect("e", 100, "geometry_disagreement"),   # outside, but F8 stopped it
            {"event": "v9_f8_zone_stop", "step": 97, "decision": "stopped", "request_id": "e"},
            stop("f", 110, 120, far), defect("f", 120, "tracking_left_tube"),     # outside, no F8 stop: not counted
            {"event": "v9_f9_start_relief", "step": 130, "request_id": "g", "decision": "allowed"},
            stop("g", 130, 136, near), defect("g", 136, "scene_changed"),         # in zone, PE-12 grace: left out
            stop("h", 140, 150, near, group="joint_limit"),                       # joint limit: never a zone stop
            exec_timed("i", 160, 170, "done")]


def zone_plans():
    start, end = np.array([0.5, 0.0, 0.23]), np.array([0.1, 0.0, 0.23])
    return {rid: {"p0": start, "p1": end} for rid in ("a", "b", "c", "e", "f", "g", "h")}


def test_zone_conservative_count_reads_every_in_zone_stop():
    out = vm.zone_stop_metrics(zone_events(), zone_plans(), site_fn=site)
    # the PLAN 4.2 keys as before: only 'a' is a strict zone stop
    assert (out["exec_timed"], out["guard_stops"], out["geometry_disagreement"], out["unclassified"]) == (9, 7, 3, 1)
    assert (out["zone_stops"], out["zone_stops_with_grace"], out["grace_rows"]) == (1, 1, 0)
    assert out["rate"] == pytest.approx(1 / 9) and [r["request_id"] for r in out["rows"]] == ["a"]
    # the conservative count adds b (in zone, scene_changed), c (in zone, no guard_defect), d (zone unknown) and
    # e (F8 zone stop); g sits in the zone but is a PE-12 grace row; f is outside with no F8 stop
    extra = [(r["request_id"], r["why"], r["pe12_grace"]) for r in out["conservative_extra_rows"]]
    assert extra == [("b", "in_zone:scene_changed", False), ("c", "in_zone:None", False), ("d", "zone_unknown", False),
                     ("e", "v9_f8_zone_stop", False), ("g", "in_zone:scene_changed", True)]
    assert out["zone_stops_conservative"] == 5 and out["rate_conservative"] == pytest.approx(5 / 9)
    assert out["no_guard_defect"] == 1
    assert out["explanations"] == {"None": 1, "geometry_disagreement": 3, "scene_changed": 2,
                                   "tracking_left_tube": 1}
    row = out["conservative_extra_rows"][3]
    assert row["f8_zone_stop"] is True and row["explanation"] == "geometry_disagreement"
    assert row["near_start"] is False and row["near_end"] is False
    unknown = out["conservative_extra_rows"][2]
    assert unknown["d_start_m"] is None and unknown["near_start"] is None and unknown["near_end"] is None


def test_zone_conservative_equals_strict_when_every_stop_is_classified_geometry():
    """The controls: every non-joint-limit guard stop has a geometry_disagreement guard_defect and an archived plan,
    so the conservative count equals the strict one and no extra row is listed."""
    ev = [e for e in zone_events() if e.get("request_id") in ("a", "f", "h", "i")]
    for e in ev:
        if e["event"] == "guard_defect":
            e["explanation"] = "geometry_disagreement"
    out = vm.zone_stop_metrics(ev, zone_plans(), site_fn=site)
    assert (out["zone_stops"], out["zone_stops_conservative"], out["conservative_extra_rows"]) == (1, 1, [])
    assert out["rate_conservative"] == out["rate"] and out["no_guard_defect"] == 0


def test_zone_conservative_with_no_executions():
    out = vm.zone_stop_metrics([], {}, site_fn=site)
    assert (out["zone_stops_conservative"], out["rate_conservative"], out["explanations"]) == (0, None, {})


# ============================================================================== G4b wrist supplement (R8)
def wrist_events():
    transit = exec_timed("t2", 299, 303, "guard_stop", group="joint_limit", step=2,
                         stop_q=list(q7_at(6, 0.999)) + [0, 0])
    return [seg_end(100, 4, "joint_limit", joint=5),                                  # contact J5 (PLAN source)
            {"event": "v9_f9_stop", "step": 100, "decision": "stopped", "joint": 5, "reason": "declined"},  # same stop
            {"event": "v9_f9_stop", "step": 110, "decision": "stopped", "joint": 5, "reason": "exhausted"},
            {"event": "v9_f9_stop", "step": 120, "decision": "stopped", "joint": 5, "reason": "worsened"},
            {"event": "v9_f9_stop", "step": 125, "decision": "stopped", "joint": 3, "reason": "declined"},  # no wrist
            transit,                                                                    # transit J6 (PLAN source)
            {"event": "v9_f9_start_stop", "step": 301, "decision": "stopped", "request_id": "t2", "joint": 6,
             "reason": "grace_expired"},                                                # already counted by t2
            exec_timed("t9", 400, 410, "guard_stop", group="self", step=3, stop_q=[0.0] * 9),
            {"event": "v9_f9_start_stop", "step": 404, "decision": "stopped", "request_id": "t9", "joint": 6,
             "reason": "self_clearance"},                                               # counted at t9's stop 407
            {"event": "v9_f9_start_stop", "step": 420, "decision": "stopped", "request_id": "t8", "joint": 2,
             "reason": "grace_expired"},                                                # no wrist
            f7seg(96, 100, 4),                                                          # matches the v3 end at 100
            f7seg(495, 500, 6),                                                         # internal end, moved
            f7seg(600, 599, 0),                                                         # failed in place: listed
            f7seg(700, 710, 11, reason="arrived")]


def wrist_q9():
    q9 = np.zeros((800, 9))
    q9[500, 5] = 0.98          # J6 at 20 mrad (< 30): counted at the internal end
    q9[500, 6] = -0.95         # J7 at 50 mrad: not counted
    return q9


def test_wrist_supplement_sources_and_plan_literal_count():
    out = vm.wrist_pin_metrics(wrist_events(), wrist_q9(), np.zeros((800, 8)), LIM, f9_on=False)
    assert out["stops_by_source"] == {"contact": 1, "transit": 1, "f9_stop": 2, "f9_start_stop": 1, "internal": 1}
    assert (out["stops"], out["supplement_stops"]) == (6, 4)
    sup = [(s["source"], s["step"], s["joint"]) for s in out["stop_rows"][2:]]
    assert sup == [("f9_stop", 110, 5), ("f9_stop", 120, 5), ("f9_start_stop", 407, 6), ("internal", 500, 6)]
    assert out["stop_rows"][-1]["margin_mrad"] == pytest.approx(20.0)
    # J5 100 / 110 / 120 is a deadlock only with the F9 stops; the PLAN-literal count sees one contact stop
    assert (out["j5_j6_deadlocks"], out["j5_j6_deadlocks_plan_literal"]) == (1, 0)
    assert out["deadlocks_by_joint"] == {"5": 1, "6": 0, "7": 0}
    j5 = out["incidents"][0]
    assert (j5["joint"], j5["first"], j5["last"], j5["stops"]) == (5, 100, 120, 3)
    assert j5["sources"] == {"contact": 1, "f9_stop": 2} and not j5["transit_only"]
    assert [(r["step"], r["actions"]) for r in out["joint_limit_ends_0_action"]] == [(599, 0)]
    assert out["joint_limit_ends_unresolved"] == []


def test_wrist_supplement_internal_end_without_rows_is_unresolved():
    out = vm.wrist_pin_metrics(wrist_events(), None, None, LIM, f9_on=False)
    assert [(r["step"], r["first"]) for r in out["joint_limit_ends_unresolved"]] == [(500, 495)]
    assert out["stops_by_source"] == {"contact": 1, "transit": 1, "f9_stop": 2, "f9_start_stop": 1}
    assert all(s["evidence"] is None for s in out["stop_rows"])


def test_wrist_supplement_is_empty_for_v8_logs():
    """The controls log no v9 events: the conservative and PLAN-literal counts agree and nothing is listed."""
    ev = [e for e in wrist_events() if not e["event"].startswith("v9_")]
    out = vm.wrist_pin_metrics(ev, wrist_q9(), np.zeros((800, 8)), LIM, f9_on=False)
    assert (out["supplement_stops"], out["j5_j6_deadlocks"], out["j5_j6_deadlocks_plan_literal"]) == (0, 0, 0)
    assert (out["joint_limit_ends_0_action"], out["joint_limit_ends_unresolved"]) == ([], [])
    assert out["stops_by_source"] == {"contact": 1, "transit": 1}
