"""Frozen v9 evaluation metrics (scripts/reham_metrics.py): statistics on known examples, metric definitions on
synthetic logs, pairing and gates, and the run/compare wiring on a tiny synthetic run directory. No GPU, no Isaac."""
from fractions import Fraction
import importlib.util
from itertools import product
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/reham_metrics.py"
spec = importlib.util.spec_from_file_location("v9_metrics", SCRIPT)
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)


# ============================================================================== statistics
@pytest.mark.parametrize("b, c, expected", [
    # gate_stats.out / v_stats.py (rev4 evidence)
    (16, 2, 0.0007), (27, 13, 0.0192), (14, 4, 0.0154), (15, 5, 0.0207), (20, 10, 0.0494), (12, 4, 0.0384),
])
def test_mcnemar_matches_review_values(b, c, expected):
    assert round(vm.mcnemar_one_sided(b, c), 4) == expected


def test_mcnemar_exact_small_cases():
    assert vm.mcnemar_one_sided(0, 0) == 1.0
    assert vm.mcnemar_one_sided(5, 0) == 1 / 32
    assert vm.mcnemar_one_sided(0, 5) == 1.0
    assert vm.mcnemar_one_sided(2, 1) == 4 / 8  # P(Bin(3, .5) >= 2)


@pytest.mark.parametrize("k, expected", [(68, 0.1223), (70, 0.0773), (71, 0.0601), (72, 0.0460), (74, 0.0257)])
def test_fisher_matches_review_values(k, expected):
    assert round(vm.fisher_one_sided(k, 120, 58, 120), 4) == expected


def test_fisher_hand_example_and_scipy():
    assert vm.fisher_one_sided(3, 3, 0, 3) == pytest.approx(1 / 20)  # all 3 successes in the treatment row
    assert vm.fisher_one_sided(0, 3, 3, 3) == 1.0
    stats = pytest.importorskip("scipy.stats")
    for kt, nt, kc, nc in [(7, 10, 3, 10), (2, 9, 5, 7), (40, 60, 31, 60), (0, 4, 0, 4)]:
        ref = stats.fisher_exact([[kt, nt - kt], [kc, nc - kc]], alternative="greater")[1]
        assert vm.fisher_one_sided(kt, nt, kc, nc) == pytest.approx(ref, rel=1e-9)


def test_permutation_review_clustering_example():
    # gate_stats.py: 4 tasks +3, 4 tasks -1 (task nets over 3 replicates), 12 ties -> 36/256 = 0.1406
    nets = [3] * 4 + [-1] * 4 + [0] * 12
    assert vm.paired_permutation_one_sided(nets) == 36 / 256
    assert vm.paired_permutation_one_sided([Fraction(d, 3) for d in nets]) == 36 / 256  # rates, same p


def test_permutation_small_cases():
    assert vm.paired_permutation_one_sided([]) == 1.0
    assert vm.paired_permutation_one_sided([0, 0]) == 1.0
    assert vm.paired_permutation_one_sided([1]) == 0.5
    assert vm.paired_permutation_one_sided([1, 1]) == 0.25
    assert vm.paired_permutation_one_sided([-1]) == 1.0
    assert vm.paired_permutation_one_sided([Fraction(1, 3), Fraction(-1, 3)]) == 0.75  # sums 2/3, 0, 0, -2/3


def test_permutation_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(25):
        n = int(rng.integers(1, 9))
        d = [Fraction(int(rng.integers(-3, 4)), 3) - Fraction(int(rng.integers(0, 2)), 2) for _ in range(n)]
        obs = sum(d)
        hits = sum(sum(s * abs(x) for s, x in zip(signs, d)) >= obs for signs in product((1, -1), repeat=n))
        assert vm.paired_permutation_one_sided(d) == pytest.approx(hits / 2 ** n, abs=0)


def test_mean_sd_population_and_sample():
    mean, pop, sample = vm.mean_sd([0, 0, 2, 2])
    assert (mean, pop, sample) == (1.0, 1.0, pytest.approx((4 / 3) ** 0.5))
    assert vm.mean_sd([]) == (None, None, None)


# ============================================================================== metric definitions
def log_event(step, name, info):
    return {"step": step, "code": 0, "name": name, "info": info, "score": 0.0}


def test_collisions_grasp_filter_and_dedup():
    events = [
        log_event(100, "OBJECT_GRABBED_SUCCESS", "success: object_grabbed(object=mug_01). advanced 1 step(s)"),
        log_event(102, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'mug_01'"),  # 2 steps after its grab: grasp
        log_event(104, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'bowl'"),  # other object: collision
        log_event(200, "WRONG_OBJECT_GRABBED_FAILURE", "Wrong object grabbed: 'plate' (target objects: ['mug_01'])"),
        log_event(197, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'plate'"),  # 3 before a wrong grab: grasp
        log_event(300, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'mug_01'"),  # 200 steps after: collision
        log_event(96, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'spoon'"),
        log_event(120, "OBJECT_BUMPED", "Object bumped: 'banana' nudged 0.080m"),
        log_event(120, "OBJECT_BUMPED", "Object bumped: 'banana' nudged 0.080m"),  # exact duplicate
        log_event(130, "OBJECT_MOVED", "Object moved: 'banana' displaced 0.5m"),  # not a collision event
    ]
    c = vm.collision_metrics(events)
    assert (c["gho"], c["gho_grasp"], c["bumped"], c["raw"], c["filtered"]) == (5, 2, 1, 6, 4)
    assert c["duplicates_dropped"] == 1
    assert [h["grasp"] for h in c["hits"]] == [True, False, True, False, False]


def test_collisions_window_edge():
    grab = log_event(50, "OBJECT_GRABBED_SUCCESS", "success: object_grabbed(object=cube). advanced")
    at3 = vm.collision_metrics([grab, log_event(53, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'cube'")])
    at4 = vm.collision_metrics([grab, log_event(54, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'cube'")])
    assert (at3["filtered"], at4["filtered"]) == (0, 1)


def seg_start(step, skill="set_gripper", gripper="close", profile="contact"):
    return {"event": "v3_segment_start", "step": step,
            "segment": {"object": None, "candidates": [{"skill": skill, "gripper": gripper, "profile": profile}]}}


def seg_end(step, actions, reason, skill="set_gripper", gripper="close", profile="contact", command=None,
            cands=None, gap_mm=None, **result):
    cands = cands or [{"skill": skill, "gripper": gripper, "profile": profile, "xyz_m": None,
                       "quaternion_wxyz": None}]
    return {"event": "v3_segment_end", "step": step, "gap_mm": gap_mm,
            "gripper_command": command or (gripper if skill == "set_gripper" else "open"),
            "segment": {"object": None, "candidates": cands},
            "result": {"ok": reason in ("arrived", "stable_gap"), "reason": reason, "actions": actions, **result}}


def test_unmoved_close_criterion():
    q = np.zeros(300)
    # close A: steps 10 -> 22, fingers stay at 0 through the return, then close 0.3 rad later -> unmoved
    q[30:] = 0.3
    # close B: steps 100 -> 112, fingers closed during the segment (q_ret 0.4) -> moved
    q[100:] = 0.4
    # close C: steps 200 -> 212 from an open hand that never moves again (empty close) -> not unmoved
    q[199:] = 0.0
    events = [seg_start(10), {"event": "v9_f0_backoff", "step": 16}, seg_end(22, 12, "stable_gap"),
              seg_start(22, "move_relative", None), seg_end(60, 38, "arrived", "move_relative", None),
              seg_start(100), seg_end(112, 12, "stable_gap"),
              seg_start(150, gripper="open"), seg_end(160, 10, "stable_gap", gripper="open"),
              seg_start(200), {"event": "v9_f0_fail", "step": 216}, seg_end(216, 16, "segment_stall",
                                                                       position_error_m=0.0)]
    out = vm.close_metrics(events, q, opening_mm=lambda th: 84.69 - 100.0 * np.asarray(th, float))
    a, b, c = out["rows"]
    assert (a["unmoved"], b["unmoved"], c["unmoved"]) == (True, False, False)
    assert (a["q0"], a["q_ret"], a["q_later"]) == (0.0, 0.0, 0.3)
    assert (out["closes"], out["unmoved"], out["unmoved_stable_gap"], out["segment_stall"]) == (3, 1, 1, 1)
    assert (out["f0_backoff"], out["f0_fail"], out["f0_fail_segment_stall"]) == (1, 1, 1)
    assert [r["previous_command"] for r in out["rows"]] == ["open", "open", "open"]
    assert a["unmoved_f0_threshold"] and not b["unmoved_f0_threshold"]


def test_unmoved_close_thresholds_are_strict_and_windowed():
    def one(q_ret, later, at_row):
        q = np.full(200, q_ret)
        q[at_row:] = q_ret + later
        return vm.close_metrics([seg_start(10), seg_end(22, 12, "stable_gap")], q)["unmoved"]
    assert one(0.019, 0.051, 30) == 1
    assert one(0.02, 0.051, 30) == 0  # q_ret must be < 0.02
    assert one(0.0, 0.05, 30) == 0  # later motion must be > 0.05
    assert one(0.0, 0.2, 21 + 40) == 1  # last row of the window [s1-1, s1+40) is row 60
    assert one(0.0, 0.2, 22 + 40) == 0  # row 62 is outside


def test_premature_close_criterion_round2():
    """M1 (round 2): stable_gap, then > 0.05 rad more closing within rows [s1-1, max(s1+5, next move start)), capped at
    s1+40; an unmoved stable_gap return always counts; other reasons never count."""
    lift = lambda start, n: [seg_start(start, "move_relative", None), seg_end(start + n, n, "arrived", "move_relative",
                                                                              None)]

    def one(q_ret, later, at_row, events_after=(), reason="stable_gap"):
        q = np.full(200, q_ret)
        q[at_row:] = q_ret + later
        out = vm.close_metrics([seg_start(10), seg_end(22, 12, reason), *events_after], q)
        return out["premature"], out["rows"][0]
    # re-pinned: returned at 0.10 rad, the lift starts at once and frees the fingers on its 3rd step (row 24)
    assert one(0.10, 0.2, 24, lift(22, 20))[0] == 1
    assert one(0.10, 0.049, 24, lift(22, 20))[0] == 0  # must exceed 0.05 rad
    assert one(0.10, 0.2, 26, lift(22, 20))[0] == 1  # row 26 is the last of [21, 27)
    assert one(0.10, 0.2, 27, lift(22, 20))[0] == 0  # row 27 is outside: closing after 5 steps of motion
    # the next segment moves only from step 60 (a wait in between): closing while the hand is still counts
    prem, row = one(0.10, 0.2, 50, [seg_start(22, "wait", None), seg_end(60, 38, "wait_elapsed", "wait", None),
                                    *lift(60, 20)])
    assert prem == 1 and row["next_move_step"] == 60 and row["premature_window_end"] == 60
    move_at_60 = [seg_end(80, 20, "arrived", "move_relative", None)]  # starts at step 60: its first step is row 60
    assert one(0.10, 0.2, 59, move_at_60)[0] == 1 and one(0.10, 0.2, 60, move_at_60)[0] == 0
    # no later moving segment: up to the old 40-row horizon
    assert one(0.10, 0.2, 61)[0] == 1 and one(0.10, 0.2, 62)[0] == 0
    # unmoved (old view) always counts, even when the fingers close late in the lift
    prem, row = one(0.0, 0.3, 50, lift(22, 40))
    assert prem == 1 and row["unmoved"] and row["q_window"] == 0.0
    # only stable_gap returns
    assert one(0.10, 0.2, 24, lift(22, 20), reason="segment_stall")[0] == 0


def test_previous_command_and_f0_view_scope():
    q = np.zeros(120)
    q[5:] = 0.6  # first close grips at 0.6 rad
    q[80:] = 0.65  # the re-close does not move the fingers until later
    events = [seg_start(1), seg_end(13, 12, "stable_gap"),
              seg_start(60), seg_end(72, 12, "stable_gap", command="close")]
    out = vm.close_metrics(events, q, opening_mm=lambda th: 84.69 - 100.0 * np.asarray(th, float))
    second = out["rows"][1]
    assert second["previous_command"] == "close"
    assert not second["unmoved"] and not second["unmoved_f0_threshold"]  # started closed: outside both


def test_j5_incidents():
    events = [seg_end(s, 1, "joint_limit", "move_relative", None, joint=5) for s in (100, 101, 131, 200, 400, 401)]
    events += [seg_end(150, 1, "joint_limit", "move_relative", None, joint=4)]
    j = vm.j5_metrics(events)
    # 100, 101, 131 (gap 30 joins) | 200 | 400, 401
    assert (j["j5_stops"], j["incidents"], j["multi_stop_incidents"]) == (6, 3, 2)
    assert j["incident_sizes"] == [3, 1, 2] and j["by_joint"] == {"5": 6, "4": 1}
    assert j["deadlock_incidents"] == 1  # Rev 6.4: only the 3-stop cluster is a deadlock


def trace_cert(step, standoff):
    return {"event": "trace_result", "step": step, "result": "certified", "standoff": standoff}


def test_standoff_handover_definition():
    mtp = [{"skill": "move_to_pose", "profile": "contact", "gripper": None}]
    rel = [{"skill": "move_relative", "profile": "contact", "gripper": None}]
    transit = dict(skill="move_to_pose", gripper=None, profile="transit")
    events = [
        # 1: arrived with standoff -> contact move_to_pose rejected
        seg_start(0, **transit), trace_cert(1, 0.03), seg_end(50, 50, "arrived", **transit),
        seg_end(50, 0, vm.ENVELOPE_REJECT, cands=mtp),
        # 2: arrived with standoff -> contact move_to_pose that runs
        seg_start(60, **transit), trace_cert(61, 0.02), seg_end(90, 30, "arrived", **transit),
        seg_end(120, 30, "arrived", cands=mtp),
        # 3: arrived with standoff -> contact move_relative (other contact)
        seg_start(130, **transit), trace_cert(131, 0.02), seg_end(150, 20, "arrived", **transit),
        seg_end(160, 10, "arrived", cands=rel),
        # 4: no standoff; 5: standoff certified in an earlier segment does not carry over
        seg_start(170, **transit), trace_cert(171, 0.0), seg_end(190, 20, "arrived", **transit),
        seg_end(190, 0, vm.ENVELOPE_REJECT, cands=mtp),
        trace_cert(195, 0.03), seg_start(200, **transit), seg_end(220, 20, "arrived", **transit),
        seg_end(220, 0, vm.ENVELOPE_REJECT, cands=mtp),
        # 6: standoff transit that did not arrive
        seg_start(230, **transit), trace_cert(231, 0.03), seg_end(240, 10, "guard_stop", **transit),
        seg_end(240, 0, vm.ENVELOPE_REJECT, cands=mtp),
        # 7: last segment of the episode
        seg_start(250, **transit), trace_cert(251, 0.03), seg_end(280, 30, "arrived", **transit),
    ]
    s = vm.standoff_metrics(events)
    assert (s["certified"], s["certified_standoff"]) == (7, 6)
    assert (s["arrivals"], s["arrivals_followed"], s["contact_move_to_pose"], s["rejected"]) == (4, 3, 2, 1)
    assert [r["next"] for r in s["rows"]] == ["contact_move_to_pose", "contact_move_to_pose", "contact_other"]


def test_contact_and_trace_rows_use_event_step_to_row_mapping():
    step_len = np.zeros(100)
    step_len[10:20] = 0.001  # moves made by env steps 11..20
    events = [
        seg_end(20, 10, "arrived", "move_relative", None),  # rows 10..19: 10 mm in 10 steps
        seg_end(30, 10, "segment_stall", "move_relative", None),  # no motion
        seg_end(31, 1, "stable_gap"),  # set_gripper is not a moving contact segment
        seg_end(40, 5, "arrived", "move_to_pose", None, profile="transit"),
        {"event": "exec_timed", "step": 20, "first_step": 11, "last_step": 20, "steps": 10, "status": "done",
         "request_id": "0001_v3_transit", "info": {"duration": 0.6}},
        {"event": "trace_request", "step": 10}, trace_cert(10, 0.0),
    ]
    rows = vm.contact_metrics(events, step_len)["rows"]
    assert [(r["reason"], r["steps"], round(r["path_m"], 6)) for r in rows] == [("arrived", 10, 0.01),
                                                                                   ("segment_stall", 10, 0.0)]
    assert rows[0]["speed_cm_s"] == pytest.approx(1.5)  # 1 mm per step at 15 Hz
    tr = vm.trace_exec_metrics(events, step_len)
    assert (tr["executions"], tr["steps"], tr["requests"], tr["certified_events"]) == (1, 10, 1, 1)
    assert tr["path_m"] == pytest.approx(0.01)


def test_site_step_lengths_apply_the_site_offset():
    P = np.zeros((3, 3))
    identity = [1.0, 0.0, 0.0, 0.0]
    yaw90 = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
    L = vm.site_step_lengths(P, np.array([identity, identity, yaw90]))
    # the hand does not translate; a 90 degree yaw swings the site (0.1301 m along local x) by sqrt(2) * 0.1301
    assert L[:2] == pytest.approx([0.0, 0.0]) and L[2] == pytest.approx(np.sqrt(2) * 0.1301)


# ============================================================================== pairing, summaries, gates
def episode(task, seed=0, ep=0, success=False, collisions=0, grasp=0, unmoved=0, j5=(), standoff=None,
            trace=(0, 0.0), contact=(), tokens=(10, 1000), audit=(0, 0)):
    """A per-episode record built with the real metric helpers from synthetic events."""
    log = [log_event(500, "OBJECT_GRABBED_SUCCESS", "success: object_grabbed(object=thing).")] * bool(grasp)
    log += [log_event(500, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'thing'")] * grasp
    log += [log_event(10 * i, "OBJECT_BUMPED", f"Object bumped: 'o{i}' nudged 0.1m") for i in range(collisions)]
    q = np.zeros(4000)
    events = []
    for k in range(unmoved):
        s0 = 1000 + 100 * k
        q[s0 + 30:s0 + 60] = 0.3
        events += [seg_start(s0), seg_end(s0 + 12, 12, "stable_gap")]
    if unmoved:  # the agent opens again: the contact moves below start with an empty hand (round-3 hand state)
        events.append(seg_end(2990, 1, "stable_gap", gripper="open"))
    events += [seg_end(s, 1, "joint_limit", "move_relative", None, joint=5) for s in j5]
    step_len = np.full(4000, 0.001)
    steps, metres = trace
    if steps:
        step_len[2000:2000 + steps] = metres / steps
        events.append({"event": "exec_timed", "step": 2000 + steps, "first_step": 2001, "last_step": 2000 + steps,
                       "steps": steps, "status": "done", "request_id": "x", "info": {}})
    for k, (n, speed) in enumerate(contact):
        end = 3000 + 50 * k + n
        step_len[end - n:end] = speed / 100 / 15
        events.append(seg_end(end, n, "arrived", "move_relative", None))
    if standoff is not None:
        transit = dict(skill="move_to_pose", gripper=None, profile="transit")
        mtp = [{"skill": "move_to_pose", "profile": "contact", "gripper": None}]
        events += [seg_start(3500, **transit), trace_cert(3501, 0.03), seg_end(3550, 50, "arrived", **transit),
                   seg_end(3550, 0, vm.ENVELOPE_REJECT if standoff else "arrived", cands=mtp)]
    events.sort(key=lambda e: e["step"])
    calls, per = tokens
    return {"task": task, "seed": seed, "episode": ep, "success": success, "hdf5_alignment_mismatches": 0,
            "collisions": vm.collision_metrics(log), "closes": vm.close_metrics(events, q),
            "trace": vm.trace_exec_metrics(events, step_len), "contact": vm.contact_metrics(events, step_len),
            "standoff": vm.standoff_metrics(events), "j5": vm.j5_metrics(events),
            "model": {"calls": calls, "attempts": calls, "input_tokens": calls * per, "output_tokens": 0,
                      "reasoning_tokens": 0, "request_files": calls},
            "v9_events": {}, "trace_archive": None,
            "audit": {"requests": calls, "failures": ["x"] * audit[0], "private_key_matches": audit[1],
                      "private_key_paths": []}}


def test_summarize_pools_and_medians():
    eps = [episode("A", success=True, collisions=1, grasp=1, unmoved=1, j5=(10, 11, 300),
                   trace=(30, 0.10), contact=[(10, 2.0), (20, 3.0)], standoff=True),
           episode("B", collisions=2, trace=(60, 0.10), contact=[(10, 4.0)], standoff=False)]
    t = vm.summarize(eps)
    c = t["collisions"]
    assert (c["gho"], c["gho_grasp"], c["raw"], c["filtered"]) == (1, 1, 4, 3)
    assert (c["raw_mean"], c["filtered_mean"]) == (2.0, 1.5)
    assert (t["closes"]["closes"], t["closes"]["unmoved_stable_gap"]) == (1, 1)
    assert (t["j5"]["incidents"], t["j5"]["multi_stop_incidents"], t["j5"]["stops_by_task"]) == (2, 1, {"A": 3})
    assert (t["j5"]["deadlock_incidents"], t["j5"]["two_stop_incidents"]) == (0, 1)
    assert t["trace"]["s_per_m"] == pytest.approx((90 / 15) / 0.2)
    assert t["contact"]["arrived_median_cm_s"] == pytest.approx(3.0)
    assert t["contact"]["arrived_pooled_cm_s"] == pytest.approx((10 * 2 + 20 * 3 + 10 * 4) / 40)
    assert (t["standoff"]["contact_move_to_pose"], t["standoff"]["rejected"], t["standoff"]["rejection_rate"]) == (
        2, 1, 0.5)
    assert t["model"]["input_tokens_per_request"] == 1000


def test_pairing_by_key_and_replicate():
    control = [episode("A", 0, 0), episode("A", 1, 0), episode("B", 0, 0)]
    treatment = [episode("A", 0, 0), episode("A", 0, 1), episode("C", 0, 0)]
    pairs, uc, ut = vm.pair_episodes(control, treatment, "key")
    assert [(c["task"], c["seed"], t["episode"]) for c, t in pairs] == [("A", 0, 0)]
    assert uc == ["('A', 1, 0)", "('B', 0, 0)"] and ut == ["('A', 0, 1)", "('C', 0, 0)"]
    pairs, uc, ut = vm.pair_episodes(control, treatment, "replicate")
    assert [((c["seed"], c["episode"]), (t["seed"], t["episode"])) for c, t in pairs] == [((0, 0), (0, 0)),
                                                                                         ((1, 0), (0, 1))]


def arms(control_success, treatment_success):
    """Paired arms from per-task success lists (one list entry per replicate)."""
    control, treatment = [], []
    for task, (cs, ts) in enumerate(zip(control_success, treatment_success)):
        for rep, (c, t) in enumerate(zip(cs, ts)):
            control.append(episode(f"T{task:02d}", rep, 0, bool(c)))
            treatment.append(episode(f"T{task:02d}", rep, 0, bool(t)))
    return control, treatment


def test_success_and_task_statistics():
    # 4 tasks x 3 replicates: task nets +3, +1, -1, 0
    control, treatment = arms([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
                              [[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]])
    res = vm.compare_arms(control, treatment, [{}], [{}])
    s, tk = res["success"], res["tasks"]
    assert (s["pairs"], s["control"], s["treatment"], s["net"]) == (12, 6, 9, 3)
    assert (s["treatment_only"], s["control_only"]) == (4, 1)
    assert s["mcnemar_p_one_sided"] == vm.mcnemar_one_sided(4, 1) == 6 / 32
    assert s["fisher_p_one_sided"] == vm.fisher_one_sided(9, 12, 6, 12)
    assert [r["diff"] for r in tk["per_task"]] == pytest.approx([1.0, 1 / 3, -1 / 3, 0.0])
    # sign flips of (3, 1, 1)/3 with sum >= 1: (+,+,+), (+,+,-), (+,-,+) -> 3/8
    assert tk["permutation_p_one_sided"] == 3 / 8 and tk["mean_diff"] == pytest.approx(0.25)


def test_m1_gate_checks():
    control, treatment = arms([[0, 0, 0]] * 20, [[1, 1, 0]] + [[0, 0, 0]] * 19)
    for e in control:
        e.update(episode(e["task"], e["seed"], 0, e["success"], collisions=1, unmoved=1, j5=(5, 6),
                         trace=(60, 0.1), contact=[(10, 2.0)], standoff=True))
    for e in treatment:
        e.update(episode(e["task"], e["seed"], 0, e["success"], collisions=1, trace=(30, 0.1),
                         contact=[(10, 2.2)], standoff=False))
    res = vm.compare_arms(control, treatment, [{}], [{}])
    m1 = {c["id"]: c for c in res["gates"]["M1"]["checks"]}
    assert m1["M1.net"]["value"] == 2 and m1["M1.net"]["pass"] is False  # net +2 < +4
    assert m1["M1.premature_close"]["pass"] and m1["M1.j5"]["pass"] and m1["M1.standoff"]["pass"]
    assert res["gates"]["M1"]["reported"]["unmoved_stable_gap_hdf5_view"] == 0
    assert m1["M1.trace"]["value"] == pytest.approx(0.5) and m1["M1.trace"]["pass"]
    # Rev 6.4: the contact-speed gate is the F2 paired statistic (none given here); the frozen ratio is reported
    assert m1["M1.contact_speed"]["value"] is None and m1["M1.contact_speed"]["pass"] is None
    rep = res["gates"]["M1"]["reported"]
    assert rep["contact_speed_ratio_of_medians_frozen"][0] == pytest.approx(1.1)
    # the control's closes carry no probe fields (no HDF5 probe): the probe-criterion total is not evaluable
    assert m1["M1.premature_total"]["value"] == [None, 0.0] and m1["M1.premature_total"]["pass"] is None
    assert rep["premature_rate_frozen_m1"] == [None, 1.0] and rep["probe_missing"] == [0, 60]
    assert m1["M1.collisions"]["pass"] is True
    assert m1["M1.hold_drift"]["pass"] is None  # no episode_audit.json
    assert res["gates"]["M1"]["verdict"] == "fail"
    assert res["gates"]["M1"]["scope_ok"] is False  # synthetic task names, not the plan's 20
    res = vm.compare_arms(control, treatment, [{}], [{}], f2_paired={"gate_value": 0.99, "rows": {"treatment": []}})
    m1 = {c["id"]: c for c in res["gates"]["M1"]["checks"]}
    assert m1["M1.contact_speed"]["value"] == 0.99 and m1["M1.contact_speed"]["pass"] is False
    assert "rows" not in res["f2_paired"] and "rows" not in res["gates"]["M1"]["reported"]["f2_paired"]


def test_collision_noninferiority_boundary_and_m3_scope():
    control, treatment = arms([[0]] * 5, [[0]] * 5)
    for e in control:
        e.update(episode(e["task"], e["seed"], 0, False, collisions=0))
    for e, n in zip(treatment, (1, 0, 0, 0, 0)):  # mean 0.20 = control + 0.20 exactly -> passes
        e.update(episode(e["task"], e["seed"], 0, False, collisions=n))
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]
    m1 = {c["id"]: c for c in g["M1"]["checks"]}
    assert m1["M1.collisions"]["pass"] is True
    treatment[1].update(episode(treatment[1]["task"], 1, 0, False, collisions=1))
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]
    assert {c["id"]: c for c in g["M1"]["checks"]}["M1.collisions"]["pass"] is False
    m3 = {c["id"]: c for c in g["M3"]["checks"]}
    assert g["M3"]["scope_ok"] is False and m3["M3.success"]["pass"] is None


def test_m3_gate_full_scope():
    # 120 tasks: control 58 successes; treatment 72 with 16 wins / 2 losses -> McNemar 0.0007
    c = [1] * 58 + [0] * 62
    t = [1] * 56 + [0] * 2 + [1] * 16 + [0] * 46
    control, treatment = arms([[x] for x in c], [[x] for x in t])
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M3"]
    checks = {x["id"]: x for x in g["checks"]}
    assert g["scope_ok"] is True
    assert checks["M3.success"]["value"] == 72 and checks["M3.success"]["pass"] is True
    assert checks["M3.mcnemar"]["value"] == pytest.approx(vm.mcnemar_one_sided(16, 2))
    assert checks["M3.fisher"]["value"] == pytest.approx(0.0460, abs=5e-5) and checks["M3.fisher"]["pass"]
    assert checks["M3.private_keys"]["pass"] is True and checks["M3.videos"]["pass"] is None
    assert g["verdict"] == "incomplete"  # videos need episode_audit.json


def test_m2_gate_tokens_and_audit():
    control, treatment = arms([[0, 0, 0]] * 20, [[1, 1, 1]] * 3 + [[0, 0, 0]] * 17)
    for e in treatment:
        e.update(episode(e["task"], e["seed"], 0, e["success"], tokens=(10, 1079)))
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M2"]
    checks = {x["id"]: x for x in g["checks"]}
    assert checks["M2.net"]["value"] == 9 and checks["M2.net"]["pass"]
    assert checks["M2.permutation"]["value"] == 1 / 8 and checks["M2.permutation"]["pass"] is False
    assert checks["M2.tokens"]["value"] == pytest.approx(1.079) and checks["M2.tokens"]["pass"]
    assert checks["M2.audit"]["pass"] is True
    treatment[0].update(episode(treatment[0]["task"], 0, 0, True, audit=(0, 1)))
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M2"]
    assert {x["id"]: x for x in g["checks"]}["M2.audit"]["pass"] is False


# ============================================================================== request audit reuse
def test_audit_requests_scans_private_keys_even_when_the_structure_check_fails(tmp_path):
    folder = tmp_path / "slots/T/T/v3_trace_ep0/model"
    folder.mkdir(parents=True)
    packet = {"input": [{"content": [{"type": "input_text",
                                      "text": json.dumps({"step": 0, "context": {"success": True}})}]}]}
    (folder / "01_x.request.json").write_text(json.dumps(packet))
    out = vm.audit_requests(tmp_path, vm.request_paths(folder.parent), 450)
    assert out["requests"] == 1 and len(out["failures"]) == 1
    assert out["private_key_matches"] == 1 and out["private_key_paths"] == ["01_x.request.json:input.content.text.context.success"]


# ============================================================================== run / compare wiring
def make_run(root, task_success, seed=0, gap_error_mm=0.0):
    """A minimal sealed run: launch.json, merged results, official logs, HDF5 and events (no receipts/archive)."""
    model = vm.robot_model()
    root.mkdir(parents=True)
    tasks = sorted(task_success)
    (root / "launch.json").write_text(json.dumps({"num_runs": 1, "seed": seed, "tasks": tasks}))
    rows = []
    for task in tasks:
        n = 60
        q = np.zeros((n, 9))
        q[30:, 7] = 0.3  # fingers start closing only after the close returned at step 22
        pos = np.c_[np.linspace(0.4, 0.46, n), np.zeros(n), np.full(n, 0.3)]
        scene = root / "merged" / task
        scene.mkdir(parents=True)
        with h5py.File(scene / "run_0.hdf5", "w") as fh:
            demo = fh.create_group("data/demo_0")
            demo["states/articulation/robot/joint_position"] = q
            demo["ee_pose/position"] = pos
            demo["ee_pose/orientation"] = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        (scene / "log_0_env0.json").write_text(json.dumps({"success": task_success[task], "events": [
            log_event(5, "OBJECT_BUMPED", "Object bumped: 'cup' nudged 0.05m")]}))
        gap = 1000 * model.opening_from_theta(0.0) + gap_error_mm
        events = [seg_start(10), seg_end(22, 12, "stable_gap", gap_mm=gap),
                  seg_end(40, 18, "arrived", "move_relative", None, gap_mm=1000 * model.opening_from_theta(0.3))]
        ep_dir = root / "slots" / task / task / "v3_trace_ep0"
        ep_dir.mkdir(parents=True)
        (ep_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        rows.append({"env_name": task, "task_name": task, "episode": 0, "env_id": 0,
                     "success": task_success[task], "score": 1.0 if task_success[task] else 0.0,
                     "episode_step": n, "astra": {"calls": 2, "attempts": 2, "input_tokens": 200}})
    (root / "merged" / "episode_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def test_run_metrics_on_a_synthetic_run(tmp_path):
    run = make_run(tmp_path / "run", {"AlphaTask": True, "BetaTask": False})
    res = vm.run_metrics(run, workers=1, trace_archive=False, audit=False)
    t = res["totals"]
    assert res["complete"] and (t["episodes"], t["success"]) == (2, 1)
    assert t["hdf5_alignment_mismatches"] == 0
    assert (t["closes"]["closes"], t["closes"]["unmoved"], t["collisions"]["raw"]) == (2, 2, 2)
    assert t["contact"]["arrived_segments"] == 2
    # 0.06 m over 59 row-to-row moves; the arrived segment covers rows 22..39 (18 moves)
    assert t["contact"]["arrived_median_cm_s"] == pytest.approx(100 * 15 * 0.06 / 59)
    bad = vm.run_metrics(make_run(tmp_path / "bad", {"AlphaTask": True}, gap_error_mm=0.5), workers=1,
                         trace_archive=False, audit=False)
    assert bad["totals"]["hdf5_alignment_mismatches"] == 1
    only = vm.run_metrics(run, workers=1, trace_archive=False, audit=False, tasks={"BetaTask"})
    assert [e["task"] for e in only["episodes"]] == ["BetaTask"] and only["complete"]


def test_cli_run_then_compare_from_metrics_files(tmp_path):
    control = make_run(tmp_path / "control", {"AlphaTask": False, "BetaTask": False})
    treatment = make_run(tmp_path / "treatment", {"AlphaTask": True, "BetaTask": False})
    for name, run in (("c", control), ("t", treatment)):
        assert vm.main(["run", str(run), "--workers", "1", "--no-trace-archive", "--no-audit",
                        "--out", str(tmp_path / name)]) == 0
    assert vm.main(["compare", "--control", str(tmp_path / "c/metrics.json"), "--treatment",
                    str(tmp_path / "t/metrics.json"), "--out", str(tmp_path / "cmp"), "--workers", "1"]) == 0
    res = json.loads((tmp_path / "cmp/compare.json").read_text())
    assert (res["pairs"], res["success"]["net"], res["success"]["treatment_only"]) == (2, 1, 1)
    assert (tmp_path / "cmp/compare.md").read_text().startswith("# v9 gate statistics")


# ============================================================================== round 3 (notes2/fixes.md §2)
def test_segment_records_hand_state_and_cut_segments():
    """F2's holding rule at each segment start: attached object, or close command with the fingers above 2 mm; a
    final start without an end is the segment cut by the episode end (inferred); a logged episode_end end is not."""
    transit = dict(skill="move_to_pose", gripper=None, profile="transit")
    events = [
        seg_start(0, **transit), seg_end(10, 10, "arrived", **transit),                       # open: empty
        seg_start(10), seg_end(20, 10, "stable_gap", gap_mm=30.0),                             # close (empty at start)
        seg_start(20, "move_relative", None), seg_end(30, 10, "arrived", "move_relative", None, command="close"),
        {"event": "v3_attached", "step": 30}, seg_start(30, **transit),
        seg_end(40, 10, "grip_lost", **transit, command="close"), {"event": "v3_detached", "step": 40},
        seg_start(40, "move_relative", None), seg_end(50, 10, "arrived", "move_relative", None, command="close"),
        seg_start(50, "move_relative", None),
    ]
    gaps = {20: 30.0, 30: 30.0, 40: 1.5, 50: 1.5}
    segs = vm.segment_records(events, lambda step: gaps.get(step, 85.0), episode_step=57)
    assert [g["hand"] for g in segs] == ["empty", "empty", "holding", "holding", "empty", "empty"]
    assert [(g["cut"], g["inferred"]) for g in segs][-1] == (True, True) and segs[-1]["actions"] == 7
    assert vm.segment_records(events, None)[2]["hand"] == "unknown"      # close command, no finger reading
    logged = events[:-1] + [seg_start(50, "move_relative", None),
                            seg_end(57, 7, "episode_end", "move_relative", None, command="close")]
    last = vm.segment_records(logged, lambda step: 1.5, episode_step=57)[-1]
    assert (last["cut"], last["inferred"], last["actions"]) == (True, False, 7)


def _contact_episode(task, speeds, seed=0):
    """Episode whose arrived contact moves have the given (speed cm/s, hand) list: 'holding' ones follow a close at
    30 mm (the fingers stopped on something), 'empty' ones an open."""
    ep = episode(task, seed)
    events, step_len, step = [], np.zeros(4000), 100
    for speed, hand in speeds:
        events.append(seg_end(step, 1, "stable_gap", gripper="close" if hand == "holding" else "open"))
        step_len[step:step + 10] = speed / 100 / 15
        events.append(seg_end(step + 10, 10, "arrived", "move_relative", None, command="close"))
        step += 50
    ep["contact"] = vm.contact_metrics(events, step_len, open_mm=lambda s: 30.0)
    return ep


def test_contact_speed_gate_uses_arrived_moves_with_an_empty_hand():
    control = [_contact_episode("A", [(2.0, "empty"), (1.0, "holding")])]
    treatment = [_contact_episode("A", [(2.3, "empty"), (0.5, "holding")])]
    st = vm.summarize(treatment)["contact"]
    assert st["arrived_empty_median_cm_s"] == pytest.approx(2.3) and st["arrived_empty_segments"] == 1
    assert st["by_hand"]["holding"]["arrived_median_cm_s"] == pytest.approx(0.5)
    assert set(st["by_skill_hand"]) == {"move_relative|empty", "move_relative|holding"}
    res = vm.compare_arms(control, treatment, [{}], [{}])
    m1 = {c["id"]: c for c in res["gates"]["M1"]["checks"]}
    assert res["gates"]["M1"]["reported"]["contact_speed_ratio_of_medians_frozen"][0] == pytest.approx(1.15)
    assert m1["M1.contact_speed"]["pass"] is None  # Rev 6.4: gated by the F2 paired statistic, none given
    # all hands pooled would fail (2.8 / 3.0); it is reported, not gated
    assert res["gates"]["M1"]["reported"]["contact_speed_ratio_all_hands_pooled"] == pytest.approx(2.8 / 3.0)


def test_premature_gate_counts_closes_in_f0_scope_and_total_is_non_inferior():
    q = np.zeros(400)
    q[30:] = 0.3            # close A (steps 10 -> 22): unmoved, then the fingers close: premature
    q[130:] = 0.6           # close B (steps 110 -> 122): same
    events = [seg_start(10), seg_end(22, 12, "stable_gap"), seg_start(110), seg_end(122, 12, "stable_gap")]
    h = {21: -0.0005, 121: -0.0030}        # fingertips 0.5 mm / 3 mm below their entry height at the return
    out = vm.close_metrics(events, q, tip_height=lambda r0, k: h[k])
    assert [r["f0_scope"] for r in out["rows"]] == [True, False]
    assert (out["premature"], out["premature_f0_scope"], out["premature_below_entry"]) == (2, 1, 1)
    assert vm.close_metrics(events, q)["premature_scope_unknown"] == 2
    ep_t, ep_c = episode("A"), episode("A")
    ep_t["closes"] = vm.close_metrics(events[2:], q, tip_height=lambda r0, k: h[k])   # B only: below entry
    ep_c["closes"] = out
    res = vm.compare_arms([ep_c], [ep_t], [{}], [{}])
    rep = res["gates"]["M1"]["reported"]                  # Rev 6.4: the frozen definition is report-only
    assert rep["premature_close_frozen_m1_f0_scope"] == [0, 0] and rep["premature_rate_frozen_m1"] == [1.0, 1.0]
    m1 = {c["id"]: c for c in res["gates"]["M1"]["checks"]}
    assert m1["M1.premature_close"]["pass"] is None and m1["M1.premature_total"]["pass"] is None  # no probe rows
    ep_t["closes"] = vm.close_metrics(events, q)                                       # scope unknown
    rep = vm.compare_arms([ep_c], [ep_t], [{}], [{}])["gates"]["M1"]["reported"]
    assert rep["premature_close_frozen_m1_f0_scope"] == [0, 2]


def test_tip_height_is_rise_along_minus_approach_minus_finger_advance():
    model = vm.robot_model()
    n = 4
    pos = np.zeros((n, 3))
    pos[:, 0] = [0.0, -0.005, -0.005, -0.005]   # identity orientation: approach = +x; the hand backs off 5 mm
    fq = np.array([0.0, 0.0, 0.0, 0.4])
    h = vm.tip_height_fn(pos, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), fq, model)
    assert h(0, 1) == pytest.approx(0.005)
    adv = np.interp(0.4, model.pad_thetas, model.tip_max_x) - model.tip_max_x[0]
    assert h(0, 3) == pytest.approx(0.005 - adv)


def test_step_budget_accounts_every_env_step():
    transit = dict(skill="move_to_pose", gripper=None, profile="transit")
    events = [
        seg_start(0, **transit), {"event": "exec_timed", "step": 30, "first_step": 1, "last_step": 30, "steps": 30,
                                  "status": "done"}, seg_end(30, 30, "arrived", **transit),
        seg_start(30, **transit), {"event": "exec_timed", "step": 40, "first_step": 31, "last_step": 40, "steps": 10,
                                   "status": "tube_exit"}, seg_end(52, 22, "grip_lost", **transit),  # 12 unlogged
        seg_start(52, "move_relative", None), seg_end(70, 18, "arrived", "move_relative", None),
        seg_start(70), seg_end(80, 10, "stable_gap", gap_mm=1.5),
        seg_start(80, "wait", None), seg_end(83, 3, "done", "wait", None),
        seg_start(83, "move_relative", None),                                   # cut by the episode end at 90
    ]
    segs = vm.segment_records(events, lambda s: 85.0, episode_step=90)
    b = vm.step_budget(segs, events, 90, 90, horizon=90, success=False, exit_reason="environment_terminated")
    assert b["mechanism"] == {"trace": 40, "trace_unlogged": 12, "contact_move": 18 + 7, "set_gripper": 10,
                              "wait": 3, "between_segments": 0, "after_exit": 0}
    assert b["accounted"] and b["ran_out_of_steps"] and b["trace_status"] == {"done": 30, "tube_exit": 10}
    assert b["cut"] == {"steps": 7, "profile": "contact", "skill": "move_relative", "hand": "empty", "logged": False}
    assert b["by_skill_hand"]["transit:move_to_pose|empty"] == 52
    # the harness exited at 83 (no cut segment) and the hold ran to 100: 17 after_exit steps
    b = vm.step_budget(segs[:-1], events[:-1], 100, 83, horizon=100, success=False, exit_reason="blocked")
    assert b["mechanism"]["after_exit"] == 17 and b["mechanism"]["between_segments"] == 0
    assert b["accounted"] and not b["ran_out_of_steps"] and b["cut"] is None


def _box(center, half):
    c, h = np.asarray(center, float), np.asarray(half, float)
    return np.array([c + h * np.array(s) for s in product((-1, 1), repeat=3)])


def test_close_truth_labels():
    n = 40
    site = np.zeros((n, 3))
    site[11:, 2] = np.linspace(0.0, 0.05, n - 11)          # the hand lifts 5 cm after row 10
    cube = np.array([_box(site[k], [0.01, 0.01, 0.01]) for k in range(n)])          # rises with the hand
    bin_ = np.repeat(_box([0, 0, 0], [0.2, 0.2, 0.2])[None], n, axis=0)              # static, contains the site
    z = {"cube": site[:, 2].copy(), "bin": np.zeros(n)}
    assert vm.close_truth(site, {"cube": cube, "bin": bin_}, z, 10, n)["label"] == "held"
    assert vm.close_truth(site, {"cube": cube, "bin": bin_}, z, 10, n)["object"] == "cube"
    assert vm.close_truth(site, {"bin": bin_}, z, 10, n)["label"] == "slipped"
    assert vm.close_truth(site, {"bin": bin_}, z, 10, 15)["label"] == "no_lift"      # no 2 cm lift before row 15
    far = np.repeat(_box([1, 1, 1], [0.01, 0.01, 0.01])[None], n, axis=0)
    assert vm.close_truth(site, {"far": far}, {"far": np.zeros(n)}, 10, n)["label"] == "empty"


def test_thin_close_rows_pair_truth_with_f4():
    q = np.zeros(200)
    events = [seg_start(10), seg_end(22, 12, "stable_gap", gap_mm=1.6),
              {"event": "v9_f4_thin_check", "step": 30, "certified": False},
              seg_start(40), seg_end(52, 12, "stable_gap", gap_mm=31.0),
              seg_start(60), seg_end(72, 12, "stable_gap", gap_mm=3.9)]
    closes = vm.close_metrics(events, q)
    segs = vm.segment_records(events)
    rows = vm.thin_close_metrics(events, closes["rows"], segs, truth=lambda s1, nxt: {"label": "held", "object": "k"})
    assert [(r["s1"], r["truth"], r["f4_certified"]) for r in rows["rows"]] == [(22, "held", False), (72, "held", None)]
    assert vm.thin_close_metrics(events, closes["rows"], segs)["rows"][0]["truth"] is None


def test_joint_limit_incidents_cause_pins_and_end():
    lim = np.array([[-1.0, 1.0]] * 7)
    n = 120
    joints = np.zeros((n, 7))
    actions = np.zeros((n, 7))
    joints[:, 4] = 1.0003                        # J5 0.3 mrad past its upper limit ...
    actions[:, 4] = 0.98                         # ... commanded 20 mrad inside: held by an external load
    joints[60:, 4] = 0.99                        # freed (10 mrad) from row 60 on (env step 61)
    transit = dict(skill="move_to_pose", gripper=None, profile="transit")
    events = [seg_start(10, "move_relative", None), seg_end(20, 10, "joint_limit", "move_relative", None, joint=5),
              seg_start(20, "move_relative", None), seg_end(25, 5, "joint_limit", "move_relative", None, joint=5),
              seg_start(25, gripper="open"), seg_end(70, 45, "stable_gap", gripper="open"),
              seg_start(70, **transit), seg_end(80, 10, "arrived", **transit)]
    segs = vm.segment_records(events, lambda s: 85.0)
    out = vm.joint_limit_incidents(events, segs, joints, actions, lim)
    (row,) = out["rows"]
    assert (row["joint"], row["first_step"], row["last_step"], row["stops"]) == (5, 20, 25, 2)
    assert row["cause"] == "external_load" and row["end"] == "agent_open"
    assert row["pins"] == [{"first": 20, "last": 25, "end": "agent_open", "recovered_step": 61}]
    actions[:, 4] = 0.999                        # commanded only 1 mrad inside: a posture / dead-zone stop
    assert vm.joint_limit_incidents(events, segs, joints, actions, lim)["rows"][0]["cause"] == "posture"
    events_f5 = events[:4] + [seg_start(25, "move_relative", None),
                              {"event": "v9_f5_release", "step": 61, "joints": [5], "stopped": False},
                              seg_end(70, 45, "arrived", "move_relative", None)] + events[6:]
    segs_f5 = vm.segment_records(events_f5, lambda s: 85.0)
    assert vm.joint_limit_incidents(events_f5, segs_f5, joints, actions, lim)["rows"][0]["end"] == "f5_release"
    joints[60:, 4] = 1.0003                      # never freed
    assert vm.joint_limit_incidents(events, segs, joints, actions, lim, ran_out=True)["rows"][0]["end"] == "budget"
    assert vm.joint_limit_incidents(events, segs, joints, actions, lim)["rows"][0]["end"] == "not_recovered"
    assert vm.joint_limit_incidents(events, segs)["rows"][0]["cause"] is None          # no HDF5


def test_flip_funnel_and_no_path_reasons():
    flips = [{"event": "v9_f5_flip_fallback", "step": 1, "candidate": 0},       # presmoke: offer only
             {"event": "v9_f5_flip_fallback", "step": 2, "flipped_ik": True, "flipped_safe_ik": True,
              "certified": True, "executed": True, "arrived": False},
             {"event": "v9_f5_flip_fallback", "step": 3, "flipped_ik": False, "flipped_safe_ik": False,
              "certified": False, "executed": False, "arrived": False}]
    assert vm.flip_funnel(flips) == {"offered": 3, "with_outcome": 2, "ik": 1, "safe_ik": 1, "certified": 1,
                                     "executed": 1, "arrived": 0}
    why = {"kind": "path_blocked", "term": "clear_finger"}
    events = [{"event": "trace_result", "step": 1, "result": "no_path"},
              {"event": "trace_result", "step": 2, "result": "certified"},
              seg_end(3, 0, "no_path", "move_to_pose", None, profile="transit", detail={"why": why}),
              seg_end(4, 0, "no_path", "move_to_pose", None, profile="transit",
                      detail={"why": {"kind": "arm", "reason": "joint_limit"}})]
    assert vm.no_path_metrics(events) == {"requests": 1, "segments": 2,
                                          "reasons": {"path_blocked:clear_finger": 1, "arm:joint_limit": 1}}


# ============================================================================== Rev 6.3 (notes3/rev6_3_design.md §2)
def test_standoff_first_motion_segment_passes_over_set_gripper_and_wait():
    """Post-freeze TakeMugs 757/765: transit on its standoff, set_gripper(open), refused contact move_to_pose. The
    next-segment rule (frozen keys, unchanged) sees 'contact_other' and no rejection; first_move counts it."""
    mtp = [{"skill": "move_to_pose", "profile": "contact", "gripper": None}]
    transit = dict(skill="move_to_pose", gripper=None, profile="transit")
    events = [
        seg_start(734, **transit), trace_cert(734, 0.03), seg_end(757, 23, "arrived", **transit),
        seg_start(757, gripper="open"), {"event": "v9_f3_relay", "step": 757, "relayed": []},
        seg_end(765, 8, "stable_gap", gripper="open"),
        seg_start(765, "move_to_pose", None), seg_end(765, 0, vm.ENVELOPE_REJECT, cands=mtp),
        # a wait and a set_gripper (both carried by the harness), then a contact move_to_pose that runs
        seg_start(800, **transit), trace_cert(801, 0.02), seg_end(820, 20, "arrived", **transit),
        seg_start(820, "wait", None), seg_end(823, 3, "wait_elapsed", "wait", None),
        {"event": "v9_f3_relay_carry", "step": 823, "kept": True},
        seg_start(823, gripper="open"), seg_end(830, 7, "stable_gap", gripper="open"),
        {"event": "v9_f3_relay_carry", "step": 830, "kept": True},
        seg_start(830, "move_to_pose", None), seg_end(860, 30, "arrived", cands=mtp),
        # a close (the relay is dropped), then a transit: the first motion segment is not a contact move
        seg_start(900, **transit), trace_cert(901, 0.02), seg_end(920, 20, "arrived", **transit),
        seg_start(920), seg_end(925, 5, "stable_gap", gripper="close"),
        {"event": "v9_f3_relay_carry", "step": 925, "kept": False},
        seg_start(925, **transit), seg_end(950, 25, "arrived", **transit),
        # an arrival whose next segments are cut by the episode end: no row
        seg_start(960, **transit), trace_cert(961, 0.02), seg_end(980, 20, "arrived", **transit),
        seg_start(980, gripper="open"), seg_end(985, 5, "stable_gap", gripper="open"),
    ]
    s = vm.standoff_metrics(events)
    # frozen keys: the very next segment (set_gripper / wait = 'contact_other'): no hand-over case, no rejection
    assert (s["arrivals"], s["arrivals_followed"], s["contact_move_to_pose"], s["rejected"]) == (4, 4, 0, 0)
    assert [r["next"] for r in s["rows"]] == ["contact_other"] * 4
    fm = s["first_move"]
    assert (fm["followed"], fm["contact_move_to_pose"], fm["rejected"], fm["rejected_any"], fm["after_non_moving"]) \
        == (3, 2, 1, 1, 3)
    assert [(r["step"], r["next"], r["next_step"], r["passed"]) for r in fm["rows"]] == [
        (757, "contact_move_to_pose", 765, ["set_gripper"]), (820, "contact_move_to_pose", 860, ["wait", "set_gripper"]),
        (920, "other", 950, ["set_gripper"])]
    assert fm["rows"][0]["rejected"] and not fm["rows"][1]["rejected"]
    assert (s["relay_carry_kept"], s["relay_carry_dropped"]) == (2, 1)
    t = vm.summarize([dict(episode("A"), standoff=s)])["standoff"]
    assert t["rejection_rate"] is None and t["first_move"]["rejection_rate"] == 0.5
    assert (t["relay_carry_kept"], t["relay_carry_dropped"]) == (2, 1)
    # the M1 gate reads the first motion segment; the next-segment rate stays reported
    res = vm.compare_arms([episode("A")], [dict(episode("A"), standoff=s)], [{}], [{}])
    m1 = {c["id"]: c for c in res["gates"]["M1"]["checks"]}
    assert m1["M1.standoff"]["value"] == 0.5 and m1["M1.standoff"]["pass"] is False
    rep = res["gates"]["M1"]["reported"]
    assert rep["standoff_cases_first_move"] == 2 and rep["standoff_rejection_rate_next_segment"] is None
    old = {k: v for k, v in s.items() if k != "first_move"}       # a metrics.json written before Rev 6.3
    assert vm.summarize([dict(episode("A"), standoff=old)])["standoff"]["first_move"] is None


def test_probe_premature_criterion():
    """A stable_gap close, then the next moving segment rises along -approach (identity: approach = +x, so the hand
    backs off along -x): premature by the probe criterion when the gap drops >= 1.5 mm before the hand has risen 2 mm.
    Waits are passed over; a set_gripper first, or a close that did not end stable_gap, is not evaluated."""
    n = 80
    pos = np.zeros((n, 3))
    pos[30:, 0] = -0.001 * np.arange(1, n - 29)                # the lift: rows 30.. rise 1 mm per row
    gap = np.full(n, 40.0)
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))

    def one(drop_at, drop, after=(), reason="stable_gap", lift=(30, 50)):
        g = gap.copy()
        g[drop_at:] -= drop
        events = [seg_start(10), seg_end(22, 12, reason), *after, seg_start(lift[0], "move_relative", None),
                  seg_end(lift[1], lift[1] - lift[0], "arrived", "move_relative", None)]
        out = vm.close_metrics(events, np.zeros(n), probe=vm.probe_drop_fn(pos, quat, g))
        return out["rows"][0], out
    # the move starts at step 30 (state row 29); rows 30, 31 rise 1 and 2 mm: the window is rows 29..31
    row, out = one(31, 1.6)
    assert row["probe_rows"] == (29, 49) and row["probe_rise_mm"] == pytest.approx(2.0)
    assert row["premature_probe"] and row["probe_complete"] and row["probe_drop_mm"] == pytest.approx(1.6)
    assert (out["premature_probe"], out["probe_evaluated"], out["probe_incomplete"]) == (1, 1, 0)
    assert out["premature_probe_and_m1"] == 0                                 # the finger angle never moved
    assert one(31, 1.4)[0]["premature_probe"] is False                       # < 1.5 mm
    assert one(32, 5.0)[0]["premature_probe"] is False                       # after the first 2 mm of rise
    wait = [seg_start(22, "wait", None), seg_end(30, 8, "wait_elapsed", "wait", None)]
    assert one(31, 2.0, after=wait)[0]["premature_probe"] is True             # a wait is passed over
    reopen = [seg_start(22, gripper="open"), seg_end(25, 3, "stable_gap", gripper="open")]
    row, out = one(31, 2.0, after=reopen)
    assert row["premature_probe"] is None and out["probe_evaluated"] == 0     # opened before any move
    assert one(31, 2.0, reason="segment_stall")[0]["premature_probe"] is None
    short = one(30, 1.0, lift=(30, 31))[0]                                   # rose 1 mm only: incomplete window
    assert short["probe_complete"] is False and short["probe_rise_mm"] == pytest.approx(1.0)
    assert short["premature_probe"] is False
    plain = vm.close_metrics([seg_start(10), seg_end(22, 12, "stable_gap")], np.zeros(n))
    assert "premature_probe" not in plain["rows"][0] and plain["probe_evaluated"] == 0   # no HDF5 probe: no keys


def test_f0_fails_by_cause_read_generically():
    events = [seg_start(10), {"event": "v9_f0_fail", "step": 20, "fail_cause": "pinned"},
              seg_end(20, 10, "segment_stall"),
              seg_start(30), {"event": "v9_f0_fail", "step": 40, "fail_cause": "no_rise"},
              seg_end(40, 10, "segment_stall"),
              seg_start(50), {"event": "v9_f0_fail", "step": 60}, seg_end(60, 10, "segment_stall")]
    out = vm.close_metrics(events, np.zeros(100))
    assert out["f0_fail"] == 3 and out["f0_fail_by_cause"] == {"no_rise": 1, "pinned": 1, "unlogged": 1}
    assert [r["f0_fail_causes"] for r in out["rows"]] == [["pinned"], ["no_rise"], [None]]
    rows = [dict(r) for r in out["rows"]]
    rows[0].pop("f0_fail_causes")                                             # a row written before Rev 6.3
    assert vm.f0_fail_by_cause(rows) == {"no_rise": 1, "unknown": 1, "unlogged": 1}
    assert vm.summarize([dict(episode("A"), closes=out)])["closes"]["f0_fail_by_cause"] == out["f0_fail_by_cause"]


def test_contact_speed_set_share_at_the_f2_free_lead_cap():
    """F2's L_free = clip(40 N / K3, 5 mm, 6 mm) is at its 6 mm cap exactly when K3 <= 6.67 kN/m."""
    config = pytest.importorskip("reham_robolab.config")
    assert vm.F2_L_CAP_M == config.P_F2.L_cap_m
    assert config.P_F2.F_impact_N / vm.F2_L_CAP_M == pytest.approx(6666.67, abs=0.01)
    two = [{"skill": "move_relative", "gripper": None, "profile": "contact"}] * 2
    step_len, events, step = np.zeros(1000), [], 100
    # (free lead m, short chord, candidate run) per arrived empty-hand contact move; None = no F2 event (v8)
    for spec in ((0.006, False, 0), (0.005, False, 0), (0.006, True, 0), (0.006 - 5e-7, False, 1), None):
        events += [seg_start(step - 1, gripper="open"), seg_end(step, 1, "stable_gap", gripper="open"),
                   seg_start(step, "move_relative", None)]
        if spec is not None:
            lead, short, cand = spec
            if cand:   # candidate 0 was refused before any step at the 5 mm floor; the segment ran candidate 1
                events.append({"event": "v9_f2_contact", "step": step, "candidate": 0, "L_free_med_m": 0.005,
                               "short": False})
            events.append({"event": "v9_f2_contact", "step": step + 10, "candidate": cand, "L_free_med_m": lead,
                           "short": short})
        step_len[step:step + 10] = 0.002 if spec is not None and spec[0] == 0.006 else 0.001
        events.append(seg_end(step + 10, 10, "arrived", cands=two, candidate=0 if spec is None else spec[2]))
        step += 50
    rows = vm.contact_metrics(events, step_len, open_mm=lambda s: 85.0)["rows"]
    assert [r["hand"] for r in rows] == ["empty"] * 5
    assert [r["f2_at_cap"] for r in rows] == [True, False, False, True, None]
    assert [r["f2_short"] for r in rows] == [False, False, True, False, None]
    assert [r["f2_L_free_mm"] for r in rows[:4]] == pytest.approx([6.0, 5.0, 6.0, 5.9995])
    assert rows[4]["f2_L_free_mm"] is None
    ep_t = dict(episode("A"), contact={"rows": rows})
    ep_c = dict(episode("A"), contact={"rows": [dict(r, f2_at_cap=None, f2_short=None, f2_L_free_mm=None)
                                                for r in rows]})
    ct, cc = vm.summarize([ep_t])["contact"], vm.summarize([ep_c])["contact"]
    assert (ct["arrived_empty_f2_at_cap"], ct["arrived_empty_f2_logged"], ct["arrived_empty_f2_at_cap_share"]) \
        == (2, 4, 0.5)
    assert cc["arrived_empty_f2_logged"] == 0 and cc["arrived_empty_f2_at_cap_share"] is None   # v8: no F2 events
    # pooled speed = total path / total steps: (2 x 20 + 3 x 10 mm) / 50 steps at 15 Hz = 2.1 cm/s
    assert ct["arrived_empty_pooled_cm_s"] == pytest.approx(2.1)
    ep_c["contact"]["rows"] = [dict(r, path_m=0.01, speed_cm_s=1.5) for r in ep_c["contact"]["rows"]]
    res = vm.compare_arms([ep_c], [ep_t], [{}], [{}])
    assert res["ratios"]["contact_arrived_empty_pooled"] == pytest.approx(2.1 / 1.5)
    assert res["ratios"]["contact_arrived_empty_median"] == pytest.approx(1.5 / 1.5)
    assert res["gates"]["M1"]["reported"]["contact_speed_gate_at_f2_free_lead_cap"] == {
        "treatment": [2, 4, 0.5], "control": [0, 0, None]}
    assert "pooled ratio (total path / total steps) 1.4000" in vm.compare_markdown(res)


# ============================================================================== Rev 6.4 M1 gates
def _probe_closes(drop_mm, h_ret_m, reason="stable_gap"):
    """One close (steps 10 -> 22) followed by a lift (rows 30.. rise 1 mm per row along -approach); the gap drops
    by drop_mm at row 31 (inside the first 2 mm of rise); the fingertips sit h_ret_m off their entry height."""
    n = 80
    pos = np.zeros((n, 3))
    pos[30:, 0] = -0.001 * np.arange(1, n - 29)
    gap = np.full(n, 40.0)
    gap[31:] -= drop_mm
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    events = [seg_start(10), seg_end(22, 12, reason), seg_start(30, "move_relative", None),
              seg_end(50, 20, "arrived", "move_relative", None)]
    return vm.close_metrics(events, np.zeros(n), probe=vm.probe_drop_fn(pos, quat, gap),
                            tip_height=lambda r0, k: h_ret_m)


def _m1(control_closes, treatment_closes):
    ep_c, ep_t = episode("A"), episode("A")
    ep_c["closes"], ep_t["closes"] = control_closes, treatment_closes
    g = vm.compare_arms([ep_c], [ep_t], [{}], [{}])["gates"]["M1"]
    return {c["id"]: c for c in g["checks"]}, g["reported"]


def test_rev64_probe_premature_gates():
    in_scope, below, clean = _probe_closes(1.6, -0.0005), _probe_closes(1.6, -0.003), _probe_closes(1.4, -0.0005)
    assert [c["rows"][0]["premature_probe"] for c in (in_scope, below, clean)] == [True, True, False]
    assert [c["rows"][0]["f0_scope"] for c in (in_scope, below, clean)] == [True, False, True]
    m1, rep = _m1(clean, in_scope)
    assert m1["M1.premature_close"]["value"] == 1 and m1["M1.premature_close"]["pass"] is False
    assert m1["M1.premature_total"]["value"] == [1.0, 0.0] and m1["M1.premature_total"]["pass"] is False
    m1, rep = _m1(in_scope, below)            # below F0's entry height: outside the scope gate, inside the total
    assert m1["M1.premature_close"]["value"] == 0 and m1["M1.premature_close"]["pass"] is True
    assert m1["M1.premature_total"]["value"] == [1.0, 1.0] and m1["M1.premature_total"]["pass"] is True
    # every set_gripper(close) is in the denominator, evaluated by the probe or not (a stalled close is not)
    two = dict(below, rows=below["rows"] + _probe_closes(0.0, -0.0005, reason="segment_stall")["rows"])
    assert two["rows"][1]["premature_probe"] is None
    m1, rep = _m1(in_scope, two)
    assert m1["M1.premature_total"]["value"] == [0.5, 1.0] and m1["M1.premature_total"]["pass"] is True
    assert rep["premature_probe_rate_per_evaluated"] == [1.0, 1.0]
    unknown = vm.close_metrics(*_probe_closes_events())  # probe without tip height: F0 scope unknown
    m1, rep = _m1(clean, unknown)
    assert m1["M1.premature_close"]["pass"] is None and rep["premature_probe_scope_unknown"] == 1


def _probe_closes_events():
    n = 80
    pos = np.zeros((n, 3))
    pos[30:, 0] = -0.001 * np.arange(1, n - 29)
    gap = np.full(n, 40.0)
    gap[31:] -= 2.0
    events = [seg_start(10), seg_end(22, 12, "stable_gap"), seg_start(30, "move_relative", None),
              seg_end(50, 20, "arrived", "move_relative", None)]
    return events, np.zeros(n), None, None, vm.probe_drop_fn(pos, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), gap)


def test_rev64_j5_gate_counts_clusters_of_three_or_more():
    m1 = {c["id"]: c for c in vm.compare_arms([episode("A")], [episode("A", j5=(100, 101))], [{}], [{}])
          ["gates"]["M1"]["checks"]}
    assert m1["M1.j5"]["value"] == 0 and m1["M1.j5"]["pass"] is True          # a 2-stop cluster is reported only
    g = vm.compare_arms([episode("A")], [episode("A", j5=(100, 101, 131))], [{}], [{}])["gates"]["M1"]
    m1 = {c["id"]: c for c in g["checks"]}
    assert m1["M1.j5"]["value"] == 1 and m1["M1.j5"]["pass"] is False
    assert (g["reported"]["j5_multi_stop_incidents"], g["reported"]["j5_two_stop_incidents"]) == (1, 0)


def test_rev64_lean_m1_scope_and_net():
    control = [episode(t, 0, 0, False) for t in vm.M1_TASKS]
    treatment = [episode(t, 0, 0, k < 2) for k, t in enumerate(vm.M1_TASKS)]
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]
    m1 = {c["id"]: c for c in g["M1"]["checks"]}
    assert g["M1"]["scope_ok"] is True and g["M1"]["reported"]["lean_scope"] is True
    assert (m1["M1.net"]["value"], m1["M1.net"]["threshold"], m1["M1.net"]["pass"]) == (2, ">= +2", True)
    assert g["M2"]["scope_ok"] is False                                        # M2 keeps the 60-pair scope
    treatment[1]["success"] = False
    m1 = {c["id"]: c for c in vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M1"]["checks"]}
    assert m1["M1.net"]["pass"] is False


# ============================================================================== Rev 6.5 own-transport filter (decision 2)
TARGETS_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/task_targets.py"
_tspec = importlib.util.spec_from_file_location("v9_task_targets", TARGETS_SCRIPT)
tt = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(tt)
V8_LAUNCH = Path(__file__).resolve().parents[1] / "runs/robolab120_baseline_seed0/launch.json"


def _grab(step, obj, intended="['group1']"):
    return log_event(step, "WRONG_OBJECT_GRABBED_FAILURE", f"Wrong object grabbed: '{obj}' (target objects: {intended})")


def _detach(step, obj):
    return {"step": step, "code": 0, "name": "OK", "info": f"Wrong object that was grabbed is now detached: '{obj}'",
            "score": 0.0}


def _bump(step, obj, disp=0.082):
    return log_event(step, "OBJECT_BUMPED", f"Object bumped: '{obj}' nudged {disp:.3f}m")


def _carry(n=400, start_row=165, stop_row=181, disp=0.082):
    """HDF5-like root pose / velocity of one object: still, moving > 5 cm/s over rows [start_row, stop_row) while it is
    carried disp metres along x, still again from stop_row (official steps: start_row + 1 .. stop_row + 1)."""
    pose, vel = np.zeros((n, 7)), np.zeros((n, 6))
    pose[:, 3] = 1.0
    pose[start_row:stop_row + 1, 0] = np.linspace(0.0, disp, stop_row - start_row + 1)
    pose[stop_row + 1:, 0] = disp
    vel[start_row:stop_row, 0] = 0.06
    return pose, vel


def _whitemug_log(*extra):
    """v9 M1 WhiteMug pattern: grab of the mug at 74 (with its first-contact GHO), carried, bump at 182 (motion 166-182)."""
    return [_grab(74, "mug"), log_event(74, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'mug'"), _bump(182, "mug"),
            *extra]


def _mug_motions(**kw):
    return {"mug": vm.motion_windows(*_carry(**kw))}


def test_motion_windows_replay_robolab_bump_rule():
    n = 400
    pose, vel = np.zeros((n, 7)), np.zeros((n, 6))
    pose[:, 3] = 1.0

    def move(r0, r1, axis, d):               # moving rows r0 .. r1 - 1 at 6 cm/s, still from row r1; d metres
        vel[r0:r1, axis] = 0.06
        pose[r0:r1 + 1, axis] = pose[r0, axis] + np.linspace(0.0, d, r1 - r0 + 1)
        pose[r1 + 1:, axis] = pose[r1, axis]
    move(10, 14, 0, 0.03)                    # 3 cm: a motion without an event
    move(165, 181, 0, 0.082)                 # official steps 166 .. 182: OBJECT_BUMPED
    move(300, 302, 1, 0.6)                   # OBJECT_MOVED
    vel[398:, 2] = 0.2                       # still moving at the end: no completed motion
    w = vm.motion_windows(pose, vel)
    assert [(m["start_step"], m["stop_step"], m["kind"]) for m in w] == [(11, 15, None), (166, 182, "BUMPED"),
                                                                         (301, 303, "MOVED")]
    assert w[1]["disp_m"] == pytest.approx(0.082) and w[0]["disp_m"] == pytest.approx(0.03)
    vel[170, 0] = 0.05                       # exactly 5 cm/s is not moving: the carry splits in two motions
    assert [(m["start_step"], m["stop_step"]) for m in vm.motion_windows(pose, vel)][1:3] == [(166, 171), (172, 182)]


def test_own_transport_target_carried_inside_one_grab_interval_is_excluded():
    c = vm.collision_metrics(_whitemug_log(), targets=frozenset({"mug"}), motions=_mug_motions())
    assert (c["gho"], c["gho_grasp"], c["filtered"]) == (1, 1, 1)               # official counts unchanged
    (b,) = c["bumps"]
    assert (b["target"], b["replay_matched"], b["motion_start"], b["grab_step"]) == (True, True, 166, 74)
    assert b["own_transport"] and b["ot_reason"] == "own_transport" and b["official_disp_m"] == 0.082
    assert (c["own_transport_excluded"], c["own_transport_filtered"], c["own_transport_unmatched"]) == (1, 0, 0)
    assert c["own_transport_events"] == [{"step": 182, "object": "mug", "motion_start": 166, "grab_step": 74,
                                          "reason": "own_transport"}]
    # a detach and re-grab before the motion starts: the latest grab g <= a holds (RubiksCubeBehindBowl 64/65/66)
    c = vm.collision_metrics(_whitemug_log(_detach(75, "mug"), _grab(76, "mug")), targets={"mug"},
                             motions=_mug_motions())
    assert c["bumps"][0]["grab_step"] == 76 and c["own_transport_excluded"] == 1
    # the grab may come at the motion's first step (g == a), not after it (g > a: no grab state at a)
    assert vm.collision_metrics([_grab(166, "mug"), _bump(182, "mug")], targets={"mug"},
                                motions=_mug_motions())["own_transport_excluded"] == 1
    late = vm.collision_metrics([_grab(167, "mug"), _bump(182, "mug")], targets={"mug"}, motions=_mug_motions())
    assert late["own_transport_excluded"] == 0 and late["bumps"][0]["ot_reason"] == "no_grab_logged"


def test_own_transport_released_before_the_stop_is_counted():
    for step in (170, 182):                                   # inside the window, or at the stop step s itself
        c = vm.collision_metrics(_whitemug_log(_detach(step, "mug")), targets={"mug"}, motions=_mug_motions())
        (b,) = c["bumps"]
        assert not b["own_transport"] and b["ot_reason"] == "detached" and b["grab_broken_by"] == [step, "detach", "mug"]
        assert (c["own_transport_excluded"], c["own_transport_filtered"]) == (0, 1)
    # a detach after the stop does not matter
    assert vm.collision_metrics(_whitemug_log(_detach(183, "mug")), targets={"mug"},
                                motions=_mug_motions())["own_transport_excluded"] == 1


def test_own_transport_non_target_carried_is_counted():
    c = vm.collision_metrics(_whitemug_log(), targets=frozenset({"bowl"}), motions=_mug_motions())
    assert c["bumps"][0]["ot_reason"] == "not_target" and c["bumps"][0]["replay_matched"]
    assert (c["own_transport_excluded"], c["own_transport_filtered"], c["own_transport_unmatched"]) == (0, 1, 0)
    # targets unknown (task missing from the table): never filtered
    c = vm.collision_metrics(_whitemug_log(), targets=None, motions=_mug_motions())
    assert c["bumps"][0]["ot_reason"] == "targets_unknown" and c["own_transport_filtered"] == 1
    assert c["own_transport_targets_known"] is False


def test_own_transport_grab_switched_inside_the_window_is_counted():
    c = vm.collision_metrics(_whitemug_log(_grab(175, "bowl")), targets={"mug", "bowl"}, motions=_mug_motions())
    b = c["bumps"][0]
    assert b["ot_reason"] == "grab_switched" and b["grab_broken_by"] == [175, "grab", "bowl"]
    assert (c["own_transport_excluded"], c["own_transport_filtered"]) == (0, 1)
    # a grab of another object before the mug's grab does not break it
    c = vm.collision_metrics([_grab(60, "bowl"), *_whitemug_log()], targets={"mug"}, motions=_mug_motions())
    assert c["own_transport_excluded"] == 1


def test_own_transport_unmatched_replay_is_counted_and_flagged():
    flagged = [{"step": 182, "object": "mug", "motion_start": None, "grab_step": None, "reason": "replay_unmatched"}]
    for motions in (_mug_motions(stop_row=180),                # the replayed motion stops at 181, not 182
                    {"mug": [dict(vm.motion_windows(*_carry())[0], kind=None)]},   # stops at s, not a bump
                    {}, None):                                 # object not replayed / no HDF5 replay at all
        c = vm.collision_metrics(_whitemug_log(), targets={"mug"}, motions=motions)
        assert c["bumps"][0]["ot_reason"] == "replay_unmatched" and not c["bumps"][0]["own_transport"]
        assert (c["own_transport_excluded"], c["own_transport_filtered"], c["own_transport_unmatched"]) == (0, 1, 1)
        assert c["own_transport_flagged"] == flagged
    # flagged also when the object is not a target (the replay checks every official bump)
    c = vm.collision_metrics(_whitemug_log(), targets={"bowl"}, motions={})
    assert c["own_transport_unmatched"] == 1 and c["bumps"][0]["ot_reason"] == "not_target"


@pytest.mark.skipif(not V8_LAUNCH.is_file(), reason="archived v8 launch.json missing")
def test_task_target_table_known_tasks_and_written_file():
    table = tt.build()
    assert tt.render(table) == (TARGETS_SCRIPT.parent / "task_targets.json").read_text()  # the file is current
    t = table["tasks"]
    assert len(t) == 120 and table["tasks_total"] == 120
    assert t["WhiteMugInCenterOfTableTask"]["targets"] == ["mug"]
    assert t["WhiteMugInCenterOfTableTask"]["non_targets"] == {"reference": ["table"]}
    # stacking: every object of stacked(objects=[...]) is a target, the stack's base included
    assert t["Stack3RubiksCubeTask"]["targets"] == ["rubiks_cube", "rubiks_cube_1", "rubiks_cube_2"]
    assert t["StackWhiteMugsTask"]["targets"] == ["sideways_white_mug", "upright_white_mug"]
    # containers and supports are not targets (pick_and_place / pick_and_place_on_surface forward object=)
    assert (t["MarkerInMugTask"]["targets"], t["MarkerInMugTask"]["non_targets"]) == (["marker"],
                                                                                    {"container": ["ceramic_mug"]})
    assert (t["TakeMugsOffOfShelfTask"]["targets"], t["TakeMugsOffOfShelfTask"]["non_targets"]) == (
        ["ceramic_mug", "mug"], {"support": ["table"]})
    assert t["FoodPackingByColorTask"]["targets"] == ["coffee_can", "mustard"]  # sugar_box: termination only
    assert table["unsure"] == ["FoodPackingByColorTask"] and len(table["flagged"]) == 5
    assert {k: v["class"] for k, v in table["keywords"].items() if v["class"] == "target"} == {
        "object": "target", "objects": "target"}
    assert vm.task_targets()["WhiteMugInCenterOfTableTask"] == {"mug"}


def test_task_target_parser_forms_and_unknown_keywords(tmp_path):
    bench = tmp_path / "benchmark"
    bench.mkdir()
    (bench / "a.py").write_text('''
class Terminations:
    success = DoneTerm(func=f, params={"object": ["cup", "plate"], "container": "bin"})

class FormsTask(Task):
    contact_object_list = ["cup", "plate", "bowl", "bin", "table"]
    terminations = Terminations
    subtasks = [
        Subtask(name="s", conditions={"g1": [partial(object_grabbed, object="cup"),
                                             partial(object_left_of, object="cup", reference_object="bowl")],
                                      "g2": partial(stacked, objects=["plate", "bowl"], order=None)}, score=1.0),
        pick_and_place(object=["cup"], container="bin", logical="all", score=0.5),
        pick_and_place_on_surface(object="plate", surface="table", score=0.5),
        pick_and_place_grouped(groups=[{"object": "cup", "container": "bin"}], score=1.0),
    ]
''')
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps({"tasks": ["FormsTask"]}))
    row = tt.build(launch, bench)["tasks"]["FormsTask"]
    assert row["targets"] == ["bowl", "cup", "plate"]       # bowl: a stacked object here, a reference elsewhere
    assert row["non_targets"] == {"reference": ["bowl"], "container": ["bin"], "support": ["table"]}
    assert any("both a target and a reference" in f for f in row["flags"])
    assert any("success termination names ['cup', 'plate']" in f for f in row["flags"])
    (bench / "a.py").write_text('class BadTask(Task):\n    subtasks = [partial(object_grabbed, thing="cup")]\n')
    launch.write_text(json.dumps({"tasks": ["BadTask"]}))
    with pytest.raises(tt.TableError, match="unclassified keyword 'thing'"):
        tt.build(launch, bench)
    (bench / "a.py").write_text('class VarTask(Task):\n    subtasks = [partial(object_grabbed, object=NAME)]\n')
    launch.write_text(json.dumps({"tasks": ["VarTask"]}))
    with pytest.raises(tt.TableError, match="unsupported value"):
        tt.build(launch, bench)


def _ot_episode(task, seed, ot_bumps=0, counted_bumps=0, ep=0):
    """An episode whose log holds ot_bumps own-transport bumps of 'mug' (grabbed at 10, each a replayed 0.082 m carry)
    and counted_bumps bumps of non-target objects (replayed too: matched, counted, not flagged)."""
    e = episode(task, seed, ep)
    log, motions = [_grab(10, "mug")], {"mug": []}
    for k in range(ot_bumps):
        start = 100 + 50 * k
        log.append(_bump(start + 16, "mug"))
        motions["mug"].append({"start_step": start, "stop_step": start + 16, "disp_m": 0.082, "kind": "BUMPED"})
    for k in range(counted_bumps):
        log.append(_bump(1000 + k, f"o{k}"))
        motions[f"o{k}"] = [{"start_step": 990 + k, "stop_step": 1000 + k, "disp_m": 0.06, "kind": "BUMPED"}]
    e["collisions"] = vm.collision_metrics(log, targets=frozenset({"mug"}), motions=motions)
    return e


def test_rev65_collision_gates_use_own_transport_filtered_counts():
    control = [_ot_episode(t, 0) for t in "ABCDE"]
    treatment = [_ot_episode("A", 0, ot_bumps=2, counted_bumps=1)] + [_ot_episode(t, 0) for t in "BCDE"]
    res = vm.compare_arms(control, treatment, [{}], [{}])
    for gate in ("M1", "M2"):
        g = res["gates"][gate]
        chk = {c["id"]: c for c in g["checks"]}[f"{gate}.collisions"]
        assert chk["value"] == [pytest.approx(0.2), 0.0] and chk["pass"] is True       # 0.2 <= 0 + 0.2
        rep = g["reported"]
        assert rep["collisions_grasp_filtered_official_per_episode"] == [pytest.approx(0.6), 0.0]
        assert rep["collisions_grasp_filtered_frozen_gate_pass"] is False                # 0.6 > 0.2: the old gate
        assert rep["own_transport_excluded"] == [2, 0] and rep["own_transport_unmatched_flagged"] == [0, 0]
    tc = res["treatment"]["collisions"]
    assert (tc["filtered"], tc["own_transport_excluded"], tc["own_transport_filtered"]) == (3, 2, 1)
    assert [(r["task"], r["step"]) for r in tc["own_transport_events"]] == [("A", 116), ("A", 166)]
    md = vm.compare_markdown(res)
    assert "## Collisions (Rev 6.5 own-transport filter)" in md and "| A | 0 | 0 | 116 | mug | 100 | 10 |" in md
    # one more counted bump fails the gate
    treatment[1] = _ot_episode("B", 0, counted_bumps=1)
    chk = {c["id"]: c for c in vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M1"]["checks"]}
    assert chk["M1.collisions"]["pass"] is False
    # an episode record written before Rev 6.5 (no own-transport fields): the gate is not evaluated
    old = dict(treatment[2], collisions={k: v for k, v in treatment[2]["collisions"].items()
                                         if not k.startswith("own_transport")})
    res = vm.compare_arms(control, treatment[:2] + [old] + treatment[3:], [{}], [{}])
    chk = {c["id"]: c for c in res["gates"]["M1"]["checks"]}["M1.collisions"]
    assert chk["value"][0] is None and chk["pass"] is None
    assert res["treatment"]["collisions"]["own_transport_missing_episodes"] == 1


def test_rev65_m3_collision_threshold_is_the_v8_own_transport_baseline():
    assert (vm.V8_OT_FILTERED, vm.V8_OT_EXCLUDED) == (49, 16)
    assert vm.M3_COLLISION_OT_MAX == pytest.approx(49 / 120 + 0.20)
    c = [1] * 58 + [0] * 62
    t = [1] * 56 + [0] * 2 + [1] * 16 + [0] * 46
    control, treatment = arms([[x] for x in c], [[x] for x in t])
    for k, e in enumerate(treatment):          # 73 counted bumps over 120 episodes = 0.6083 = the threshold
        e["collisions"] = _ot_episode(e["task"], e["seed"], ot_bumps=1, counted_bumps=int(k < 73))["collisions"]
    m3 = {c["id"]: c for c in vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M3"]["checks"]}
    assert m3["M3.collisions"]["value"] == pytest.approx(73 / 120) and m3["M3.collisions"]["pass"] is True
    treatment[73]["collisions"] = _ot_episode("x", 0, ot_bumps=1, counted_bumps=1)["collisions"]
    g = vm.compare_arms(control, treatment, [{}], [{}])["gates"]["M3"]
    assert {c["id"]: c for c in g["checks"]}["M3.collisions"]["pass"] is False
    assert g["reported"]["grasp_filtered_reference_max"] == 0.742
    assert g["reported"]["grasp_filtered_collisions_per_episode"] == pytest.approx((74 + 120) / 120)


def test_rev65_gate4_drift_is_the_max_over_every_treatment_run():
    def meta(run, drifts):
        return {"run": run, "episode_audit": None if drifts is None else {
            "max_abs_dz_mm_by_task": drifts, "audit_passed": True, "decoded_videos": 2, "expected_episodes": 1}}
    a, b = meta("a", {"PickGlassesTask": 0.5}), meta("b", {"PickGlassesTask": 3.5, "ReorientJugTask": 0.1,
                                                          "BananaInBowlTask": 9.0})
    for order in ([a, b], [b, a]):        # the frozen code kept the last run's value per task
        g = vm.compare_arms([episode("A")], [episode("A")], [{}], order)["gates"]["M1"]
        chk = {c["id"]: c for c in g["checks"]}["M1.hold_drift"]
        assert chk["value"] == 3.5 and chk["pass"] is False and g["reported"]["gate4_drift_by_task"] == {
            "PickGlassesTask": 3.5, "ReorientJugTask": 0.1}
    g = vm.compare_arms([episode("A")], [episode("A")], [{}], [a, meta("c", None)])["gates"]["M1"]
    assert {c["id"]: c for c in g["checks"]}["M1.hold_drift"]["pass"] is None
    assert g["reported"]["gate4_runs_without_episode_audit"] == ["c"]


def test_rev65_episode_audit_drift_is_the_max_over_a_tasks_episodes(tmp_path):
    hold = lambda dz: {"hold_intervals": [{"max_abs_dz_mm": dz}]}
    (tmp_path / "episode_audit.json").write_text(json.dumps({"passed": True, "decoded_videos": 4, "expected": 2,
                                                             "episodes": [dict(task="T", episode=0, **hold(2.0)),
                                                                          dict(task="T", episode=1, **hold(0.5))]}))
    assert vm.episode_audit_summary(tmp_path)["max_abs_dz_mm_by_task"] == {"T": 2.0}


def make_ot_run(root, seed, stop=182):
    """make_run for WhiteMugInCenterOfTableTask (a real task: its targets come from the table) with the mug's HDF5
    root state (carried over steps 166-182) and a log with the grab at 74 and a bump at `stop`."""
    run = make_run(root, {"WhiteMugInCenterOfTableTask": True}, seed=seed)
    scene = run / "merged" / "WhiteMugInCenterOfTableTask"
    pose, vel = _carry()
    with h5py.File(scene / "run_0.hdf5", "a") as fh:
        grp = fh["data/demo_0"].create_group("states/rigid_object/mug")
        grp["root_pose"], grp["root_velocity"] = pose, vel
    log = json.loads((scene / "log_0_env0.json").read_text())
    log["events"] = _whitemug_log() if stop == 182 else [_grab(74, "mug"), _bump(stop, "mug")]
    (scene / "log_0_env0.json").write_text(json.dumps(log))
    return run


def test_rev65_run_metrics_replay_the_hdf5_and_compare_several_runs_per_arm(tmp_path):
    t0, t1 = make_ot_run(tmp_path / "t0", 0), make_ot_run(tmp_path / "t1", 1)
    c0, c1 = make_ot_run(tmp_path / "c0", 0, stop=190), make_ot_run(tmp_path / "c1", 1, stop=190)
    res = vm.run_metrics(t0, workers=1, trace_archive=False, audit=False)
    c = res["episodes"][0]["collisions"]
    assert (c["own_transport_excluded"], c["own_transport_filtered"], c["own_transport_unmatched"]) == (1, 0, 0)
    assert c["bumps"][0]["motion_start"] == 166 and res["totals"]["collisions"]["own_transport_filtered_mean"] == 0.0
    c = vm.run_metrics(c0, workers=1, trace_archive=False, audit=False)["episodes"][0]["collisions"]
    assert (c["own_transport_excluded"], c["own_transport_unmatched"]) == (0, 1)       # replay stops at 182, not 190
    assert vm.episode_sources([t0, t1]) == {("WhiteMugInCenterOfTableTask", 0, 0): t0,
                                            ("WhiteMugInCenterOfTableTask", 1, 0): t1}
    with pytest.raises(ValueError, match="in both"):
        vm.episode_sources([t0, t0])
    out = tmp_path / "cmp"
    assert vm.main(["compare", "--control", str(c0), str(c1), "--treatment", str(t0), str(t1), "--workers", "1",
                    "--no-trace-archive", "--no-audit", "--no-f2-paired", "--out", str(out)]) == 0
    cmp = json.loads((out / "compare.json").read_text())
    assert cmp["pairs"] == 2 and [m["launch"]["seed"] for m in cmp["treatment_runs"]] == [0, 1]
    m1 = {x["id"]: x for x in cmp["gates"]["M1"]["checks"]}
    assert m1["M1.collisions"]["value"] == [0.0, 1.0] and m1["M1.collisions"]["pass"] is True
    md = (out / "compare.md").read_text()
    assert "Treatment runs (2):" in md and "Control, flagged: the replay did not match (counted): 2" in md


def test_rev65_f2_paired_stat_takes_each_pair_from_its_own_run(tmp_path, monkeypatch):
    """Several run directories per arm: each paired episode's moves come from the run holding its (task, seed,
    episode); rows are concatenated and the gate is the mean over all treatment moves."""
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import contact_speed_eval
    runs = {name: make_run(tmp_path / name, {"AlphaTask": False, "BetaTask": False}, seed=seed)
            for name, seed in (("t0", 0), ("t1", 1), ("c0", 0), ("c1", 1))}
    calls = []

    def rows(run, task, law, ep=0, metrics=None):
        calls.append((Path(run).name, task, law, ep))
        ratio = {"t0": 1.2, "t1": 0.9}.get(Path(run).name, 1.0)
        return [{"run": str(run), "task": task, "episode": ep, "law": law, "ratio": ratio, "ratio_time": ratio,
                 "n_measured": 10, "t_other_model": 10, "v_f2": 2.0, "v_v8": 2.0, "kind": law, "grown_steps": 0,
                 "short": False, "zero_chord": False, "aligned": True, "f2_logged": True, "model_capped": False}]
    monkeypatch.setattr(contact_speed_eval, "episode_rows", rows)
    treatment, _ = vm.load_arm([runs["t0"], runs["t1"]], 1, False, False)
    control, _ = vm.load_arm([runs["c0"], runs["c1"]], 1, False, False)
    out = vm.f2_paired_stat([runs["c0"], runs["c1"]], [runs["t0"], runs["t1"]], control, treatment, "key")
    assert sorted(c for c in calls if c[2] == "f2") == [("t0", "AlphaTask", "f2", 0), ("t0", "BetaTask", "f2", 0),
                                                       ("t1", "AlphaTask", "f2", 0), ("t1", "BetaTask", "f2", 0)]
    assert sorted(c[0] for c in calls if c[2] == "v8") == ["c0", "c0", "c1", "c1"]
    assert out["n_treatment"] == 4 and out["gate_value"] == pytest.approx((1.2 * 2 + 0.9 * 2) / 4)
    assert out["runs"]["treatment"] == {str(runs["t0"]): 2, str(runs["t1"]): 2}
    meta_file = tmp_path / "m.json"
    meta_file.write_text("{}")
    assert vm.f2_paired_stat([runs["c0"]], [meta_file], control, treatment, "key") is None   # a metrics.json source


# ============================================================================== v9 chassis (Route B PLAN 4.2 / 4.3)
LIM = np.array([[-1.0, 1.0]] * 7)   # synthetic joint limits: margin = 1 - |q|


def f7seg(first, last, skill="move_relative", reason="arrived"):
    return {"event": "v9_f7_segment", "step": last, "decision": "info", "skill": skill, "seg_first_step": first,
            "seg_last_step": last, "actions": last - first + 1, "ok": reason == "arrived", "reason": reason}


def f7ev(name, step, **kw):
    decision = {"v9_f7_allowed": "allowed", "v9_f7_scaled": "scaled", "v9_f7_brake_scaled": "scaled",
                "v9_f7_stopped": "stopped", "v9_f7_escalated": "escalated"}.get(name, "info")
    return {"event": name, "step": step, "decision": kw.pop("decision", decision), **kw}


def exec_timed(rid, first, last, status, **info):
    return {"event": "exec_timed", "step": last, "request_id": rid, "status": status, "steps": last - first + 1,
            "first_step": first, "last_step": last, "info": {"first_step": first, "last_step": last, **info}}


def q7_at(j=None, value=0.0):
    q = np.zeros(7)
    if j is not None:
        q[j - 1] = value
    return q


def test_chassis_constants_match_the_build():
    from reham_robolab.config import SelfCollisionEscapeParams
    from reham_robolab.levels import ZONE
    p = SelfCollisionEscapeParams()
    assert (vm.CH_BAND_M, vm.CH_ZONE_M, vm.CH_EPS_M) == (p.band_m, p.zone_m, p.eps_m)
    assert (p.fine_slack_m, p.fine_spacing_m) == (0.0045, 0.003)  # = fine_distance's defaults (the calibrated sampler)
    assert vm.CH_ZONE_SITE_M == ZONE


def test_hdf5_q9_follows_the_index_rule():
    rm = vm.robot_model()
    joints = np.zeros((4, 13))
    joints[:, 0] = [0.1, 0.2, 0.3, 0.4]
    joints[:, 7] = [0.0, 0.3, 0.9, -0.1]          # finger_joint is clipped to [0, theta_max]
    init = np.zeros(13)
    init[0], init[7] = -0.5, 0.2
    q9 = vm.hdf5_q9(joints, init)
    assert q9.shape == (5, 9) and q9[0, 0] == -0.5 and list(q9[1:, 0]) == [0.1, 0.2, 0.3, 0.4]
    for s, th in enumerate([0.2, 0.0, 0.3, rm.theta_max, 0.0]):
        f = rm.f_eff_from_theta(th)
        assert q9[s, 7] == pytest.approx(f) and q9[s, 8] == pytest.approx(-f)
    assert list(vm.hdf5_q9(joints)[0, :1]) == [0.1]   # no initial_state: row 0 stands in


def test_exec_stop_step_uses_the_brake_rule():
    assert vm.exec_stop_step(exec_timed("a", 10, 15, "guard_stop", stop_q=[0.0] * 9, step=3)) == 12
    assert vm.exec_stop_step(exec_timed("a", 10, 15, "done")) == 15
    assert vm.exec_stop_step(exec_timed("a", 10, 15, "grip_lost")) == 15


def test_self_collision_pe1_chains_escalations_and_band_starts():
    """G3a: members at one step form a chain (a 0-action no_path end in between does not break it); a chain of >= 2 is
    a deadlock when a member is blind (no v9_f7_stopped since the previous end) or the robot never moves again."""
    mr = dict(skill="move_relative", gripper=None)
    events = [
        seg_start(90, **mr), seg_end(100, 10, "robot_self_collision", **mr),          # a moving refusal: no member
        seg_start(100, **mr), seg_end(100, 0, "robot_self_collision", **mr),          # blind member
        {"event": "v3_request", "step": 100},
        seg_end(100, 0, "no_path", "move_to_pose", None, "transit"),                  # 0-action non-member
        seg_end(100, 0, "robot_self_collision", **mr),                                # blind member: chain of 2
        seg_end(130, 30, "arrived", **mr), {"event": "v3_request", "step": 130},
        f7ev("v9_f7_stopped", 200, actions=0, kind="preview_enter_zone"),
        seg_end(200, 0, "robot_self_collision", **mr),
        f7ev("v9_f7_escalated", 200, candidate=0, profile="contact", remaining=1, self_stop="worse_than_coast"),
        f7ev("v9_f7_stopped", 200, actions=0, kind="worse_than_coast"),
        seg_end(200, 0, "robot_self_collision", self_escalated_reason="no_path", **mr),
        seg_end(240, 40, "arrived", **mr),                                            # moves again: no deadlock
        f7ev("v9_f7_stopped", 300, actions=0, kind="hold_worse"), seg_end(300, 0, "robot_self_collision", **mr),
        f7ev("v9_f7_stopped", 300, actions=0, kind="hold_worse"), seg_end(300, 0, "robot_self_collision", **mr),
    ]
    d12 = np.full(301, 0.02)
    d12[100:130] = 0.003
    out = vm.self_collision_metrics(events, d12, np.full(301, 0.03), f7_on=False, episode_step=300)
    assert (out["zero_action_self_refusals"], out["blind_refusals"]) == (6, 2)
    assert [(c["step"], c["members"], c["blind"], c["never_moves_again"], c["deadlock"]) for c in out["chains"]] == [
        (100, 2, True, False, True), (200, 2, False, False, False), (300, 2, False, True, True)]
    assert out["deadlock_incidents"] == 2
    esc = out["escalations"]
    assert len(esc) == 1 and (esc[0]["end_step"], esc[0]["final_reason"], esc[0]["self_escalated_reason"]) == (
        200, "robot_self_collision", "no_path")
    assert out["band_starts"] == [{"step": 100, "d12_m": 0.003, "escape_step": 130, "steps": 30, "calls": 1,
                                   "escaped": True}]


def test_f7_step_class_of_every_pre_step_event():
    def one(*evs):
        return vm.f7_step_class(list(evs))
    assert one() == ("preview_miss", "unlogged")                                    # 'clear' is not logged
    assert one(f7ev("v9_f7_scaled", 5, scale=0.5)) == ("preview_miss", "scaled")
    assert one(f7ev("v9_f7_allowed", 5, kind="coast")) == ("coast", "coast")
    for kind in ("momentum", "momentum_band", "better_than_coast"):
        assert one(f7ev("v9_f7_allowed", 5, kind=kind)) == ("momentum", kind)
    assert one(f7ev("v9_f7_allowed", 5, kind="in_zone_ok", d_pred=0.0049, d_zero=0.00495)) == (
        "momentum", "in_zone_ok:coast_clause")
    assert one(f7ev("v9_f7_allowed", 5, kind="in_zone_ok", d_pred=0.0047, d_zero=0.0049)) == (
        "preview_miss", "in_zone_ok:entry_clause")
    assert one(f7ev("v9_f7_allowed", 5, kind="measured_in_band")) == ("preview_miss", "unlogged")  # post-step only
    assert one(f7ev("v9_f7_brake_scaled", 5, kind="momentum", d_alpha=0.005, d_plain=0.0049)) == (
        "momentum", "brake_scaled:momentum")
    assert one(f7ev("v9_f7_brake_scaled", 5, kind="scaled", hand_scale=0.5)) == ("preview_miss", "brake_scaled:scaled")
    assert one(f7ev("v9_f7_allowed", 5, kind="coast"), f7ev("v9_f7_brake_scaled", 5, kind="clear")) == (
        "preview_miss", "brake_scaled:clear")
    assert one(f7ev("v9_f7_segment_start", 5, decision="allowed", verdict="moving")) == (
        "preview_miss", "segment_start:moving")


def test_self_collision_drops_fine_touches_and_d35():
    """G3b drops classed by F7's pre-step event at the entry step; G3c fine minimum and touches; D35 rows."""
    n = 80
    d12, fine = np.full(n, 0.02), np.full(n, 0.03)
    d12[10], d12[11:16], d12[16:20] = 0.010, [0.009, 0.008, 0.007, 0.006, 0.005], 0.0035   # run A: entry at p = 15
    d12[20], d12[21:26], d12[26:30] = 0.010, 0.006, 0.0035                                  # run B: entry at 25
    d12[30], d12[31:36], d12[36:41] = 0.010, 0.006, 0.0035                                  # run C: entry at 35
    d12[41:56] = 0.005                                                  # run D (rows 50..55): inside the zone
    fine[50:56] = [0.002, 0.0009, 0.00005, 0.0002, 0.00008, 0.0004]
    events = [{"event": "harness_version", "step": 0, "v9_flags": ["F7"]},
              f7ev("v9_f7_allowed", 15, kind="momentum"), f7seg(11, 20),
              f7seg(21, 30),                                               # entry not logged: 'clear'
              f7ev("v9_f7_scaled", 35, scale=0.5), f7seg(31, 40),
              f7ev("v9_f7_allowed", 52, kind="coast", d_now=0.005),
              f7ev("v9_f7_allowed", 54, kind="in_zone_ok", d_pred=0.004, d_zero=0.0049, d_now=0.005), f7seg(51, 55)]
    out = vm.self_collision_metrics(events, d12, fine)
    assert out["f7_on"] and out["contact_runs"] == 4 and out["contact_steps"] == 35
    assert [(d["first"], d["class"], [x["step"] for x in d["entries"]]) for d in out["drop_rows"]] == [
        (11, "momentum", [15]), (21, "preview_miss", [25]), (31, "preview_miss", [35])]
    assert (out["drops"], out["preview_miss_drops"], out["drops_by_class"]) == (3, 2, {"momentum": 1,
                                                                                       "preview_miss": 2})
    assert (out["fine_min_m"], out["fine_min_step"], out["fine_touch_steps"]) == (0.00005, 52, 2)
    assert out["fine_touch_allowed_non_coast"] == 1                       # 52 is a coast step, 54 in_zone_ok entry
    assert [(r["step"], r["kind"]) for r in out["fine_low_rows"]] == [(51, "unlogged"), (53, "unlogged")]
    assert [(w["first"], w["min_step"]) for w in out["in_zone_worsening"]] == [(51, 52)]   # 2 mm -> 0.05 mm
    assert out["logged_d_now_checked"] == 2 and out["logged_d_now_max_err_m"] == pytest.approx(0.0)
    fine2 = fine.copy()
    fine2[50:56] = [0.003, 0.0025, 0.0023, 0.0025, 0.0024, 0.0028]         # at most 0.7 mm below its 3 mm start
    assert vm.self_collision_metrics(events, d12, fine2)["in_zone_worsening"] == []
    ctl = vm.self_collision_metrics([seg_end(20, 10, "arrived", "move_relative", None)], d12, fine)
    assert (ctl["f7_on"], ctl["drops_by_class"], ctl["fine_touch_allowed_non_coast"]) == (False, {"no_f7": 1}, None)


def test_self_collision_d40_entry_reading():
    """D40: D35 in both readings. Entry reading = steps of a run that starts inside the zone (d12 < 5.5 mm) whose fine
    ends more than 0.3 mm below the run's entry fine while decreasing; the literal list is unchanged."""
    n = 80
    d12, fine = np.full(n, 0.02), np.full(n, 0.03)
    d12[41:56] = 0.005                                                  # run D (rows 50..55): inside the zone
    fine[50:56] = [0.003, 0.0025, 0.0023, 0.0025, 0.0024, 0.0028]       # entry 3 mm; never below 0.3 mm
    d12[60], d12[61:70] = 0.010, 0.008                                  # run E starts outside the zone
    fine[60:70] = np.linspace(0.03, 0.0002, 10)                         # 30 mm -> 0.2 mm, decreasing
    events = [{"event": "harness_version", "step": 0, "v9_flags": ["F7"]},
              f7ev("v9_f7_allowed", 52, kind="coast", d_now=0.005), f7seg(51, 55), f7seg(61, 69)]
    out = vm.self_collision_metrics(events, d12, fine)
    assert [(r["step"], r["first"], r["fine_entry_m"], r["fine_after_m"], r["kind"])
            for r in out["fine_entry_low_rows"]] == [(50, 51, 0.003, 0.0025, "unlogged"),
                                                     (51, 51, 0.003, 0.0023, "unlogged"),
                                                     (53, 51, 0.003, 0.0024, "unlogged")]
    assert out["fine_entry_low_decreasing"] == 3                       # run E is outside the zone at entry
    assert [r["step"] for r in out["fine_low_rows"]] == [68]           # literal: only run E's last step (< 0.3 mm)
    assert out["fine_low_decreasing"] == 1
    ctl = vm.self_collision_metrics([seg_end(55, 5, "arrived", "move_relative", None)], d12, fine)
    assert (ctl["fine_entry_low_decreasing"], [r["kind"] for r in ctl["fine_entry_low_rows"]]) == (
        3, ["no_f7"] * 3)


def test_self_collision_transit_band_reports():
    d12 = np.full(40, 0.02)
    d12[12:14] = 0.003
    events = [exec_timed("t", 10, 20, "done"), exec_timed("u", 21, 30, "done"),
              {"event": "v9_f7_transit", "step": 30, "decision": "info", "measured_end_d": 0.0035},
              f7ev("v9_f7_stopped", 31, kind="entered_band", actions=3)]
    out = vm.self_collision_metrics(events, d12, np.full(40, 0.03), f7_on=True)
    assert [(r["request_id"], r["min_step"]) for r in out["transit_band_rows"]] == [("t", 12)]
    assert (out["f7_transit_end_below_band"], out["entered_band_stops"], out["transit_end_below_band_hdf5"]) == (1, 1, 0)


def test_pinned_start_outcomes_hdf5_view():
    """G4a on the HDF5 view (F9 off): m0 = min(margin(T.q[0]), margin(q_init)); (i) k=1 joint_limit stops whose binding
    joint is pinned; (ii) pinned starts ending != done within 5 checks, plus v9_f9_start_stop grace_expired."""
    q9 = np.zeros((80, 9))
    q9[10, 5] = 0.995                                                       # q_init of 'a': J6 pinned (5 mrad)
    plans = {"b": {"q0": q7_at(2, -0.996)}, "c": {"q0": q7_at(4, 0.997)}, "d": {"q0": q7_at(1, 0.999)},
             "e": {"q0": np.zeros(7)}}
    events = [exec_timed("a", 11, 14, "guard_stop", group="joint_limit", step=1, stop_q=list(q7_at(6, 0.996)) + [0, 0]),
              exec_timed("b", 21, 30, "done"),
              exec_timed("c", 41, 47, "tube_exit", stop_q=[0.0] * 9, step=4),             # stop 44: 4 checks
              exec_timed("d", 51, 60, "guard_stop", group="arm", stop_q=[0.0] * 9, step=7),  # stop 57: 7 checks
              exec_timed("e", 61, 64, "guard_stop", group="joint_limit", step=1,
                         stop_q=list(q7_at(3, 0.998)) + [0, 0]),                          # J3 binds, not pinned
              {"event": "v9_f9_start_stop", "step": 70, "request_id": "f", "reason": "grace_expired", "k1": 5},
              {"event": "v9_f9_start_stop", "step": 14, "request_id": "a", "reason": "grace_expired", "k1": 1},
              {"event": "v9_f9_start_stop", "step": 75, "request_id": "g", "reason": "self_clearance", "k1": 1}]
    out = vm.pinned_start_outcomes(events, q9, plans, LIM, f9_on=False)
    assert (out["executions"], out["pinned_starts"], out["plans_missing"]) == (5, 4, 1)
    assert (out["k1_joint_limit_stops"], out["k1_pinned_stops"]) == (2, 1)
    assert [(r["request_id"], r["joint"], r["binding_pinned"]) for r in out["k1_rows"]] == [("a", 6, True),
                                                                                           ("e", 3, False)]
    assert [r["request_id"] for r in out["outcome_rows"]] == ["a", "c", "f"] and out["outcomes"] == 3
    assert out["outcomes_by_status"] == {"guard_stop": 1, "tube_exit": 1, "grace_expired": 1}
    assert out["grace_expired"] == 2 and [r["request_id"] for r in out["f9_self_clearance_start_stops"]] == ["g"]


def test_pinned_start_outcomes_f9_counter_n():
    """F9's start stops carry the check counter `n` (PLAN 1.3, the built StepGuard; live/f8f9_tooling_check): the
    v9_f9_start_stop rows of pinned_start_outcomes (grace_expired outcomes of an uncounted request, self_clearance
    listings) keep `k1` (None with the built code) and add `n` (new key); counts unchanged."""
    events = [{"event": "v9_f9_start_stop", "step": 70, "request_id": "f", "reason": "grace_expired", "n": 5,
               "decision": "stopped", "joint": 5},
              {"event": "v9_f9_start_stop", "step": 75, "request_id": "g", "reason": "self_clearance", "n": 2,
               "decision": "stopped", "joint": 6}]
    out = vm.pinned_start_outcomes(events, np.zeros((80, 9)), {}, LIM, f9_on=True)
    assert out["outcomes"] == 1 and out["grace_expired"] == 1
    (row,) = out["outcome_rows"]
    assert (row["request_id"], row["n"], row["k1"], row["status"], row["joint"]) == ("f", 5, None, "grace_expired", 5)
    (sc,) = out["f9_self_clearance_start_stops"]
    assert (sc["request_id"], sc["n"], sc["k1"]) == ("g", 2, None)


def test_wrist_pin_metrics():
    """F9 test 21 (F9_DESIGN): on synthetic events the generalised incident clustering (contact plus transit stops,
    J5-J7, gap 30, >= 3) and the k=1 pinned-start counter (F9 fields and the HDF5 fallback) match the hand count, and
    j5_metrics' output is unchanged."""
    mr = dict(skill="move_relative", gripper=None)

    def jl(step, joint, n=1):
        return seg_end(step, n, "joint_limit", joint=joint, **mr)

    def transit_jl(rid, stop, joint, **info):
        return exec_timed(rid, stop - 1, stop + 3, "guard_stop", group="joint_limit", step=2,
                          stop_q=list(q7_at(joint, 0.999)) + [0, 0], **info)
    events = [jl(100, 5), jl(110, 5, 0), jl(125, 5), transit_jl("t1", 150, 5),   # J5: 4 stops, gaps <= 30
              transit_jl("t2", 300, 6), transit_jl("t3", 320, 6), jl(400, 6),   # J6: 2 + 1
              jl(500, 7), jl(520, 7), jl(545, 7),                               # J7: 3
              jl(700, 5), jl(731, 5),                                           # J5: gap 31 splits
              exec_timed("t4", 800, 805, "guard_stop", group="joint_limit", step=2,
                         stop_q=list(q7_at(2, 0.999)) + [0, 0])]               # J2: not a wrist stop
    events.sort(key=lambda e: e["step"])
    q9 = np.zeros((900, 9))
    q9[99:101, 4] = 0.999                                    # J5 at its upper limit before and after step 100
    actions = np.zeros((900, 8))
    actions[99, 4] = 0.990                                   # the command stood 9 mrad inward
    out = vm.wrist_pin_metrics(events, q9, actions, LIM, f9_on=False)
    assert [(r["joint"], r["first"], r["last"], r["stops"], r["deadlock"]) for r in out["incidents"]] == [
        (5, 100, 150, 4, True), (5, 700, 700, 1, False), (5, 731, 731, 1, False),
        (6, 300, 320, 2, False), (6, 400, 400, 1, False), (7, 500, 545, 3, True)]
    assert out["deadlocks_by_joint"] == {"5": 1, "6": 0, "7": 1}
    assert (out["j5_j6_deadlocks"], out["j7_deadlocks"], out["stops"]) == (1, 1, 12)
    assert out["stops_by_source"] == {"contact": 9, "transit": 3} and out["incidents"][3]["transit_only"]
    first = out["stop_rows"][0]
    assert first["step"] == 100 and first["evidence"] == {"applied_inward_mrad": 9.0, "gain_mrad": 0.0, "load": True}
    assert out["incidents"][0]["load_evidence"] == 1
    # j5_metrics unchanged: contact J5 ends only (100, 110, 125 | 700 | 731), joint_limit ends of every joint
    legacy = vm.j5_metrics(events)
    assert legacy == {"joint_limit_stops": 9, "by_joint": {"5": 5, "6": 1, "7": 3}, "j5_stops": 5, "incidents": 3,
                      "multi_stop_incidents": 1, "deadlock_incidents": 1, "incident_sizes": [3, 1, 1],
                      "incident_steps": [[100, 125], [700, 700], [731, 731]]}
    assert out["legacy_j5_deadlocks"] == 1
    # the k = 1 pinned-start counter: F9 fields when F9 is on, the HDF5 view otherwise (one each by hand)
    k1 = [exec_timed("p", 11, 14, "guard_stop", group="joint_limit", step=1, stop_q=list(q7_at(6, 0.996)) + [0, 0])]
    q9k = np.zeros((20, 9))
    q9k[10, 5] = 0.995
    assert vm.pinned_start_outcomes(k1, q9k, {}, LIM, f9_on=False)["k1_pinned_stops"] == 1
    assert vm.pinned_start_outcomes(k1, np.zeros((20, 9)), {}, LIM, f9_on=False)["k1_pinned_stops"] == 0
    f9 = [exec_timed("p", 11, 14, "guard_stop", group="joint_limit", step=1, joint=6, start_margin_rad=0.004,
                     pinned_start=True, stop_q=[0.0] * 9),
          exec_timed("q", 21, 24, "guard_stop", group="joint_limit", step=1, joint=6, start_margin_rad=0.02,
                     pinned_start=False, stop_q=list(q7_at(6, 0.999)) + [0, 0])]
    res = vm.pinned_start_outcomes(f9, np.zeros((30, 9)), {}, LIM, f9_on=True)
    assert [(r["joint"], r["binding_pinned"], r["source"]) for r in res["k1_rows"]] == [(6, True, "f9"),
                                                                                       (6, False, "f9")]
    assert res["k1_pinned_stops"] == 1 and res["f9_field_disagreements"] == 1   # 'p': the HDF5 view saw no pin


def test_zone_stop_metrics_census_rules_grace_and_f8():
    def stop(rid, first, last, group="payload", q=(0.5, 0.0, 0.2)):
        return exec_timed(rid, first, last, "guard_stop", group=group, stop_q=list(q) + [0.0] * 6, step=2,
                          clearance=0.001, need=0.002)

    def defect(rid, step, explanation="geometry_disagreement"):
        return {"event": "guard_defect", "step": step, "request_id": rid, "kind": "guard_stop",
                "explanation": explanation}
    far, near = np.array([0.9, 0.0, 0.2]), np.array([0.5, 0.0, 0.23])
    plans = {"z1": {"p0": near, "p1": far}, "z2": {"p0": far, "p1": far}, "z3": {"p0": far, "p1": near},
             "z4": {"p0": near, "p1": far}, "z5": {"p0": near, "p1": near}}
    events = [{"event": "v9_f9_start_relief", "step": 10, "request_id": "z1", "decision": "allowed"},
              stop("z1", 10, 16), defect("z1", 16),                     # near start, stop 13: 4 checks -> PE-12 grace
              stop("z2", 20, 30), defect("z2", 30),                     # far from both ends
              stop("z3", 40, 50), defect("z3", 50, "tracking"),         # near the end, not geometry
              stop("z4", 60, 70), defect("z4", 70),                     # zone stop
              stop("z5", 80, 84, group="joint_limit"),                  # joint limit: not a zone stop
              exec_timed("z6", 90, 99, "done"),
              {"event": "v9_f8_relief", "step": 5, "decision": "relieved", "request_id": "x", "anchor_c": 0.002},
              {"event": "v9_f8_relief", "step": 6, "decision": "relieved", "request_id": "y", "anchor_c": -0.001},
              {"event": "v9_f8_relief", "step": 7, "decision": "relieved", "request_id": "w", "anchor_c": None},
              {"event": "v9_f8_zone_stop", "step": 70, "decision": "stopped", "request_id": "z4"}]
    out = vm.zone_stop_metrics(events, plans, site_fn=lambda q7: np.asarray(q7[:3], float))
    assert (out["exec_timed"], out["guard_stops"], out["geometry_disagreement"]) == (6, 4, 3)
    assert (out["zone_stops_with_grace"], out["grace_rows"], out["zone_stops"]) == (2, 1, 1)
    assert out["rate"] == pytest.approx(1 / 6) and out["rate_with_grace"] == pytest.approx(2 / 6)
    assert [(r["request_id"], r["near_start"], r["pe12_grace"]) for r in out["rows"]] == [("z1", True, True),
                                                                                          ("z4", True, False)]
    assert (out["f8_on"], out["f8_relief"], out["f8_zone_stop"], out["zone_stops_without_f8_event"]) == (True, 3, 1, 1)
    assert (out["f8_relief_c_pos"], out["f8_relief_c_nonpos"], out["f8_relief_c_unknown"]) == (1, 1, 1)
    assert [r["request_id"] for r in out["f8_relief_c_pos_rows"]] == ["x"]
    assert vm.zone_stop_metrics(events[1:3], {})["unclassified"] == 1          # no archived plan: not classified


def test_zone_stop_metrics_uses_the_grip_site_fk():
    rm = vm.robot_model()
    q = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8])
    site = rm.site_pose(rm.full_q(q[None]))[1][0]
    plans = {"r": {"p0": site + [0.0, 0.0, 0.049], "p1": site + [0.3, 0.0, 0.0]}}
    events = [exec_timed("r", 10, 15, "guard_stop", group="arm", stop_q=list(q) + [0, 0], step=2),
              {"event": "guard_defect", "step": 15, "request_id": "r", "kind": "guard_stop",
               "explanation": "geometry_disagreement"}]
    assert vm.zone_stop_metrics(events, plans)["zone_stops"] == 1
    plans["r"]["p0"] = site + [0.0, 0.0, 0.051]
    assert vm.zone_stop_metrics(events, plans)["zone_stops"] == 0


def test_trace_refusal_rates():
    def rq(i, mode, **kw):
        return {"event": "trace_request", "step": 1, "id": i, "mode": mode, **kw}

    def rs(i, result):
        return {"event": "trace_result", "step": 1, "id": i, "result": result}
    events = [rq("a", "straight"), rs("a", "certified"), rq("b", "straight"), rs("b", "no_path"),
              rq("c", "trace"), rs("c", "not_certifiable"), rq("d", "v0"), rs("d", "certified"),
              rq("e", "trace", tier=2), rs("e", "certified"), rq("f", "straight"),
              {"event": "v9_f8_look_rule", "step": 2, "decision": "relabelled"},
              {"event": "v9_f7_trace", "step": 3, "decision": "stopped", "refused": 2, "result": "no_path"},
              {"event": "v9_f7_trace", "step": 4, "decision": "escalated", "refused": 1, "result": "certified",
               "rerouted": True},
              {"event": "v9_f8_arm_end_floor", "step": 5, "decision": "relieved", "out_of_map_kept": True},
              {"event": "v9_f8_arm_end_floor", "step": 6, "decision": "relieved", "out_of_map_kept": False}]
    out = vm.trace_refusal_rates(events)
    assert out["straight"] == {"requests": 2, "certified": 1, "U": 0.5, "results": {"certified": 1, "no_path": 1}}
    assert out["trace"] == {"requests": 2, "certified": 1, "U": 0.5,
                            "results": {"not_certifiable": 1, "certified": 1}}
    assert (out["tier2_excluded"], out["unpaired"], out["f8_look_rule"]) == (1, 1, 1)
    assert (out["f7_trace_refused_uncertified"], out["f7_trace_rerouted"]) == (1, 1)
    assert (out["f8_arm_end_floor_outside_map"], out["f8_arm_end_floor_inside_map"]) == (1, 1)


def test_chassis_events_count_any_switch_event_by_decision():
    events = [f7ev("v9_f7_allowed", 1, kind="coast"), f7ev("v9_f7_allowed", 2, kind="momentum"),
              f7ev("v9_f7_brake_scaled", 3, kind="momentum"), {"event": "v9_f9_new_thing", "step": 4},
              {"event": "v9_switch_log_error", "step": 5, "name": "x", "error": "boom"},
              {"event": "v9_f5_release", "step": 6, "decision": "relieved"}, {"event": "exec_timed", "step": 7}]
    assert vm.chassis_events(events) == {"v9_f7_allowed": {"allowed": 2}, "v9_f7_brake_scaled": {"scaled": 1},
                                         "v9_f9_new_thing": {"None": 1}, "v9_switch_log_error": {"None": 1}}
    assert vm.chassis_flags(events) == {"F7": True, "F8": False, "F9": True}
    assert vm.chassis_flags([{"event": "harness_version", "step": 0, "v9_flags": ["F8"]}])["F8"] is True


def _carry_scene(n=60, a_row=10, b_row=40, slip=0.0, spin=0.0, finger=0.3, pivot=False):
    """EE pose rows and an object held 10 cm below the EE origin from a_row to b_row: the EE translates 2 mm per row
    along x and turns about z (0.01 rad per row); slip / spin add a drift of the object in the EE frame (m / rad at
    b_row); pivot: the EE origin stays and only turns (0.02 rad per row)."""
    ee_p, yaw = np.zeros((n, 3)), np.zeros(n)
    for r in range(n):
        k = min(max(r - a_row, 0), b_row - a_row)
        yaw[r] = (0.02 if pivot else 0.01) * k
        ee_p[r] = [0.4 + (0.0 if pivot else 0.002 * k), 0.0, 0.3]
    ee_q = np.c_[np.cos(yaw / 2), np.zeros(n), np.zeros(n), np.sin(yaw / 2)]
    R = vm.quat_wxyz_to_mats(ee_q)
    pose = np.zeros((n, 7))
    for r in range(n):
        frac = min(max(r - a_row, 0), b_row - a_row) / (b_row - a_row)
        local = np.array([0.1 if pivot else 0.0, slip * frac, -0.1])
        pose[r, :3] = ee_p[r] + R[r] @ local
        oyaw = yaw[r] + spin * frac
        pose[r, 3:] = [np.cos(oyaw / 2), 0, 0, np.sin(oyaw / 2)]
    return pose, ee_p, ee_q, np.full(n, finger)


def test_hdf5_carried_tests_each_condition():
    a, s = 11, 41                                                     # official steps: rows 10 .. 40
    assert vm.hdf5_carried(*_carry_scene(), a, s)["carried"] is True
    assert vm.hdf5_carried(*_carry_scene(slip=0.015), a, s)["reason"] == "position"
    assert vm.hdf5_carried(*_carry_scene(slip=0.009), a, s)["carried"] is True
    assert vm.hdf5_carried(*_carry_scene(spin=0.2), a, s)["reason"] == "rotation"
    pose, ee_p, ee_q, finger = _carry_scene()
    finger[25] = 0.01
    assert vm.hdf5_carried(pose, ee_p, ee_q, finger, a, s)["reason"] == "finger"
    assert vm.hdf5_carried(pose, ee_p, ee_q, finger, a, 25)["carried"] is True            # row 25 outside [10, 23]
    out = vm.hdf5_carried(*_carry_scene(pivot=True), a, s)                # carried by a turn about the EE origin
    assert out["reason"] == "ee_share" and out["ee_disp_m"] == 0.0 and out["obj_disp_m"] > 0.05
    assert vm.hdf5_carried(*_carry_scene(), 0, s)["reason"] == "rows_out_of_range"


def test_carried_collisions_exclude_carried_target_bumps_and_report_gho_grasps():
    """G6a (H): a target bump RoboLab's grab state missed (no grab logged: grip below its threshold, M-1) is excluded
    when the HDF5 shows the hand carried it; H+ (report-only) also drops the GHO that started that carry."""
    n = 400
    pose, vel = _carry(n)                                           # mug moves over rows 165 .. 181 (steps 166 .. 182)
    ee_p = pose[:, :3] + [0.0, 0.0, 0.1]
    ee_q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    log = [log_event(150, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'mug'"), _bump(182, "mug"),
           log_event(300, "GRIPPER_HIT_OBJECT", "Gripper hit object: 'bowl'")]
    targets = frozenset({"mug"})
    col = vm.collision_metrics(log, targets=targets, motions={"mug": vm.motion_windows(pose, vel)})
    assert (col["own_transport_excluded"], col["own_transport_filtered"]) == (0, 3)   # no grab logged
    objects = {"mug": {"root_pose": pose, "root_velocity": vel}}
    out = vm.carried_collisions(col, objects, ee_p, ee_q, np.full(n, 0.3), targets)
    assert (out["carried_excluded"], out["own_transport_or_carried_filtered"]) == (1, 2)
    assert (out["carried_grasp_excluded"], out["own_transport_or_carried_grasp_filtered"]) == (1, 1)
    assert out["carried_events"][0]["motion_start"] == 166 and out["carried_grasp_events"][0]["step"] == 150
    pushed = vm.carried_collisions(col, objects, np.tile([0.4, 0.0, 0.3], (n, 1)), ee_q, np.full(n, 0.3), targets)
    assert (pushed["carried_excluded"], pushed["own_transport_or_carried_filtered"]) == (0, 3)   # hand did not move
    gone = vm.carried_collisions(col, {}, ee_p, ee_q, np.full(n, 0.3), targets)
    assert (gone["carried_unevaluated"], gone["own_transport_or_carried_filtered"]) == (1, 3)
    e1, e2 = episode("WhiteMugInCenterOfTableTask"), episode("WhiteMugInCenterOfTableTask", ep=1)
    e1["collisions"] = dict(col, **out)
    e2["collisions"] = dict(col, **pushed)
    tot = vm.summarize([e1, e2])["collisions"]
    assert (tot["own_transport_or_carried_filtered"], tot["own_transport_or_carried_filtered_mean"]) == (5, 2.5)
    assert tot["carried_excluded"] == 1 and [r["episode"] for r in tot["carried_events"]] == [0]
    assert tot["own_transport_or_carried_grasp_filtered_mean"] == 2.0
    assert vm.summarize([episode("A")])["collisions"]["own_transport_or_carried_filtered_mean"] is None


def test_conditional_binomial_one_sided():
    assert vm.conditional_binomial_one_sided(0, 10, 4, 10) == pytest.approx(1 / 16)
    assert vm.conditional_binomial_one_sided(1, 10, 1, 10) == pytest.approx(3 / 4)
    assert vm.conditional_binomial_one_sided(2, 100, 23, 302) == pytest.approx(
        sum(__import__("math").comb(25, x) * (100 / 402) ** x * (302 / 402) ** (25 - x) for x in range(3)))
    assert vm.conditional_binomial_one_sided(0, 10, 0, 10) == 1.0


def _strip_new(obj):
    """compare / run output minus the chassis keys: what a build without the chassis metrics writes."""
    new = {"chassis", *vm.carried_totals([]).keys()}
    if isinstance(obj, dict):
        return {k: _strip_new(v) for k, v in obj.items() if k not in new}
    if isinstance(obj, list):
        return [_strip_new(v) for v in obj]
    return obj


def test_chassis_wiring_adds_new_keys_only(tmp_path):
    t0, c0 = make_ot_run(tmp_path / "t0", 0), make_ot_run(tmp_path / "c0", 0, stop=190)
    res = vm.run_metrics(t0, workers=1, trace_archive=False, audit=False)
    ch = res["episodes"][0]["chassis"]
    assert ch["errors"] == [] and ch["init_from_row0"] is True and ch["flags"] == {"F7": False, "F8": False,
                                                                                  "F9": False}
    assert res["totals"]["chassis"]["episodes"] == 1 and res["totals"]["chassis"]["errors"] == []
    assert res["totals"]["chassis"]["self_collision"]["contact_runs"] == 2
    off = vm.run_metrics(t0, workers=1, trace_archive=False, audit=False, chassis=False)
    assert "chassis" not in off["episodes"][0] and off["totals"]["chassis"] is None
    assert _strip_new(res) == _strip_new(off)
    outs = {}
    for name, extra in (("on", []), ("off", ["--no-chassis"])):
        outs[name] = tmp_path / name
        assert vm.main(["compare", "--control", str(c0), "--treatment", str(t0), "--workers", "1", "--no-trace-archive",
                        "--no-audit", "--no-f2-paired", "--out", str(outs[name]), *extra]) == 0
    on, off = (json.loads((outs[k] / "compare.json").read_text()) for k in ("on", "off"))
    assert on["chassis"]["G5a"]["p_one_sided"] == 1.0 and off["chassis"] is None
    assert set(on["chassis"]["G5a"]["control"]) == set(on["chassis"]["G5a"]["treatment"])
    assert _strip_new(on) == _strip_new(off)
    assert (outs["on"] / "compare.md").read_text() == (outs["off"] / "compare.md").read_text()
    assert (outs["on"] / "chassis.md").read_text().startswith("# v9 chassis metrics")
    assert not (outs["off"] / "chassis.md").exists()
