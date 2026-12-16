#!/usr/bin/env python3
"""ReHAM evaluation metrics, paired comparisons, and offline carried-target collision filtering.

Modes:
  run RUN [--out DIR]                       metrics of one run directory (scripts/launch_robolab_eval.py layout)
  compare --control A.. --treatment B..     paired gate statistics; each argument is a run directory or a
                                            metrics.json written by `run`; pairs by (task, seed, episode)
  vs-baseline --treatment B..               compare against a baseline run, restricted to the treatment's tasks
  vs-v8 --treatment B..                     alias of vs-baseline (kept for backward compatibility)
  validate-v8                               recompute the v8 run and check every plan number (expected vs got)

Everything is computed offline from a sealed run: merged official results and logs, HDF5, events.jsonl, the
archived model requests and the TRACE archive. Each definition reproduces the v8 review's evidence scripts
(archived review evidence scripts); the script named in each helper's docstring is the reference.
Simulator truth (official logs, HDF5) is used here only for scoring, never by the harness.
"""
from __future__ import annotations

import os

if __name__ == "__main__":  # CPU-only analysis; keep pool workers to one BLAS thread each
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_key, "1")

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import importlib.util
import json
from math import comb, lcm, sqrt
from pathlib import Path
import pickle
import re
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
V8_RUN = ROOT / "runs" / "robolab120_baseline_seed0"
METADATA = ROOT / "third_party" / "RoboLab" / "robolab" / "tasks" / "_metadata" / "task_metadata.json"
CONTROL_HZ = 15

# HDF5 ee_pose (position, wxyz) -> open grip site: R @ [0.1301, 0, 0] (numbers/notes.md: matches the logged
# segment poses to 0.0003 mm). Event step s is HDF5 row s - 1.
SITE_OFFSET = np.array([0.1301, 0.0, 0.0])

# Plan §3: fixed 20-task M1/M2 set (repr12 + 2 more J5 tasks + 6 named mechanism tasks) and the gate4 tasks.
M1_TASKS = (
    "BananaInBowlTask", "FoodPackingByColorTask", "JugsOnShelfTask", "KeyboardOutOfBinTask", "MarkerInMugTask",
    "MustardAboveRaisinTask", "OneBottleOnShelfTask", "PickGlassesTask", "ReorientJugTask", "ReorientRedMugTask",
    "SpoonInMugTask", "Stack3RubiksCubeTask", "StackWhiteMugsTask", "PutTwoMugsOnShelfTask",
    "TakeMugsOffOfShelfTask", "BagelsOnPlateTask", "RubiksCubeBehindBowlTask", "WhiteMugInCenterOfTableTask",
    "FoodPacking1CansTask", "WoodSpatulaToBowlTask",
)
GATE4_TASKS = ("PickGlassesTask", "ReorientJugTask", "SpoonInMugTask", "Stack3RubiksCubeTask")

# ---- metric definitions (frozen with M0) ----
COLLISION_EVENTS = ("GRIPPER_HIT_OBJECT", "OBJECT_BUMPED")
GRASP_WINDOW_STEPS = 3  # a GRIPPER_HIT_OBJECT within +-3 steps of a grab of the same object is a grasp contact
UNMOVED_Q_RET_RAD = 0.02  # finger joint at the close's return row ...
UNMOVED_LATER_RAD = 0.05  # ... and later finger motion above this ...
UNMOVED_LATER_ROWS = 40  # ... within rows [s1 - 1, s1 + 40) (close_onset.py)
F0_DG_MOVE_MM = 1.5  # informational only: F0's own 'moved' threshold (plan §2.0)
# M1 premature close (round 2, notes2/f0v2.md §7): a stable_gap return followed by more finger closing than
# PREMATURE_LATER_RAD within the next PREMATURE_ROWS control steps (rows [s1 - 1, s1 + 5)) or before the next segment
# moves the hand (rows [s1 - 1, start step of the next moving segment)), at most UNMOVED_LATER_ROWS rows; an unmoved
# stable_gap return (old HDF5 view) always counts. Covers the unmoved returns and the re-pinned ones (fingers moved a
# little, then held open by the support).
PREMATURE_LATER_RAD = 0.05
PREMATURE_ROWS = 5
NON_MOVING_SKILLS = ("set_gripper", "wait")  # segments that do not move the hand
J5_JOINT = 5  # result["joint"] is 1-based (v3_trace.py), so 5 is panda_joint5
J5_INCIDENT_GAP_STEPS = 30  # J5 stops more than 30 steps apart start a new incident (moduleB/notes.md)
ENVELOPE_REJECT = "target_exceeds_profile_envelope"
MIN_PATH_FOR_RATE_M = 0.01  # per-path s/m medians skip executions shorter than 1 cm
# round 3 (diagnostics/v9_m0_20261208/notes2/fixes.md §2)
HOLDING_GAP_MM = 2.0  # F2's holding rule (v3_trace._contact): an attached object, or a close command with the fingers
#                       stopped above 2 mm; else the hand is empty
F0_SCOPE_H_RET_MM = -1.0  # premature closes in F0's scope: fingertips at the return not below their entry height by more
#                           than half F0's 2 mm clearance (close_gate.CloseMotionGate.at_entry_height; notes2/f0v2.md)
THIN_CLOSE_MM = 4.0  # report-only: set_gripper(close) returns at or below 4 mm (F4's thin class and droid_sim's band)
TRUTH_OBB_TOL_M = 0.003  # truth: grip site inside an object's OBB grown by 3 mm (presmoke_review thin_close_check.py)
TRUTH_LIFT_M = 0.02  # truth: a lift = the grip site 2 cm above its height at the return ...
TRUTH_LIFT_ROWS = 150  # ... within 150 rows (10 s) and before the next set_gripper(open) starts ...
TRUTH_FOLLOW = 0.5  # ... held = an object around the site at the return rose by >= half the hand's rise at that row
JL_LOAD_DEMAND_RAD = 0.005  # joint_limit stop held by an external load: its command sat >= 5 mrad (2 N*m at kp 400)
JL_MOVED_RAD = 1e-4  # further inside than the joint and the step moved it inward by <= 0.1 mrad (F5's release floor);
#                      v8: 12-80 mrad on the 30 load-held J5 steps, 0-2.6 mrad on the 12 dead-zone steps (notes/f35.md)
JL_RECOVERED_RAD = 0.002  # a joint-limit incident ends when the joint's margin exceeds 2 mrad (F5 near_limit_rad)
STAGE_FAILURE_REASONS = ("grip_lost", "gap_rise")  # transit ends raised out of run_timed (no exec_timed before round 3)
# Rev 6.3 (diagnostics/v9_m0_20261208/notes3/rev6_3_design.md §2), report-only unless stated: no existing number changes
PROBE_RISE_MM = 2.0  # probe criterion: within the first 2 mm of measured hand rise of the next moving segment ...
PROBE_DROP_MM = 1.5  # ... the finger gap drops >= 1.5 mm (the Rev 6.3 F0 probe's probe_rise_m = c, probe_drop_m = dg_move)
F2_L_CAP_M = 0.006  # config.F2Params.L_cap_m: L_free = clip(F_impact / K3, L_floor, L_cap) sits at this 6 mm cap exactly
#                     when K3 <= F_impact / L_cap = 40 N / 6 mm = 6.67 kN/m (v9_f2_contact field L_free_med_m)

# ---- gate thresholds (plan §3) ----
M1_NET_MIN = 4
M1_STANDOFF_REJECT_LT = 0.05
M1_TRACE_S_PER_M_RATIO_MAX = 0.60  # "每米 TRACE 巡航耗时缩减 >= 40%"
M1_CONTACT_SPEED_RATIO_MIN = 1.10
COLLISION_MARGIN = 0.20
HOLD_DRIFT_LT_MM = 3.0
M2_NET_MIN = 8
ALPHA = 0.05
M2_TOKEN_RATIO_LT = 1.08
M2_BELOW_M1_MAX = 2
M3_SUCCESS_MIN = 72
M3_TASKS = 120
M3_COLLISION_FILTERED_MAX = 0.742  # v8 0.542 + 0.20 (Rev 6.5: reported beside the own-transport gate below)
M3_COLLISION_RAW_REF = 1.042  # v8 0.842 + 0.20 (reported, not a gate)
# ---- Rev 6.5 own-transport collision filter (plan Rev 6.5 decision 2; the user approved the leans on 2026-12-09;
#      written before any rerun data; diagnostics/v9_m1_20261209/rev65/notes_ot.md) ----
TASK_TARGETS_JSON = ROOT / "scripts" / "task_targets.json"  # built by scripts/task_targets.py
BUMP_SPEED_MPS = 0.05  # RoboLab EventTracker velocity_threshold: an object moves while |root linear velocity| > 0.05
BUMP_MIN_M = 0.05  # bump_threshold: on stopping, 0.05 <= displacement from the start position < 0.50 m = OBJECT_BUMPED
BUMP_MOVE_M = 0.50  # move_threshold: >= 0.50 m = OBJECT_MOVED
# archived v8 run, 120 episodes, computed with this code on 2026-12-09 before any rerun data
# (rev65/v8_baseline/metrics.json): grasp-filtered 65 - 16 own transport = 49 (0 replay unmatched)
V8_OT_FILTERED = 49
V8_OT_EXCLUDED = 16
V8_OT_FILTERED_MEAN = V8_OT_FILTERED / M3_TASKS  # 0.4083 per episode (official grasp-filtered 0.542)
M3_COLLISION_OT_MAX = V8_OT_FILTERED_MEAN + COLLISION_MARGIN  # Rev 6.5 M3 gate: 0.6083 (official: 0.742)
# ---- Rev 6.4 M1 gates (plan Rev 6.4 变更摘要 2, 5, 6, 7; the user adopted all six leans on 2026-12-09) ----
M1_LEAN_PAIRS = len(M1_TASKS)  # lean M1: the 20 M1 tasks x seed 0 against the archived v8 seed 0 (20 pairs)
M1_LEAN_NET_MIN = 2  # +4 net wins per 60 pairs (6.7 pt) on 20 pairs = 1.33, rounded up
M1_F2_PAIRED_RATIO_MIN = 1.0  # decision 5 (construction Rev 6.4.1): mean over v9's moves of T_v8 model / T_v9 measured
J5_DEADLOCK_MIN_STOPS = 3  # decision 6: a J5 deadlock = an incident (J5 stops <= 30 steps apart) of >= 3 stops


# =============================================================================================== statistics
def mcnemar_one_sided(b: int, c: int) -> float:
    """Exact one-sided McNemar: P(Bin(b + c, 1/2) >= b); b = treatment-only successes, c = control-only."""
    n = b + c
    if n == 0:
        return 1.0
    return float(Fraction(sum(comb(n, i) for i in range(b, n + 1)), 2 ** n))


def fisher_one_sided(k_t: int, n_t: int, k_c: int, n_c: int) -> float:
    """Exact one-sided Fisher test that the treatment rate is higher (scipy fisher_exact 'greater' on
    [[k_t, n_t - k_t], [k_c, n_c - k_c]]): hypergeometric P(X >= k_t)."""
    total, succ = n_t + n_c, k_t + k_c
    num = sum(comb(succ, x) * comb(total - succ, n_t - x) for x in range(k_t, min(n_t, succ) + 1))
    return float(Fraction(num, comb(total, n_t)))


def paired_permutation_one_sided(diffs) -> float:
    """Exact one-sided sign-flip test of sum(diffs) > 0 over clusters (plan §3: N tasks, d_i = per-task success-rate
    difference in [-1, 1]). Exact rational arithmetic; the null distribution is built by convolution, so any N works.
    Returns #{sign vectors s: sum(s_i |d_i|) >= sum(d_i)} / 2^m over the m nonzero d_i."""
    fr = [Fraction(d) for d in diffs]
    observed = sum(fr, Fraction(0))
    mags = [abs(d) for d in fr if d != 0]
    if not mags:
        return 1.0
    scale = 1
    for d in mags + [observed]:
        scale = lcm(scale, d.denominator)
    ints = [int(d * scale) for d in mags]
    target = int(observed * scale)
    dist = {0: 1}
    for a in ints:
        new = defaultdict(int)
        for s, cnt in dist.items():
            new[s + a] += cnt
            new[s - a] += cnt
        dist = new
    return float(Fraction(sum(cnt for s, cnt in dist.items() if s >= target), 2 ** len(ints)))


def mean_sd(values):
    """Mean, population SD (the plan's 1.245) and sample SD."""
    values = list(values)
    if not values:
        return None, None, None
    pop = statistics.pstdev(values)
    return statistics.fmean(values), pop, (statistics.stdev(values) if len(values) > 1 else None)


# =============================================================================================== io helpers
def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def task_horizons():
    if not METADATA.is_file():
        return {}
    rows = read_json(METADATA)
    return {r["task_name"]: round(float(r["episode_s"]) * CONTROL_HZ) for r in rows
            if r["filename"].startswith("benchmark/")}


def chosen_candidate(event):
    """The candidate a segment ran: result['candidate'] (0 if missing), clamped to the list (speed_split.py)."""
    cands = event["segment"]["candidates"]
    idx = (event.get("result") or {}).get("candidate") or 0
    return cands[min(idx, len(cands) - 1)]


def quat_wxyz_to_mats(Q):
    Q = np.asarray(Q, float)
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    w, x, y, z = Q.T
    R = np.empty((len(Q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def site_step_lengths(position, orientation_wxyz):
    """step_len[k] = grip-site displacement from HDF5 row k-1 to row k (step_len[0] = 0), i.e. the move made by
    env step k + 1. A segment of n actions ending at event step s covers step_len[s-n:s]."""
    site = np.asarray(position, float) + np.einsum("kij,j->ki", quat_wxyz_to_mats(orientation_wxyz), SITE_OFFSET)
    return np.r_[0.0, np.linalg.norm(np.diff(site, axis=0), axis=1)]


# =============================================================================================== per-episode metrics
_QUOTED = re.compile(r"'([^']+)'")
_GRABBED = re.compile(r"object_grabbed\(object=([A-Za-z0-9_]+)\)")


def collision_metrics(log_events, window=GRASP_WINDOW_STEPS, targets=None, motions=None):
    """Official collisions from one merged log (verify_gates_stats/v_g9_gho.py). Exact duplicates (step, name, info)
    are dropped first (none in v8). A GRIPPER_HIT_OBJECT is a grasp contact when an OBJECT_GRABBED_SUCCESS or a
    WRONG_OBJECT_GRABBED_FAILURE of the same object lies within +-window steps.
    Rev 6.5 (decision 2): every OBJECT_BUMPED is also tested for own transport (own_transport(); targets = the task's
    target objects, None when unknown; motions = {object: motion_windows(...)} replayed from the HDF5, None without
    one). own_transport_filtered = filtered - own-transport bumps is the gate count; GRIPPER_HIT_OBJECT handling and
    every key above are unchanged. A bump the replay does not match is counted and listed in own_transport_flagged."""
    seen, events, duplicates = set(), [], 0
    for e in log_events:
        key = (e.get("step"), e.get("name"), str(e.get("info", "")))
        if key in seen:
            duplicates += e.get("name") in COLLISION_EVENTS
            continue
        seen.add(key)
        events.append(e)
    grabs = []
    for e in events:
        info = str(e.get("info", ""))
        if e["name"] == "OBJECT_GRABBED_SUCCESS":
            m = _GRABBED.search(info)
            if m:
                grabs.append((e["step"], m.group(1)))
        elif e["name"] == "WRONG_OBJECT_GRABBED_FAILURE":
            names = _QUOTED.findall(info.split("(target")[0])
            if names:
                grabs.append((e["step"], names[0]))
    hits, bumps = [], []
    for e in events:
        if e["name"] not in COLLISION_EVENTS:
            continue
        names = _QUOTED.findall(str(e.get("info", "")))
        obj = names[0] if names else None
        row = {"step": e["step"], "object": obj}
        if e["name"] == "GRIPPER_HIT_OBJECT":
            row["grasp"] = obj is not None and any(abs(e["step"] - s) <= window and obj == g for s, g in grabs)
            hits.append(row)
        else:
            bumps.append(row)
    grasp = sum(h["grasp"] for h in hits)
    # Rev 6.5 own-transport filter (bumps only)
    grab_events = grab_state_events(events)
    nudged = {}
    for e in events:
        if e["name"] == "OBJECT_BUMPED":
            m = _NUDGED.search(str(e.get("info", "")))
            names = _QUOTED.findall(str(e.get("info", "")))
            if m and names:
                nudged[(e["step"], names[0])] = float(m.group(1))
    excluded, flagged = [], []
    for b in bumps:
        b.update(own_transport(b["object"], b["step"], targets, motions, grab_events),
                 official_disp_m=nudged.get((b["step"], b["object"])))
        brief = {"step": b["step"], "object": b["object"], "motion_start": b["motion_start"],
                 "grab_step": b["grab_step"], "reason": b["ot_reason"]}
        if b["own_transport"]:
            excluded.append(brief)
        if not b["replay_matched"]:
            flagged.append(brief)
    filtered = len(hits) - grasp + len(bumps)
    return {"gho": len(hits), "gho_grasp": grasp, "bumped": len(bumps), "raw": len(hits) + len(bumps),
            "filtered": filtered, "duplicates_dropped": duplicates, "hits": hits, "bumps": bumps,
            "own_transport_targets_known": targets is not None, "own_transport_replayed": motions is not None,
            "own_transport_excluded": len(excluded), "own_transport_filtered": filtered - len(excluded),
            "own_transport_unmatched": len(flagged), "own_transport_events": excluded,
            "own_transport_flagged": flagged}


# ---- Rev 6.5 own-transport filter (plan decision 2) ----
_NUDGED = re.compile(r"nudged ([0-9.]+)m")
_WRONG_GRAB = "Wrong object grabbed:"  # event_tracker.py: StatusCode.WRONG_OBJECT_GRABBED
_WRONG_DETACH = "Wrong object that was grabbed is now detached:"  # event_tracker.py: logged with StatusCode.OK
_TASK_TARGETS = None


def task_targets():
    """{task: frozenset(target objects)} from scripts/task_targets.json (scripts/task_targets.py: the objects
    named by an object argument (object=, objects=) of a condition in the task's subtasks), one load per process."""
    global _TASK_TARGETS
    if _TASK_TARGETS is None:
        rows = read_json(TASK_TARGETS_JSON)["tasks"]
        _TASK_TARGETS = {t: frozenset(r["targets"]) for t, r in rows.items()}
    return _TASK_TARGETS


def motion_windows(root_pose, root_velocity):
    """RoboLab's OBJECT_BUMPED rule replayed on one object's HDF5 root state (event_tracker.py
    _check_movement_transitions_batched; port of diagnostics/v9_m1_20261209/diag_collisions/tools/bump_replay.py,
    which reproduces all 33 official M1 bumps, v9 19/19 and v8 14/14). Row r is the state after env step r + 1, so
    official step = row + 1. The object moves while |root linear velocity| > BUMP_SPEED_MPS; a motion starts at the
    first moving row and stops at the first still row after it; its displacement d is measured between the two rows:
    BUMP_MIN_M <= d < BUMP_MOVE_M is 'BUMPED', d >= BUMP_MOVE_M 'MOVED', else None. Returns every completed motion as
    {start_step, stop_step, disp_m, kind}."""
    speed = np.linalg.norm(np.asarray(root_velocity, float)[:, :3], axis=1)
    pos = np.asarray(root_pose, float)[:, :3]
    out, moving_prev, start = [], False, None
    for r in range(len(speed)):
        moving = bool(speed[r] > BUMP_SPEED_MPS)
        if moving and not moving_prev:
            start = r
        elif not moving and moving_prev and start is not None:
            disp = float(np.linalg.norm(pos[r] - pos[start]))
            kind = "BUMPED" if BUMP_MIN_M <= disp < BUMP_MOVE_M else ("MOVED" if disp >= BUMP_MOVE_M else None)
            out.append({"start_step": start + 1, "stop_step": r + 1, "disp_m": disp, "kind": kind})
            start = None
        moving_prev = moving
    return out


def grab_state_events(events):
    """RoboLab's grab state as logged (event_tracker.py check_events): (step, 'grab', o) for a WRONG_OBJECT_GRABBED_FAILURE
    "Wrong object grabbed: 'o' ..." and (step, 'detach', o) for "Wrong object that was grabbed is now detached: 'o'"
    (status OK), in log order. RoboLab logs these only for objects outside the tracker's intended set, the objects
    that can be BUMPED; 'grabbed' = the gripper at least 30% closed (gripper_slightly_closed) and in contact with o.
    A grab of another object while o is held is logged as a new grab, without a detach of o."""
    out = []
    for e in events:
        info = str(e.get("info", ""))
        if e.get("name") == "WRONG_OBJECT_GRABBED_FAILURE" and info.startswith(_WRONG_GRAB):
            names = _QUOTED.findall(info.split("(target")[0])
            if names:
                out.append((int(e["step"]), "grab", names[0]))
        elif info.startswith(_WRONG_DETACH):
            names = _QUOTED.findall(info)
            if names:
                out.append((int(e["step"]), "detach", names[0]))
    return out


def own_transport(obj, step, targets, motions, grab_events):
    """Rev 6.5 own-transport test of one official OBJECT_BUMPED of object o = obj at official step s = step. The bump
    is own transport (excluded from the gate count) iff
      1. o is a target of the task (targets: scripts/task_targets.json; None = unknown, never a target), and
      2. RoboLab's own grab state held o for the whole motion window [a, s]: a = the start step of the replayed motion
         of o that stops at s (motions[o], motion_windows(); a bump the replay cannot match by (object, stop step)
         as a replayed BUMPED motion is not filtered and is flagged), and the log has a grab of o at a step g <= a
         (the latest such g) with neither a detach of o nor a grab of another object in (g, s].
    Returns the fields added to the bump row; ot_reason = the first failed condition, or 'own_transport'."""
    row = {"target": bool(targets is not None and obj is not None and obj in targets), "replay_matched": False,
           "motion_start": None, "replay_disp_m": None, "grab_step": None, "grab_broken_by": None,
           "own_transport": False, "ot_reason": None}
    match = [m for m in (motions or {}).get(obj, []) if m["stop_step"] == step and m["kind"] == "BUMPED"]
    if len(match) == 1:
        row.update(replay_matched=True, motion_start=int(match[0]["start_step"]), replay_disp_m=match[0]["disp_m"])
        a = row["motion_start"]
        grabs = [s for s, kind, o in grab_events if kind == "grab" and o == obj and s <= a]
        if grabs:
            g = max(grabs)
            row["grab_step"] = g
            broken = next(([s, kind, o] for s, kind, o in grab_events if g < s <= step
                           and ((kind == "detach" and o == obj) or (kind == "grab" and o != obj))), None)
            row["grab_broken_by"] = broken
    if not row["target"]:
        reason = "targets_unknown" if targets is None else "not_target"
    elif not row["replay_matched"]:
        reason = "replay_unmatched"
    elif row["grab_step"] is None:
        reason = "no_grab_logged"
    elif row["grab_broken_by"] is not None:
        reason = "detached" if row["grab_broken_by"][1] == "detach" else "grab_switched"
    else:
        reason = "own_transport"
    row["own_transport"] = reason == "own_transport"
    row["ot_reason"] = reason
    return row


def _actions(event):
    return int((event.get("result") or {}).get("actions") or 0)


def tip_height_fn(position, orientation_wxyz, finger_q, model):
    """F0's fingertip height h(r0, k) in metres (work2/f0v2/f0v2_analysis/premature_v8_profile.py): the grip site's
    rise along -approach (HDF5 ee frame x axis) from row r0 minus the fingertips' model advance along the approach as
    the finger joint goes from fq[r0] to fq[k]."""
    R = quat_wxyz_to_mats(orientation_wxyz)
    site = np.asarray(position, float) + np.einsum("kij,j->ki", R, SITE_OFFSET)
    approach, fq = R[:, :, 0], np.asarray(finger_q, float)
    thetas, tips = np.asarray(model.pad_thetas, float), np.asarray(model.tip_max_x, float)

    def adv(th):
        return float(np.interp(np.clip(th, 0.0, model.theta_max), thetas, tips) - tips[0])

    def h(r0, k):
        return float((site[k] - site[r0]) @ -approach[r0] - (adv(fq[k]) - adv(fq[r0])))
    return h


def close_metrics(events, finger_q, opening_mm=None, tip_height=None, probe=None):
    """set_gripper(close) returns (rev5_recheck/close_onset.py). s0 = step of the latest v3_segment_start, s1 = the
    end step; q0 = q[s0-1], q_ret = q[s1-1], q_later = max q[s1-1 : s1+40].
    Premature (M1 gate, round 2): reason stable_gap and (max q[s1-1 : end] - q_ret > 0.05 rad, or unmoved), end =
    max(s1 + 5, s_move) capped at s1 + 40, s_move = start step (end step - actions) of the next segment after the close
    that moves the hand (chosen skill not set_gripper/wait, actions > 0); no such segment -> s1 + 40.
    Unmoved (old HDF5 view, plan M1 before round 2) = q_ret < 0.02 rad and q_later - q_ret > 0.05 rad, any reason.
    opening_mm (theta -> mm) adds an informational view with F0's own threshold: started open (q0 < 0.02 rad), max gap
    drop up to the return < 1.5 mm, same later motion.
    tip_height (tip_height_fn) adds F0's scope (round 3): h_ret = h(s0 - 1, s1 - 1) >= F0_SCOPE_H_RET_MM, i.e. the
    fingertips were still at their entry height when the close returned; the M1 gate counts premature closes in it.
    Rev 6.3, report-only: probe (probe_drop_fn) adds the probe criterion, premature_probe = a stable_gap close whose
    finger gap drops >= PROBE_DROP_MM within the first PROBE_RISE_MM of measured hand rise (along -approach of the
    close pose) of the next segment that moves the hand (_next_move_rows; None when not evaluable); each close also
    keeps the fail_cause of its v9_f0_fail events, read as logged (any value)."""
    fq = np.asarray(finger_q, float)
    move_starts = sorted(int(e["step"]) - _actions(e) for e in events
                         if e["event"] == "v3_segment_end" and _actions(e) > 0
                         and chosen_candidate(e).get("skill") not in NON_MOVING_SKILLS)
    seg_ends = [e for e in events if e["event"] == "v3_segment_end"]
    rows, last_start, prev_command, f0_buffer, f0_causes, n_end = [], None, "open", [], [], 0
    for e in events:
        kind = e["event"]
        if kind == "v3_segment_start":
            last_start, f0_buffer, f0_causes = e, [], []
            continue
        if kind.startswith("v9_f0_"):
            f0_buffer.append(kind[len("v9_f0_"):])
            if kind == "v9_f0_fail":
                f0_causes.append(e.get("fail_cause"))
            continue
        if kind != "v3_segment_end":
            continue
        n_end += 1
        cand = chosen_candidate(e)
        res = e["result"]
        if cand.get("skill") == "set_gripper" and cand.get("gripper") == "close" and len(fq):
            s1 = int(e["step"])
            s0 = int(last_start["step"]) if last_start is not None else s1 - int(res.get("actions") or 0)
            r_ret = min(max(s1 - 1, 0), len(fq) - 1)
            q0, q_ret = float(fq[min(max(0, s0 - 1), len(fq) - 1)]), float(fq[r_ret])
            q_later = float(fq[r_ret:min(s1 + UNMOVED_LATER_ROWS, len(fq))].max())
            later = q_later - q_ret > UNMOVED_LATER_RAD
            s_move = next((s for s in move_starts if s >= s1), None)
            end = s1 + UNMOVED_LATER_ROWS if s_move is None else max(s1 + PREMATURE_ROWS, s_move)
            end = max(r_ret + 1, min(end, s1 + UNMOVED_LATER_ROWS, len(fq)))
            q_window = float(fq[r_ret:end].max())
            row = {"s0": s0, "s1": s1, "actions": res.get("actions"), "reason": res.get("reason"),
                   "previous_command": prev_command, "q0": q0, "q_ret": q_ret, "q_later": q_later,
                   "unmoved": q_ret < UNMOVED_Q_RET_RAD and later, "f0_events": list(f0_buffer),
                   "next_move_step": s_move, "premature_window_end": end, "q_window": q_window,
                   "premature": res.get("reason") == "stable_gap" and (q_window - q_ret > PREMATURE_LATER_RAD
                                                                       or (q_ret < UNMOVED_Q_RET_RAD and later)),
                   "gap_mm": e.get("gap_mm"), "h_ret_mm": None, "f0_scope": None}
            if tip_height is not None:
                row["h_ret_mm"] = 1e3 * tip_height(min(max(0, s0 - 1), len(fq) - 1), r_ret)
                row["f0_scope"] = row["h_ret_mm"] >= F0_SCOPE_H_RET_MM
            if opening_mm is not None:
                window = fq[min(max(0, s0 - 1), len(fq) - 1):r_ret + 1]
                drop = float(opening_mm(q0) - np.min(opening_mm(window)))
                row["max_drop_mm"] = drop
                # F0's scope: fingers open at entry (q0 < 0.02 rad, as close_onset.py's 'closes starting open').
                row["unmoved_f0_threshold"] = q0 < UNMOVED_Q_RET_RAD and drop < F0_DG_MOVE_MM and later
            row["f0_fail_causes"] = list(f0_causes)
            if probe is not None:
                window = _next_move_rows(seg_ends[n_end:]) if res.get("reason") == "stable_gap" else None
                got = None if window is None else probe(r_ret, *window)
                row.update(probe_rows=window, probe_drop_mm=None if got is None else got[0],
                           probe_rise_mm=None if got is None else got[1],
                           probe_complete=None if got is None else got[2],
                           premature_probe=None if got is None else got[0] >= PROBE_DROP_MM)
            rows.append(row)
        if e.get("gripper_command") is not None:
            prev_command = e["gripper_command"]
    reasons = Counter(r["reason"] for r in rows if r["unmoved"])
    return {"closes": len(rows), "premature": sum(r["premature"] for r in rows),
            "premature_f0_scope": sum(r["premature"] and r["f0_scope"] is True for r in rows),
            "premature_below_entry": sum(r["premature"] and r["f0_scope"] is False for r in rows),
            "premature_scope_unknown": sum(r["premature"] and r["f0_scope"] is None for r in rows),
            "premature_open_return": sum(r["premature"] and r["q_ret"] < UNMOVED_Q_RET_RAD for r in rows),
            "unmoved": sum(r["unmoved"] for r in rows), "unmoved_by_reason": dict(reasons),
            "unmoved_stable_gap": reasons.get("stable_gap", 0),
            "unmoved_f0_threshold": sum(bool(r.get("unmoved_f0_threshold")) for r in rows),
            "segment_stall": sum(r["reason"] == "segment_stall" for r in rows),
            "f0_backoff": sum("backoff" in r["f0_events"] for r in rows),
            "f0_relieved": sum("relieved" in r["f0_events"] for r in rows),
            "f0_fail": sum("fail" in r["f0_events"] for r in rows),
            "f0_fail_segment_stall": sum("fail" in r["f0_events"] and r["reason"] == "segment_stall" for r in rows),
            **probe_totals(rows), "f0_fail_by_cause": f0_fail_by_cause(rows),
            "rows": rows}


def _next_move_rows(later_ends):
    """Rev 6.3 probe window: HDF5 rows (start step - 1, end step - 1) of the first segment after a close that moves the
    hand (chosen skill not set_gripper/wait, actions > 0), i.e. its start state to its last row; None when a
    set_gripper segment comes first (the close was opened or redone before any move) or nothing moves."""
    for g in later_ends:
        skill, n = chosen_candidate(g).get("skill"), _actions(g)
        if skill == "set_gripper":
            return None
        if skill in NON_MOVING_SKILLS or n == 0:
            continue
        return int(g["step"]) - n - 1, int(g["step"]) - 1
    return None


def probe_drop_fn(position, orientation_wxyz, gap_mm):
    """Rev 6.3 probe criterion from HDF5 (report-only). probe(r_close, r0, r1) -> (drop_mm, rise_mm, complete) or None:
    over rows r0..r1 (_next_move_rows), the window ends at the first row whose grip-site rise from row r0 along
    -approach of the close pose (row r_close; HDF5 ee frame x axis, as tip_height_fn) reaches PROBE_RISE_MM; drop = gap
    at r0 minus the smallest gap in the window, rise = the largest rise in it, complete = PROBE_RISE_MM was reached.
    gap_mm: finger opening (mm) per HDF5 row."""
    R = quat_wxyz_to_mats(orientation_wxyz)
    site = np.asarray(position, float) + np.einsum("kij,j->ki", R, SITE_OFFSET)
    approach, gap_mm = R[:, :, 0], np.asarray(gap_mm, float)

    def probe(r_close, r0, r1):
        r0, r1 = max(int(r0), 0), min(int(r1), len(site) - 1)
        if r1 < r0:
            return None
        rise = 1e3 * ((site[r0:r1 + 1] - site[r0]) @ -approach[min(max(int(r_close), 0), len(site) - 1)])
        hit = np.flatnonzero(rise >= PROBE_RISE_MM)
        n = int(hit[0]) + 1 if len(hit) else len(rise)
        window = gap_mm[r0:r0 + n]
        return float(window[0] - window.min()), float(rise[:n].max()), bool(len(hit))
    return probe


def probe_totals(rows):
    """Rev 6.3 probe-criterion counts over close rows (rows without the probe fields count as not evaluated)."""
    return {"premature_probe": sum(r.get("premature_probe") is True for r in rows),
            "premature_probe_f0_scope": sum(r.get("premature_probe") is True and r.get("f0_scope") is True
                                            for r in rows),
            "premature_probe_and_m1": sum(r.get("premature_probe") is True and bool(r.get("premature")) for r in rows),
            "probe_evaluated": sum(r.get("premature_probe") is not None for r in rows),
            "probe_incomplete": sum(r.get("premature_probe") is not None and r.get("probe_complete") is False
                                    for r in rows),
            # Rev 6.4: the M1 gate needs F0's scope of every probe-premature close and the probe run on every row
            "premature_probe_scope_unknown": sum(r.get("premature_probe") is True and r.get("f0_scope") is None
                                                 for r in rows),
            "probe_missing": sum("premature_probe" not in r for r in rows)}


def f0_fail_by_cause(rows):
    """Rev 6.3: v9_f0_fail events by their logged fail_cause value, as logged ('unlogged' when the field is absent;
    'unknown' for a close row written before Rev 6.3 that has a fail event but no cause list)."""
    causes = Counter()
    for r in rows:
        logged = r.get("f0_fail_causes")
        if logged is None:
            causes["unknown"] += sum(k == "fail" for k in r.get("f0_events") or [])
        for c in logged or []:
            causes["unlogged" if c is None else str(c)] += 1
    return dict(sorted(causes.items()))


def trace_exec_metrics(events, step_len):
    """Executed certified TRACE paths (exec_timed events): executed steps (= HDF5 rows first_step-1..last_step-1)
    and the measured grip-site path over the same steps. M1 gate metric: pooled seconds per metre."""
    rows = []
    for e in events:
        if e["event"] != "exec_timed":
            continue
        first, last = int(e["first_step"]), int(e["last_step"])
        steps = int(e.get("steps") or (last - first + 1))
        path = float(np.sum(step_len[max(first - 1, 0):last])) if len(step_len) else 0.0
        rows.append({"request_id": e.get("request_id"), "status": e.get("status"), "first_step": first,
                     "last_step": last, "steps": steps, "path_m": path,
                     "planned_s": (e.get("info") or {}).get("duration")})
    certified = sum(e["event"] == "trace_result" and e.get("result") == "certified" for e in events)
    return {"requests": sum(e["event"] == "trace_request" for e in events), "certified_events": certified,
            "executions": len(rows), "steps": sum(r["steps"] for r in rows),
            "path_m": sum(r["path_m"] for r in rows), "status": dict(Counter(r["status"] for r in rows)),
            "rows": rows}


def segment_records(events, open_mm=None, episode_step=None):
    """Executed segments in order (round 3): start/end step, actions, chosen profile/skill/gripper, end reason and the
    hand at the start. hand = F2's holding rule at the segment start (v3_trace._contact): 'holding' with an attached
    object (v3_attached .. v3_detached) or with the gripper command in force 'close' and the fingers stopped above
    HOLDING_GAP_MM (open_mm(step) = opening in mm at HDF5 row step - 1; without it a close reads 'unknown'), else
    'empty'. cut = ended by the episode end: logged since round 3 (reason episode_end) or, given episode_step, inferred
    for older logs from a final v3_segment_start without an end (candidate 0; inferred=True)."""
    segs, cur, attached, command = [], None, False, "open"

    def hand(step):
        if attached:
            return "holding"
        if command != "close":
            return "empty"
        gap = None if open_mm is None else open_mm(step)
        return "unknown" if gap is None else ("holding" if gap > HOLDING_GAP_MM else "empty")

    for e in events:
        kind = e["event"]
        if kind == "v3_attached":
            attached = True
        elif kind == "v3_detached":
            attached = False
        elif kind == "v3_segment_start":
            first = ((e.get("segment") or {}).get("candidates") or [{}])[0]
            cur = {"start": int(e["step"]), "hand": hand(int(e["step"])), "first": first}
        elif kind == "v3_segment_end":
            res, cand, n = e.get("result") or {}, chosen_candidate(e), _actions(e)
            start = cur["start"] if cur is not None else int(e["step"]) - n
            segs.append({"start": start, "end": int(e["step"]), "actions": n, "profile": cand.get("profile"),
                         "skill": cand.get("skill"), "gripper": cand.get("gripper"), "reason": res.get("reason"),
                         "hand": cur["hand"] if cur is not None else hand(start),
                         "cut": res.get("reason") == "episode_end", "inferred": False})
            cur = None
            if e.get("gripper_command") is not None:
                command = e["gripper_command"]
    if cur is not None and episode_step is not None:
        c = cur["first"]
        segs.append({"start": cur["start"], "end": int(episode_step), "actions": max(0, int(episode_step) - cur["start"]),
                     "profile": c.get("profile"), "skill": c.get("skill"), "gripper": c.get("gripper"),
                     "reason": "episode_end", "hand": cur["hand"], "cut": True, "inferred": True})
    return segs


def contact_metrics(events, step_len, open_mm=None):
    """_contact moving segments (accounting_stalls/speed_split.py): chosen candidate profile 'contact', skill not
    set_gripper/wait, actions > 0. Per segment: steps and grip-site path; speed = path * 15 / steps; round 3 adds the
    skill and the hand at the segment start (segment_records; logged segment ends only). Rev 6.3 (report-only) adds
    F2's logged free lead (f2_segment_events): f2_at_cap = a free-phase (not short-chord) segment whose median L_free
    is F2's 6 mm cap (K3 <= 6.67 kN/m); None without a v9_f2_contact event."""
    rows = []
    for g, f2 in zip(segment_records(events, open_mm), f2_segment_events(events)):
        n = g["actions"]
        if n == 0 or g["profile"] != "contact" or g["skill"] in NON_MOVING_SKILLS:
            continue
        s = g["end"]
        path = float(np.sum(step_len[max(s - n, 0):s]))
        row = {"step": s, "steps": n, "path_m": path, "reason": g["reason"],
               "speed_cm_s": 100.0 * CONTROL_HZ * path / n, "skill": g["skill"], "hand": g["hand"]}
        lead = None if f2 is None else f2.get("L_free_med_m")
        row.update(f2_L_free_mm=None if lead is None else 1e3 * float(lead),
                   f2_short=None if f2 is None else bool(f2.get("short")),
                   f2_at_cap=None if lead is None else (not f2.get("short") and float(lead) >= F2_L_CAP_M - 1e-6))
        rows.append(row)
    return {"rows": rows}


def f2_segment_events(events):
    """Rev 6.3: for each v3_segment_end in order, the v9_f2_contact event of the candidate the segment ran
    (result['candidate'], 0 if missing; the last such event since the previous segment start/end), or None."""
    out, current = [], []
    for e in events:
        kind = e["event"]
        if kind == "v3_segment_start":
            current = []
        elif kind == "v9_f2_contact":
            current.append(e)
        elif kind == "v3_segment_end":
            idx = (e.get("result") or {}).get("candidate") or 0
            out.append(next((f for f in reversed(current) if (f.get("candidate") or 0) == idx), None))
            current = []
    return out


def _next_kind(cands):
    if any(c.get("profile") == "contact" and c.get("skill") == "move_to_pose" for c in cands):
        return "contact_move_to_pose"
    return "contact_other" if any(c.get("profile") == "contact" for c in cands) else "other"


def standoff_metrics(events):
    """Standoff hand-over (rev4 grasp_limits_finish/standoff_relay.py). A transit (chosen candidate profile
    'transit') that ended 'arrived' with a certified trace_result of standoff > 0 since its segment start arms a
    check of the very next v3_segment_end. That segment is a contact move_to_pose when any candidate is one;
    rejected when it ended target_exceeds_profile_envelope. v8: 38 of 46.
    Rev 6.3 (F3 relay carry; the M1 gate reads it): first_move evaluates the first motion segment after the arrival
    instead, passing over segments whose candidates are all set_gripper / wait (they do not move the hand), with the
    same categories (post-freeze TakeMugs 757 -> set_gripper(open) -> refused contact move_to_pose 765 is a rejection
    here, 'contact_other' under the next-segment rule). relay_carry_* count the harness's v9_f3_relay_carry events."""
    certified = certified_standoff = arrivals = 0
    last_cert, pending, rows, first, first_rows = None, None, [], None, []
    for e in events:
        kind = e["event"]
        if kind == "v3_segment_start":
            last_cert = None
        elif kind == "trace_result" and e.get("result") == "certified":
            certified += 1
            certified_standoff += (e.get("standoff") or 0) > 0
            last_cert = e
        elif kind == "v3_segment_end":
            res, cands = e["result"], e["segment"]["candidates"]
            if pending is not None:
                if any(c.get("profile") == "contact" and c.get("skill") == "move_to_pose" for c in cands):
                    pending["next"] = "contact_move_to_pose"
                elif any(c.get("profile") == "contact" for c in cands):
                    pending["next"] = "contact_other"
                else:
                    pending["next"] = "other"
                pending.update(next_step=e["step"], next_reason=res.get("reason"),
                               rejected=res.get("reason") == ENVELOPE_REJECT)
                rows.append(pending)
                pending = None
            if first is not None:
                if cands and all(c.get("skill") in NON_MOVING_SKILLS for c in cands):
                    first["passed"].append(chosen_candidate(e).get("skill"))
                else:
                    first.update(next=_next_kind(cands), next_step=e["step"], next_reason=res.get("reason"),
                                 rejected=res.get("reason") == ENVELOPE_REJECT)
                    first_rows.append(first)
                    first = None
            cand = chosen_candidate(e)
            if (cand.get("profile") == "transit" and res.get("reason") == "arrived" and last_cert is not None
                    and (last_cert.get("standoff") or 0) > 0):
                arrivals += 1
                pending = {"step": e["step"], "standoff_m": float(last_cert["standoff"])}
                first = dict(pending, passed=[])
    mtp = [r for r in rows if r["next"] == "contact_move_to_pose"]
    first_mtp = [r for r in first_rows if r["next"] == "contact_move_to_pose"]
    carry = [e for e in events if e["event"] == "v9_f3_relay_carry"]
    return {"certified": certified, "certified_standoff": certified_standoff, "arrivals": arrivals,
            "arrivals_followed": len(rows), "contact_move_to_pose": len(mtp),
            "rejected": sum(r["rejected"] for r in mtp),
            "rejected_any_next": sum(r["rejected"] for r in rows),
            "relay_events": sum(e["event"] == "v9_f3_relay" for e in events),
            "relayed": sum(e["event"] == "v9_f3_relay" and bool(e.get("relayed")) for e in events),
            "rows": rows,
            "first_move": {"followed": len(first_rows), "contact_move_to_pose": len(first_mtp),
                           "rejected": sum(r["rejected"] for r in first_mtp),
                           "rejected_any": sum(r["rejected"] for r in first_rows),
                           "after_non_moving": sum(bool(r["passed"]) for r in first_rows),
                           "rows": first_rows},
            "relay_carry_kept": sum(bool(e.get("kept")) for e in carry),
            "relay_carry_dropped": sum(not e.get("kept") for e in carry)}


def j5_metrics(events):
    """joint_limit segment ends (moduleB/jl_extract.py); J5 = result['joint'] == 5 (1-based). Incidents cluster the
    J5 stops of one episode, splitting at gaps > 30 steps (moduleB/notes.md: v8 6 incidents, 68 stops)."""
    stops, by_joint = [], Counter()
    for e in events:
        if e["event"] != "v3_segment_end" or e["result"].get("reason") != "joint_limit":
            continue
        joint = e["result"].get("joint")
        by_joint[str(joint)] += 1
        if joint == J5_JOINT:
            stops.append(int(e["step"]))
    stops.sort()
    incidents = []
    for s in stops:
        if incidents and s - incidents[-1][-1] <= J5_INCIDENT_GAP_STEPS:
            incidents[-1].append(s)
        else:
            incidents.append([s])
    return {"joint_limit_stops": sum(by_joint.values()), "by_joint": dict(by_joint), "j5_stops": len(stops),
            "incidents": len(incidents), "multi_stop_incidents": sum(len(c) >= 2 for c in incidents),
            "deadlock_incidents": sum(len(c) >= J5_DEADLOCK_MIN_STOPS for c in incidents),
            "incident_sizes": [len(c) for c in incidents], "incident_steps": [[c[0], c[-1]] for c in incidents]}


def step_budget(segs, events, episode_step, policy_active_steps=None, horizon=None, success=None, exit_reason=None):
    """Step accounting of one episode (round 3, report-only). Every env step goes to exactly one mechanism:
      trace            inside an exec_timed [first_step, last_step] (a certified TRACE path, any status)
      trace_unlogged   other steps of a transit segment that ended grip_lost/gap_rise or was cut by the episode end
                       (before round 3 run_timed left no exec_timed when an exception ended the path)
      transit_other    the remaining transit-segment steps
      contact_move     contact segments that move the hand; set_gripper; wait
      between_segments harness-active steps outside segments (finish-settle hold) = policy_active_steps - segments
      after_exit       episode_step - policy_active_steps (the hold after the harness exited)
    Segment steps also by f"{profile}:{skill}|{hand}" (segment_records, cut segment included). ran_out_of_steps: the
    harness was still running when the episode reached its horizon without success."""
    mech, by_skill, trace_status = Counter(), Counter(), Counter()
    execs = [(int(e["first_step"]), int(e["last_step"]), e.get("status")) for e in events if e["event"] == "exec_timed"]
    seg_steps = 0
    for g in segs:
        n = g["actions"]
        seg_steps += n
        by_skill[f"{g['profile']}:{g['skill']}|{g['hand']}"] += n
        lo, hi = g["end"] - n + 1, g["end"]
        covered = 0
        for first, last, status in execs:
            k = max(0, min(hi, last) - max(lo, first) + 1)
            covered += k
            if k:
                trace_status[status] += k
        mech["trace"] += covered
        rest = n - covered
        if g["profile"] == "transit":
            if rest:
                mech["trace_unlogged" if g["reason"] in STAGE_FAILURE_REASONS or g["cut"] else "transit_other"] += rest
        elif g["skill"] in NON_MOVING_SKILLS:
            mech[g["skill"]] += rest
        else:
            mech["contact_move"] += rest
    active = int(policy_active_steps) if policy_active_steps is not None else int(episode_step)
    mech["between_segments"] = active - seg_steps
    mech["after_exit"] = int(episode_step) - active
    cut = next(({"steps": g["actions"], "profile": g["profile"], "skill": g["skill"], "hand": g["hand"],
                 "logged": not g["inferred"]} for g in segs if g["cut"]), None)
    ran_out = (exit_reason == "environment_terminated" and success is False
               and (horizon is None or int(episode_step) >= int(horizon)))
    return {"episode_step": int(episode_step), "horizon": horizon, "policy_active_steps": active,
            "mechanism": dict(mech), "trace_status": dict(trace_status), "by_skill_hand": dict(by_skill),
            "cut": cut, "ran_out_of_steps": ran_out, "accounted": sum(mech.values()) == int(episode_step)}


def close_truth(site, boxes, obj_z, rr, end_row):
    """Simulator truth for a close returning at HDF5 row rr (scoring only). Candidates = objects whose OBB (8 corners,
    grown by TRUTH_OBB_TOL_M) contains the grip site at rr. Lift = first row k in (rr, end_row) with the site
    TRUTH_LIFT_M above rr. label: 'held' (a candidate's centre rose >= TRUTH_FOLLOW of the hand's rise by k),
    'slipped' (lift, no candidate followed), 'no_lift' (candidates, no lift in the window), 'empty' (no candidate)."""
    cands = []
    for name, corners in boxes.items():
        C = corners[rr]
        c = C.mean(0)
        D = C - c
        _, _, Vt = np.linalg.svd(D, full_matrices=False)
        excess = float(np.max(np.abs(Vt @ (site[rr] - c)) - np.abs(D @ Vt.T).max(0)))
        if excess <= TRUTH_OBB_TOL_M:
            cands.append(name)
    rise = site[rr + 1:max(rr + 1, end_row), 2] - site[rr, 2]
    ks = np.flatnonzero(rise >= TRUTH_LIFT_M)
    if not cands:
        return {"label": "empty", "objects": [], "object": None}
    if not len(ks):
        return {"label": "no_lift", "objects": cands, "object": None}
    k = rr + 1 + int(ks[0])
    follow = {n: float(obj_z[n][k] - obj_z[n][rr]) / float(site[k, 2] - site[rr, 2]) for n in cands if n in obj_z}
    best = max(follow, key=follow.get) if follow else None
    held = best is not None and follow[best] >= TRUTH_FOLLOW
    return {"label": "held" if held else "slipped", "objects": cands, "object": best if held else None,
            "follow": None if best is None else round(follow[best], 3)}


def thin_close_metrics(events, close_rows, segs, truth=None):
    """Report-only (round 3): every set_gripper(close) whose return gap (logged gap_mm) is <= THIN_CLOSE_MM, with the
    simulator-truth label (truth(s1, next_open_step) -> close_truth dict; None without HDF5 boxes) against F4: the
    first v9_f4_thin_check after the return and before the next set_gripper segment (certified True/False, None =
    never checked) and a thin attach (v3_attached at <= THIN_CLOSE_MM in the same window)."""
    gripper_starts = sorted(g["start"] for g in segs if g["skill"] == "set_gripper")
    open_starts = sorted(g["start"] for g in segs if g["skill"] == "set_gripper" and g["gripper"] == "open")
    rows = []
    for r in close_rows:
        gap = r.get("gap_mm")
        if gap is None or gap > THIN_CLOSE_MM:
            continue
        s1 = r["s1"]
        nxt = next((s for s in gripper_starts if s >= s1), None)
        window = [e for e in events if s1 <= int(e["step"]) and (nxt is None or int(e["step"]) <= nxt)]
        check = next((e for e in window if e["event"] == "v9_f4_thin_check"), None)
        attach = next((e for e in window if e["event"] == "v3_attached"
                       and (e.get("gap_mm") or 99.0) <= THIN_CLOSE_MM), None)
        next_open = next((s for s in open_starts if s >= s1), None)
        label = truth(s1, next_open) if truth is not None else None
        rows.append({"s1": s1, "gap_mm": gap, "reason": r["reason"],
                     "truth": None if label is None else label["label"],
                     "truth_object": None if label is None else label.get("object"),
                     "f4_certified": None if check is None else bool(check.get("certified")),
                     "thin_attached": attach is not None})
    return {"rows": rows}


def joint_limit_incidents(events, segs, joints=None, actions=None, limits=None, ran_out=None):
    """Report-only (round 3): joint_limit stops clustered per joint (a gap > J5_INCIDENT_GAP_STEPS starts a new
    incident). Per incident: joint, first/last stop, stops, hand at the first stop's segment start, cause and end.
    cause (HDF5; actions = absolute joint targets, action of env step s = actions[s - 1], state before it = row s - 2):
    a post-step stop whose command sat >= JL_LOAD_DEMAND_RAD further inside than the joint while the step moved it
    inward by <= JL_MOVED_RAD = 'external_load', any other post-step stop 'posture'; incident = external_load if any
    stop is, else posture; 'preview' if no stop took a step; None without HDF5 actions.
    pins: a stop is pinned when the joint's margin after it is <= JL_RECOVERED_RAD; a pin = pinned stops with no
    recovery (margin > JL_RECOVERED_RAD) between them. Each pin's end: none -> 'budget' when the episode ran out of
    steps, else 'not_recovered' (the harness exited with the joint there); else 'f5_release' if a v9_f5_release
    (stopped False) of the joint was logged in the segment holding the recovery step, 'agent_open' if a
    set_gripper(open) started between the pin's last stop and the recovery, else 'agent_<profile>:<skill>' of that
    segment ('outside_segments' when no segment holds it). An incident without pinned stops ends the same way at the
    first row its margin is JL_RECOVERED_RAD above that of its last stop. end = the last pin's end."""
    stops = defaultdict(list)
    for e in events:
        if e["event"] == "v3_segment_end" and (e.get("result") or {}).get("reason") == "joint_limit":
            joint = e["result"].get("joint")
            if joint is not None:
                stops[int(joint)].append((int(e["step"]), _actions(e)))
    have = joints is not None and limits is not None and len(joints) > 0
    lim = None if limits is None else np.asarray(limits, float)[:7]
    releases = [e for e in events if e["event"] == "v9_f5_release" and not e.get("stopped")]

    def margin(q, j):
        return float(min(q - lim[j, 0], lim[j, 1] - q))

    def recovery(j, s, floor):
        return next((r for r in range(max(s, 0), len(joints)) if margin(joints[r, j], j) > floor), None)

    def ended(joint, ref, rec):
        if rec is None:
            return "budget" if ran_out else "not_recovered", None
        step = rec + 1
        holder = next((g for g in segs if g["start"] < step <= g["end"]), None)
        if holder is not None and any(holder["start"] < int(e["step"]) <= holder["end"]
                                      and joint in (e.get("joints") or []) for e in releases):
            return "f5_release", step
        if any(g["skill"] == "set_gripper" and g["gripper"] == "open" and ref <= g["start"] < step for g in segs):
            return "agent_open", step
        return ("outside_segments" if holder is None else f"agent_{holder['profile']}:{holder['skill']}"), step

    rows = []
    for joint, js in sorted(stops.items()):
        js.sort()
        groups = []
        for s, n in js:
            if groups and s - groups[-1][-1][0] <= J5_INCIDENT_GAP_STEPS:
                groups[-1].append((s, n))
            else:
                groups.append([(s, n)])
        j = joint - 1
        for grp in groups:
            first, last = grp[0][0], grp[-1][0]
            seg = next((g for g in segs if g["end"] == first and g["reason"] == "joint_limit"), None)
            row = {"joint": joint, "first_step": first, "last_step": last, "stops": len(grp),
                   "hand": None if seg is None else seg["hand"], "cause": None, "end": None, "pins": []}
            if not (have and 0 <= j < 7):
                rows.append(row)
                continue
            if actions is not None and len(actions):
                kinds = []
                for s, n in grp:
                    if n <= 0 or s - 2 < 0 or s - 1 >= len(joints) or s - 1 >= len(actions):
                        continue
                    before, after = margin(joints[s - 2, j], j), margin(joints[s - 1, j], j)
                    demand = margin(actions[s - 1, j], j) - before
                    kinds.append("external_load" if demand >= JL_LOAD_DEMAND_RAD and after - before <= JL_MOVED_RAD
                                 else "posture")
                row["cause"] = "external_load" if "external_load" in kinds else ("posture" if kinds else "preview")
            after = {s: margin(joints[min(max(s - 1, 0), len(joints) - 1), j], j) for s, _ in grp}
            pins, cur = [], None
            for s, _ in grp:
                if after[s] > JL_RECOVERED_RAD:
                    continue
                if cur is not None and (cur["rec"] is None or s <= cur["rec"] + 1):
                    cur["last"], cur["rec"] = s, recovery(j, s, JL_RECOVERED_RAD)
                else:
                    if cur is not None:
                        pins.append(cur)
                    cur = {"first": s, "last": s, "rec": recovery(j, s, JL_RECOVERED_RAD)}
            if cur is not None:
                pins.append(cur)
            for pin in pins:
                end, step = ended(joint, pin["last"], pin["rec"])
                row["pins"].append({"first": pin["first"], "last": pin["last"], "end": end, "recovered_step": step})
            if pins:
                row["end"] = row["pins"][-1]["end"]
            else:
                row["end"] = ended(joint, last, recovery(j, last, after[last] + JL_RECOVERED_RAD))[0]
            rows.append(row)
    return {"incidents": len(rows), "rows": rows}


def flip_funnel(events):
    """Report-only (round 3): F5.2 flipped-wrist offers -> IK for the flipped wrist -> certified -> executed ->
    arrived (v9_f5_flip_fallback; events before round 3 carry the offer only: counted in 'offered')."""
    rows = [e for e in events if e["event"] == "v9_f5_flip_fallback"]
    full = [e for e in rows if "certified" in e]
    return {"offered": len(rows), "with_outcome": len(full),
            "ik": sum(bool(e.get("flipped_ik")) for e in full),
            "safe_ik": sum(bool(e.get("flipped_safe_ik")) for e in full),
            "certified": sum(bool(e.get("certified")) for e in full),
            "executed": sum(bool(e.get("executed")) for e in full),
            "arrived": sum(bool(e.get("arrived")) for e in full)}


def no_path_metrics(events):
    """Report-only (round 3): TRACE no_path per request (trace_result) and per segment end with the planner's reason
    (result.detail.why: kind, plus term or reason)."""
    reasons = Counter()
    for e in events:
        res = e.get("result") if e["event"] == "v3_segment_end" else None
        if res and res.get("reason") == "no_path":
            why = (res.get("detail") or {}).get("why") or {}
            sub = why.get("term") or why.get("reason")
            reasons[f"{why.get('kind') or 'unknown'}" + (f":{sub}" if sub else "")] += 1
    return {"requests": sum(e["event"] == "trace_result" and e.get("result") == "no_path" for e in events),
            "segments": sum(reasons.values()), "reasons": dict(reasons)}


_TRACE_IMPORTED = False


def trace_archive_metrics(episode_dir):
    """Archived planned timing of certified TRACE paths (rev4 f1_full_retime/f1_retime_model.py): trace/req_*.pkl with
    rs.result == 'certified' and rs.timed; duration T.t[-1], grid steps len(T.t), planned path |diff(T.p)|.
    v8: 628 paths, 4,065 s, 61,605 grid steps. Returns None without an archive."""
    global _TRACE_IMPORTED
    folder = Path(episode_dir) / "trace"
    if not folder.is_dir():
        return None
    index = folder / "trace.jsonl"
    wanted = None
    if index.is_file():  # only certified requests need their pickle
        wanted = {row["request"]["request_id"] for row in read_jsonl(index)
                  if row.get("response", {}).get("result") == "certified"}
    if not _TRACE_IMPORTED:
        import traceplan.contract  # noqa: F401 -- classes needed to unpickle the archive
        _TRACE_IMPORTED = True
    rows = []
    for path in sorted(folder.glob("req_*.pkl")):
        if wanted is not None and path.stem[len("req_"):] not in wanted:
            continue
        with path.open("rb") as fh:
            _, rs = pickle.load(fh)
        if rs.result != "certified" or rs.timed is None:
            continue
        t, p = np.asarray(rs.timed.t, float), np.asarray(rs.timed.p, float)
        rows.append({"request_id": rs.request_id, "grid_steps": int(len(t)),
                     "duration_s": float(t[-1]) if len(t) else 0.0,
                     "planned_path_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0,
                     "standoff_m": float(rs.standoff or 0.0)})
    return {"certified": len(rows), "duration_s": sum(r["duration_s"] for r in rows),
            "grid_steps": sum(r["grid_steps"] for r in rows),
            "planned_path_m": sum(r["planned_path_m"] for r in rows), "rows": rows}


_AUDIT = None
_MODEL = None


def robot_model():
    """DroidRobotModel (finger theta -> pad opening), one per process."""
    global _MODEL
    if _MODEL is None:
        from reham_robolab.droid_model import DroidRobotModel
        _MODEL = DroidRobotModel()
    return _MODEL


def audit_module():
    """scripts/audit_robolab_eval.py, reused for the request checks and the private-key scan."""
    global _AUDIT
    if _AUDIT is None:
        spec = importlib.util.spec_from_file_location("audit_robolab_eval", ROOT / "scripts" / "audit_robolab_eval.py")
        _AUDIT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_AUDIT)
    return _AUDIT


def audit_requests(root, paths, horizon):
    """audit_robolab_eval.audit_request on every receipt. A receipt that fails a structural check still gets its
    private-key scan, so private_key_matches is complete either way."""
    audit = audit_module()
    out = {"requests": 0, "failures": [], "private_key_matches": 0, "private_key_paths": []}
    for path in paths:
        out["requests"] += 1
        try:
            receipt = audit.audit_request(root, path, horizon)
            hits, where = receipt["private_key_matches"], receipt["private_key_paths"]
        except Exception as exc:  # noqa: BLE001 -- record and keep scanning
            out["failures"].append(f"{path.relative_to(root)}: {type(exc).__name__}: {exc}")
            try:
                where = list(audit.private_matches(json.loads(path.read_bytes())))
            except ValueError:
                where = ["<unreadable request>"]
            hits = len(where)
        out["private_key_matches"] += hits
        out["private_key_paths"] += [f"{path.name}:{p}" for p in where]
    return out


def request_paths(episode_dir):
    return sorted((Path(episode_dir) / "model").glob("*.request.json"), key=lambda p: int(p.name.split("_")[0]))


def episode_metrics(job):
    """All per-episode metrics. job = (root, row, seed, horizon, options)."""
    import h5py

    root, row, seed, horizon, opts = job
    root = Path(root)
    task, ep, env_id = row["env_name"], int(row["episode"]), int(row.get("env_id", 0))
    scene_slot = root / "slots" / task / task
    ep_dir = scene_slot / f"reham_ep{ep}"
    if not ep_dir.exists():
        ep_dir = scene_slot / f"v3_trace_ep{ep}"
    scene = root / "merged" / task
    events = read_jsonl(ep_dir / "events.jsonl")
    log = read_json(scene / f"log_{ep}_env0.json")
    # Rev 6.5: the objects of the official OBJECT_BUMPED events get RoboLab's bump rule replayed from the HDF5
    bumped = sorted({n[0] for n in (_QUOTED.findall(str(e.get("info", ""))) for e in log["events"]
                                    if e.get("name") == "OBJECT_BUMPED") if n})
    boxes, obj_z, actions, motions = {}, {}, None, {}
    with h5py.File(scene / f"run_{ep}.hdf5", "r") as fh:
        demo = fh[f"data/demo_{env_id}"]
        joints = demo["states/articulation/robot/joint_position"][:]
        position, orientation = demo["ee_pose/position"][:], demo["ee_pose/orientation"][:]
        if "actions" in demo:
            actions = demo["actions"][:].astype(float)
        if "bbox/bbox_mm" in demo:
            boxes = {n: demo[f"bbox/bbox_mm/{n}"][:].astype(float) / 1000.0 for n in demo["bbox/bbox_mm"]}
        if "states/rigid_object" in demo:
            obj_z = {n: demo[f"states/rigid_object/{n}/root_pose"][:, 2].astype(float)
                     for n in demo["states/rigid_object"]}
            for n in bumped:  # an object without HDF5 root state stays unreplayed: its bumps are flagged
                group = demo["states/rigid_object"].get(n)
                if group is not None and "root_pose" in group and "root_velocity" in group:
                    motions[n] = motion_windows(group["root_pose"][:], group["root_velocity"][:])
    step_len = site_step_lengths(position, orientation)
    model = robot_model()

    def opening_mm(theta):
        return 1000.0 * np.asarray(model.opening_from_theta(theta), float)

    fq = joints[:, 7]

    def open_at(step):  # finger opening (mm) when env step `step` had been taken: HDF5 row step - 1
        return float(opening_mm(fq[min(max(int(step) - 1, 0), len(fq) - 1)])) if len(fq) else None

    site = np.asarray(position, float) + np.einsum("kij,j->ki", quat_wxyz_to_mats(orientation), SITE_OFFSET)

    def truth(s1, next_open):
        rr = min(max(s1 - 1, 0), len(site) - 1)
        end = min(rr + 1 + TRUTH_LIFT_ROWS, len(site), len(site) if next_open is None else max(next_open, rr + 1))
        return close_truth(site, boxes, obj_z, rr, end)

    segs = segment_records(events, open_at, row.get("episode_step"))
    closes = close_metrics(events, fq, opening_mm, tip_height_fn(position, orientation, fq, model) if len(fq) else None,
                           probe_drop_fn(position, orientation, opening_mm(fq)) if len(fq) else None)
    exit_reason = row.get("reham_exit_reason", row.get("v3_exit_reason"))
    budget = step_budget(segs, events, row.get("episode_step") or len(fq), row.get("policy_active_steps"),
                         horizon or None, bool(row["success"]), exit_reason)
    # Event-step <-> HDF5-row alignment: logged gap vs the encoder at row s - 1.
    mismatches = sum(1 for e in events if e["event"] == "v3_segment_end" and e["step"] and e.get("gap_mm") is not None
                     and abs(float(opening_mm(fq[min(e["step"], len(fq)) - 1])) - e["gap_mm"]) > 0.02)
    astra = row.get("astra") or {}
    requests = request_paths(ep_dir)
    out = {"task": task, "seed": seed, "episode": ep, "success": bool(row["success"]), "score": row.get("score"),
           "episode_step": row.get("episode_step"), "policy_active_steps": row.get("policy_active_steps"),
           "exit": exit_reason, "hdf5_rows": int(len(fq)), "hdf5_alignment_mismatches": mismatches,
           "official_log_success": bool(log.get("success")),
           "collisions": collision_metrics(log["events"], targets=task_targets().get(task), motions=motions),
           "closes": closes,
           "trace": trace_exec_metrics(events, step_len), "contact": contact_metrics(events, step_len, open_at),
           "standoff": standoff_metrics(events), "j5": j5_metrics(events), "budget": budget,
           "thin_closes": thin_close_metrics(events, closes["rows"], segs, truth if boxes else None),
           "joint_limit": joint_limit_incidents(events, segs, joints[:, :7], actions, model.limits[:7],
                                                budget["ran_out_of_steps"]),
           "flip": flip_funnel(events), "no_path": no_path_metrics(events),
           "model": {k: int(astra.get(k) or 0) for k in ("calls", "attempts", "input_tokens", "output_tokens",
                                                          "reasoning_tokens")},
           "v9_events": dict(Counter(e["event"] for e in events if e["event"].startswith("v9_")))}
    out["model"]["request_files"] = len(requests)
    out["trace_archive"] = trace_archive_metrics(ep_dir) if opts.get("trace_archive", True) else None
    out["audit"] = audit_requests(root, requests, horizon) if opts.get("audit", True) else None
    if opts.get("chassis", True):  # v9 chassis (PLAN 4.3): new keys only; G6a (H) adds collision keys
        out["chassis"], carried = chassis_episode(ep_dir, scene / f"run_{ep}.hdf5", env_id, events, out["collisions"],
                                                  task_targets().get(task), row.get("episode_step"))
        out["collisions"].update(carried)
    return out


# =============================================================================================== v9 chassis (Route B)
# Live-check metrics of the F7 / F8 / F9 chassis switches (analysis/reham_chassis_20261211/design: PLAN.md rev 2
# sections 4.1-4.3 and DECISIONS.md D6, D13, D18, D19, D22, D25, D35). New functions and new output keys only: every
# number above is unchanged. Reports and gate inputs only; the thresholds live in live/gates.py.
# Index rule (PLAN 4.1): the state when rb.steps == s is q9(s) = HDF5 row s - 1 (s = 0: initial_state); the command
# sent while rb.steps == p is actions row p and its result is q9(p + 1). A pre-step event at step p judges that command.
CH_BAND_M = 0.004            # F7 band_m (config.SelfCollisionEscapeParams): d12 below 4 mm = check()'s band
CH_ZONE_M = 0.0055           # F7 zone_m: 5.5 mm
CH_EPS_M = 1e-4              # F7 eps_m: "no worse than the plain coast" tolerance
CH_D12_CAP_M = 0.06          # DroidSelfCollisionCheck.distance's cap (F7's D12_CAP)
CH_FINE_CAP_M = 0.03         # fine_distance's cap; PLAN 1.1 calibrated sampler (slack 4.5 mm, 3 mm spacing, defaults)
CH_FINE_TOUCH_M = 1e-4       # G3c: contact steps whose start state has fine < 0.1 mm
CH_FINE_LOW_M = 3e-4         # D35: contact steps whose fine distance ends below 0.3 mm while decreasing
CH_FINE_WORSEN_M = 8e-4      # G3b report: a run starting inside the zone whose fine falls > 0.8 mm below its start
CH_PIN_MARGIN_RAD = 0.010    # G4a: a pinned start has a joint with m0 = min(margin(T.q[0]), margin(q_init)) < 10 mrad
CH_GRACE_CHECKS = 5          # F9 grace_steps + 1: stopped within 5 checks <=> stop step - first_step <= 4
CH_BRAKE_STEPS = 3           # run_timed brakes 3 steps after a stop that logs info.stop_q (PLAN 4.1)
CH_WRIST_JOINTS = (5, 6, 7)  # G4b wrist joints (1-based)
CH_WRIST_GAP_STEPS = 30      # G4b: per joint, stops more than 30 steps apart start a new incident
CH_WRIST_DEADLOCK = 3        # G4b: an incident of >= 3 stops is a deadlock (gate: J5 + J6 == 0, D13)
CH_INTERNAL_WRIST_RAD = 0.030  # G4b supplement (review R8): an internal run's joint_limit end counts for every wrist
#                                joint within 30 mrad of its limit at q9(last) (v8 acts below 10 mrad; a preview stop
#                                judges the predicted step, so its current margin can be larger: a superset)
CH_LOAD_INWARD_RAD = 0.002   # G4b load evidence: the last command stood >= 2 mrad inward of the joint ...
CH_LOAD_GAIN_RAD = 1e-4      # ... and that step raised the joint's margin by <= 0.1 mrad (F9_DESIGN 1.4)
CH_ZONE_SITE_M = 0.05        # G5a: grip site of FK(stop_q) within levels.ZONE of the path's first or last point
CH_CARRY_POS_M = 0.010       # G6a (H) hdf5_carried: object position in the EE frame within 10 mm of row a - 1 ...
CH_CARRY_ROT_RAD = 0.15      # ... its rotation relative to the EE within 0.15 rad ...
CH_CARRY_FINGER_RAD = 0.02   # ... finger_joint >= 0.02 rad on every row ...
CH_CARRY_EE_SHARE = 0.80     # ... and the EE moved >= 80 % of the object's displacement (net, rows a - 1 -> s - 1)
CH_CARRY_GHO_STEPS = 40      # H+ (gated with L, D38): a non-grasp GHO of a target whose next motion is within 40 steps
CH_TRACE_MODES = {"straight": "straight", "trace": "trace", "v0": "trace"}  # G5b: trace = trace + v0
# G4b named risk clusters (PLAN 4.2; D13: reported, never used to narrow the gate)
CH_RISK_CLUSTERS = (("WhiteMugsInBinTask", 6, 188, 223, "old full: J6, refused by F9's strict payload gate (D8)"),
                    ("WhiteMugsInBinTask", 5, 635, 666, "T1: J5, transit-only, outside F9's reach"))
F7_STEP_EVENTS = ("v9_f7_allowed", "v9_f7_scaled", "v9_f7_brake_scaled", "v9_f7_segment_start", "v9_f7_stopped",
                  "v9_f7_relieved")
F7_PRE_STEP = ("v9_f7_brake_scaled", "v9_f7_scaled", "v9_f7_allowed", "v9_f7_segment_start")  # by priority
_SELF_CHECK = None


def self_check():
    """DroidSelfCollisionCheck on robot_model() (the repo's src, read-only), one per process."""
    global _SELF_CHECK
    if _SELF_CHECK is None:
        from reham_robolab.droid_model import DroidSelfCollisionCheck
        _SELF_CHECK = DroidSelfCollisionCheck(robot_model())
    return _SELF_CHECK


def _rd(x, nd=6):
    return None if x is None else round(float(x), nd)


def _keyed(e, row):
    return dict(row, task=e["task"], seed=e["seed"], episode=e["episode"])


def chassis_flags(events):
    """{'F7', 'F8', 'F9'} -> on in this episode: harness_version's v9_flags, or any v9_f7_* / v9_f8_* / v9_f9_* event."""
    flags = set()
    for e in events:
        if e["event"] == "harness_version":
            flags.update(e.get("v9_flags") or [])
    names = {e["event"] for e in events}
    return {k: k in flags or any(n.startswith(f"v9_{k.lower()}_") for n in names) for k in ("F7", "F8", "F9")}


def hdf5_q9(joints, init=None):
    """PLAN 4.1 robot states: row s of the result is q9(s) = [q7, f, -f] (rb.q()), f = f_eff_from_theta(clip(
    finger_joint, 0, theta_max)), from HDF5 joint_position row s - 1; row 0 is the initial state (init =
    initial_state/articulation/robot/joint_position[0]; None: HDF5 row 0 stands in)."""
    rm = robot_model()
    J = np.asarray(joints, float)
    first = J[0] if init is None else np.asarray(init, float).reshape(-1)
    A = np.vstack([first[:8][None], J[:, :8]])
    f = np.asarray(rm.f_eff_from_theta(np.clip(A[:, 7], 0.0, rm.theta_max)), float).reshape(-1)
    return np.c_[A[:, :7], f, -f]


def joint_margins(q7, limits):
    """Per joint min(q - lo, hi - q) (rad) of the 7 arm joints."""
    lim = np.asarray(limits, float)[:7]
    q = np.asarray(q7, float)[..., :7]
    return np.minimum(q - lim[:, 0], lim[:, 1] - q)


def exec_stop_step(e):
    """PLAN 4.1 stop step of an exec_timed: last_step - 3 when info.stop_q is logged (guard_stop, tube_exit, contact:
    run_timed brakes 3 steps), else last_step (done, dropped, and the unreturned grip_lost / gap_rise / episode_end)."""
    info = e.get("info") or {}
    last = int(e["last_step"])
    return last - CH_BRAKE_STEPS if info.get("stop_q") is not None else last


def _binding_joint(info, limits, f9_on):
    """The binding joint (1-based) of a joint_limit guard stop: info.joint with F9 on, else argmin margin(stop_q)."""
    if f9_on and info.get("joint") is not None:
        return int(info["joint"])
    q = info.get("stop_q")
    if q is None:
        return None
    return int(np.argmin(joint_margins(np.asarray(q, float)[:7], limits))) + 1


def chassis_contact_runs(events, f7_on=False):
    """Contact runs (PLAN 4.1), each {first, last, skill, source, reason, f7}: executed steps first .. last (S0 .. S1),
    i.e. commands sent while rb.steps = first - 1 .. last - 1 from the start state q9(first - 1); first > last when the
    run took no action. F7 off (the controls): every v3_segment_end whose executed candidate (result.candidate) has
    profile contact or skill wait / set_gripper. F7 on: every v9_f7_segment (internal runs included, R7) with the F7
    per-step events logged since the previous one (f7), plus any v3 contact segment no v9_f7_segment covers
    (source v3_unlogged, no F7 events)."""
    v3 = []
    for e in events:
        if e["event"] != "v3_segment_end":
            continue
        cand, n = chosen_candidate(e), _actions(e)
        if cand.get("profile") == "contact" or cand.get("skill") in NON_MOVING_SKILLS:
            s = int(e["step"])
            v3.append({"first": s - n + 1, "last": s, "skill": cand.get("skill"), "source": "v3_segment_end",
                       "reason": (e.get("result") or {}).get("reason"), "f7": []})
    if not f7_on:
        return v3
    runs, buf = [], []
    for e in events:
        if e["event"] in F7_STEP_EVENTS:
            buf.append(e)
        elif e["event"] == "v9_f7_segment":
            runs.append({"first": int(e["seg_first_step"]), "last": int(e["seg_last_step"]), "skill": e.get("skill"),
                         "source": "v9_f7_segment", "reason": e.get("reason"), "f7": buf})
            buf = []
    logged = {(r["first"], r["last"]) for r in runs}
    runs += [dict(r, source="v3_unlogged") for r in v3 if r["last"] >= r["first"] and (r["first"], r["last"]) not in logged]
    return sorted(runs, key=lambda r: (r["first"], r["last"]))


def f7_step_class(evs):
    """(class, kind) of one executed contact command from F7's pre-step events at its step (PLAN 4.2 G3b). class:
      preview_miss  allowed or scaled on F7's own prediction: v9_f7_scaled, a brake-scaled step sent hand-scaled,
                    'clear' (not logged), in_zone_ok by D27.3's entry clause (d_pred >= entry - noise), any other kind;
      coast         a coast verdict;
      momentum      not worse than the plain coast: momentum, momentum_band, better_than_coast, in_zone_ok by D27.3's
                    coast clause (logged d_pred >= d_zero - eps_m).
    A v9_f7_brake_scaled step (D32) is classed by the sent step's verdict (kind, d_alpha against d_plain)."""
    x = name = None
    for name in F7_PRE_STEP:
        hits = [e for e in evs if e["event"] == name
                and not (name == "v9_f7_allowed" and e.get("kind") == "measured_in_band")
                and not (name == "v9_f7_segment_start" and e.get("decision") != "allowed")]
        if hits:
            x = hits[-1]
            break
    if x is None:
        return "preview_miss", "unlogged"
    if name == "v9_f7_scaled":
        return "preview_miss", "scaled"
    if name == "v9_f7_segment_start":
        return "preview_miss", f"segment_start:{x.get('verdict')}"
    kind, tag = x.get("kind"), ""
    d_pred, d_zero = x.get("d_pred"), x.get("d_zero")
    if name == "v9_f7_brake_scaled":
        if x.get("hand_scale") is not None or kind == "scaled":
            return "preview_miss", "brake_scaled:scaled"
        d_pred, d_zero, tag = x.get("d_alpha"), x.get("d_plain"), "brake_scaled:"
    if kind == "coast":
        return "coast", tag + "coast"
    if kind in ("momentum", "momentum_band", "better_than_coast"):
        return "momentum", tag + kind
    if kind == "in_zone_ok":
        if d_pred is not None and d_zero is not None and float(d_pred) >= float(d_zero) - CH_EPS_M:
            return "momentum", tag + "in_zone_ok:coast_clause"
        return "preview_miss", tag + "in_zone_ok:entry_clause"
    return "preview_miss", tag + str(kind)


def self_collision_metrics(events, d12, fine, runs=None, f7_on=None, episode_step=None):
    """PLAN 4.2 G3a / G3b / G3c and DECISIONS D35 on one episode. d12[s] = DroidSelfCollisionCheck.distance(q9(s)).d
    (cap 6 cm); fine = fine_distance(q9(s)).d (calibrated sampler, cap 3 cm), a callable of s or an array; runs =
    chassis_contact_runs(events, f7_on).
    G3a: a chain member is a 0-action v3_segment_end with reason robot_self_collision, or with a 0-action
    v9_f7_stopped or a v9_f7_escalated at its step since the previous v3_segment_end; a chain = the members at one step
    with no action executed between them (0-action ends of other reasons, e.g. a no_path transit, do not break it: the
    robot did not move); a deadlock = a chain of >= 2 with a blind member (no v9_f7_stopped since the previous
    v3_segment_end) or
    no later event past its step (or the episode's last step). Band starts: a v3_segment_start with d12 < 4 mm, steps
    and model calls (v3_request) until d12 >= 5.5 mm.
    G3b: a drop = a contact run starting at d12 >= 5.5 mm with a row below 4 mm; its entries (q9(p) >= 4 mm, q9(p + 1)
    < 4 mm) are classed by f7_step_class (no_f7 with F7 off); a drop is a preview-miss drop when any entry is one.
    Reports: transit executions with a row below 4 mm, v9_f7_transit.measured_end_d < 4 mm, in-zone worsening, the
    entered_band stops. G3c: fine at every contact step's start state; per episode the minimum, and the steps below
    0.1 mm that F7 allowed with a kind other than coast. D35: contact steps whose fine ends below 0.3 mm while
    decreasing, with F7's kind (the literal reading). D40 entry reading (new keys fine_entry_low_*): in a contact run
    whose entry state q9(first - 1) is inside F7's zone (d12 < 5.5 mm; outside it the 3 cm fine cap makes 'entry'
    meaningless), the steps whose fine ends more than 0.3 mm below the entry fine while decreasing."""
    if f7_on is None:
        f7_on = chassis_flags(events)["F7"]
    if runs is None:
        runs = chassis_contact_runs(events, f7_on)
    entry_rows = []
    d12 = np.asarray(d12, float)
    fine_at = fine if callable(fine) else (lambda s, _a=np.asarray(fine, float): float(_a[s]))
    n_states = len(d12)

    def inside(s):
        return 0 <= s < n_states

    # ---- G3a
    ep_last = max([int(e.get("step") or 0) for e in events] + [int(episode_step or 0)])
    refusals, chains, escalations, pending, since, cur = [], [], [], [], [], None
    for i, e in enumerate(events):
        name = e["event"]
        if name in ("v9_f7_stopped", "v9_f7_escalated"):
            since.append(e)
            if name == "v9_f7_escalated":
                pending.append({"step": int(e["step"]), "candidate": e.get("candidate"), "profile": e.get("profile"),
                                "remaining": e.get("remaining"), "self_stop": e.get("self_stop")})
            continue
        if name != "v3_segment_end":
            continue
        res, n, s = e.get("result") or {}, _actions(e), int(e["step"])
        self_ref = res.get("reason") == "robot_self_collision"
        f7_zero = any(x["event"] == "v9_f7_stopped" and int(x.get("actions") or 0) == 0 and int(x["step"]) == s
                      for x in since)
        f7_esc = any(x["event"] == "v9_f7_escalated" and int(x["step"]) == s for x in since)
        member = n == 0 and (self_ref or f7_zero or f7_esc)
        blind = member and not any(x["event"] == "v9_f7_stopped" for x in since)
        for r in pending:
            r.update(end_step=s, final_reason=res.get("reason"), final_actions=n,
                     self_escalated_reason=res.get("self_escalated_reason"))
        escalations += pending
        pending, since = [], []
        if n == 0 and self_ref:
            refusals.append({"step": s, "blind": bool(blind), "self_stop": res.get("self_stop")})
        if n > 0 or (cur is not None and cur["step"] != s):  # the robot moved: the chain ends
            if cur is not None:
                chains.append(cur)
            cur = None
        if member and cur is not None:  # same step, nothing executed since: 0-action non-members do not break it
            cur.update(members=cur["members"] + 1, blind=cur["blind"] or blind, last_index=i)
        elif member:
            cur = {"step": s, "members": 1, "blind": bool(blind), "last_index": i}
    if cur is not None:
        chains.append(cur)
    escalations += pending
    chain_rows = []
    for c in chains:
        if c["members"] < 2:
            continue
        later = max([int(x.get("step") or 0) for x in events[c["last_index"] + 1:]] + [c["step"]])
        never = later <= c["step"] or c["step"] >= ep_last
        chain_rows.append({"step": c["step"], "members": c["members"], "blind": c["blind"],
                           "never_moves_again": bool(never), "deadlock": bool(c["blind"] or never)})
    band_starts, calls, open_until = [], [(i, int(e.get("step") or 0)) for i, e in enumerate(events)
                                          if e["event"] == "v3_request"], -1
    for i, e in enumerate(events):
        if e["event"] != "v3_segment_start":
            continue
        s = int(e["step"])
        if s <= open_until or not inside(s) or d12[s] >= CH_BAND_M:
            continue
        above = np.flatnonzero(d12[s:] >= CH_ZONE_M)
        t = s + int(above[0]) if len(above) else None
        band_starts.append({"step": s, "d12_m": _rd(d12[s]), "escape_step": t, "steps": None if t is None else t - s,
                            "calls": sum(1 for j, cs in calls if j > i and (t is None or cs < t)),
                            "escaped": t is not None})
        open_until = t if t is not None else 1 << 60

    # ---- G3b, G3c, D35 over the contact runs
    drops, worsening, touch_rows, low_rows = [], [], [], []
    contact_steps = touch = 0
    touch_non_coast = 0 if f7_on else None
    fine_min = fine_min_step = None
    for r in runs:
        first, last = r["first"], r["last"]
        if last < first or not inside(first - 1) or not inside(last):
            continue
        pre = defaultdict(list)
        for x in r["f7"]:
            pre[int(x["step"])].append(x)

        def klass(p, _pre=pre):
            return f7_step_class(_pre.get(p, [])) if f7_on else ("no_f7", "no_f7")
        start, steps = first - 1, range(first - 1, last)
        contact_steps += len(steps)
        if d12[start] >= CH_ZONE_M and d12[first:last + 1].min() < CH_BAND_M:
            entries = []
            for p in steps:
                if d12[p] >= CH_BAND_M and d12[p + 1] < CH_BAND_M:
                    c, k = klass(p)
                    entries.append({"step": p, "class": c, "kind": k, "d12_before_m": _rd(d12[p]),
                                    "d12_after_m": _rd(d12[p + 1])})
            cls = ("preview_miss" if any(x["class"] == "preview_miss" for x in entries)
                   else entries[0]["class"] if entries else "unknown")
            drops.append({"first": first, "last": last, "skill": r["skill"], "source": r["source"],
                          "reason": r["reason"], "start_d12_m": _rd(d12[start]),
                          "min_d12_m": _rd(d12[first:last + 1].min()), "class": cls, "entries": entries})
        if d12[start] < CH_ZONE_M:
            f0 = fine_at(start)
            k = min(range(first, last + 1), key=fine_at)
            if fine_at(k) < f0 - CH_FINE_WORSEN_M:
                worsening.append({"first": first, "last": last, "skill": r["skill"], "start_d12_m": _rd(d12[start]),
                                  "start_fine_m": _rd(f0), "min_fine_m": _rd(fine_at(k)), "min_step": k})
        for p in steps:
            f0, f1 = fine_at(p), fine_at(p + 1)
            if fine_min is None or f0 < fine_min:
                fine_min, fine_min_step = f0, p
            if f0 < CH_FINE_TOUCH_M:
                touch += 1
                c, k = klass(p)
                if f7_on and c != "coast":
                    touch_non_coast += 1
                touch_rows.append({"step": p, "fine_m": _rd(f0), "class": c, "kind": k, "skill": r["skill"]})
            if f1 < CH_FINE_LOW_M and f1 < f0:
                c, k = klass(p)
                low_rows.append({"step": p, "fine_before_m": _rd(f0), "fine_after_m": _rd(f1), "class": c, "kind": k,
                                 "skill": r["skill"], "d12_after_m": _rd(d12[p + 1])})
            if d12[start] < CH_ZONE_M and f1 < fine_at(start) - CH_FINE_LOW_M and f1 < f0:     # D40 entry reading
                c, k = klass(p)
                entry_rows.append({"step": p, "first": first, "fine_entry_m": _rd(fine_at(start)),
                                   "fine_before_m": _rd(f0), "fine_after_m": _rd(f1), "class": c, "kind": k,
                                   "skill": r["skill"], "d12_entry_m": _rd(d12[start]),
                                   "d12_after_m": _rd(d12[p + 1])})
    transit_rows, end_below = [], 0
    for e in events:
        if e["event"] != "exec_timed":
            continue
        a, b = int(e["first_step"]), int(e["last_step"])
        if b < a or not inside(a - 1) or not inside(b):
            continue
        end_below += bool(d12[b] < CH_BAND_M)
        seg = d12[a:b + 1]
        if seg.min() < CH_BAND_M:
            k = int(np.argmin(seg))
            transit_rows.append({"request_id": e.get("request_id"), "status": e.get("status"), "first_step": a,
                                 "last_step": b, "start_d12_m": _rd(d12[a - 1]), "min_d12_m": _rd(seg[k]),
                                 "min_step": a + k, "end_d12_m": _rd(d12[b])})
    d_err, d_checked = None, 0
    for r in runs:
        for x in r["f7"]:
            s, d = int(x["step"]), x.get("d_now")
            if d is not None and inside(s) and d12[s] < CH_FINE_CAP_M and float(d) < CH_FINE_CAP_M:
                d_checked += 1
                d_err = max(d_err or 0.0, abs(float(d) - float(d12[s])))
    drop_classes = Counter(d["class"] for d in drops)
    return {"f7_on": bool(f7_on),
            "zero_action_self_refusals": len(refusals), "blind_refusals": sum(r["blind"] for r in refusals),
            "refusal_rows": refusals, "chains": chain_rows, "deadlock_incidents": sum(c["deadlock"] for c in chain_rows),
            "escalations": escalations, "band_starts": band_starts,
            "band_starts_unescaped": sum(not b["escaped"] for b in band_starts),
            "contact_runs": sum(r["last"] >= r["first"] for r in runs), "contact_steps": contact_steps,
            "unlogged_runs": sum(r["source"] == "v3_unlogged" for r in runs),
            "drops": len(drops), "drops_by_class": dict(drop_classes),
            "preview_miss_drops": drop_classes.get("preview_miss", 0), "drop_rows": drops,
            "transit_band_rows": transit_rows, "transit_end_below_band_hdf5": end_below,
            "f7_transit_end_below_band": sum(e["event"] == "v9_f7_transit" and e.get("measured_end_d") is not None
                                             and float(e["measured_end_d"]) < CH_BAND_M for e in events),
            "in_zone_worsening": worsening,
            "entered_band_stops": sum(e["event"] == "v9_f7_stopped" and e.get("kind") == "entered_band"
                                      for e in events),
            "fine_min_m": _rd(fine_min), "fine_min_step": fine_min_step, "fine_touch_steps": touch,
            "fine_touch_allowed_non_coast": touch_non_coast, "fine_touch_rows": touch_rows,
            "fine_low_decreasing": len(low_rows), "fine_low_rows": low_rows,
            "logged_d_now_checked": d_checked, "logged_d_now_max_err_m": d_err,
            "fine_entry_low_decreasing": len(entry_rows), "fine_entry_low_rows": entry_rows}


def pinned_start_outcomes(events, q9=None, plans=None, limits=None, f9_on=None):
    """PLAN 4.2 G4a. A pinned start is an exec_timed with a joint j whose m0 = min(margin(T.q[0]), margin(q_init)) <
    10 mrad (q_init = q9(first_step - 1); T.q[0] = plans[request_id]['q0'] from trace/req_<id>.pkl); with F9 on,
    info.pinned_start / info.start_margin_rad are used when logged, and an execution with a v9_f9_start_relief is
    pinned. (i) k1_pinned_stops: guard_stop, group joint_limit, info.step == 1, binding joint pinned (any start margin:
    k1_joint_limit_stops). (ii) outcomes: pinned-start executions ending status != done within 5 checks (stop step by
    exec_stop_step), plus every v9_f9_start_stop with reason grace_expired (once per request). F9's self_clearance start
    stops are listed, not counted."""
    if limits is None:
        limits = robot_model().limits[:7]
    if f9_on is None:
        f9_on = chassis_flags(events)["F9"]
    plans = plans or {}
    relief_ids = {e.get("request_id") for e in events if e["event"] == "v9_f9_start_relief"}
    pinned_rows, k1_rows, outcome_rows = [], [], []
    executions = missing_plan = disagree = 0
    for e in events:
        if e["event"] != "exec_timed":
            continue
        executions += 1
        info, rid, first, status = e.get("info") or {}, e.get("request_id"), int(e["first_step"]), e.get("status")
        stop = exec_stop_step(e)
        parts = []
        if q9 is not None and 0 <= first - 1 < len(q9):
            parts.append(joint_margins(q9[first - 1][:7], limits))
        q0 = (plans.get(rid) or {}).get("q0")
        if q0 is not None:
            parts.append(joint_margins(q0, limits))
        else:
            missing_plan += 1
        m0 = np.minimum.reduce(parts) if parts else None
        joints = [] if m0 is None else [int(j) + 1 for j in np.flatnonzero(m0 < CH_PIN_MARGIN_RAD)]
        pinned, source = bool(joints), "hdf5" if q0 is not None else "hdf5_init_only"
        f9_margin = np.asarray(info["start_margin_rad"], float).reshape(-1) if (
            f9_on and info.get("start_margin_rad") is not None) else None
        if f9_on and info.get("pinned_start") is not None:
            disagree += bool(info["pinned_start"]) != pinned
            pinned, source = bool(info["pinned_start"]), "f9"
        elif f9_margin is not None:
            f9_pinned = bool((f9_margin < CH_PIN_MARGIN_RAD).any())
            disagree += f9_pinned != pinned
            pinned, source = f9_pinned, "f9"
        if rid in relief_ids and not pinned:
            pinned, source = True, "v9_f9_start_relief"
        row = {"request_id": rid, "first_step": first, "last_step": int(e["last_step"]), "status": status,
               "stop_step": stop, "checks": stop - first + 1, "pinned_joints": joints, "source": source,
               "m0_min_mrad": None if m0 is None else _rd(1e3 * float(m0.min()), 3)}
        if pinned:
            pinned_rows.append(row)
        if status == "guard_stop" and info.get("group") == "joint_limit" and int(info.get("step") or 0) == 1:
            j = _binding_joint(info, limits, f9_on)
            if f9_margin is not None and j is not None:
                bound = bool((f9_margin[j - 1] if len(f9_margin) == 7 else f9_margin.min()) < CH_PIN_MARGIN_RAD)
            elif f9_on and info.get("pinned_start") is not None:
                bound = bool(info["pinned_start"])
            else:
                bound = j is not None and m0 is not None and bool(m0[j - 1] < CH_PIN_MARGIN_RAD)
            k1_rows.append(dict(row, joint=j, binding_pinned=bool(bound),
                                m0_joint_mrad=None if m0 is None or j is None else _rd(1e3 * m0[j - 1], 3)))
        if pinned and status != "done" and stop - first + 1 <= CH_GRACE_CHECKS:
            outcome_rows.append(dict(row, outcome_source="exec_timed"))
    counted = {r["request_id"] for r in outcome_rows}
    grace_expired, self_clearance = 0, []
    for e in events:
        if e["event"] != "v9_f9_start_stop":
            continue
        # F9's check counter is `n` (PLAN 1.3, the built guard); `k1` (F9_DESIGN 2.6's name, None with the built code)
        # stays for the existing outputs
        brief = {"request_id": e.get("request_id"), "step": e.get("step"), "k1": e.get("k1"), "joint": e.get("joint"),
                 "reason": e.get("reason"), "n": e.get("n")}
        if e.get("reason") == "grace_expired":
            grace_expired += 1
            if e.get("request_id") is None or e.get("request_id") not in counted:
                outcome_rows.append(dict(brief, status="grace_expired", outcome_source="v9_f9_start_stop"))
                counted.add(e.get("request_id"))
        elif e.get("reason") == "self_clearance":
            self_clearance.append(brief)
    return {"executions": executions, "plans_missing": missing_plan, "pinned_starts": len(pinned_rows),
            "pinned_rows": pinned_rows, "k1_joint_limit_stops": len(k1_rows),
            "k1_pinned_stops": sum(r["binding_pinned"] for r in k1_rows), "k1_rows": k1_rows,
            "outcomes": len(outcome_rows), "outcomes_by_status": dict(Counter(r["status"] for r in outcome_rows)),
            "outcome_rows": outcome_rows, "grace_expired": grace_expired,
            "f9_self_clearance_start_stops": self_clearance, "f9_field_disagreements": disagree}


def _load_evidence(q9, actions, limits, joint, s):
    """G4b per-stop load evidence (F9_DESIGN 1.4) at stop step s, joint (1-based): the last executed command (actions
    row s - 1) stood >= 2 mrad inward of the joint's state q9(s) (inward = away from its nearer limit) and that step
    raised the joint's margin (q9(s - 1) -> q9(s)) by <= 0.1 mrad. None without the rows or the actions."""
    if q9 is None or actions is None or not 1 <= s < len(q9) or s - 1 >= len(actions):
        return None
    j = joint - 1
    lo, hi = (float(v) for v in np.asarray(limits, float)[j])
    q_now, q_prev = float(q9[s][j]), float(q9[s - 1][j])
    sign = 1.0 if q_now - lo < hi - q_now else -1.0
    applied = sign * (float(actions[s - 1][j]) - q_now)
    gain = min(q_now - lo, hi - q_now) - min(q_prev - lo, hi - q_prev)
    return {"applied_inward_mrad": _rd(1e3 * applied, 3), "gain_mrad": _rd(1e3 * gain, 3),
            "load": bool(applied >= CH_LOAD_INWARD_RAD and gain <= CH_LOAD_GAIN_RAD)}


def wrist_pin_metrics(events, q9=None, actions=None, limits=None, f9_on=None):
    """PLAN 4.2 G4b (F9_DESIGN 1.4, D13). Wrist stops: contact = v3_segment_end reason joint_limit with result.joint in
    {5, 6, 7} at the event step; transit = exec_timed guard_stop group joint_limit whose binding joint (_binding_joint)
    is in {5, 6, 7}, at exec_timed's stop step. Per joint the stops are sorted and split at gaps > 30 steps; an incident
    of >= 3 stops is a deadlock (gate J5 + J6 == 0). Each stop carries its load evidence (_load_evidence); the legacy
    j5_metrics count rides along.
    Conservative supplement (step-4 review R8, D13 strict; empty for the controls, which log no v9 events):
      f9_stop        a v9_f9_stop of a wrist joint (F9 ends the segment through _guard_stop with its own reason) that no
                     joint_limit v3_segment_end of the same joint at the same step already counts;
      f9_start_stop  a v9_f9_start_stop of a wrist joint whose request has no counted transit wrist stop;
      internal       a v9_f7_segment that moved (actions > 0) and ended joint_limit with no joint_limit
                     v3_segment_end at its last step (execute() returns at once after a moving run, so only an internal
                     run, P2's retract or _transit's settle wait, ends so): one stop for every wrist joint within
                     CH_INTERNAL_WRIST_RAD of its limit at q9(last) (v9_f7_segment logs no joint; a superset).
    0-action unmatched joint_limit segment ends (an alternative that failed in place before another moved) are listed
    only (joint_limit_ends_0_action); an internal end without q9 is unresolved (gates.py fails G4b on any).
    j5_j6_deadlocks_plan_literal = the PLAN 4.2 sources only (contact v3_segment_end, transit exec_timed)."""
    if limits is None:
        limits = robot_model().limits[:7]
    if f9_on is None:
        f9_on = chassis_flags(events)["F9"]
    stops, jl_steps = [], defaultdict(set)
    for e in events:
        if e["event"] == "v3_segment_end" and (e.get("result") or {}).get("reason") == "joint_limit":
            j = (e.get("result") or {}).get("joint")
            jl_steps[int(e["step"])].add(j)
            if j in CH_WRIST_JOINTS:
                stops.append({"step": int(e["step"]), "joint": int(j), "source": "contact", "actions": _actions(e)})
        elif e["event"] == "exec_timed" and e.get("status") == "guard_stop":
            info = e.get("info") or {}
            if info.get("group") != "joint_limit":
                continue
            j = _binding_joint(info, limits, f9_on)
            if j in CH_WRIST_JOINTS:
                stops.append({"step": exec_stop_step(e), "joint": int(j), "source": "transit",
                              "request_id": e.get("request_id")})
    literal = len(stops)
    transit_rids = {s["request_id"] for s in stops if s["source"] == "transit"}
    exec_stop = {e.get("request_id"): exec_stop_step(e) for e in events if e["event"] == "exec_timed"}
    f9_steps, zero_action, unresolved = set(), [], []
    for e in events:
        name = e["event"]
        j = e.get("joint")
        if name == "v9_f9_stop" and j in CH_WRIST_JOINTS:
            f9_steps.add(int(e["step"]))
            if int(j) not in jl_steps.get(int(e["step"]), set()):
                stops.append({"step": int(e["step"]), "joint": int(j), "source": "f9_stop",
                              "reason": e.get("reason")})
        elif name == "v9_f9_start_stop" and j in CH_WRIST_JOINTS and e.get("request_id") not in transit_rids:
            rid = e.get("request_id")
            stops.append({"step": exec_stop.get(rid, int(e["step"])), "joint": int(j), "source": "f9_start_stop",
                          "request_id": rid, "reason": e.get("reason")})
            transit_rids.add(rid)
    for e in events:
        if e["event"] != "v9_f7_segment" or str(e.get("reason")) != "joint_limit":
            continue
        last = int(e["seg_last_step"])
        if last in jl_steps or last in f9_steps:
            continue
        row = {"step": last, "first": int(e["seg_first_step"]), "skill": e.get("skill"), "actions": e.get("actions")}
        if not int(e.get("actions") or 0):
            zero_action.append(row)
            continue
        if q9 is None or not 0 <= last < len(q9):
            unresolved.append(row)
            continue
        m = joint_margins(q9[last][:7], limits)
        for j in CH_WRIST_JOINTS:
            if m[j - 1] < CH_INTERNAL_WRIST_RAD:
                stops.append({"step": last, "joint": j, "source": "internal", "skill": e.get("skill"),
                              "margin_mrad": _rd(1e3 * m[j - 1], 3)})
    for s in stops:
        s["evidence"] = _load_evidence(q9, actions, limits, s["joint"], s["step"])

    def cluster(stop_list):
        incidents = []
        for j in CH_WRIST_JOINTS:
            cur = []
            for s in sorted((x for x in stop_list if x["joint"] == j), key=lambda x: x["step"]):
                if cur and s["step"] - cur[-1]["step"] > CH_WRIST_GAP_STEPS:
                    incidents.append(cur)
                    cur = []
                cur.append(s)
            if cur:
                incidents.append(cur)
        return [{"joint": c[0]["joint"], "first": c[0]["step"], "last": c[-1]["step"], "stops": len(c),
                 "sources": dict(Counter(x["source"] for x in c)),
                 "transit_only": all(x["source"] == "transit" for x in c),
                 "load_evidence": sum(bool(x["evidence"] and x["evidence"]["load"]) for x in c),
                 "evidence_known": sum(x["evidence"] is not None for x in c),
                 "deadlock": len(c) >= CH_WRIST_DEADLOCK} for c in incidents]
    rows = cluster(stops)
    dead = Counter(str(r["joint"]) for r in rows if r["deadlock"])
    dead_literal = Counter(str(r["joint"]) for r in cluster(stops[:literal]) if r["deadlock"])
    return {"stops": len(stops), "stops_by_joint": dict(Counter(str(s["joint"]) for s in stops)),
            "stops_by_source": dict(Counter(s["source"] for s in stops)), "incidents": rows,
            "deadlocks_by_joint": {str(j): dead.get(str(j), 0) for j in CH_WRIST_JOINTS},
            "j5_j6_deadlocks": dead.get("5", 0) + dead.get("6", 0), "j7_deadlocks": dead.get("7", 0),
            "legacy_j5_deadlocks": j5_metrics(events)["deadlock_incidents"], "stop_rows": stops,
            # step-4 review R8: the PLAN-literal count beside the conservative one, and the ends listed only
            "j5_j6_deadlocks_plan_literal": dead_literal.get("5", 0) + dead_literal.get("6", 0),
            "supplement_stops": len(stops) - literal, "joint_limit_ends_0_action": zero_action,
            "joint_limit_ends_unresolved": unresolved}


def chassis_plans(ep_dir, request_ids):
    """{request_id: {q0, p0, p1}} of the given requests from trace/req_<id>.pkl: resp.timed.q[0] (7,) (None without
    q) and the path's first and last grip-site points resp.timed.p[0], p[-1]. Missing pickles are left out."""
    global _TRACE_IMPORTED
    folder = Path(ep_dir) / "trace"
    out = {}
    if not folder.is_dir():
        return out
    if not _TRACE_IMPORTED:
        import traceplan.contract  # noqa: F401 -- classes needed to unpickle the archive
        _TRACE_IMPORTED = True
    for rid in sorted({r for r in request_ids if r is not None}):
        path = folder / f"req_{rid}.pkl"
        if not path.is_file():
            continue
        with path.open("rb") as fh:
            _, rs = pickle.load(fh)
        T = getattr(rs, "timed", None)
        if T is None or not len(T.p):
            continue
        q = getattr(T, "q", None)
        out[rid] = {"q0": None if q is None or not len(q) else np.asarray(q[0], float)[:7],
                    "p0": np.asarray(T.p[0], float), "p1": np.asarray(T.p[-1], float)}
    return out


def zone_stop_metrics(events, plans=None, site_fn=None):
    """PLAN 4.2 G5a (port of design/f8_tools/census.py). A zone stop is an exec_timed with status guard_stop, info.group
    != joint_limit, a matching guard_defect (same request_id, kind guard_stop; the one at the same step, else the
    first) with explanation geometry_disagreement, and the grip site of FK(info.stop_q) within 5 cm of the path's first
    or last point (plans: chassis_plans). PE-12-grace rows (the execution logged v9_f9_start_relief and stopped within 5
    checks) are left out of zone_stops (kept in zone_stops_with_grace). rate = zone_stops / every exec_timed. Reported:
    v9_f8_relief / v9_f8_zone_stop counts, zone stops without a v9_f8_zone_stop (F8 on only), F8 releases by the anchor
    clearance c > 0 / c <= 0 (the c > 0 ones listed for G6b).
    Conservative count (new keys, step-4 review R4/R8; the G5a gate input): zone_stops plus every other non-joint-limit
    guard stop (PE-12-grace rows still left out) whose stop site lies in a start/end zone whatever its guard_defect
    says (none, scene_changed or tracking_left_tube: tracemotion.defect labels a zone stop so whenever the scene version
    changed or the tracking ratio passed 1 anywhere on the path), or whose zone is unknown (no plan or no stop_q), or
    whose request logged a v9_f8_zone_stop. Each extra row names why (conservative_extra_rows)."""
    plans = plans or {}
    if site_fn is None:
        rm = robot_model()

        def site_fn(q7):
            return np.asarray(rm.site_pose(rm.full_q(np.asarray(q7, float)[None]))[1][0], float)
    defects = defaultdict(list)
    for e in events:
        if e["event"] == "guard_defect" and e.get("kind") == "guard_stop":
            defects[e.get("request_id")].append(e)
    relief_ids = {e.get("request_id") for e in events if e["event"] == "v9_f9_start_relief"}
    f8_zone = [e for e in events if e["event"] == "v9_f8_zone_stop"]
    f8_relief = [e for e in events if e["event"] == "v9_f8_relief"]
    f8_on = chassis_flags(events)["F8"]
    f8_ids = {e.get("request_id") for e in f8_zone}
    rows, executions, guard_stops, unclassified, geometry = [], 0, 0, 0, 0
    extra, explained, no_defect = [], Counter(), 0
    for e in events:
        if e["event"] != "exec_timed":
            continue
        executions += 1
        info = e.get("info") or {}
        if e.get("status") != "guard_stop" or info.get("group") == "joint_limit":
            continue
        guard_stops += 1
        rid, ds = e.get("request_id"), defects.get(e.get("request_id"), [])
        match = [x for x in ds if x.get("step") == e.get("step")] or ds
        explanation = match[0].get("explanation") if match else None
        geometry += explanation == "geometry_disagreement"
        explained[str(explanation)] += 1
        no_defect += not ds
        plan, q = plans.get(rid), info.get("stop_q")
        stop = exec_stop_step(e)
        checks = stop - int(e["first_step"]) + 1
        d0 = d1 = None
        if plan is None or q is None:
            unclassified += 1
        else:
            site = site_fn(np.asarray(q, float)[:7])
            d0, d1 = float(np.linalg.norm(site - plan["p0"])), float(np.linalg.norm(site - plan["p1"]))
        in_zone = None if d0 is None else bool(d0 < CH_ZONE_SITE_M or d1 < CH_ZONE_SITE_M)
        row = {"request_id": rid, "first_step": int(e["first_step"]), "stop_step": stop, "checks": checks,
               "group": info.get("group"), "clearance": info.get("clearance"), "need": info.get("need"),
               "d_start_m": _rd(d0), "d_end_m": _rd(d1), "near_start": None if d0 is None else bool(d0 < CH_ZONE_SITE_M),
               "near_end": None if d1 is None else bool(d1 < CH_ZONE_SITE_M),
               "pe12_grace": bool(rid in relief_ids and checks <= CH_GRACE_CHECKS)}
        if explanation == "geometry_disagreement" and in_zone:
            rows.append(row)
            continue
        why = ("zone_unknown" if in_zone is None else f"in_zone:{explanation}" if in_zone
               else "v9_f8_zone_stop" if rid in f8_ids else None)
        if why is not None:
            extra.append(dict(row, explanation=explanation, why=why, f8_zone_stop=rid in f8_ids))
    zone = sum(not r["pe12_grace"] for r in rows)
    zone_cons = zone + sum(not r["pe12_grace"] for r in extra)

    def c_of(e):
        return None if e.get("anchor_c") is None else float(e["anchor_c"])
    return {"exec_timed": executions, "guard_stops": guard_stops, "geometry_disagreement": geometry,
            "unclassified": unclassified, "zone_stops": zone, "zone_stops_with_grace": len(rows),
            "grace_rows": len(rows) - zone, "rate": zone / executions if executions else None,
            "rate_with_grace": len(rows) / executions if executions else None, "rows": rows,
            "no_guard_defect": no_defect, "explanations": dict(sorted(explained.items())),
            "zone_stops_conservative": zone_cons, "rate_conservative": zone_cons / executions if executions else None,
            "conservative_extra_rows": extra,
            "f8_on": bool(f8_on), "f8_relief": len(f8_relief), "f8_zone_stop": len(f8_zone),
            "zone_stops_without_f8_event": sum(r["request_id"] not in f8_ids for r in rows) if f8_on else None,
            "f8_relief_c_pos": sum(c_of(e) is not None and c_of(e) > 0 for e in f8_relief),
            "f8_relief_c_nonpos": sum(c_of(e) is not None and c_of(e) <= 0 for e in f8_relief),
            "f8_relief_c_unknown": sum(c_of(e) is None for e in f8_relief),
            "f8_relief_c_pos_rows": [{"request_id": e.get("request_id"), "step": e.get("step"),
                                      "at_step": e.get("at_step"), "anchor_c": c_of(e)}
                                     for e in f8_relief if c_of(e) is not None and c_of(e) > 0]}


def trace_refusal_rates(events):
    """PLAN 4.2 G5b. Tier-1 trace_request / trace_result pairs (joined by id, in log order; a request with tier 2 is
    left out) per mode m in {straight, trace (= trace + v0)}: U_m = 1 - certified / requests. Reported: raw result
    counts, unpaired requests, v9_f8_look_rule relabels, v9_f7_trace refusals that ended uncertified and rerouted
    requests, v9_f8_arm_end_floor gains inside / outside the map (out_of_map_kept)."""
    pending, by, tier2, unpaired = {}, {}, 0, 0
    for e in events:
        if e["event"] == "trace_request":
            unpaired += e.get("id") in pending
            pending[e.get("id")] = e
        elif e["event"] == "trace_result" and e.get("id") in pending:
            rq = pending.pop(e["id"])
            if rq.get("tier") not in (None, 1):
                tier2 += 1
                continue
            row = by.setdefault(CH_TRACE_MODES.get(rq.get("mode"), "other"),
                                {"requests": 0, "certified": 0, "results": Counter()})
            row["requests"] += 1
            row["certified"] += e.get("result") == "certified"
            row["results"][str(e.get("result"))] += 1
    out = {}
    for m in ("straight", "trace", "other"):
        r = by.get(m, {"requests": 0, "certified": 0, "results": Counter()})
        out[m] = {"requests": r["requests"], "certified": r["certified"],
                  "U": 1.0 - r["certified"] / r["requests"] if r["requests"] else None, "results": dict(r["results"])}
    floor = [e for e in events if e["event"] == "v9_f8_arm_end_floor"]
    f7t = [e for e in events if e["event"] == "v9_f7_trace"]
    out.update(tier2_excluded=tier2, unpaired=unpaired + len(pending),
               f8_look_rule=sum(e["event"] == "v9_f8_look_rule" for e in events),
               f7_trace_refused_uncertified=sum(bool(e.get("refused")) and e.get("result") != "certified" for e in f7t),
               f7_trace_rerouted=sum(bool(e.get("rerouted")) for e in f7t),
               f8_arm_end_floor=len(floor), f8_arm_end_floor_outside_map=sum(bool(e.get("out_of_map_kept")) for e in floor),
               f8_arm_end_floor_inside_map=sum(not e.get("out_of_map_kept") for e in floor))
    return out


def chassis_events(events):
    """Counts of the chassis switch events (v9_f7_*, v9_f8_*, v9_f9_* and v9_switch_log_error) by name and decision
    (any name, so new events such as v9_f7_brake_scaled are counted as they come; a missing decision is 'None')."""
    out = defaultdict(Counter)
    for e in events:
        name = e["event"]
        if name.startswith(("v9_f7_", "v9_f8_", "v9_f9_")) or name == "v9_switch_log_error":
            out[name][str(e.get("decision"))] += 1
    return {name: dict(sorted(c.items())) for name, c in sorted(out.items())}


def hdf5_carried(obj_pose, ee_position, ee_orientation, finger, a, s):
    """PLAN 4.2 G6a (H): is object o carried by the hand over its replayed motion window [a, s] (official steps; HDF5
    rows a - 1 .. s - 1)? True iff over those rows o's root position in the EE frame (ee_pose position + wxyz) stays
    within 10 mm of its row a - 1 value and its rotation relative to the EE within 0.15 rad, finger_joint >= 0.02 rad on
    every row, and the EE moved >= 80 % of o's displacement (net, row a - 1 -> row s - 1). obj_pose = the object's
    root_pose rows (x, y, z, qw, qx, qy, qz). Returns the verdict, the first failed test and the measured values."""
    r0, r1 = int(a) - 1, int(s) - 1
    n = min(len(obj_pose), len(ee_position), len(ee_orientation), len(finger))
    if r0 < 0 or r1 >= n or r1 < r0:
        return {"carried": False, "reason": "rows_out_of_range"}
    pose = np.asarray(obj_pose, float)[r0:r1 + 1]
    pe, po = np.asarray(ee_position, float)[r0:r1 + 1], pose[:, :3]
    Re, Ro = quat_wxyz_to_mats(np.asarray(ee_orientation, float)[r0:r1 + 1]), quat_wxyz_to_mats(pose[:, 3:7])
    rel_p = np.einsum("kji,kj->ki", Re, po - pe)                # R_ee^T (p_obj - p_ee)
    rel_R = np.einsum("kji,kjl->kil", Re, Ro)                   # R_ee^T R_obj
    dR = np.einsum("ji,kjl->kil", rel_R[0], rel_R)              # change of the relative rotation since row a - 1
    pos_dev = float(np.linalg.norm(rel_p - rel_p[0], axis=1).max())
    rot_dev = float((2.0 * np.arcsin(np.clip(np.linalg.norm(dR - np.eye(3), axis=(1, 2)) / (2.0 * sqrt(2.0)), 0.0,
                                             1.0))).max())
    finger_min = float(np.min(np.asarray(finger, float)[r0:r1 + 1]))
    ee_disp, obj_disp = float(np.linalg.norm(pe[-1] - pe[0])), float(np.linalg.norm(po[-1] - po[0]))
    tests = (("position", pos_dev <= CH_CARRY_POS_M), ("rotation", rot_dev <= CH_CARRY_ROT_RAD),
             ("finger", finger_min >= CH_CARRY_FINGER_RAD), ("ee_share", ee_disp >= CH_CARRY_EE_SHARE * obj_disp))
    failed = next((name for name, ok in tests if not ok), None)
    return {"carried": failed is None, "reason": failed or "carried", "pos_dev_max_m": _rd(pos_dev),
            "rot_dev_max_rad": _rd(rot_dev), "finger_min_rad": _rd(finger_min), "ee_disp_m": _rd(ee_disp),
            "obj_disp_m": _rd(obj_disp)}


def carried_collisions(collisions, objects, ee_position, ee_orientation, finger, targets=None):
    """G6a (H) keys of one episode beside collision_metrics' (L) keys. Every OBJECT_BUMPED of a task target that
    own_transport() did not exclude is tested with hdf5_carried over its replayed window [motion_start, step]; carried
    ones are excluded: own_transport_or_carried_filtered = own_transport_filtered - carried_excluded (a target bump the
    replay did not match, or without HDF5 root state, stays counted: carried_unevaluated). Report-only (H+, not in the
    PLAN's definition): a non-grasp GRIPPER_HIT_OBJECT of a target whose next replayed BUMPED / MOVED motion starts
    within 40 steps and is hdf5_carried is the contact of a grasp RoboLab's grab check missed (M-1, grip below its
    0.23562 rad threshold): own_transport_or_carried_grasp_filtered also drops those. objects = {name: {root_pose,
    root_velocity}} from the HDF5; finger = finger_joint rows."""
    rows, unevaluated = [], 0
    for b in collisions.get("bumps") or []:
        if not b.get("target") or b.get("own_transport"):
            continue
        obj = objects.get(b.get("object"))
        if not b.get("replay_matched") or obj is None:
            unevaluated += 1
            rows.append({"step": b["step"], "object": b.get("object"), "motion_start": b.get("motion_start"),
                         "carried": False, "reason": "unevaluated"})
            continue
        rows.append(dict({"step": b["step"], "object": b["object"], "motion_start": b["motion_start"]},
                         **hdf5_carried(obj["root_pose"], ee_position, ee_orientation, finger, b["motion_start"],
                                        b["step"])))
    grasp_rows = []
    for h in collisions.get("hits") or []:
        obj = objects.get(h.get("object"))
        if h.get("grasp") or targets is None or h.get("object") not in targets or obj is None \
                or obj.get("root_velocity") is None:
            continue
        g = int(h["step"])
        nxt = [m for m in motion_windows(obj["root_pose"], obj["root_velocity"])
               if m["kind"] in ("BUMPED", "MOVED") and g <= m["start_step"] <= g + CH_CARRY_GHO_STEPS]
        if nxt:
            m = nxt[0]
            grasp_rows.append(dict({"step": g, "object": h["object"], "motion_start": m["start_step"],
                                    "motion_stop": m["stop_step"], "motion_kind": m["kind"]},
                                   **hdf5_carried(obj["root_pose"], ee_position, ee_orientation, finger,
                                                  m["start_step"], m["stop_step"])))
    excluded = sum(r["carried"] for r in rows)
    grasp_excluded = sum(r["carried"] for r in grasp_rows)
    base = collisions.get("own_transport_filtered")
    h_count = None if base is None else base - excluded
    return {"carried_excluded": excluded, "own_transport_or_carried_filtered": h_count,
            "carried_unevaluated": unevaluated, "carried_events": rows, "carried_grasp_excluded": grasp_excluded,
            "own_transport_or_carried_grasp_filtered": None if h_count is None else h_count - grasp_excluded,
            "carried_grasp_events": grasp_rows}


def chassis_episode(ep_dir, h5_path, env_id, events, collisions, targets=None, episode_step=None):
    """Every v9 chassis metric of one episode (PLAN 4.3) -> (chassis record, G6a (H) collision keys). The HDF5 gives
    q9 (initial_state and joint_position), the actions, ee_pose and the root state of the objects in the official
    collision events; d12 is evaluated on every state (distance_many, exact), fine only where a metric reads it (fine
    == 3 cm exactly when d12 >= 3 cm, as fine_distance itself returns). A sub-metric that raises is recorded in errors
    (with its key None) so the legacy keys always come out."""
    import h5py

    out, extra = {"flags": chassis_flags(events), "errors": []}, {}
    wanted = {b.get("object") for b in collisions.get("bumps") or []}
    wanted |= {h.get("object") for h in collisions.get("hits") or [] if not h.get("grasp")}
    objects = {}
    try:
        with h5py.File(h5_path, "r") as fh:
            demo = fh[f"data/demo_{env_id}"]
            joints = demo["states/articulation/robot/joint_position"][:].astype(float)
            key = "initial_state/articulation/robot/joint_position"
            init = demo[key][0].astype(float) if key in demo else None
            actions = demo["actions"][:].astype(float) if "actions" in demo else None
            position, orientation = demo["ee_pose/position"][:].astype(float), demo["ee_pose/orientation"][:].astype(float)
            group = demo["states/rigid_object"] if "states/rigid_object" in demo else None
            for name in sorted(n for n in wanted if n):
                g = None if group is None else group.get(name)
                if g is not None and "root_pose" in g:
                    objects[name] = {"root_pose": g["root_pose"][:].astype(float),
                                     "root_velocity": g["root_velocity"][:].astype(float) if "root_velocity" in g
                                     else None}
        q9 = hdf5_q9(joints, init)
        d12 = self_check().distance_many(q9, CH_D12_CAP_M)[0]
    except Exception as exc:  # noqa: BLE001 -- reported; the legacy keys stay
        out["errors"].append(f"hdf5: {type(exc).__name__}: {exc}")
        return out, extra
    out.update(init_from_row0=init is None, states=int(len(q9)))
    cache = {}

    def fine(s):
        if s not in cache:
            cache[s] = CH_FINE_CAP_M if d12[s] >= CH_FINE_CAP_M else float(self_check().fine_distance(q9[s]).d)
        return cache[s]
    plans = {}
    try:
        plans = chassis_plans(ep_dir, [e.get("request_id") for e in events if e["event"] == "exec_timed"])
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"trace_plans: {type(exc).__name__}: {exc}")
    limits, flags = robot_model().limits[:7], out["flags"]
    for key, fn, args in (("self_collision", self_collision_metrics, (events, d12, fine, None, flags["F7"], episode_step)),
                          ("pinned_starts", pinned_start_outcomes, (events, q9, plans, limits, flags["F9"])),
                          ("wrist", wrist_pin_metrics, (events, q9, actions, limits, flags["F9"])),
                          ("zone_stops", zone_stop_metrics, (events, plans)),
                          ("trace_refusal", trace_refusal_rates, (events,)),
                          ("events", chassis_events, (events,))):
        try:
            out[key] = fn(*args)
        except Exception as exc:  # noqa: BLE001
            out[key] = None
            out["errors"].append(f"{key}: {type(exc).__name__}: {exc}")
    out.update(trace_plans=len(plans), fine_evaluated=sum(d12[s] < CH_FINE_CAP_M for s in cache))
    try:
        extra = carried_collisions(collisions, objects, position, orientation, joints[:, 7], targets)
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"carried: {type(exc).__name__}: {exc}")
    return out, extra


def carried_totals(episodes):
    """G6a (H) totals beside own_transport_totals: the H count, its per-episode mean and SDs, and the excluded (and
    report-only H+) events with their episode keys; None values when an episode lacks the keys (no chassis record)."""
    vals = [e["collisions"].get("own_transport_or_carried_filtered") for e in episodes]
    plus = [e["collisions"].get("own_transport_or_carried_grasp_filtered") for e in episodes]
    missing = sum(v is None for v in vals)
    mean, pop, sample = mean_sd(vals) if vals and not missing else (None, None, None)
    p_mean = mean_sd(plus)[0] if plus and not any(v is None for v in plus) else None

    def keyed(field, carried_only=True):
        return [_keyed(e, r) for e in episodes for r in e["collisions"].get(field) or []
                if r.get("carried") or not carried_only]
    return {"carried_excluded": sum(e["collisions"].get("carried_excluded") or 0 for e in episodes),
            "own_transport_or_carried_filtered": None if missing else sum(vals),
            "own_transport_or_carried_filtered_mean": mean, "own_transport_or_carried_filtered_sd_pop": pop,
            "own_transport_or_carried_filtered_sd_sample": sample, "carried_missing_episodes": missing,
            "carried_unevaluated": sum(e["collisions"].get("carried_unevaluated") or 0 for e in episodes),
            "carried_events": keyed("carried_events"), "carried_tested": keyed("carried_events", False),
            "carried_grasp_excluded": sum(e["collisions"].get("carried_grasp_excluded") or 0 for e in episodes),
            "own_transport_or_carried_grasp_filtered": None if missing else sum(plus),
            "own_transport_or_carried_grasp_filtered_mean": p_mean,
            "carried_grasp_events": keyed("carried_grasp_events", False)}


def conditional_binomial_one_sided(k_t, n_t, k_c, n_c):
    """Exact one-sided p of a lower treatment event rate per exposure (G5a, D19): given k_t + k_c events, k_t ~ Bin(k_t
    + k_c, n_t / (n_t + n_c)) when the rates are equal; p = P(X <= k_t). 1.0 without events or exposure."""
    K = int(k_t) + int(k_c)
    if K == 0 or not n_t + n_c:
        return 1.0
    pi = Fraction(int(n_t), int(n_t) + int(n_c))
    return float(sum(comb(K, x) * pi ** x * (1 - pi) ** (K - x) for x in range(int(k_t) + 1)))


def chassis_totals(episodes):
    """Totals of the per-episode chassis records of one arm (None when no episode has one). Lists carry the episode
    keys. errors lists every sub-metric that raised (a gate script must treat any as a failure)."""
    eps = [e for e in episodes if e.get("chassis")]
    if not eps:
        return None

    def blocks(key):
        return [(e, e["chassis"].get(key)) for e in eps if e["chassis"].get(key) is not None]

    def total(key, field):
        vals = [b.get(field) for _, b in blocks(key) if b.get(field) is not None]
        return sum(vals) if vals else None

    def rows(key, field):
        return [_keyed(e, r) for e, b in blocks(key) for r in b.get(field) or []]

    def merged(key, field):
        c = Counter()
        for _, b in blocks(key):
            c.update(b.get(field) or {})
        return dict(sorted(c.items()))
    sc = blocks("self_collision")
    fine_rows = [_keyed(e, {"fine_min_m": b["fine_min_m"], "step": b["fine_min_step"]}) for e, b in sc
                 if b.get("fine_min_m") is not None]
    chains = rows("self_collision", "chains")
    d_err = [b["logged_d_now_max_err_m"] for _, b in sc if b.get("logged_d_now_max_err_m") is not None]
    zs = blocks("zone_stops")
    z_exec, z_count, z_grace = total("zone_stops", "exec_timed"), total("zone_stops", "zone_stops"), \
        total("zone_stops", "zone_stops_with_grace")
    z_cons = total("zone_stops", "zone_stops_conservative")
    tr = blocks("trace_refusal")
    modes = {}
    for m in ("straight", "trace", "other"):
        req = sum(b[m]["requests"] for _, b in tr)
        cert = sum(b[m]["certified"] for _, b in tr)
        res = Counter()
        for _, b in tr:
            res.update(b[m]["results"])
        modes[m] = {"requests": req, "certified": cert, "U": 1.0 - cert / req if req else None,
                    "results": dict(sorted(res.items()))}
    wr = blocks("wrist")
    incidents = rows("wrist", "incidents")
    risk = []
    for task, joint, lo, hi, label in CH_RISK_CLUSTERS:
        same = [r for r in incidents if r["task"] == task and r["joint"] == joint]
        risk.append({"label": label, "task": task, "joint": joint, "steps": [lo, hi],
                     "overlapping": [r for r in same if r["first"] <= hi and r["last"] >= lo],
                     "same_task_joint": same})
    ev = Counter()
    for e in eps:
        for name, by in (e["chassis"].get("events") or {}).items():
            for d, k in by.items():
                ev[(name, d)] += k
    events_by = defaultdict(dict)
    for (name, d), k in sorted(ev.items()):
        events_by[name][d] = k
    return {
        "episodes": len(eps), "episodes_without_chassis": len(episodes) - len(eps),
        "errors": [f"{e['task']}/{e['seed']}/{e['episode']}: {x}" for e in eps for x in e["chassis"].get("errors") or []],
        "flags_on_episodes": {k: sum(bool((e["chassis"].get("flags") or {}).get(k)) for e in eps)
                              for k in ("F7", "F8", "F9")},
        "init_from_row0_episodes": sum(bool(e["chassis"].get("init_from_row0")) for e in eps),
        "self_collision": {
            "zero_action_self_refusals": total("self_collision", "zero_action_self_refusals"),
            "blind_refusals": total("self_collision", "blind_refusals"),
            "refusal_rows": rows("self_collision", "refusal_rows"), "chains": chains,
            "deadlock_incidents": sum(c["deadlock"] for c in chains),
            "escalations": rows("self_collision", "escalations"),
            "band_starts": rows("self_collision", "band_starts"),
            "band_starts_unescaped": total("self_collision", "band_starts_unescaped"),
            "contact_runs": total("self_collision", "contact_runs"),
            "contact_steps": total("self_collision", "contact_steps"),
            "unlogged_runs": total("self_collision", "unlogged_runs"),
            "drops": total("self_collision", "drops"), "drops_by_class": merged("self_collision", "drops_by_class"),
            "preview_miss_drops": total("self_collision", "preview_miss_drops"),
            "drop_rows": rows("self_collision", "drop_rows"),
            "transit_band_rows": rows("self_collision", "transit_band_rows"),
            "transit_end_below_band_hdf5": total("self_collision", "transit_end_below_band_hdf5"),
            "f7_transit_end_below_band": total("self_collision", "f7_transit_end_below_band"),
            "in_zone_worsening": rows("self_collision", "in_zone_worsening"),
            "entered_band_stops": total("self_collision", "entered_band_stops"),
            "fine_min_m": min((r["fine_min_m"] for r in fine_rows), default=None),
            "fine_min_by_episode": fine_rows,
            "fine_touch_steps": total("self_collision", "fine_touch_steps"),
            "fine_touch_allowed_non_coast": total("self_collision", "fine_touch_allowed_non_coast"),
            "fine_touch_rows": rows("self_collision", "fine_touch_rows"),
            "fine_low_decreasing": total("self_collision", "fine_low_decreasing"),
            "fine_low_rows": rows("self_collision", "fine_low_rows"),
            "logged_d_now_checked": total("self_collision", "logged_d_now_checked"),
            "logged_d_now_max_err_m": max(d_err) if d_err else None,
            "fine_entry_low_decreasing": total("self_collision", "fine_entry_low_decreasing"),   # D40 entry reading
            "fine_entry_low_rows": rows("self_collision", "fine_entry_low_rows")},
        "pinned_starts": {
            **{k: total("pinned_starts", k) for k in ("executions", "plans_missing", "pinned_starts",
                                                      "k1_joint_limit_stops", "k1_pinned_stops", "outcomes",
                                                      "grace_expired", "f9_field_disagreements")},
            "outcomes_by_status": merged("pinned_starts", "outcomes_by_status"),
            "k1_rows": rows("pinned_starts", "k1_rows"), "outcome_rows": rows("pinned_starts", "outcome_rows"),
            "f9_self_clearance_start_stops": rows("pinned_starts", "f9_self_clearance_start_stops")},
        "wrist": {
            "stops": total("wrist", "stops"), "stops_by_joint": merged("wrist", "stops_by_joint"),
            "stops_by_source": merged("wrist", "stops_by_source"),
            "deadlocks_by_joint": merged("wrist", "deadlocks_by_joint"),
            "j5_j6_deadlocks": total("wrist", "j5_j6_deadlocks"), "j7_deadlocks": total("wrist", "j7_deadlocks"),
            "legacy_j5_deadlocks": total("wrist", "legacy_j5_deadlocks"),
            "deadlock_incidents": [r for r in incidents if r["deadlock"]], "incidents": incidents,
            "risk_clusters": risk, "episodes": len(wr),
            # step-4 review R8: PLAN-literal count, the supplement's stops and the ends listed only
            "j5_j6_deadlocks_plan_literal": total("wrist", "j5_j6_deadlocks_plan_literal"),
            "supplement_stops": total("wrist", "supplement_stops"),
            "joint_limit_ends_0_action": rows("wrist", "joint_limit_ends_0_action"),
            "joint_limit_ends_unresolved": rows("wrist", "joint_limit_ends_unresolved")},
        "zone_stops": {
            "exec_timed": z_exec, "guard_stops": total("zone_stops", "guard_stops"),
            "geometry_disagreement": total("zone_stops", "geometry_disagreement"),
            "unclassified": total("zone_stops", "unclassified"), "zone_stops": z_count,
            "zone_stops_with_grace": z_grace, "grace_rows": total("zone_stops", "grace_rows"),
            "rate": z_count / z_exec if z_exec else None, "rate_with_grace": z_grace / z_exec if z_exec else None,
            "rows": rows("zone_stops", "rows"), "f8_on_episodes": sum(bool(b.get("f8_on")) for _, b in zs),
            **{k: total("zone_stops", k) for k in ("f8_relief", "f8_zone_stop", "zone_stops_without_f8_event",
                                                   "f8_relief_c_pos", "f8_relief_c_nonpos", "f8_relief_c_unknown")},
            "f8_relief_c_pos_rows": rows("zone_stops", "f8_relief_c_pos_rows"),
            # step-4 review R4/R8: the conservative count (the G5a gate input) and what the strict count leaves out
            "no_guard_defect": total("zone_stops", "no_guard_defect"),
            "explanations": merged("zone_stops", "explanations"),
            "zone_stops_conservative": z_cons, "rate_conservative": z_cons / z_exec if z_exec and z_cons is not None
            else None, "conservative_extra_rows": rows("zone_stops", "conservative_extra_rows")},
        "trace_refusal": {**modes, **{k: total("trace_refusal", k) for k in (
            "tier2_excluded", "unpaired", "f8_look_rule", "f7_trace_refused_uncertified", "f7_trace_rerouted",
            "f8_arm_end_floor", "f8_arm_end_floor_inside_map", "f8_arm_end_floor_outside_map")}},
        "events": dict(events_by),
    }


def chassis_compare(control, treatment):
    """The chassis numbers of a paired comparison side by side (control = T1 or old full; summarize() outputs), with
    G5a's exact one-sided conditional-binomial p (D19) and the G5b / G6a differences. Numbers only: no verdict."""
    c, t = control.get("chassis"), treatment.get("chassis")
    if c is None or t is None:
        return None

    def pair(get):
        return {"control": get(c), "treatment": get(t)}
    zc, zt = c["zone_stops"], t["zone_stops"]
    g5b = {}
    for m in ("straight", "trace"):
        uc, ut = c["trace_refusal"][m]["U"], t["trace_refusal"][m]["U"]
        g5b[m] = {"control": uc, "treatment": ut, "diff": None if uc is None or ut is None else ut - uc,
                  "requests": pair(lambda x, m=m: x["trace_refusal"][m]["requests"]),
                  "certified": pair(lambda x, m=m: x["trace_refusal"][m]["certified"])}
    cc, ct = control["collisions"], treatment["collisions"]
    g6a = {}
    # D38: G6a gates L and H+ and reports H; the key H_plus_report_only keeps its step-4 name (it is the H+ gate input)
    for name, key in (("L", "own_transport_filtered_mean"), ("H", "own_transport_or_carried_filtered_mean"),
                      ("H_plus_report_only", "own_transport_or_carried_grasp_filtered_mean")):
        a, b = cc.get(key), ct.get(key)
        g6a[name] = {"control": a, "treatment": b, "diff": None if a is None or b is None else b - a}
    return {
        "G3a_deadlock_incidents": pair(lambda x: x["self_collision"]["deadlock_incidents"]),
        "G3a_zero_action_self_refusals": pair(lambda x: x["self_collision"]["zero_action_self_refusals"]),
        "G3b_preview_miss_drops": pair(lambda x: x["self_collision"]["preview_miss_drops"]),
        "G3b_drops": pair(lambda x: x["self_collision"]["drops"]),
        "G3c_fine_min_m": pair(lambda x: x["self_collision"]["fine_min_m"]),
        "G3c_fine_touch_allowed_non_coast": pair(lambda x: x["self_collision"]["fine_touch_allowed_non_coast"]),
        "D35_fine_low_decreasing": pair(lambda x: x["self_collision"]["fine_low_decreasing"]),
        "G4a_k1_pinned_stops": pair(lambda x: x["pinned_starts"]["k1_pinned_stops"]),
        "G4a_k1_joint_limit_stops": pair(lambda x: x["pinned_starts"]["k1_joint_limit_stops"]),
        "G4a_outcomes": pair(lambda x: x["pinned_starts"]["outcomes"]),
        "G4b_j5_j6_deadlocks": pair(lambda x: x["wrist"]["j5_j6_deadlocks"]),
        "G4b_j7_deadlocks": pair(lambda x: x["wrist"]["j7_deadlocks"]),
        "G5a": {**{arm: {**{k: z[k] for k in ("zone_stops", "zone_stops_with_grace", "exec_timed", "rate",
                                               "rate_with_grace")},
                         **{k: z.get(k) for k in ("zone_stops_conservative", "rate_conservative")}}
                   for arm, z in (("control", zc), ("treatment", zt))},
                "rate_ratio": _ratio(zt["rate"], zc["rate"]),
                "p_one_sided": conditional_binomial_one_sided(zt["zone_stops"] or 0, zt["exec_timed"] or 0,
                                                              zc["zone_stops"] or 0, zc["exec_timed"] or 0),
                # step-4 review R4/R8: the gate reads the treatment's conservative count against T1's strict rate
                "rate_ratio_conservative": _ratio(zt.get("rate_conservative"), zc["rate"]),
                "p_one_sided_conservative": conditional_binomial_one_sided(
                    zt.get("zone_stops_conservative") or 0, zt["exec_timed"] or 0, zc["zone_stops"] or 0,
                    zc["exec_timed"] or 0)},
        "G5b": g5b, "G6a": g6a,
        "errors": pair(lambda x: len(x["errors"])),
        "D40_fine_entry_low_decreasing": pair(lambda x: x["self_collision"].get("fine_entry_low_decreasing")),
        "G4b_j5_j6_deadlocks_plan_literal": pair(lambda x: x["wrist"].get("j5_j6_deadlocks_plan_literal")),
    }


def chassis_markdown(arms, cmp=None, title="v9 chassis metrics (PLAN 4.2)"):
    """A short table of the chassis numbers per arm (arms = {name: summarize() output}) and, for a comparison, the G5a
    p and the G5b / G6a differences. Reports only; the gates are decided in live/gates.py."""
    names = list(arms)
    ch = {n: arms[n].get("chassis") for n in names}
    lines = [f"# {title}", "", "| metric | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]

    def row(label, get):
        vals = []
        for n in names:
            try:
                vals.append(_f(get(ch[n], arms[n]), 4))
            except (KeyError, TypeError):
                vals.append("-")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    row("episodes (with chassis record)", lambda x, a: x["episodes"])
    row("sub-metric errors", lambda x, a: len(x["errors"]))
    row("G3a PE-1 deadlock incidents", lambda x, a: x["self_collision"]["deadlock_incidents"])
    row("G3a 0-action self refusals", lambda x, a: x["self_collision"]["zero_action_self_refusals"])
    row("G3b drops (preview miss)", lambda x, a: f"{x['self_collision']['drops']} "
                                                 f"({x['self_collision']['preview_miss_drops']})")
    row("G3c min fine at a contact step (mm)", lambda x, a: 1e3 * x["self_collision"]["fine_min_m"])
    row("G3c steps < 0.1 mm allowed, not coast", lambda x, a: x["self_collision"]["fine_touch_allowed_non_coast"])
    row("D35 steps ending < 0.3 mm while decreasing", lambda x, a: x["self_collision"]["fine_low_decreasing"])
    row("D40 entry reading: > 0.3 mm below the in-zone entry fine, decreasing",
        lambda x, a: x["self_collision"]["fine_entry_low_decreasing"])
    row("G4a (i) k=1 pinned stops (any margin)", lambda x, a: f"{x['pinned_starts']['k1_pinned_stops']} "
                                                              f"({x['pinned_starts']['k1_joint_limit_stops']})")
    row("G4a (ii) pinned-start outcomes", lambda x, a: x["pinned_starts"]["outcomes"])
    row("G4b J5+J6 deadlocks (J7)", lambda x, a: f"{x['wrist']['j5_j6_deadlocks']} ({x['wrist']['j7_deadlocks']})")
    row("G4b J5+J6 deadlocks, PLAN-literal sources only", lambda x, a: x["wrist"]["j5_j6_deadlocks_plan_literal"])
    row("G5a zone stops / exec_timed", lambda x, a: f"{x['zone_stops']['zone_stops']}/{x['zone_stops']['exec_timed']}"
                                                    f" = {_f(x['zone_stops']['rate'], 4)}")
    row("G5a conservative zone stops / exec_timed (gate input)",
        lambda x, a: f"{x['zone_stops']['zone_stops_conservative']}/{x['zone_stops']['exec_timed']}"
                     f" = {_f(x['zone_stops']['rate_conservative'], 4)}")
    for m in ("straight", "trace"):
        row(f"G5b U {m} (certified / requests)",
            lambda x, a, m=m: f"{_f(x['trace_refusal'][m]['U'], 3)} ({x['trace_refusal'][m]['certified']}/"
                              f"{x['trace_refusal'][m]['requests']})")
    row("G6a (L) own-transport-filtered / ep", lambda x, a: a["collisions"].get("own_transport_filtered_mean"))
    row("G6a (H) + hdf5_carried / ep (reported, D38)",
        lambda x, a: a["collisions"].get("own_transport_or_carried_filtered_mean"))
    row("G6a (H+) + grasp exclusion / ep (gated with L, D38)",
        lambda x, a: a["collisions"].get("own_transport_or_carried_grasp_filtered_mean"))
    if cmp:
        g5 = cmp["G5a"]
        lines += ["", f"G5a: rate ratio treatment / control {_f(g5['rate_ratio'], 3)}, exact one-sided "
                      f"conditional-binomial p = {_f(g5['p_one_sided'], 4)}.",
                  "G5b U diff (treatment - control): " + ", ".join(f"{m} {_f(v['diff'], 3)}"
                                                                   for m, v in cmp["G5b"].items()) + ".",
                  "G6a mean diff (treatment - control): " + ", ".join(f"{k} {_f(v['diff'], 3)}"
                                                                      for k, v in cmp["G6a"].items()) + "."]
    for n in names:
        x = ch[n]
        if not x:
            continue
        dl = [f"{r['task']} J{r['joint']} {r['first']}-{r['last']} ({r['stops']} stops, "
              f"{'transit-only' if r['transit_only'] else 'contact+transit' if r['sources'].get('transit') else 'contact'})"
              for r in x["wrist"]["deadlock_incidents"]]
        lines += ["", f"{n}: wrist deadlock incidents: " + ("; ".join(dl) if dl else "none") + ".",
                  f"{n}: PE-1 chains >= 2: " + ("; ".join(f"{r['task']} step {r['step']} x{r['members']}"
                                                          f"{' deadlock' if r['deadlock'] else ''}"
                                                          for r in x["self_collision"]["chains"]) or "none") + "."]
        if x["errors"]:
            lines.append(f"{n}: ERRORS: " + "; ".join(x["errors"]))
    return "\n".join(lines) + "\n"


# =============================================================================================== summaries
def _pooled_cm_s(rows):
    steps = sum(r["steps"] for r in rows)
    return 100.0 * CONTROL_HZ * sum(r["path_m"] for r in rows) / steps if steps else None


def _median(values):
    values = list(values)
    return float(np.median(values)) if values else None


def summarize(episodes):
    """Totals over a set of per-episode records (a whole run, or one arm of a paired comparison)."""
    n = len(episodes)
    raw = [e["collisions"]["raw"] for e in episodes]
    filt = [e["collisions"]["filtered"] for e in episodes]
    raw_mean, raw_pop, raw_sample = mean_sd(raw)
    f_mean, f_pop, f_sample = mean_sd(filt)
    ot = own_transport_totals(episodes)
    closes = [r for e in episodes for r in e["closes"]["rows"]]
    unmoved_reasons = Counter(r["reason"] for r in closes if r["unmoved"])
    execs = [r for e in episodes for r in e["trace"]["rows"]]
    exec_steps, exec_path = sum(r["steps"] for r in execs), sum(r["path_m"] for r in execs)
    contact = [r for e in episodes for r in e["contact"]["rows"]]
    arrived = [r for r in contact if r["reason"] == "arrived"]
    arrived_empty = [r for r in arrived if r.get("hand") == "empty"]  # round 3: the M1 approach-speed basis
    stalled = [r for r in contact if r["reason"] == "segment_stall"]
    archives = [e["trace_archive"] for e in episodes if e.get("trace_archive") is not None]
    so = [e["standoff"] for e in episodes]
    so_mtp, so_rej = sum(s["contact_move_to_pose"] for s in so), sum(s["rejected"] for s in so)
    first_move = _first_move_totals(so)
    j5_by_task = Counter()
    for e in episodes:
        j5_by_task[e["task"]] += e["j5"]["j5_stops"]
    calls = sum(e["model"]["calls"] for e in episodes)
    tokens = sum(e["model"]["input_tokens"] for e in episodes)
    audits = [e["audit"] for e in episodes if e.get("audit") is not None]
    v9_events = Counter()
    for e in episodes:
        v9_events.update(e.get("v9_events") or {})
    return {
        "episodes": n,
        "success": sum(e["success"] for e in episodes),
        "success_rate": sum(e["success"] for e in episodes) / n if n else None,
        "hdf5_alignment_mismatches": sum(e["hdf5_alignment_mismatches"] for e in episodes),
        "collisions": {
            "gho": sum(e["collisions"]["gho"] for e in episodes),
            "gho_grasp": sum(e["collisions"]["gho_grasp"] for e in episodes),
            "bumped": sum(e["collisions"]["bumped"] for e in episodes),
            "raw": sum(raw), "raw_mean": raw_mean, "raw_sd_pop": raw_pop, "raw_sd_sample": raw_sample,
            "filtered": sum(filt), "filtered_mean": f_mean, "filtered_sd_pop": f_pop, "filtered_sd_sample": f_sample,
            "duplicates_dropped": sum(e["collisions"]["duplicates_dropped"] for e in episodes),
            **ot, **carried_totals(episodes)},
        "closes": {
            "closes": len(closes), "premature": sum(r["premature"] for r in closes),
            "premature_rate": sum(r["premature"] for r in closes) / len(closes) if closes else None,
            "premature_f0_scope": sum(r["premature"] and r.get("f0_scope") is True for r in closes),
            "premature_below_entry": sum(r["premature"] and r.get("f0_scope") is False for r in closes),
            "premature_scope_unknown": sum(r["premature"] and r.get("f0_scope") is None for r in closes),
            "premature_open_return": sum(r["premature"] and r["q_ret"] < UNMOVED_Q_RET_RAD for r in closes),
            "premature_and_unmoved": sum(r["premature"] and r["unmoved"] for r in closes),
            "unmoved": sum(r["unmoved"] for r in closes),
            "unmoved_by_reason": dict(unmoved_reasons), "unmoved_stable_gap": unmoved_reasons.get("stable_gap", 0),
            "unmoved_f0_threshold": sum(bool(r.get("unmoved_f0_threshold")) for r in closes),
            "segment_stall": sum(r["reason"] == "segment_stall" for r in closes),
            "f0_backoff": sum(e["closes"]["f0_backoff"] for e in episodes),
            "f0_relieved": sum(e["closes"]["f0_relieved"] for e in episodes),
            "f0_fail": sum(e["closes"]["f0_fail"] for e in episodes),
            "f0_fail_segment_stall": sum(e["closes"]["f0_fail_segment_stall"] for e in episodes),
            **probe_totals(closes),
            "premature_probe_rate": (sum(r.get("premature_probe") is True for r in closes) / len(closes)
                                     if closes else None),
            "premature_probe_rate_evaluated": _ratio(sum(r.get("premature_probe") is True for r in closes),
                                                     sum(r.get("premature_probe") is not None for r in closes)),
            "f0_fail_by_cause": f0_fail_by_cause(closes)},
        "trace": {
            "requests": sum(e["trace"]["requests"] for e in episodes),
            "certified_events": sum(e["trace"]["certified_events"] for e in episodes),
            "executions": len(execs), "steps": exec_steps, "seconds": exec_steps / CONTROL_HZ, "path_m": exec_path,
            "s_per_m": (exec_steps / CONTROL_HZ / exec_path) if exec_path > 0 else None,
            "s_per_m_median": _median(r["steps"] / CONTROL_HZ / r["path_m"] for r in execs
                                      if r["path_m"] >= MIN_PATH_FOR_RATE_M),
            "status": dict(sum((Counter(e["trace"]["status"]) for e in episodes), Counter())),
            "archive": None if not archives else {
                "episodes": len(archives), "certified": sum(a["certified"] for a in archives),
                "duration_s": sum(a["duration_s"] for a in archives),
                "grid_steps": sum(a["grid_steps"] for a in archives),
                "planned_path_m": sum(a["planned_path_m"] for a in archives)}},
        "contact": {
            "segments": len(contact), "pooled_cm_s": _pooled_cm_s(contact),
            "arrived_segments": len(arrived), "arrived_steps": sum(r["steps"] for r in arrived),
            "arrived_path_m": sum(r["path_m"] for r in arrived), "arrived_pooled_cm_s": _pooled_cm_s(arrived),
            "arrived_median_cm_s": _median(r["speed_cm_s"] for r in arrived),
            "stall_segments": len(stalled), "stall_pooled_cm_s": _pooled_cm_s(stalled),
            "arrived_empty_segments": len(arrived_empty),
            "arrived_empty_median_cm_s": _median(r["speed_cm_s"] for r in arrived_empty),
            "arrived_empty_pooled_cm_s": _pooled_cm_s(arrived_empty),
            "by_hand": _speed_split(contact, lambda r: r.get("hand")),
            "by_skill_hand": _speed_split(contact, lambda r: f"{r.get('skill')}|{r.get('hand')}"),
            **_f2_lead_totals(arrived_empty)},
        "standoff": {
            "certified_standoff": sum(s["certified_standoff"] for s in so),
            "arrivals": sum(s["arrivals"] for s in so), "arrivals_followed": sum(s["arrivals_followed"] for s in so),
            "contact_move_to_pose": so_mtp, "rejected": so_rej, "rejection_rate": so_rej / so_mtp if so_mtp else None,
            "rejected_any_next": sum(s["rejected_any_next"] for s in so),
            "relay_events": sum(s["relay_events"] for s in so), "relayed": sum(s["relayed"] for s in so),
            "first_move": first_move,
            "relay_carry_kept": sum(s.get("relay_carry_kept") or 0 for s in so),
            "relay_carry_dropped": sum(s.get("relay_carry_dropped") or 0 for s in so)},
        "j5": {
            "joint_limit_stops": sum(e["j5"]["joint_limit_stops"] for e in episodes),
            "j5_stops": sum(e["j5"]["j5_stops"] for e in episodes),
            "incidents": sum(e["j5"]["incidents"] for e in episodes),
            "multi_stop_incidents": sum(e["j5"]["multi_stop_incidents"] for e in episodes),
            "deadlock_incidents": sum(sum(k >= J5_DEADLOCK_MIN_STOPS for k in e["j5"]["incident_sizes"])
                                      for e in episodes),
            "two_stop_incidents": sum(sum(k == 2 for k in e["j5"]["incident_sizes"]) for e in episodes),
            "episodes_with_incident": sum(e["j5"]["incidents"] > 0 for e in episodes),
            "stops_by_task": {t: k for t, k in sorted(j5_by_task.items(), key=lambda kv: (-kv[1], kv[0])) if k}},
        "model": {
            "calls": calls, "request_files": sum(e["model"]["request_files"] for e in episodes),
            "attempts": sum(e["model"]["attempts"] for e in episodes), "input_tokens": tokens,
            "output_tokens": sum(e["model"]["output_tokens"] for e in episodes),
            "input_tokens_per_request": tokens / calls if calls else None},
        "audit": None if not audits else {
            "requests": sum(a["requests"] for a in audits),
            "failures": sum(len(a["failures"]) for a in audits),
            "private_key_matches": sum(a["private_key_matches"] for a in audits)},
        "v9_events": dict(sorted(v9_events.items())),
        **round3_totals(episodes),
        "chassis": chassis_totals(episodes),
    }


def own_transport_totals(episodes):
    """Rev 6.5 collision totals: the gate count own_transport_filtered (= the official grasp-filtered count minus the
    own-transport bumps) with its per-episode mean and SDs, the excluded bumps and the flagged ones (replay unmatched),
    listed with their episode keys. Episodes from a metrics.json written before Rev 6.5 lack the per-episode keys: they
    are counted in own_transport_missing_episodes and the mean is then None (the gate is not evaluated)."""
    vals = [e["collisions"].get("own_transport_filtered") for e in episodes]
    missing = sum(v is None for v in vals)
    mean, pop, sample = mean_sd(vals) if vals and not missing else (None, None, None)

    def keyed(field):
        return [dict(r, task=e["task"], seed=e["seed"], episode=e["episode"])
                for e in episodes for r in e["collisions"].get(field) or []]
    return {"own_transport_filtered": None if missing else sum(vals), "own_transport_filtered_mean": mean,
            "own_transport_filtered_sd_pop": pop, "own_transport_filtered_sd_sample": sample,
            "own_transport_excluded": sum(e["collisions"].get("own_transport_excluded") or 0 for e in episodes),
            "own_transport_unmatched": sum(e["collisions"].get("own_transport_unmatched") or 0 for e in episodes),
            "own_transport_missing_episodes": missing,
            "own_transport_targets_unknown_episodes": sum(
                e["collisions"].get("own_transport_targets_known") is False for e in episodes),
            "own_transport_events": keyed("own_transport_events"),
            "own_transport_flagged": keyed("own_transport_flagged")}


def _first_move_totals(so):
    """Rev 6.3 standoff hand-over totals (standoff_metrics first_move; the M1 gate); None if any episode record
    predates it (a metrics.json written before Rev 6.3)."""
    if not so or any(s.get("first_move") is None for s in so):
        return None
    fm = [s["first_move"] for s in so]
    out = {k: sum(f[k] for f in fm) for k in ("followed", "contact_move_to_pose", "rejected", "rejected_any",
                                              "after_non_moving")}
    out["rejection_rate"] = out["rejected"] / out["contact_move_to_pose"] if out["contact_move_to_pose"] else None
    return out


def _f2_lead_totals(gate_rows):
    """Rev 6.3 (report-only): the M1 speed set's segments at F2's 6 mm free lead (contact_metrics f2_at_cap) among
    those with a v9_f2_contact event, and the pooled speed beside the median (both already in the totals)."""
    logged = [r for r in gate_rows if r.get("f2_at_cap") is not None]
    at_cap = sum(r["f2_at_cap"] is True for r in logged)
    return {"arrived_empty_f2_logged": len(logged), "arrived_empty_f2_at_cap": at_cap,
            "arrived_empty_f2_at_cap_share": at_cap / len(logged) if logged else None}


def _speed_split(rows, key):
    """Contact speed per group (round 3): segments, steps, pooled speed; arrived segments, median and pooled."""
    out = {}
    for k in sorted({str(key(r)) for r in rows}):
        sub = [r for r in rows if str(key(r)) == k]
        arr = [r for r in sub if r["reason"] == "arrived"]
        out[k] = {"segments": len(sub), "steps": sum(r["steps"] for r in sub), "pooled_cm_s": _pooled_cm_s(sub),
                  "arrived": len(arr), "arrived_median_cm_s": _median(r["speed_cm_s"] for r in arr),
                  "arrived_pooled_cm_s": _pooled_cm_s(arr)}
    return out


def round3_totals(episodes):
    """Round-3 totals: step budget, thin closes vs F4, joint-limit incidents, flip funnel, TRACE no_path reasons.
    Episodes from metrics.json files written before round 3 lack these records and are skipped."""
    budgets = [(e["task"], e["budget"]) for e in episodes if e.get("budget")]
    mech, skill, status = Counter(), Counter(), Counter()
    for _, b in budgets:
        mech.update(b["mechanism"])
        skill.update(b["by_skill_hand"])
        status.update(b["trace_status"])
    steps = sum(b["episode_step"] for _, b in budgets)
    cuts = [b["cut"] for _, b in budgets if b["cut"] is not None]
    thin = [dict(r, task=e["task"]) for e in episodes if e.get("thin_closes") for r in e["thin_closes"]["rows"]]
    jl = [dict(r, task=e["task"]) for e in episodes if e.get("joint_limit") for r in e["joint_limit"]["rows"]]
    flips = Counter()
    for e in episodes:
        flips.update(e.get("flip") or {})
    no_path = {e["task"]: e["no_path"] for e in episodes if e.get("no_path") and e["no_path"]["requests"]}
    reasons = Counter()
    for v in no_path.values():
        reasons.update(v["reasons"])
    return {
        "budget": None if not budgets else {
            "episodes": len(budgets), "steps": steps,
            "mechanism": dict(sorted(mech.items(), key=lambda kv: -kv[1])),
            "mechanism_share": {k: v / steps for k, v in sorted(mech.items(), key=lambda kv: -kv[1])} if steps else {},
            "trace_status": dict(status), "by_skill_hand": dict(sorted(skill.items(), key=lambda kv: -kv[1])),
            "ran_out_of_steps": sum(b["ran_out_of_steps"] for _, b in budgets),
            "ran_out_tasks": sorted(t for t, b in budgets if b["ran_out_of_steps"]),
            "cut_segments": len(cuts), "cut_logged": sum(c["logged"] for c in cuts),
            "cut_steps": sum(c["steps"] for c in cuts),
            "cut_by_skill": dict(Counter(f"{c['profile']}:{c['skill']}" for c in cuts)),
            "unaccounted_episodes": sum(not b["accounted"] for _, b in budgets)},
        "thin_closes": {
            "closes": len(thin), "by_truth": dict(Counter(str(r["truth"]) for r in thin)),
            "truth_vs_f4": dict(Counter(f"{r['truth']}|f4={r['f4_certified']}" for r in thin)),
            "thin_attached": sum(r["thin_attached"] for r in thin), "rows": thin},
        "joint_limit": {
            "incidents": len(jl), "by_joint": dict(Counter(str(r["joint"]) for r in jl)),
            "by_cause": dict(Counter(f"J{r['joint']}:{r['cause']}" for r in jl)),
            "by_end": dict(Counter(f"J{r['joint']}:{r['end']}" for r in jl)),
            "pins": sum(len(r.get("pins") or []) for r in jl),
            "pin_ends": dict(Counter(f"J{r['joint']}:{p['end']}" for r in jl for p in r.get("pins") or [])),
            "rows": jl},
        "flip": dict(flips),
        "no_path": {"requests": sum(v["requests"] for v in no_path.values()),
                    "segments": sum(v["segments"] for v in no_path.values()),
                    "reasons": dict(reasons.most_common()), "by_task": no_path},
    }


def episode_audit_summary(root):
    """audit_robolab_eval.py's episode_audit.json, if the audit has been run on this directory: pass flag, decoded
    videos and the latched-hold drift (hold_intervals max_abs_dz_mm) per task. Returns None otherwise."""
    path = Path(root) / "episode_audit.json"
    if not path.is_file():
        return None
    audit = read_json(path)
    per_task = {}
    for ep in audit.get("episodes", []):
        drifts = [h["max_abs_dz_mm"] for h in ep.get("hold_intervals") or []]
        if drifts:  # Rev 6.5: the max over the task's episodes (a run with num_runs > 1 has several per task)
            per_task[ep["task"]] = max(per_task.get(ep["task"], max(drifts)), max(drifts))
    return {"audit_passed": bool(audit.get("passed")), "decoded_videos": audit.get("decoded_videos"),
            "expected_episodes": audit.get("expected"), "max_abs_dz_mm_by_task": per_task,
            "max_abs_dz_mm": max(per_task.values()) if per_task else None}


def partial_audit(root, horizons):
    folder = Path(root) / "partial"
    paths = sorted(folder.glob("**/*.request.json")) if folder.is_dir() else []
    out = {"requests": 0, "failures": [], "private_key_matches": 0, "private_key_paths": []}
    for path in paths:
        task = path.relative_to(folder).parts[0]
        part = audit_requests(Path(root), [path], horizons.get(task, 0))
        for key in ("requests", "private_key_matches"):
            out[key] += part[key]
        out["failures"] += part["failures"]
        out["private_key_paths"] += part["private_key_paths"]
    return out


def run_metrics(root, workers=16, trace_archive=True, audit=True, tasks=None, chassis=True):
    """Metrics of one launch directory: per-episode records plus totals. `tasks` restricts the episodes."""
    root = Path(root).resolve()
    launch = read_json(root / "launch.json")
    rows = read_jsonl(root / "merged" / "episode_results.jsonl")
    if tasks is not None:
        rows = [r for r in rows if r["env_name"] in tasks]
    horizons = task_horizons()
    seed = int(launch["seed"])
    keys = [(r["env_name"], int(r["episode"])) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate task/episode rows in {root}")
    expected = {(t, i) for t in launch["tasks"] for i in range(int(launch["num_runs"]))
                if tasks is None or t in tasks}
    opts = {"trace_archive": trace_archive, "audit": audit, "chassis": chassis}
    jobs = [(str(root), r, seed, horizons.get(r["env_name"], 0), opts) for r in rows]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            episodes = list(pool.map(episode_metrics, jobs))
    else:
        episodes = [episode_metrics(j) for j in jobs]
    episodes.sort(key=lambda e: (e["task"], e["seed"], e["episode"]))
    # Interrupted attempts are audited for the whole directory (only without a task filter).
    partial = partial_audit(root, horizons) if audit and tasks is None else None
    totals = summarize(episodes)
    if partial is not None and totals["audit"] is not None:
        totals["audit"]["partial_requests"] = partial["requests"]
        totals["audit"]["partial_failures"] = len(partial["failures"])
        totals["audit"]["private_key_matches_with_partial"] = (totals["audit"]["private_key_matches"]
                                                               + partial["private_key_matches"])
    return {"run": str(root), "launch": {k: v for k, v in launch.items() if k != "tasks"},
            "tasks": len(launch["tasks"]), "task_filter": None if tasks is None else sorted(tasks),
            "complete": set(keys) == expected,
            "missing": sorted(f"{t}/{i}" for t, i in expected - set(keys)), "totals": totals,
            "partial_audit": partial, "episode_audit": episode_audit_summary(root), "episodes": episodes}


# =============================================================================================== comparison
def load_arm(sources, workers, trace_archive=True, audit=True, tasks=None, chassis=True):
    """Episodes of one arm: run directories and/or metrics.json files written by `run`; `tasks` restricts them."""
    episodes, meta = [], []
    for src in sources:
        src = Path(src)
        data = read_json(src) if src.is_file() else run_metrics(src, workers, trace_archive, audit, tasks, chassis)
        episodes += [e for e in data["episodes"] if tasks is None or e["task"] in tasks]
        meta.append({"run": data["run"], "launch": data["launch"], "complete": data["complete"],
                     "episode_audit": data.get("episode_audit"), "partial_audit": data.get("partial_audit")})
    keys = [(e["task"], e["seed"], e["episode"]) for e in episodes]
    if len(set(keys)) != len(keys):
        raise ValueError("the same (task, seed, episode) appears twice in one arm")
    return episodes, meta


def pair_episodes(control, treatment, by="key"):
    """Pairs by (task, seed, episode) ('key') or by replicate rank within a task, ordered by (seed, episode)
    ('replicate', for arms launched with different seed/num_runs layouts). Returns (pairs, unpaired_c, unpaired_t)."""
    def keyed(eps):
        if by == "key":
            return {(e["task"], e["seed"], e["episode"]): e for e in eps}
        out, rank = {}, Counter()
        for e in sorted(eps, key=lambda x: (x["task"], x["seed"], x["episode"])):
            out[(e["task"], rank[e["task"]])] = e
            rank[e["task"]] += 1
        return out
    kc, kt = keyed(control), keyed(treatment)
    common = sorted(kc.keys() & kt.keys())
    return ([(kc[k], kt[k]) for k in common], sorted(map(str, kc.keys() - kt.keys())),
            sorted(map(str, kt.keys() - kc.keys())))


def success_stats(pairs):
    k_c = sum(c["success"] for c, _ in pairs)
    k_t = sum(t["success"] for _, t in pairs)
    b = sum(t["success"] and not c["success"] for c, t in pairs)
    c_only = sum(c["success"] and not t["success"] for c, t in pairs)
    n = len(pairs)
    return {"pairs": n, "control": k_c, "treatment": k_t, "net": k_t - k_c, "treatment_only": b,
            "control_only": c_only, "mcnemar_p_one_sided": mcnemar_one_sided(b, c_only),
            "fisher_p_one_sided": fisher_one_sided(k_t, n, k_c, n) if n else None}


def task_stats(pairs):
    """Per-task success-rate difference and the task-clustered exact sign-flip test (plan §3 M1/M2)."""
    by_task = defaultdict(list)
    for c, t in pairs:
        by_task[c["task"]].append((c["success"], t["success"]))
    per_task, diffs = [], []
    for task in sorted(by_task):
        rows = by_task[task]
        n = len(rows)
        d = Fraction(sum(t for _, t in rows), n) - Fraction(sum(c for c, _ in rows), n)
        diffs.append(d)
        per_task.append({"task": task, "pairs": n, "control": sum(c for c, _ in rows),
                         "treatment": sum(t for _, t in rows), "diff": float(d)})
    return {"tasks": len(per_task), "mean_diff": float(sum(diffs, Fraction(0)) / len(diffs)) if diffs else None,
            "tasks_up": sum(d > 0 for d in diffs), "tasks_down": sum(d < 0 for d in diffs),
            "permutation_p_one_sided": paired_permutation_one_sided(diffs) if diffs else None,
            "per_task": per_task}


def _ratio(a, b):
    return a / b if a is not None and b not in (None, 0) else None


def _check(check_id, desc, value, threshold, ok):
    return {"id": check_id, "desc": desc, "value": value, "threshold": threshold, "pass": ok}


def _gate(checks, scope_ok, scope, reported=None):
    """Verdict over the checks: pass (all True), fail (any False) or incomplete (some None). scope_ok says whether
    the paired set is the one the plan defines the gate on; the checks are still shown when it is not."""
    states = [c["pass"] for c in checks]
    verdict = "pass" if all(x is True for x in states) else ("fail" if any(x is False for x in states)
                                                             else "incomplete")
    return {"verdict": verdict, "scope_ok": scope_ok, "scope": scope, "checks": checks, "reported": reported or {}}


def _le(value, limit):
    return None if value is None else value <= limit


def gates(succ, tasks, sc, st, treatment_meta, pairs, f2_paired=None):
    """Plan §3 gates on one paired comparison. Each check is True/False, or None when it cannot be evaluated
    (missing data, no cases); a gate passes only when every check is True. f2_paired: the summary of
    scripts/contact_speed_eval.py on the same pairs (Rev 6.4 M1.contact_speed); None leaves that check unevaluated."""
    # Rev 6.5 decision 2: the collision gates count own-transport-filtered collisions in both arms (same pairs); the
    # official grasp-filtered and raw means stay reported beside them
    coll_c, coll_t = sc["collisions"]["filtered_mean"], st["collisions"]["filtered_mean"]
    ot_c = sc["collisions"].get("own_transport_filtered_mean")
    ot_t = st["collisions"].get("own_transport_filtered_mean")
    ot_ok = None if ot_c is None or ot_t is None else ot_t <= ot_c + COLLISION_MARGIN + 1e-12
    coll_reported = {
        "collisions_grasp_filtered_official_per_episode": [coll_t, coll_c],
        "collisions_grasp_filtered_frozen_gate_pass": None if coll_c is None or coll_t is None
        else coll_t <= coll_c + COLLISION_MARGIN + 1e-12,
        "collisions_raw_official_per_episode": [st["collisions"]["raw_mean"], sc["collisions"]["raw_mean"]],
        "own_transport_excluded": [st["collisions"].get("own_transport_excluded"),
                                   sc["collisions"].get("own_transport_excluded")],
        "own_transport_unmatched_flagged": [st["collisions"].get("own_transport_unmatched"),
                                            sc["collisions"].get("own_transport_unmatched")],
        "own_transport_missing_episodes": [st["collisions"].get("own_transport_missing_episodes"),
                                           sc["collisions"].get("own_transport_missing_episodes")]}
    trace_ratio = _ratio(st["trace"]["s_per_m"], sc["trace"]["s_per_m"])
    # round 3: the approach speed is that of the empty hand (arrived contact moves); pooled / all hands are reported
    speed_ratio = _ratio(st["contact"].get("arrived_empty_median_cm_s"), sc["contact"].get("arrived_empty_median_cm_s"))
    rate_t, rate_c = st["closes"].get("premature_rate"), sc["closes"].get("premature_rate")
    in_scope, unknown = st["closes"].get("premature_f0_scope"), st["closes"].get("premature_scope_unknown")
    first_move = st["standoff"].get("first_move")  # Rev 6.3: first motion segment after the standoff arrival
    reject = None if first_move is None else first_move["rejection_rate"]
    audits = [m.get("episode_audit") for m in treatment_meta]
    # Rev 6.5 (several runs per arm): per gate4 task the max over every treatment run's episode_audit.json; a run
    # without one leaves the drift check unevaluated
    gate4 = {}
    for a in audits:
        for t, d in ((a or {}).get("max_abs_dz_mm_by_task") or {}).items():
            if t in GATE4_TASKS:
                gate4[t] = max(gate4.get(t, d), d)
    no_audit = [m.get("run") for m in treatment_meta if not m.get("episode_audit")]
    drift = max(gate4.values()) if gate4 and not no_audit else None
    task_set = sorted({c["task"] for c, _ in pairs})
    # Rev 6.4 (变更摘要 7): the lean M1 = the 20 M1 tasks x seed 0 (20 pairs, net >= +2); 60 pairs keep net >= +4
    lean = succ["pairs"] == M1_LEAN_PAIRS
    net_min = M1_LEAN_NET_MIN if lean else M1_NET_MIN
    m1_scope = sorted(task_set) == sorted(M1_TASKS) and succ["pairs"] in (M1_LEAN_PAIRS, 3 * len(M1_TASKS))
    scope_text = f"{len(task_set)} tasks, {succ['pairs']} pairs"
    # Rev 6.4 decision 2: the probe criterion (premature_probe), all set_gripper(close) as the denominator
    p_scope = st["closes"].get("premature_probe_f0_scope")
    p_unknown = st["closes"].get("premature_probe_scope_unknown")
    p_missing_t, p_missing_c = st["closes"].get("probe_missing"), sc["closes"].get("probe_missing")
    prate_t, prate_c = st["closes"].get("premature_probe_rate"), sc["closes"].get("premature_probe_rate")
    deadlocks = st["j5"].get("deadlock_incidents")
    f2_mean = None if f2_paired is None else f2_paired.get("gate_value")
    m1 = _gate([
        _check("M1.net", f"net wins over the paired episodes (Rev 6.4: {M1_LEAN_PAIRS} lean pairs >= "
               f"+{M1_LEAN_NET_MIN}, {3 * len(M1_TASKS)} pairs >= +{M1_NET_MIN})", succ["net"], f">= +{net_min}",
               succ["net"] >= net_min),
        _check("M1.hold_drift", "gate4 latched-hold drift, max over gate4 tasks (episode_audit.json)", drift,
               f"< {HOLD_DRIFT_LT_MM} mm", None if drift is None else drift < HOLD_DRIFT_LT_MM),
        _check("M1.premature_close", "premature closes by the probe criterion (stable_gap return whose finger gap "
               "drops >= 1.5 mm within the first 2 mm of measured hand rise of the next moving segment; a probe cut "
               "short is judged on the rise available) in F0's scope (h_ret >= -1 mm) (Rev 6.4 decision 2)", p_scope,
               "== 0", None if p_scope is None or p_unknown or p_missing_t else p_scope == 0),
        _check("M1.premature_total", "probe-criterion premature closes per set_gripper(close) [treatment, control] "
               "(Rev 6.4 decision 2: every close in the denominator; non-inferiority)", [prate_t, prate_c],
               "treatment <= control", None if prate_t is None or prate_c is None or p_missing_t or p_missing_c
               else prate_t <= prate_c + 1e-12),
        _check("M1.j5", f"J5 deadlock incidents: clusters of >= {J5_DEADLOCK_MIN_STOPS} J5 stops <= "
               f"{J5_INCIDENT_GAP_STEPS} steps apart (Rev 6.4 decision 6)", deadlocks, "== 0",
               None if deadlocks is None else deadlocks == 0),
        _check("M1.standoff", "standoff -> contact move_to_pose envelope rejection rate (first motion segment after "
               "the arrival, set_gripper / wait passed over; Rev 6.3)", reject,
               f"< {M1_STANDOFF_REJECT_LT}", None if reject is None else reject < M1_STANDOFF_REJECT_LT),
        _check("M1.trace", "HDF5 TRACE cruise s/m, treatment / control", trace_ratio,
               f"<= {M1_TRACE_S_PER_M_RATIO_MAX}", _le(trace_ratio, M1_TRACE_S_PER_M_RATIO_MAX)),
        _check("M1.contact_speed", "v9 approach not slower than v8: mean over v9's arrived empty-hand contact moves "
               "of T_v8 / T_v9 on the same move, v9's measured steps against the v8 law's steps in the validated "
               "segment model (scripts/contact_speed_eval.py; Rev 6.4 decision 5, construction Rev 6.4.1)", f2_mean,
               f">= {M1_F2_PAIRED_RATIO_MIN}", None if f2_mean is None else f2_mean >= M1_F2_PAIRED_RATIO_MIN),
        _check("M1.collisions", "own-transport-filtered official collisions per episode [treatment, control] "
               "(Rev 6.5 decision 2: grasp-filtered, minus OBJECT_BUMPED of a task target that RoboLab's grab state "
               "held over its whole motion window; both arms, same pairs)",
               [ot_t, ot_c], "treatment <= control + 0.20", ot_ok),
    ], m1_scope, f"plan Rev 6.4: the 20 M1 tasks x seed 0 = {M1_LEAN_PAIRS} pairs (lean) or x 3 replicates = "
       f"{3 * len(M1_TASKS)} pairs; got {scope_text}", reported={
        # Rev 6.5 report-only: the official collision counts beside the own-transport gate count
        **coll_reported,
        "gate4_runs_without_episode_audit": no_audit,
        # Rev 6.4 report-only: the definitions the gates replaced, and the F2 statistic's spread
        "lean_scope": lean,
        "premature_close_frozen_m1_f0_scope": [in_scope, unknown],
        "premature_rate_frozen_m1": [rate_t, rate_c],
        "premature_probe_rate_per_evaluated": [st["closes"].get("premature_probe_rate_evaluated"),
                                               sc["closes"].get("premature_probe_rate_evaluated")],
        "premature_probe_incomplete": [st["closes"].get("probe_incomplete"), sc["closes"].get("probe_incomplete")],
        "premature_probe_scope_unknown": p_unknown, "probe_missing": [p_missing_t, p_missing_c],
        "j5_multi_stop_incidents": st["j5"]["multi_stop_incidents"],
        "j5_two_stop_incidents": st["j5"].get("two_stop_incidents"),
        "contact_speed_ratio_of_medians_frozen": [speed_ratio, f">= {M1_CONTACT_SPEED_RATIO_MIN}"],
        "f2_paired": None if f2_paired is None else {k: v for k, v in f2_paired.items() if k != "rows"},
        "f0_fail": st["closes"]["f0_fail"], "f0_fail_segment_stall": st["closes"]["f0_fail_segment_stall"],
        "close_segment_stall": st["closes"]["segment_stall"], "unmoved_any_reason": st["closes"]["unmoved"],
        "unmoved_stable_gap_hdf5_view": st["closes"]["unmoved_stable_gap"],
        "unmoved_f0_threshold": st["closes"]["unmoved_f0_threshold"], "j5_incidents": st["j5"]["incidents"],
        "premature_total": [st["closes"]["premature"], sc["closes"]["premature"]],
        "premature_below_entry": st["closes"].get("premature_below_entry"),
        "contact_speed_ratio_all_hands_median": _ratio(st["contact"]["arrived_median_cm_s"],
                                                       sc["contact"]["arrived_median_cm_s"]),
        "contact_speed_ratio_all_hands_pooled": _ratio(st["contact"]["arrived_pooled_cm_s"],
                                                       sc["contact"]["arrived_pooled_cm_s"]),
        "contact_speed_ratio_empty_pooled": _ratio(st["contact"].get("arrived_empty_pooled_cm_s"),
                                                   sc["contact"].get("arrived_empty_pooled_cm_s")),
        "standoff_cases": st["standoff"]["contact_move_to_pose"], "mean_task_diff": tasks["mean_diff"],
        "gate4_drift_by_task": gate4,
        # Rev 6.3 report-only additions
        "standoff_cases_first_move": None if first_move is None else first_move["contact_move_to_pose"],
        "standoff_rejection_rate_next_segment": st["standoff"]["rejection_rate"],
        "premature_probe": [st["closes"].get("premature_probe"), sc["closes"].get("premature_probe")],
        "premature_probe_evaluated": [st["closes"].get("probe_evaluated"), sc["closes"].get("probe_evaluated")],
        "f0_fail_by_cause": st["closes"].get("f0_fail_by_cause"),
        "contact_speed_gate_at_f2_free_lead_cap": {
            arm: [s["contact"].get("arrived_empty_f2_at_cap"), s["contact"].get("arrived_empty_f2_logged"),
                  s["contact"].get("arrived_empty_f2_at_cap_share")] for arm, s in (("treatment", st), ("control", sc))}})
    token_ratio = _ratio(st["model"]["input_tokens_per_request"], sc["model"]["input_tokens_per_request"])
    audit_t = st.get("audit")
    partial_hits = sum((m.get("partial_audit") or {}).get("private_key_matches", 0) for m in treatment_meta)
    partial_fail = sum(len((m.get("partial_audit") or {}).get("failures", [])) for m in treatment_meta)
    audit_ok = None if audit_t is None else (audit_t["failures"] == 0 and audit_t["private_key_matches"] == 0
                                             and partial_hits == 0 and partial_fail == 0
                                             and audit_t["requests"] == st["model"]["calls"])
    perm = tasks["permutation_p_one_sided"]
    m2_scope = sorted(task_set) == sorted(M1_TASKS) and succ["pairs"] == 3 * len(M1_TASKS)
    m2 = _gate([
        _check("M2.net", "net wins vs control on the same set", succ["net"], f">= +{M2_NET_MIN}",
               succ["net"] >= M2_NET_MIN),
        _check("M2.permutation", f"task-clustered exact sign-flip p (N = {tasks['tasks']} tasks)", perm,
               f"< {ALPHA}", None if perm is None else perm < ALPHA),
        _check("M2.tokens", "input tokens per request, treatment / control", token_ratio, f"< {M2_TOKEN_RATIO_LT}",
               None if token_ratio is None else token_ratio < M2_TOKEN_RATIO_LT),
        _check("M2.collisions", "own-transport-filtered official collisions per episode [treatment, control] "
               "(Rev 6.5 decision 2, as M1.collisions)", [ot_t, ot_c], "treatment <= control + 0.20", ot_ok),
        _check("M2.audit", "treatment receipts [audited, failures, private keys incl. partial]",
               None if audit_t is None else [audit_t["requests"], audit_t["failures"] + partial_fail,
                                             audit_t["private_key_matches"] + partial_hits],
               "receipts == calls, 0 failures, 0 private keys", audit_ok),
    ], m2_scope, f"plan: the 20 M1 tasks x 3 replicates = 60 pairs; got {scope_text}", reported={
        **coll_reported,
        "note": "If M2 is below M1 by more than 2 episodes, M3 merges only M1: run compare --control M1 "
                "--treatment M2 and read M2_vs_M1."})
    video_ok = None
    if audits and all(audits):
        video_ok = all(a["audit_passed"] and a["decoded_videos"] == 2 * a["expected_episodes"] for a in audits)
    full = len(task_set) == M3_TASKS and succ["pairs"] == M3_TASKS
    holdout = [(c, t) for c, t in pairs if c["task"] not in M1_TASKS]
    m3 = _gate([
        _check("M3.success", "official successes (treatment)", succ["treatment"], f">= {M3_SUCCESS_MIN}/120",
               succ["treatment"] >= M3_SUCCESS_MIN if full else None),
        _check("M3.mcnemar", "paired one-sided exact McNemar p", succ["mcnemar_p_one_sided"], f"< {ALPHA}",
               succ["mcnemar_p_one_sided"] < ALPHA),
        _check("M3.fisher", "independent one-sided Fisher p (plan: 0.046 at 72 vs 58 of 120)",
               succ["fisher_p_one_sided"], f"< {ALPHA}", _le(succ["fisher_p_one_sided"], ALPHA - 1e-15)),
        _check("M3.collisions", "own-transport-filtered collisions per episode (treatment; Rev 6.5 decision 2: "
               "threshold = the archived v8 run's own-transport-filtered mean over its 120 episodes + 0.20)", ot_t,
               "—" if M3_COLLISION_OT_MAX is None else f"<= {M3_COLLISION_OT_MAX:.4f} (v8 {V8_OT_FILTERED_MEAN:.4f} "
               f"+ {COLLISION_MARGIN})",
               None if M3_COLLISION_OT_MAX is None else _le(ot_t, M3_COLLISION_OT_MAX + 1e-12)),
        _check("M3.private_keys", "private_key_matches (treatment, incl. partial attempts)",
               None if audit_t is None else audit_t["private_key_matches"] + partial_hits, "== 0",
               None if audit_t is None else audit_t["private_key_matches"] + partial_hits == 0),
        _check("M3.videos", "episode_audit.json passed with 2 decoded videos per episode", video_ok, "True",
               video_ok),
    ], full, f"plan: 120 tasks, seed 0, one pair each; got {scope_text}", reported={
        "raw_collisions_per_episode": st["collisions"]["raw_mean"],
        "raw_reference_max": M3_COLLISION_RAW_REF,
        # Rev 6.5: the official grasp-filtered count and its frozen threshold (v8 0.542 + 0.20), reported only
        "grasp_filtered_collisions_per_episode": coll_t,
        "grasp_filtered_reference_max": M3_COLLISION_FILTERED_MAX,
        "v8_own_transport_filtered_mean": V8_OT_FILTERED_MEAN,
        "own_transport_excluded_treatment": st["collisions"].get("own_transport_excluded"),
        "own_transport_unmatched_flagged_treatment": st["collisions"].get("own_transport_unmatched"),
        "control_plus_margin_own_transport": None if ot_c is None else ot_c + COLLISION_MARGIN,
        "control_plus_margin": None if coll_c is None else coll_c + COLLISION_MARGIN,
        "holdout_outside_m1_tasks": success_stats(holdout) if holdout else None})
    m2m1 = {"net_treatment_minus_control": succ["net"],
            "m3_merges_only_m1": succ["net"] < -M2_BELOW_M1_MAX,
            "note": "Meaningful only for compare --control M1 --treatment M2 (plan §3 M2 note)."}
    return {"M1": m1, "M2": m2, "M3": m3, "M2_vs_M1": m2m1}


def episode_sources(sources):
    """(task, seed, episode) -> run directory for every episode row of the given run directories (launch.json seed,
    merged/episode_results.jsonl rows), as load_arm keys them. Raises when a key appears in two directories."""
    where = {}
    for src in sources:
        root = Path(src).resolve()  # as run_metrics names the run
        seed = int(read_json(root / "launch.json")["seed"])
        for r in read_jsonl(root / "merged" / "episode_results.jsonl"):
            key = (r["env_name"], seed, int(r["episode"]))
            if key in where:
                raise ValueError(f"{key} in both {where[key]} and {root}")
            where[key] = root
    return where


def f2_paired_stat(control_src, treatment_src, control, treatment, pair_by):
    """Rev 6.4 decision 5: scripts/contact_speed_eval.py on the paired episodes (treatment law f2, control law v8). It
    reads the HDF5 joint angles, so every source of both arms must be a run directory; None (M1.contact_speed
    unevaluated, the reason printed) otherwise, or when the module is missing.
    Rev 6.5 (decision 4, 60 pairs): an arm may have several run directories (one per seed). Each paired episode's
    moves come from the run directory that holds its (task, seed, episode) key; the rows of all runs are concatenated
    in pair order, and the gate stays the mean over the treatment arm's moves (contact_speed_eval.summarize)."""
    if not control_src or not treatment_src or not all(Path(s).is_dir() for s in [*control_src, *treatment_src]):
        print("f2_paired: every source of both arms must be a run directory; M1.contact_speed left unevaluated",
              file=sys.stderr)
        return None
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import contact_speed_eval
    except ImportError as exc:
        print(f"f2_paired: {exc}; M1.contact_speed left unevaluated", file=sys.stderr)
        return None
    pairs = pair_episodes(control, treatment, pair_by)[0]
    tasks = sorted({c["task"] for c, _ in pairs})
    ep_c = tuple(sorted({int(c["episode"]) for c, _ in pairs}))
    ep_t = tuple(sorted({int(t["episode"]) for _, t in pairs}))
    try:  # a move the module cannot rebuild raises (no move is dropped silently): report it, leave the check open
        me = sys.modules.get(__name__)  # this module (the running script under the CLI)
        where_t, where_c = episode_sources(treatment_src), episode_sources(control_src)
        rows_t, rows_c, runs = [], [], {"treatment": Counter(), "control": Counter()}
        for c, t in pairs:
            for arm, e, where, law, rows in (("treatment", t, where_t, "f2", rows_t),
                                             ("control", c, where_c, "v8", rows_c)):
                run = where[(e["task"], int(e["seed"]), int(e["episode"]))]
                rows += contact_speed_eval.episode_rows(run, e["task"], law, int(e["episode"]), metrics=me)
                runs[arm][str(run)] += 1
    except Exception as exc:  # noqa: BLE001
        print(f"f2_paired: {type(exc).__name__}: {exc}; M1.contact_speed left unevaluated", file=sys.stderr)
        return {"error": f"{type(exc).__name__}: {exc}", "gate_value": None}
    out = dict(contact_speed_eval.summarize(rows_t, rows_c))
    out.update(tasks=tasks, episodes={"treatment": list(ep_t), "control": list(ep_c)},
               runs={arm: dict(v) for arm, v in runs.items()}, rows={"treatment": rows_t, "control": rows_c})
    return out


def compare_arms(control, treatment, control_meta, treatment_meta, pair_by="key", f2_paired=None):
    pairs, unpaired_c, unpaired_t = pair_episodes(control, treatment, pair_by)
    if not pairs:
        raise ValueError("no paired episodes; check task/seed/episode keys or use --pair-by replicate")
    sc = summarize([c for c, _ in pairs])
    st = summarize([t for _, t in pairs])
    succ, tasks = success_stats(pairs), task_stats(pairs)
    return {"pair_by": pair_by, "pairs": len(pairs), "unpaired_control": unpaired_c, "unpaired_treatment": unpaired_t,
            "control_runs": control_meta, "treatment_runs": treatment_meta, "success": succ, "tasks": tasks,
            "control": sc, "treatment": st,
            "ratios": {"trace_s_per_m": _ratio(st["trace"]["s_per_m"], sc["trace"]["s_per_m"]),
                       "contact_arrived_median": _ratio(st["contact"]["arrived_median_cm_s"],
                                                        sc["contact"]["arrived_median_cm_s"]),
                       "contact_arrived_pooled": _ratio(st["contact"]["arrived_pooled_cm_s"],
                                                        sc["contact"]["arrived_pooled_cm_s"]),
                       "contact_arrived_empty_median": _ratio(st["contact"].get("arrived_empty_median_cm_s"),
                                                              sc["contact"].get("arrived_empty_median_cm_s")),
                       "contact_arrived_empty_pooled": _ratio(st["contact"].get("arrived_empty_pooled_cm_s"),
                                                              sc["contact"].get("arrived_empty_pooled_cm_s")),
                       "input_tokens_per_request": _ratio(st["model"]["input_tokens_per_request"],
                                                          sc["model"]["input_tokens_per_request"])},
            "f2_paired": None if f2_paired is None else {k: v for k, v in f2_paired.items() if k != "rows"},
            "gates": gates(succ, tasks, sc, st, treatment_meta, pairs, f2_paired),
            "chassis": chassis_compare(sc, st)}


# =============================================================================================== v8 validation
def v8_expectations(totals):
    """Plan numbers for the v8 run (header, §1.1, §3, the task brief) against the recomputed totals."""
    c, cl, tr, co, so, j5, mo = (totals[k] for k in ("collisions", "closes", "trace", "contact", "standoff", "j5",
                                                     "model"))
    au, ar = totals.get("audit") or {}, tr.get("archive") or {}
    sbt = j5["stops_by_task"]
    bu, jl = totals.get("budget"), totals.get("joint_limit")

    def r(x, d):
        return None if x is None else round(x, d)
    return [
        ("success", "58/120", f"{totals['success']}/{totals['episodes']}", (totals["success"], totals["episodes"]) == (58, 120)),
        ("GRIPPER_HIT_OBJECT (merged logs, unique)", "56", str(c["gho"]), c["gho"] == 56),
        ("OBJECT_BUMPED", "45", str(c["bumped"]), c["bumped"] == 45),
        ("raw collisions", "101", str(c["raw"]), c["raw"] == 101),
        ("raw collisions per episode", "0.842", f"{c['raw_mean']:.4f}", r(c["raw_mean"], 3) == 0.842),
        ("raw collisions SD (population)", "1.245", f"{c['raw_sd_pop']:.4f}", r(c["raw_sd_pop"], 3) == 1.245),
        ("GHO within +-3 steps of a grab of the same object", "36", str(c["gho_grasp"]), c["gho_grasp"] == 36),
        ("grasp-filtered collisions", "20 + 45 = 65", f"{c['gho'] - c['gho_grasp']} + {c['bumped']} = {c['filtered']}",
         (c["gho"] - c["gho_grasp"], c["filtered"]) == (20, 65)),
        ("grasp-filtered per episode", "0.542", f"{c['filtered_mean']:.4f}", r(c["filtered_mean"], 3) == 0.542),
        # Rev 6.5 (no plan number): the M3 own-transport baseline, frozen in V8_OT_FILTERED before any rerun data
        ("own-transport-filtered collisions (Rev 6.5 M3 baseline)",
         f"65 - {V8_OT_EXCLUDED} = {V8_OT_FILTERED} ({V8_OT_FILTERED_MEAN:.4f}/ep), 0 unmatched",
         f"{c['filtered']} - {c.get('own_transport_excluded')} = {c.get('own_transport_filtered')} "
         f"({_f(c.get('own_transport_filtered_mean'), 4)}/ep), {c.get('own_transport_unmatched')} unmatched",
         (c.get("own_transport_filtered"), c.get("own_transport_excluded"), c.get("own_transport_unmatched"))
         == (V8_OT_FILTERED, V8_OT_EXCLUDED, 0) and totals["episodes"] == M3_TASKS),
        ("set_gripper(close) segments", "362", str(cl["closes"]), cl["closes"] == 362),
        ("unmoved close returns (HDF5 criterion)", "39", f"{cl['unmoved']} {cl['unmoved_by_reason']}",
         cl["unmoved"] == 39),
        ("premature close returns (round-2 M1 criterion; no plan number)",
         "unmoved stable_gap returns (37) + re-pinned",
         f"{cl['premature']} premature ({cl['premature_open_return']} with q_ret < 0.02 rad, "
         f"{cl['premature_and_unmoved']} also unmoved)", cl["premature_and_unmoved"] == cl["unmoved_stable_gap"]),
        ("TRACE certified paths (archive)", "628", str(ar.get("certified")), ar.get("certified") == 628),
        ("TRACE planned duration (archive)", "4,065 s", f"{ar.get('duration_s', float('nan')):.1f} s",
         r(ar.get("duration_s"), 0) == 4065),
        ("TRACE grid steps (archive)", "61,605", str(ar.get("grid_steps")), ar.get("grid_steps") == 61605),
        ("arrived _contact approach speed (pooled)", "2.14-2.20 cm/s (2.20 measured; 2.14 = PD-lag model 5 mm / 0.2333 s)",
         f"{co['arrived_pooled_cm_s']:.3f} cm/s (median per segment {co['arrived_median_cm_s']:.3f})",
         r(co["arrived_pooled_cm_s"], 2) == 2.20),
        ("all _contact moving segments incl. stalls (pooled)", "1.90 cm/s", f"{co['pooled_cm_s']:.3f} cm/s",
         r(co["pooled_cm_s"], 2) == 1.90),
        ("standoff -> contact move_to_pose rejected", "38 of 46", f"{so['rejected']} of {so['contact_move_to_pose']}",
         (so["rejected"], so["contact_move_to_pose"]) == (38, 46)),
        ("certified standoffs", "80", str(so["certified_standoff"]), so["certified_standoff"] == 80),
        ("standoff arrivals", "68", str(so["arrivals"]), so["arrivals"] == 68),
        ("rejected among all segments after a standoff arrival", "38 / 65",
         f"{so['rejected_any_next']} / {so['arrivals_followed']}",
         (so["rejected_any_next"], so["arrivals_followed"]) == (38, 65)),
        ("J5 deadlock incidents (clusters, gap > 30 steps)", "6",
         f"{j5['incidents']} ({j5['multi_stop_incidents']} with >= 2 stops, {j5.get('deadlock_incidents')} with "
         f">= {J5_DEADLOCK_MIN_STOPS}; the Rev 6.4 M1 gate counts the latter)",
         j5["incidents"] == 6),
        ("J5 stops", "68", str(j5["j5_stops"]), j5["j5_stops"] == 68),
        ("J5 stops by task", "StackWhiteMugs 24, KeyboardOutOfBin 23, PutTwoMugsOnShelf 21", json.dumps(sbt),
         sbt == {"StackWhiteMugsTask": 24, "KeyboardOutOfBinTask": 23, "PutTwoMugsOnShelfTask": 21}),
        ("model calls", "2,119", str(mo["calls"]), mo["calls"] == 2119 and mo["request_files"] == 2119),
        ("input tokens", "20,871,883", str(mo["input_tokens"]), mo["input_tokens"] == 20871883),
        ("private_key_matches (incl. partial attempts)", "0",
         str(au.get("private_key_matches_with_partial")), au.get("private_key_matches_with_partial") == 0),
        ("request audit failures", "0", str(au.get("failures")), au.get("failures") == 0),
        ("HDF5 event-step alignment mismatches", "0", str(totals["hdf5_alignment_mismatches"]),
         totals["hdf5_alignment_mismatches"] == 0),
        # Round 3 (2026-12-09): no plan numbers; v8 values of the round-3 definitions, frozen with them.
        ("premature closes in F0 scope (h_ret >= -1 mm; round-3 M1 gate)",
         "60 in scope (56 tips at entry height, f0v2 premature_v8_profile, + 4 unmoved stable_gap), 67 below entry",
         f"{cl.get('premature_f0_scope')} in scope, {cl.get('premature_below_entry')} below entry, "
         f"{cl.get('premature_scope_unknown')} unknown (of {cl['premature']}; {_f(cl.get('premature_rate'), 4)} per close)",
         (cl.get("premature_f0_scope"), cl.get("premature_below_entry"), cl.get("premature_scope_unknown")) == (60, 67, 0)),
        ("arrived _contact moves with an empty hand (round-3 M1 speed basis)", "570 segments, median 2.070 cm/s",
         f"{co.get('arrived_empty_segments')} segments, median {_f(co.get('arrived_empty_median_cm_s'))} cm/s "
         f"(pooled {_f(co.get('arrived_empty_pooled_cm_s'))})",
         co.get("arrived_empty_segments") == 570 and r(co.get("arrived_empty_median_cm_s"), 3) == 2.070),
        ("step budget (round 3)", "all 120 episodes accounted; TRACE steps = exec_timed steps; 30 ran out; 88 cut",
         None if bu is None else f"unaccounted {bu['unaccounted_episodes']}, TRACE {bu['mechanism'].get('trace')} vs "
         f"{tr['steps']}, ran out {bu['ran_out_of_steps']}, cut {bu['cut_segments']} ({bu['cut_steps']} steps)",
         bu is not None and bu["unaccounted_episodes"] == 0 and bu["mechanism"].get("trace") == tr["steps"]
         and (bu["episodes"], bu["ran_out_of_steps"], bu["cut_segments"]) == (120, 30, 88)),
        ("joint-limit incidents, all joints (round 3, report-only)", "20; J5 6 = the J5 incidents above",
         None if jl is None else f"{jl['incidents']} {jl['by_joint']}",
         jl is not None and jl["incidents"] == 20 and jl["by_joint"].get("5") == j5["incidents"]),
    ]


# =============================================================================================== markdown
def _f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def totals_markdown(t, title):
    c, cl, tr, co, so, j5, mo = (t[k] for k in ("collisions", "closes", "trace", "contact", "standoff", "j5", "model"))
    ar, au = tr.get("archive"), t.get("audit")
    rows = [
        ("success", f"{t['success']}/{t['episodes']} ({100 * t['success_rate']:.1f}%)"),
        ("official collisions raw", f"{c['gho']} GHO + {c['bumped']} BUMPED = {c['raw']}; {_f(c['raw_mean'])}/ep, "
                                    f"SD {_f(c['raw_sd_pop'])}"),
        ("grasp-filtered collisions", f"{c['gho'] - c['gho_grasp']} + {c['bumped']} = {c['filtered']}; "
                                      f"{_f(c['filtered_mean'])}/ep ({c['gho_grasp']} grasp contacts dropped)"),
        ("own-transport-filtered collisions (Rev 6.5 gate count)",
         f"{_f(c.get('own_transport_filtered'))} = {c['filtered']} grasp-filtered - "
         f"{_f(c.get('own_transport_excluded'))} own transport; {_f(c.get('own_transport_filtered_mean'))}/ep, SD "
         f"{_f(c.get('own_transport_filtered_sd_pop'))}; bumps the replay did not match (counted, flagged) "
         f"{_f(c.get('own_transport_unmatched'))}; episodes without target table "
         f"{_f(c.get('own_transport_targets_unknown_episodes'))}"
         + (f"; episodes without own-transport fields {c['own_transport_missing_episodes']}"
            if c.get("own_transport_missing_episodes") else "")),
        ("set_gripper(close)", f"{cl['closes']} closes; premature (M1) {cl['premature']} "
                               f"({cl['premature_open_return']} with q_ret < 0.02 rad); unmoved (HDF5 view) "
                               f"{cl['unmoved']} {cl['unmoved_by_reason']}; F0-threshold view "
                               f"{cl['unmoved_f0_threshold']}"),
        ("premature closes (M1, round 3)", f"{cl.get('premature_f0_scope')} in F0 scope (h_ret >= -1 mm; gate "
                                           f"== 0), {cl.get('premature_below_entry')} below entry height, "
                                           f"{cl.get('premature_scope_unknown')} unknown; all kinds {cl['premature']}"
                                           f" = {_f(cl.get('premature_rate'))} per close"),
        ("close failures", f"segment_stall {cl['segment_stall']}; v9_f0 backoff {cl['f0_backoff']}, "
                           f"relieved {cl['f0_relieved']}, fail {cl['f0_fail']}"),
        ("TRACE archive (planned)", "—" if ar is None else
         f"{ar['certified']} certified, {ar['duration_s']:.1f} s, {ar['grid_steps']} grid steps, "
         f"{ar['planned_path_m']:.2f} m"),
        ("TRACE executed (HDF5)", f"{tr['executions']} paths, {tr['steps']} steps = {tr['seconds']:.1f} s, "
                                  f"{tr['path_m']:.2f} m -> {_f(tr['s_per_m'], 2)} s/m (median {_f(tr['s_per_m_median'], 2)})"),
        ("_contact approach", f"arrived {co['arrived_segments']} segs pooled {_f(co['arrived_pooled_cm_s'])} cm/s, "
                              f"median {_f(co['arrived_median_cm_s'])}; all {co['segments']} pooled "
                              f"{_f(co['pooled_cm_s'])}; stalls {co['stall_segments']} pooled {_f(co['stall_pooled_cm_s'])}"),
        ("_contact approach, empty hand (M1, round 3)",
         f"arrived {co.get('arrived_empty_segments')} segs median {_f(co.get('arrived_empty_median_cm_s'))} cm/s, "
         f"pooled {_f(co.get('arrived_empty_pooled_cm_s'))}; by hand " + "; ".join(
             f"{k}: {v['arrived']} arrived, median {_f(v['arrived_median_cm_s'])}, pooled {_f(v['arrived_pooled_cm_s'])}"
             for k, v in (co.get("by_hand") or {}).items())),
        ("standoff hand-over", f"{so['certified_standoff']} certified standoffs, {so['arrivals']} arrivals "
                               f"({so['arrivals_followed']} followed); {so['rejected']}/{so['contact_move_to_pose']} "
                               f"contact move_to_pose rejected ({_f(so['rejection_rate'])}); F3 relays "
                               f"{so['relayed']}/{so['relay_events']}"),
        ("J5 deadlock", f"{j5['incidents']} incidents ({j5['multi_stop_incidents']} multi-stop, "
                        f"{j5.get('deadlock_incidents')} with >= {J5_DEADLOCK_MIN_STOPS} stops = Rev 6.4 deadlocks), "
                        f"{j5['j5_stops']} stops {j5['stops_by_task']}"),
        ("model", f"{mo['calls']} calls ({mo['request_files']} receipts), {mo['input_tokens']:,} input tokens, "
                  f"{_f(mo['input_tokens_per_request'], 1)} per request"),
        ("request audit", "—" if au is None else
         f"{au['requests']} receipts, {au['failures']} failures, private_key_matches {au['private_key_matches']}"
         + (f" (+{au.get('partial_requests', 0)} partial; total {au.get('private_key_matches_with_partial')})"
            if "partial_requests" in au else "")),
        ("HDF5 alignment mismatches", str(t["hdf5_alignment_mismatches"])),
        ("v9 events", json.dumps(t["v9_events"]) if t["v9_events"] else "none"),
        *rev63_rows(t),
    ]
    lines = [f"## {title}", "", "| metric | value |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines) + "\n" + round3_markdown(t, title)


def rev63_rows(t):
    """Rev 6.3 rows of the run table (appended; the rows above are unchanged)."""
    cl, co, so = t["closes"], t["contact"], t["standoff"]
    fm = so.get("first_move")
    return [
        ("premature closes, probe criterion (Rev 6.4 M1 gate: in F0 scope == 0, per close <= control)",
         f"{cl.get('premature_probe')} of {cl['closes']} closes (rate {_f(cl.get('premature_probe_rate'))}); "
         f"{cl.get('premature_probe')} of {cl.get('probe_evaluated')} stable_gap closes with a next move "
         f"({cl.get('premature_probe_f0_scope')} in F0 scope, {cl.get('premature_probe_and_m1')} also M1-premature, "
         f"{cl.get('probe_incomplete')} moves rose < {PROBE_RISE_MM:g} mm) beside the frozen M1 count "
         f"{cl.get('premature_f0_scope')} in F0 scope / {cl['premature']} all kinds"),
        ("F0 fails by cause (Rev 6.3)", json.dumps(cl.get("f0_fail_by_cause") or {})),
        ("standoff hand-over, first motion segment (Rev 6.3, M1 gate)", "—" if fm is None else
         f"{fm['rejected']}/{fm['contact_move_to_pose']} contact move_to_pose rejected ({_f(fm['rejection_rate'])}); "
         f"{fm['followed']} arrivals followed by a motion segment, {fm['after_non_moving']} after set_gripper/wait; "
         f"F3 relay carried {so.get('relay_carry_kept', 0)}, dropped {so.get('relay_carry_dropped', 0)}"),
        ("M1 speed set at F2's 6 mm free lead (Rev 6.3, report-only)",
         f"{co.get('arrived_empty_f2_at_cap')} of {co.get('arrived_empty_f2_logged')} arrived empty-hand moves with a "
         f"v9_f2_contact event ({_f(co.get('arrived_empty_f2_at_cap_share'))}; L_free = 6 mm, K3 <= 6.67 kN/m); "
         f"empty-hand speed pooled {_f(co.get('arrived_empty_pooled_cm_s'))} vs median "
         f"{_f(co.get('arrived_empty_median_cm_s'))} cm/s"),
    ]


def round3_markdown(t, title):
    """Report-only tables of round 3 (no gate): step budget, contact speed by skill x hand, thin closes vs F4,
    joint-limit incidents, flip funnel, TRACE no_path reasons."""
    b, co = t.get("budget"), t.get("contact") or {}
    if b is None:
        return ""
    lines = ["", f"### {title}: report-only (round 3)", "",
             f"Step budget: {b['steps']} env steps over {b['episodes']} episodes; ran out of steps "
             f"{b['ran_out_of_steps']} {b['ran_out_tasks']}; cut by the episode end {b['cut_segments']} segments "
             f"({b['cut_logged']} logged, {b['cut_steps']} steps, {b['cut_by_skill']}); unaccounted episodes "
             f"{b['unaccounted_episodes']}.", "", "| mechanism | steps | share |", "| --- | --- | --- |"]
    lines += [f"| {k} | {v} | {b['mechanism_share'].get(k, 0):.3f} |" for k, v in b["mechanism"].items()]
    lines += ["", f"TRACE steps by exec status: {json.dumps(b['trace_status'])}", "",
              "| segment steps by profile:skill / hand | steps |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in b["by_skill_hand"].items()]
    lines += ["", "| _contact moves by skill / hand | segments | pooled cm/s | arrived | arrived median | arrived pooled |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {k} | {v['segments']} | {_f(v['pooled_cm_s'])} | {v['arrived']} | {_f(v['arrived_median_cm_s'])} | "
              f"{_f(v['arrived_pooled_cm_s'])} |" for k, v in (co.get("by_skill_hand") or {}).items()]
    th = t["thin_closes"]
    lines += ["", f"Closes returning at <= {THIN_CLOSE_MM:g} mm: {th['closes']}; truth {th['by_truth']}; truth x F4 "
              f"certification {th['truth_vs_f4']}; thin attaches {th['thin_attached']}.", ""]
    jl = t["joint_limit"]
    lines += [f"Joint-limit incidents: {jl['incidents']} by joint {jl['by_joint']}; cause {jl['by_cause']}; end "
              f"{jl['by_end']}; pins (pinned within 2 mrad) {jl.get('pins')} ended {jl.get('pin_ends')}.", "",
              "| task | joint | steps | stops | hand | cause | end | pins (first-last: end @ recovery) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['task']} | {r['joint']} | {r['first_step']}-{r['last_step']} | {r['stops']} | {r['hand']} | "
              f"{r['cause']} | {r['end']} | " + "; ".join(f"{p['first']}-{p['last']}: {p['end']} @ {p['recovered_step']}"
                                                         for p in r.get("pins") or []) + " |" for r in jl["rows"]]
    fl = t["flip"]
    lines += ["", "Flipped-wrist funnel (F5.2): " + (" -> ".join(f"{k} {fl.get(k, 0)}" for k in (
        "offered", "with_outcome", "ik", "safe_ik", "certified", "executed", "arrived")) if fl else "no offers"), ""]
    npth = t["no_path"]
    lines += [f"TRACE no_path: {npth['requests']} requests, {npth['segments']} segment ends; reasons "
              f"{json.dumps(npth['reasons'])}.", "", "| task | requests | segments | reasons |", "| --- | --- | --- | --- |"]
    lines += [f"| {task} | {v['requests']} | {v['segments']} | {json.dumps(v['reasons'])} |"
              for task, v in sorted(npth["by_task"].items())]
    return "\n".join(lines) + "\n"


def compare_markdown(res):
    s, tk = res["success"], res["tasks"]
    lines = ["# v9 gate statistics", "",
             f"Paired by {res['pair_by']}: {res['pairs']} pairs over {tk['tasks']} tasks; unpaired control "
             f"{len(res['unpaired_control'])}, treatment {len(res['unpaired_treatment'])}.", ""]
    for arm in ("treatment", "control"):  # Rev 6.5: an arm may hold several run directories (one per seed)
        runs = res.get(f"{arm}_runs") or []
        lines.append(f"{arm.capitalize()} runs ({len(runs)}): " + "; ".join(
            f"{m.get('run')} (seed {(m.get('launch') or {}).get('seed')}, complete {m.get('complete')})"
            for m in runs) + ".")
    lines += ["",
              f"Success: control {s['control']}, treatment {s['treatment']}, net {s['net']:+d} "
              f"(treatment-only {s['treatment_only']}, control-only {s['control_only']}); exact one-sided McNemar "
              f"p = {s['mcnemar_p_one_sided']:.4f}; one-sided Fisher p = {_f(s['fisher_p_one_sided'], 4)}; "
              f"task-clustered sign-flip p = {_f(tk['permutation_p_one_sided'], 4)} (mean task diff "
              f"{_f(tk['mean_diff'])}).", ""]
    for name in ("M1", "M2", "M3"):
        g = res["gates"][name]
        lines += [f"## {name}: {g['verdict']}" + ("" if g["scope_ok"] else " (outside the plan's scope)"), "",
                  f"Scope: {g['scope']}.", "", "| check | value | threshold | pass |", "| --- | --- | --- | --- |"]
        lines += [f"| {c['desc']} | {_f(c['value'], 4) if not isinstance(c['value'], list) else c['value']} | "
                  f"{c['threshold']} | {c['pass']} |" for c in g["checks"]]
        if g["reported"]:
            lines += ["", "Reported: " + json.dumps(_strip(g["reported"], True), default=str)]
        if name == "M1":  # Rev 6.3: the pooled ratio beside the gate's ratio of medians
            r = res["ratios"]
            lines += ["", f"Contact speed, empty hand, arrived (M1.contact_speed set): ratio of medians "
                          f"{_f(r.get('contact_arrived_empty_median'), 4)} (frozen gate >= "
                          f"{M1_CONTACT_SPEED_RATIO_MIN}, report-only since Rev 6.4), pooled ratio (total path / "
                          f"total steps) {_f(r.get('contact_arrived_empty_pooled'), 4)}."]
            f2 = res.get("f2_paired")
            if f2 is None or f2.get("error"):
                lines += ["", "F2 paired per-move speed (M1.contact_speed): not computed"
                          + (f" ({f2['error']})." if f2 else ".")]
            else:
                tm = f2["time"]
                lines += ["", f"F2 paired per-move speed (M1.contact_speed, Rev 6.4.1): T_v8 / T_v9 over v9's "
                              f"{f2['n_treatment']} moves, mean {_f(f2['gate_value'], 4)} (gate >= "
                              f"{M1_F2_PAIRED_RATIO_MIN})."]
                lines += [f"- time ratio, {k}: mean {_f(x['mean'], 4)}, median {_f(x['median'], 4)}, p10 "
                          f"{_f(x['p10'], 4)}, p90 {_f(x['p90'], 4)}, share below 1 {_f(x['share_below_1'], 3)}, "
                          f"pooled {_f(x.get('pooled_time_ratio'), 4)} (n {x['n']})"
                          for k, x in (("v9 moves", tm["treatment"]), ("v8 moves (F2 modelled)", tm["control"]),
                                       ("both arms", tm["union"]))]
                sc = f2["scaled"]
                lines.append(f"- scaled ratio (Rev 6.4 first construction, report-only): both arms mean "
                             f"{_f(sc['mean_ratio'], 4)}, median {_f(sc['median_ratio'], 4)}; v9 moves mean "
                             f"{_f(sc['treatment_mean'], 4)}, v8 moves mean {_f(sc['control_mean'], 4)}.")
        lines.append("")
    lines += collisions_markdown(res)
    lines += ["## Per-task success", "", "| task | pairs | control | treatment | diff |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {r['task']} | {r['pairs']} | {r['control']} | {r['treatment']} | {r['diff']:+.3f} |"
              for r in tk["per_task"]]
    lines += ["", totals_markdown(res["control"], "Control (paired episodes)"),
              totals_markdown(res["treatment"], "Treatment (paired episodes)")]
    return "\n".join(lines)


def collisions_markdown(res):
    """Rev 6.5: the collision counts per arm (official raw, official grasp-filtered, own-transport-filtered = the gate
    count) and every excluded and flagged OBJECT_BUMPED with its episode key, motion window and grab step."""
    lines = ["## Collisions (Rev 6.5 own-transport filter)", "",
             "Gate count = official grasp-filtered collisions minus OBJECT_BUMPED events of a task target that "
             "RoboLab's grab state ('Wrong object grabbed' at g <= a, no detach and no other grab in (g, s]) held "
             "over the whole replayed motion window [a, s]. Targets: scripts/task_targets.json.", "",
             "| arm | episodes | raw (official) | grasp-filtered (official) | own transport excluded | "
             "own-transport-filtered (gate) | per episode | replay unmatched (counted, flagged) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ("treatment", "control"):
        t = res[arm]
        c = t["collisions"]
        lines.append(f"| {arm} | {t['episodes']} | {c['raw']} ({_f(c['raw_mean'])}/ep) | {c['filtered']} "
                     f"({_f(c['filtered_mean'])}/ep) | {_f(c.get('own_transport_excluded'))} | "
                     f"{_f(c.get('own_transport_filtered'))} | {_f(c.get('own_transport_filtered_mean'), 4)} | "
                     f"{_f(c.get('own_transport_unmatched'))} |")
    for arm in ("treatment", "control"):
        c = res[arm]["collisions"]
        for field, title in (("own_transport_events", "excluded as own transport"),
                             ("own_transport_flagged", "flagged: the replay did not match (counted)")):
            rows = c.get(field) or []
            lines += ["", f"{arm.capitalize()}, {title}: {len(rows)}"]
            if rows:
                lines += ["", "| task | seed | episode | step s | object | motion start a | grab step g | reason |",
                          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
                lines += [f"| {r['task']} | {r['seed']} | {r['episode']} | {r['step']} | {r['object']} | "
                          f"{_f(r.get('motion_start'))} | {_f(r.get('grab_step'))} | {r.get('reason')} |"
                          for r in rows]
    return lines + [""]


def _strip(obj, drop_rows):
    """JSON copy; drop_rows removes the bulky per-segment row lists."""
    if isinstance(obj, dict):
        return {k: _strip(v, drop_rows) for k, v in obj.items() if not (drop_rows and k in ("rows", "hits", "bumps"))}
    if isinstance(obj, list):
        return [_strip(v, drop_rows) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(_strip(obj, False), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


# =============================================================================================== cli
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    common.add_argument("--no-trace-archive", action="store_true", help="skip the TRACE archive pickles")
    common.add_argument("--no-audit", action="store_true", help="skip the request audit")
    common.add_argument("--out", type=Path, help="output directory (default: print a summary only)")
    common.add_argument("--no-chassis", action="store_true",
                        help="skip the v9 chassis metrics (PLAN 4.3: d12 / fine replay, TRACE plans, hdf5_carried)")
    p_run = sub.add_parser("run", parents=[common], help="metrics of one run directory")
    p_run.add_argument("run", type=Path)
    for name in ("compare", "vs-baseline", "vs-v8"):
        p = sub.add_parser(name, parents=[common])
        if name == "compare":
            p.add_argument("--control", nargs="+", type=Path, required=True)
        else:
            p.add_argument("--control", "--baseline", "--v8", dest="control", nargs="+", type=Path,
                           default=[V8_RUN],
                           help="baseline run directory or its metrics.json (default: runs/robolab120_baseline_seed0)")
        p.add_argument("--treatment", nargs="+", type=Path, required=True)
        p.add_argument("--pair-by", choices=["key", "replicate"], default="key")
        p.add_argument("--no-f2-paired", action="store_true", help="skip the Rev 6.4 F2 paired speed statistic")
    p_val = sub.add_parser("validate-v8", parents=[common])
    p_val.add_argument("--run", type=Path, default=V8_RUN)
    p_val.add_argument("--metrics", type=Path, help="reuse a metrics.json written by `run` on the v8 directory")
    args = parser.parse_args(argv)
    kw = {"trace_archive": not args.no_trace_archive, "audit": not args.no_audit, "chassis": not args.no_chassis}

    if args.mode == "run":
        res = run_metrics(args.run, args.workers, **kw)
        md = totals_markdown(res["totals"], f"Run metrics: {res['run']}")
        if args.out:
            write_json(args.out / "metrics.json", res)
            (args.out / "metrics.md").write_text(md)
            if res["totals"].get("chassis") is not None:
                (args.out / "chassis.md").write_text(chassis_markdown({"run": res["totals"]}))
        print(md)
        return 0
    if args.mode in ("compare", "vs-baseline", "vs-v8"):
        control_src = args.control
        treatment, t_meta = load_arm(args.treatment, args.workers, **kw)
        # vs-baseline / vs-v8: restrict baseline loading to the treatment's tasks; pairing keeps common keys.
        only = {e["task"] for e in treatment} if args.mode in ("vs-baseline", "vs-v8") else None
        control, c_meta = load_arm(control_src, args.workers, **kw, tasks=only)
        f2 = None if args.no_f2_paired else f2_paired_stat(control_src, args.treatment, control, treatment,
                                                           args.pair_by)
        res = compare_arms(control, treatment, c_meta, t_meta, args.pair_by, f2)
        md = compare_markdown(res)
        if args.out:
            write_json(args.out / "compare.json", res)
            (args.out / "compare.md").write_text(md)
            if f2 is not None:
                write_json(args.out / "f2_paired_rows.json", f2.get("rows") or [])
            if res.get("chassis") is not None:
                (args.out / "chassis.md").write_text(chassis_markdown(
                    {"control": res["control"], "treatment": res["treatment"]}, res["chassis"]))
        print(md)
        return 0
    # validate-v8
    res = read_json(args.metrics) if args.metrics else run_metrics(args.run, args.workers, **kw)
    checks = v8_expectations(res["totals"])
    table = ["| metric | expected (plan) | got | match |", "| --- | --- | --- | --- |"]
    table += [f"| {m} | {e} | {g} | {'yes' if ok else 'NO'} |" for m, e, g, ok in checks]
    md = (f"# v8 baseline reproduction ({res['run']})\n\n" + "\n".join(table) + "\n\n"
          + totals_markdown(res["totals"], "v8 run metrics"))
    if args.out:
        if not args.metrics:
            write_json(args.out / "metrics.json", res)
            (args.out / "metrics.md").write_text(totals_markdown(res["totals"], f"Run metrics: {res['run']}"))
        write_json(args.out / "validation.json", {"run": res["run"], "checks": [
            {"metric": m, "expected": e, "got": g, "match": bool(ok)} for m, e, g, ok in checks]})
        (args.out / "validation.md").write_text(md)
    print(md)
    return 0 if all(ok for *_, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
