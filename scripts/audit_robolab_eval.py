#!/usr/bin/env python3
"""Offline audit of sealed RoboLab episodes, model-visible receipts and physical holds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import groupby
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reham_robolab.droid_model import DroidRobotModel
from reham_robolab.geometry import quat_wxyz_to_mat
from reham_robolab.protocol import _PRIVATE_KEYS

P1_SETTLE_KEYS = {"held_heights_above_table_m", "last_release",   # v9 P1 finish_settle_review additions
                  "held_object_lowest_z_above_table_m"}           # v9 P2 (finish_review) addition, same event
CAMERAS = {"external_left": "fixed_world_camera", "external_right": "fixed_world_camera",
           "wrist": "observed_robot_pose_fixed_mount"}
PRIVATE_KEYS = _PRIVATE_KEYS | {
    "gt_state", "subtask", "subtasks", "subtask_status", "score", "success", "termination_manager",
    "contact_sensor", "contact_sensors", "rigid_object", "rigid_object_poses", "rigid_body_poses",
}
SAM_PATH = ("input", "content", "text", "context", "tool_results", "results", "mask_candidates")
SETTLE_STEPS = 30


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def private_matches(node, path=()):
    if isinstance(node, dict):
        for name, value in node.items():
            # v3_measure exposes the RGB segmenter's uncalibrated confidence with
            # its mask area and bounds. Only this exact SAM field may be named score.
            sam_mask = (name == "score" and path == SAM_PATH and node.get("score_calibrated") is False
                        and "bbox_pixels" in node and "area_pixels" in node)
            if name.lower() in PRIVATE_KEYS and not sam_mask:
                yield ".".join((*path, name))
            yield from private_matches(value, (*path, name))
    elif isinstance(node, list):
        for item in node:
            yield from private_matches(item, path)
    elif isinstance(node, str) and node.lstrip().startswith(("{", "[")):
        try:
            decoded = json.loads(node)
        except ValueError:
            return
        yield from private_matches(decoded, path)


def _launch_model_effort(root):
    launch_path = Path(root) / "launch.json"
    if launch_path.is_file():
        cfg = read(launch_path)
        return cfg.get("model", "gpt-6.2-astra"), cfg.get("effort", "high")
    return "gpt-6.2-astra", "high"


def audit_request(root, path, horizon, expect_model=None, expect_effort=None):
    raw = path.read_bytes()
    packet = json.loads(raw)
    matches = list(private_matches(packet))
    parts = packet["input"][-1]["content"]
    fields = json.loads(parts[0]["text"])
    ctx = fields["context"]
    step = fields["step"]
    remaining = horizon - step
    check(type(step) is int and 0 <= step <= horizon, "request step outside native horizon")
    check(fields["frame_id"] == ctx["frame_id"] == ctx["step"] == step, "wrong frame ID")
    default_model, default_effort = _launch_model_effort(root)
    expected_model = default_model if expect_model is None else expect_model
    expected_effort = default_effort if expect_effort is None else expect_effort
    check(packet["model"] == expected_model and packet["reasoning"]["effort"] == expected_effort, "model settings")
    t = ctx["timing"]
    for section in (fields, ctx, t):
        check(section["max_steps"] == horizon and section["steps_remaining"] == remaining, "step budget")
    expected = {"control_hz": 15, "executed_steps": step, "executed_s": round(step / 15, 3),
                "execution_budget_s": round(horizon / 15, 3), "execution_remaining_s": round(remaining / 15, 3)}
    check(all(t.get(k) == v for k, v in expected.items()), "time budget")
    check(all(math.isfinite(t[k]) and t[k] >= 0 for k in ("model_s", "tool_s", "wall_s")), "timing")
    for history in packet["input"][:-1]:
        h = json.loads(history["content"])
        past = h["historical_contract_frame"]
        check(0 <= past <= step and h["steps_remaining"] == horizon - past, "history budget")
    poses = {k: v["pose_source"] for k, v in fields["geometry"]["cameras"].items()}
    check(poses == CAMERAS, "camera pose sources")
    feedback = ctx["feedback"]
    is_review = feedback.get("reason") == "finish_settle_review"
    check(len(parts) == 7, "expected current task fields and three labelled images")
    for i, name in enumerate(CAMERAS):
        camera = fields["geometry"]["cameras"][name]
        label, image = parts[1 + 2*i:3 + 2*i]
        check(camera["sensor_name"] in label["text"]
              and label["text"].endswith(f"frame {step}, observation step {step}"), "camera frame label")
        img_path = path.parent / image["file"]
        check(image["type"] == "input_image" and img_path.is_file(), "missing RGB receipt")
        if is_review:
            archived = cv2.imread(str(img_path))
            current = cv2.imread(str(path.parent.parent / "frames" / f"{step:05d}_{name}.png"))
            check(current is not None and archived is not None and np.array_equal(current, archived),
                  f"settled review RGB differs from fresh {name} snapshot")
    return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest(),
            "call": int(path.name.split("_")[0]), "step": step, "max_steps": horizon,
            "steps_remaining": remaining, "timing": t, "private_key_matches": len(matches),
            "private_key_paths": matches, "feedback": feedback if is_review else {"reason": feedback.get("reason")},
            "joint_position_rad": fields["joint_position_rad"], "settled_rgb_compared": is_review}


def decode(path):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(path),
         "-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough", "-threads", "1",
         "-progress", "pipe:1", "-f", "null", "-"],
        text=True, capture_output=True, check=True)
    return int(re.findall(r"^frame=(\d+)$", result.stdout, flags=re.MULTILINE)[-1])


def _ep_dir(scene_dir, ep=0):
    d = scene_dir / f"reham_ep{ep}"
    return d if d.exists() else scene_dir / f"v3_trace_ep{ep}"


def _meta(row, key):
    return row.get(f"reham_{key}", row.get(f"v3_{key}"))


def finish_audit(row, events, receipts, limit, errors):
    n, active, reason = row["episode_step"], row["policy_active_steps"], _meta(row, "exit_reason")
    contracts = [e for e in events if e["event"] == "v3_contract"]
    logged = [e for e in events if e["event"] == "v3_finish_settle_review"]
    # v9 P1 (rev 6.6.2 audit fix): the finish_settle_review additions are computed on the settled views and logged
    # as their own event at the review step; the request must carry exactly the logged base plus these extras.
    p1_extras = {}
    for e in events:
        if e["event"] == "v9_p1_settle_review":
            extra = {k: v for k, v in e.items() if k not in ("t", "step", "event")}
            if e["step"] in p1_extras or not extra or set(extra) - P1_SETTLE_KEYS:
                errors.append(f"unexpected v9_p1_settle_review event at step {e['step']}")
            p1_extras[e["step"]] = extra
    p1_used = set()
    # v9 P2 (finish_review): a clear-view retract (one contact move) runs between a tentative finish and its settle
    # hold. retract_start is logged at the finish step, the end event `steps` later; a start without an end means
    # the episode ended during the rise.
    retract_started = {e["step"] for e in events if e["event"] == "v9_p2_retract_start"}
    retract_steps = {e["step"] - e["steps"]: e["steps"] for e in events
                     if e["event"] == "v9_p2_clear_view_retract" and "steps" in e}
    if set(retract_steps) - retract_started:
        errors.append("v9_p2_clear_view_retract without its start event")
    holds, reviews, terminated, confirm = [], [], [], []
    pending = False
    for event in contracts:
        call, start = event["queue"], event["step"]
        status = event["answer"]["status"]
        check(receipts[call-1]["step"] == start, "contract step disagrees with receipt")
        if status == "blocked" and (call != len(receipts) or active != start or reason != "blocked"):
            errors.append(f"call {call} blocked without immediate policy exit")
        if status == "execute":
            pending = False
        if status != "finish":
            continue
        if pending:
            confirm.append({"call": call, "step": start})
            if call != len(receipts) or reason != "finished" or active != start:
                errors.append(f"call {call} confirmed finish without immediate policy exit")
            continue
        if start >= limit:
            if call != len(receipts) or reason != "finished":
                errors.append(f"call {call} zero step budget without immediate exit")
            continue
        rise = retract_steps.get(start, 0)
        cut = start in retract_started and start not in retract_steps
        settle = start + rise
        end = min(limit, settle + SETTLE_STEPS)
        if call < len(receipts):
            next_request = receipts[call]
            fb = next_request["feedback"]
            logs = [e for e in logged if e["queue"] == call]
            expected = {**logs[0]["feedback"], **p1_extras.get(end, {})} if len(logs) == 1 else None
            if end in p1_extras:
                p1_used.add(end)
            if (end == limit or len(logs) != 1 or next_request["step"] != end or logs[0]["step"] != end
                    or expected != fb or fb.get("kind") != "execution_feedback" or cut
                    or fb.get("reason") != "finish_settle_review" or fb.get("held_steps") != end - settle
                    or fb.get("held_s") != round((end - settle) / 15, 3)
                    or (fb.get("clear_view_retract") or {}).get("steps", 0) != rise):
                errors.append(f"call {call} missing or inconsistent settled review at step {end}")
                continue
            holds.append((settle, end, "settle_before_review"))
            reviews.append({"finish_call": call, "review_call": call + 1, "start": start, "end": end,
                            "fresh_views_matched": 3})
            pending = True
        elif start < n <= end and n == active and reason == "environment_terminated":
            terminated.append({"finish_call": call, "start": start, "end": n, "success": row["success"],
                               "extra_calls": len(receipts) - call})
            if not cut and settle < n:
                holds.append((settle, n, "settle_until_terminal"))
        elif reason == "finished" and n == limit == end == active and not cut:
            if settle < n:
                holds.append((settle, n, "settle_until_budget"))
        else:
            errors.append(f"call {call} finish at step {start} lacked a review or a terminal settle")
    review_calls = [r["call"] for r in receipts if r["feedback"].get("reason") == "finish_settle_review"]
    if review_calls != [r["review_call"] for r in reviews] or len(reviews) != len(logged):
        errors.append("unmatched settle review events or requests")
    if set(p1_extras) - p1_used:
        errors.append("v9_p1_settle_review event without a matching settled review request")
    if active < n:
        holds.append((active, n, "post_policy"))
    return holds, {"reviews": reviews, "terminated_during_settle": terminated, "confirmations": confirm}


def hold_measure(holds, q, actions, initial_q, mount, check_drift, errors):
    merged = []
    for start, end, kind in sorted(holds):
        if merged and start == merged[-1][1]:
            merged[-1][1] = end
            merged[-1][2].append(kind)
        else:
            merged.append([start, end, [kind]])
    if not merged:
        return []
    model = DroidRobotModel()
    model.root_p = np.asarray(mount["pos"])
    model.root_R = quat_wxyz_to_mat(mount["rot"])
    enc = np.vstack((initial_q, q))
    results = []
    for start, end, kinds in merged:
        z = model.site_pose(enc[start:end+1])[1][:, 2] * 1000
        targets = actions[start:end, :7]
        change = float(np.ptp(targets, axis=0).max())
        drift = float(np.max(np.abs(z - z[0])))
        if change != 0:
            errors.append(f"hold {start}..{end} arm target range {change:.8f} rad")
        if check_drift and drift >= 3:
            errors.append(f"hold {start}..{end} max absolute height displacement {drift:.4f} mm")
        results.append(dict(start=start, end=end, kinds=kinds, steps=end-start,
                            start_z_mm=float(z[0]), end_z_mm=float(z[-1]), min_z_mm=float(z.min()),
                            max_z_mm=float(z.max()), net_dz_mm=float(z[-1]-z[0]),
                            max_abs_dz_mm=drift, max_drop_from_start_mm=float(z[0]-z.min()),
                            max_target_span_rad=change))
    return results


def audit_episode(root, row, receipts, limit, drift, expect_model=None, expect_effort=None):
    task = row["env_name"]
    slot = root / "slots" / task
    scene = root / "merged" / task
    cfg = read(scene / "env_cfg.json")
    dt = cfg["sim"]["dt"] * cfg["decimation"]
    check(cfg["seed"] == 0 and cfg["scene"]["num_envs"] == 1, "environment settings")
    check(math.isclose(dt, 1/15) and math.isclose(row["dt"], dt)
          and math.ceil(cfg["episode_length_s"] / dt) == limit, "metadata/config horizon mismatch")
    n, active = row["episode_step"], row["policy_active_steps"]
    check(lines(slot / "episode_results.jsonl") == [row], "shard differs from official merge")
    terminal = read(scene / "log_0_env0.json")
    check(row["episode"] == row["run"] == row["env_id"] == 0 and type(row["episode"]) is int
          and terminal["task"] == task and terminal["run"] == terminal["env_id"] == 0, "episode identity")
    check(type(row["success"]) is bool and terminal["success"] == row["success"] and math.isfinite(row["score"]),
          "official result")
    check(0 < n <= limit and _meta(row, "steps") == terminal["final_step"] == n and 0 <= active <= n, "step counts")
    check(math.isclose(row["duration"], n / 15, abs_tol=.011), "episode duration")
    check(_meta(row, "calibration") == {"live_residual_audit": "skipped", "external_cameras": "authored_static_mounts",
          "wrist_camera": "encoder_fk_and_hand_eye", "robot_base": "configured_fixed_mount"}, "calibration")
    default_model, default_effort = _launch_model_effort(root)
    expected_model = default_model if expect_model is None else expect_model
    expected_effort = default_effort if expect_effort is None else expect_effort
    check(_meta(row, "model") == expected_model and _meta(row, "effort") == expected_effort
          and row["instruction_type"] == "default" and row["astra"]["max_calls"] is None, "run settings")
    events = lines(_ep_dir(slot / task, 0) / "events.jsonl")
    seen = [r["step"] for r in receipts]
    check(seen and seen[0] == 0 and seen == sorted(seen) and seen[-1] <= n, "request ordering")
    check([e["frame_id"] for e in events if e["event"] == "v3_request"] == seen, "request event sequence")
    errors = []
    exit_reason = _meta(row, "exit_reason")
    if exit_reason not in {"environment_terminated", "blocked", "finished"}:
        errors.append(f"unexpected exit {exit_reason}")
    holds, finish = finish_audit(row, events, receipts, limit, errors)
    with h5py.File(scene / "run_0.hdf5", "r") as h5:
        demo = h5["data/demo_0"]
        actions = demo["actions"][:]
        q = demo["states/articulation/robot/joint_position"][:, :7]
        check(int(demo.attrs["num_samples"]) == n and actions.shape == (n, 8) and q.shape == (n, 7),
              "HDF5 step counts")
        check(np.isfinite(actions).all() and np.isfinite(q).all(), "nonfinite action/encoder")
    check(all(np.array_equal(r["joint_position_rad"], q[r["step"]-1]) for r in receipts if r["step"]),
          "policy encoder data disagrees with HDF5")
    intervals = hold_measure(holds, q, actions, receipts[0]["joint_position_rad"], cfg["scene"]["robot"]["init_state"],
                             drift, errors)
    vids = sorted(scene.glob("*.mp4"))
    check(len(vids) == 2 and sum(p.stem.endswith("_viewport") for p in vids) == 1, "video pair incomplete")
    frames = {p.name: decode(p) for p in vids}
    check(all(count == n-1 for count in frames.values()), f"decoded frames {frames} vs {n-1}")
    return dict(task=task, episode=0, success=row["success"], score=row["score"],
                official_score=1 if row["success"] else row["score"], exit=exit_reason,
                steps=n, limit=limit, active_steps=active, hold_steps=n-active, calls=len(receipts),
                max_calls_at_one_step=max(sum(1 for _ in group) for _, group in groupby(seen)),
                protocol_repairs=sum(e["event"] == "v3_protocol_repair" for e in events),
                wall_s=row["wall_s"], exec_s=n/15, reason_s=row["wall_s"]-n/15, videos=frames,
                hdf5_actions=len(actions), num_samples=n, terminal_steps=terminal["final_step"],
                client_steps=row.get("reham_steps", row.get("v3_steps")), finish=finish, hold_intervals=intervals, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--expect-tasks", nargs="+", help="explicit subset (default: canonical 120)")
    parser.add_argument("--expect-model", help="require a specific model name (default: use launch.json)")
    parser.add_argument("--expect-effort", help="require a specific reasoning effort (default: use launch.json)")
    parser.add_argument("--check-drift", nargs="+", default=[], help="apply <3 mm displacement gate to named tasks")
    parser.add_argument("--output-dir", type=Path, help="default: run directory")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.run.resolve()
    dest = args.output_dir or root
    dest.mkdir(exist_ok=True, parents=True)
    meta = read(ROOT / "third_party/RoboLab/robolab/tasks/_metadata/task_metadata.json")
    horizons = {r["task_name"]: round(float(r["episode_s"]) * 15)
                for r in meta if r["filename"].startswith("benchmark/")}
    check(len(horizons) == 120, "canonical task count")
    expected = sorted(args.expect_tasks or horizons)
    check(set(args.check_drift) <= set(expected) <= horizons.keys(), "unknown drift or cohort tasks")
    cfg = read(root / "launch.json")
    expected_model = args.expect_model or cfg.get("model")
    expected_effort = args.expect_effort or cfg.get("effort")
    check(isinstance(expected_model, str) and bool(expected_model.strip()), "missing model setting")
    check(isinstance(expected_effort, str) and bool(expected_effort.strip()), "missing effort setting")
    check(sorted(cfg["tasks"]) == expected and cfg["seed"] == 0 and cfg["num_runs"] == 1
          and cfg["model"] == expected_model and cfg["effort"] == expected_effort
          and cfg["instruction_type"] == "default"
          and cfg["video_mode"] == "all" and cfg["max_calls"] == cfg["max_wall"] == 0, "launch settings/cohort")
    rows = lines(root / "merged/episode_results.jsonl")
    check(sorted((r["env_name"],r["episode"]) for r in rows) == [(t,0) for t in expected], "merged identity set")
    req_errors, ep_errors, by_task, partial = [], [], {}, {}
    by_name = {r["env_name"]: r for r in rows}
    for t in expected:
        paths = sorted((_ep_dir(root / "slots" / t / t, 0) / "model").glob("*.request.json"),
                       key=lambda p: int(p.name.split("_")[0]))
        by_task[t] = []
        for path in paths:
            try:
                by_task[t].append(audit_request(root, path, horizons[t], expected_model, expected_effort))
            except Exception as exc:
                req_errors.append(f"{t}/{path.name}: {exc}")
        if [r["call"] for r in by_task[t]] != list(range(1, by_name[t]["astra"]["calls"] + 1)) or not paths:
            req_errors.append(f"{t}: incomplete logical call receipts")
    for path in sorted((root / "partial").glob("**/*.request.json")):
        try:
            t = path.relative_to(root / "partial").parts[0]
            partial.setdefault(t, []).append(audit_request(root, path, horizons[t], expected_model, expected_effort))
        except Exception as exc:
            req_errors.append(f"{path.relative_to(root)}: {exc}")
    total_calls = sum(map(len, by_task.values()))
    all_receipts = [r for cohort in (by_task, partial) for calls in cohort.values() for r in calls]
    hits = sum(r["private_key_matches"] for r in all_receipts)
    if hits:
        req_errors.append(f"{hits} private key matches")
    stamp = datetime.now(timezone.utc).isoformat()
    request_audit = dict(passed=not req_errors, verified_utc=stamp, requests=total_calls, partial_requests=partial,
                         private_key_matches=hits, errors=req_errors, tasks=by_task)
    def save(name, result):
        tmp = dest / f".{name}.tmp"
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(dest / name)
    save("request_audit.json", request_audit)

    def audit(t):
        try:
            return audit_episode(root, by_name[t], by_task[t], horizons[t], t in args.check_drift,
                                 expected_model, expected_effort)
        except Exception as exc:
            return {"task": t, "errors": [f"{type(exc).__name__}: {exc}"]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        episodes = list(pool.map(audit, expected))
    ep_errors.extend(f"{e['task']}: {error}" for e in episodes for error in e["errors"])
    complete = [e for e in episodes if "success" in e]
    report = dict(passed=not ep_errors and not req_errors, verified_utc=stamp, expected=len(expected),
                  audited=len(complete), successes=sum(e["success"] for e in complete),
                  mean_final_score=sum(e["score"] for e in complete)/len(complete) if complete else None,
                  score_total=sum(e["official_score"] for e in complete)/len(complete) if complete else None,
                  actions=sum(e["steps"] for e in complete), calls=total_calls,
                  decoded_videos=sum(len(e["videos"]) for e in complete),
                  decoded_frames=sum(sum(e["videos"].values()) for e in complete), episodes=episodes, errors=ep_errors)
    save("episode_audit.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "episodes"}, indent=2))
    for error in req_errors:
        print(error, file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
