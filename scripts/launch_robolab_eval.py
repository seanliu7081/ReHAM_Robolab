#!/usr/bin/env python3
"""Dispatch isolated RoboLab-120 task processes and verify the official merged results."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reham_robolab import config
from reham_robolab.eval_output import repair_results_tail

ROBOLAB = ROOT / "third_party" / "RoboLab"
METADATA = ROBOLAB / "robolab" / "tasks" / "_metadata"
RESULTS = "episode_results.jsonl"


def select_tasks(names, timing_file):
    records = json.loads((METADATA / "task_metadata.json").read_text())
    lengths = {r["task_name"]: float(r["episode_s"]) for r in records if r["filename"].startswith("benchmark/")}
    if names and (len(set(names)) != len(names) or set(names) - lengths.keys()):
        raise ValueError(f"Duplicate or unknown benchmark task in {names}")
    timing = {}
    if timing_file and timing_file.is_file():
        timing = {r["task_name"]: r["wall_total_s"] for r in json.loads(timing_file.read_text())}
    return sorted(names or lengths, key=lambda t: (-timing.get(t, lengths[t]), t))


def result_keys(folder, expected):
    path = folder / RESULTS
    keys = set()
    if path.exists():
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            row = json.loads(line)
            key = (row["env_name"], row["episode"])
            if (key in keys or key not in expected or type(row["episode"]) is not int
                    or type(row.get("success")) is not bool):
                raise ValueError(f"{path}:{line_no}: duplicate, unexpected, or unfinished episode {key}")
            keys.add(key)
    return keys


def artifact_episode(path):
    for pattern in (r"run_(\d+)\.hdf5", r"log_(\d+)_env0\.json", r"(?:reham|v3_trace)_ep(\d+)",
                    r".+_(\d+)(?:_viewport)?\.mp4"):
        match = re.fullmatch(pattern, path.name)
        if match:
            return int(match[1])
    return None


def recover_partial(slot, task, num_runs, recovery_dir):
    """Archive only uncommitted episodes. A killed append may leave a torn final JSON line."""
    repair_results_tail(slot / RESULTS, recovery_dir)
    expected = {(task, i) for i in range(num_runs)}
    completed = result_keys(slot, expected)
    scene = slot / task
    if scene.exists():
        for path in scene.iterdir():
            idx = artifact_episode(path)
            if idx is not None and (task, idx) not in completed:
                recovery_dir.mkdir(parents=True, exist_ok=True)
                path.rename(recovery_dir / path.name)
    return expected - completed


def gpu_ids(requested):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    mapping = dict(line.strip().split(", ") for line in output.splitlines())
    ids = [i for group in requested for i in group.split(",")]
    if len(set(ids)) != len(ids) or set(ids) - mapping.keys():
        raise ValueError(f"Invalid or duplicate physical GPU indices: {ids}")
    return {i: mapping[i] for i in ids}


def task_run(args, task, gpu, uuid):
    root = args.output_folder_name
    slot = root / "slots" / task
    slot.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid,
           "OMNI_KIT_ACCEPT_EULA": "YES", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}
    cmd = [sys.executable, str(ROOT / "scripts" / "eval_robolab.py"), "--task-dirs", "benchmark",
           "--task", task, "--num-runs", str(args.num_runs), "--num-envs", "1", "--seed", str(args.seed),
           "--instruction-type", args.instruction_type, "--output-folder-name", str(slot),
           "--model", args.model, "--effort", args.effort, "--max-calls", str(args.max_calls),
           "--max-wall", str(args.max_wall), "--device", "cuda:0", f"--kit_args=--/renderer/activeGpu={gpu}", "--video-mode", args.video_mode]
    version = getattr(args, "harness_version", "v8")
    if version != "v8":
        cmd += ["--harness-version", version, "--v9-flags", ",".join(sorted(config.validate(version, args.v9_flags)))]
    for attempt in range(args.restarts + 1):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        if not recover_partial(slot, task, args.num_runs, root / "partial" / task / stamp):
            return
        log_path = root / "logs" / f"{task}_{stamp}.log"
        print(f"GPU {gpu}  {task}  attempt {attempt + 1}  {log_path}", flush=True)
        with log_path.open("w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        # Check and isolate even the final failed attempt, so a later launch starts cleanly.
        missing = recover_partial(slot, task, args.num_runs, root / "partial" / task / (stamp + "_exit"))
        if not missing:
            return
        print(f"{task} exited {rc}; {len(missing)} episodes pending", flush=True)
    raise RuntimeError(f"{task} exhausted {args.restarts} restarts on GPU {gpu}; see {log_path}")


def merge_results(root, tasks, num_runs):
    expected = {(t, i) for t in tasks for i in range(num_runs)}
    merged = root / "merged"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROBOLAB), os.environ.get("PYTHONPATH", "")])}
    for task in tasks:
        wanted = {(task, i) for i in range(num_runs)}
        if result_keys(root / "slots" / task, wanted) != wanted:
            raise ValueError(f"Incomplete source rows for {task}")
    if not merged.exists():
        # Upstream --keep still moves every top-level task file. Hard links let it
        # do so without removing source artifacts or copying large HDF5s/videos.
        with tempfile.TemporaryDirectory(prefix=".merge-", dir=root) as temp:
            staging = Path(temp)
            slots = []
            for task in tasks:
                source = root / "slots" / task
                slot = staging / "inputs" / task
                scene = slot / task
                scene.mkdir(parents=True)
                os.link(source / RESULTS, slot / RESULTS)
                for path in (source / task).iterdir():
                    if path.is_file() and (path.name == "env_cfg.json" or artifact_episode(path) is not None):
                        os.link(path, scene / path.name)
                slots.append(str(slot))
            dest = staging / "merged"
            subprocess.run([sys.executable, str(ROBOLAB / "analysis/compile_results.py"), *slots,
                            "--merge", str(dest), "--keep", "-y"], env=env, check=True)
            if result_keys(dest, expected) != expected:
                raise ValueError("Official merge did not produce every requested episode")
            dest.rename(merged)
    if result_keys(merged, expected) != expected:
        raise ValueError(f"Incomplete merged result in {merged}")
    subprocess.run([sys.executable, str(ROBOLAB / "analysis/read_results.py"), str(merged)], env=env, check=True)
    print(f"Verified {len(expected)} unique task/episode pairs in {merged / RESULTS}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", required=True, help="Physical nvidia-smi indices, e.g. 6,7")
    parser.add_argument("--task", nargs="+", help="Restrict to named benchmark tasks (default: all 120)")
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instruction-type", choices=["default", "vague", "specific"], default="default")
    parser.add_argument("--output-folder-name", type=Path, required=True, help="Sharded run directory")
    parser.add_argument("--timing-file", type=Path, default=METADATA / "task_timing.json")
    parser.add_argument("--video-mode", choices=["all", "viewport", "sensor", "none"], default="all")
    parser.add_argument("--restarts", type=int, choices=range(4), default=3)
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-calls", type=int, default=0, help="Model calls per episode (0 for unlimited)")
    parser.add_argument("--max-wall", type=float, default=0.0, help="Wall-clock seconds per episode (0 for unlimited)")
    parser.add_argument("--mode", choices=["baseline", "execution", "full"], default=None,
                        help="Harness preset: baseline, execution (execution fixes only, identical prompt), or full (execution + structured feedback + trace_search)")
    parser.add_argument("--features", default="",
                        help="Comma-separated feature switches: close_gate,self_clearance,contact_leash,standoff_relay,thin_attach,limit_escape,protocol_feedback,trace_search; outside every preset until their live checks pass: finish_review,limit_escape_v2,trace_margins,self_collision_escape,zone_guard_align,limit_pin_escape,observe_wrist_load,persistent_wrist_load,adaptive_wrist_load")
    parser.add_argument("--harness-version", choices=["v8", "v9"], default=None,
                        help="Legacy alias for --mode (v8|v9)")
    parser.add_argument("--v9-flags", default="", help="Legacy alias for --features (F0..F5,P1,T1)")
    args = parser.parse_args()
    try:
        version, flags = config.resolve_cli(args.mode, args.features, args.harness_version, args.v9_flags)
    except ValueError as exc:
        parser.error(str(exc))
    args.harness_version = version
    args.v9_flags = ",".join(sorted(flags))
    if args.num_runs < 1 or args.seed < 0:
        parser.error("num-runs must be positive and seed must be nonnegative")
    if args.max_calls < 0 or args.max_wall < 0:
        parser.error("--max-calls and --max-wall must be nonnegative")
    root = args.output_folder_name = args.output_folder_name.resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks = select_tasks(args.task, args.timing_file)
    gpus = gpu_ids(args.gpus)
    with (root / ".launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = {k: getattr(args, k) for k in ("num_runs", "seed", "instruction_type", "model", "effort",
                                                   "max_calls", "max_wall", "video_mode")}
        settings["tasks"] = sorted(tasks)
        if args.harness_version != "v8":  # v8 manifests stay byte-identical, so v8 runs resume as before
            settings["harness_version"] = args.harness_version
            settings["v9_flags"] = sorted(flags)
        manifest = root / "launch.json"
        if manifest.exists() and json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Resume settings differ from {manifest}")
        if not manifest.exists():
            tmp = root / ".launch.json.tmp"
            tmp.write_text(json.dumps(settings, indent=2) + "\n")
            tmp.replace(manifest)
        queue = Queue()
        for task in tasks:
            queue.put(task)

        def worker(gpu, uuid):
            errors = []
            while True:
                try:
                    task = queue.get_nowait()
                except Empty:
                    return errors
                try:
                    task_run(args, task, gpu, uuid)
                except Exception as exc:
                    errors.append(f"{task}: {exc}")
                    print(errors[-1], file=sys.stderr, flush=True)

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [pool.submit(worker, gpu, uuid) for gpu, uuid in gpus.items()]
            errors = [msg for future in futures for msg in future.result()]
        if errors:
            raise RuntimeError("\n".join(errors))
        merge_results(root, tasks, args.num_runs)


if __name__ == "__main__":
    main()
