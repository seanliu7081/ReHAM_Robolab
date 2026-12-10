"""Validate the instruction protocol before RoboLab applies its episode-ID resume rule."""
from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from pathlib import Path
from time import time_ns


def repair_results_tail(table, archive_dir):
    """Keep committed rows if a process died during the last append."""
    if table.exists():
        raw = table.read_bytes()
        if raw and not raw.endswith(b"\n"):
            body, sep, tail = raw.rpartition(b"\n")
            try:
                json.loads(tail)
            except (ValueError, UnicodeDecodeError):
                archive_dir.mkdir(parents=True, exist_ok=True)
                (archive_dir / table.name).write_bytes(raw)
                repaired = body + sep
            else:
                repaired = raw + b"\n"
            with tempfile.NamedTemporaryFile(dir=table.parent, delete=False) as f:
                f.write(repaired)
            os.replace(f.name, table)


def ensure_instruction_protocol(folder, instruction_type, override=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    expected = {"instruction_type": instruction_type, "instruction_override": override}
    marker = folder / ".reham_protocol.json"
    legacy_marker = folder / ".v3_trace_protocol.json"
    # Lock the directory itself so simultaneous initializations see one complete marker.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        active_marker = marker if marker.exists() else (legacy_marker if legacy_marker.exists() else None)
        if active_marker is not None and json.loads(active_marker.read_text()) != expected:
            raise ValueError(f"Different instruction protocol already present in {folder}")
        jsonl = folder / "episode_results.jsonl"
        repair_results_tail(jsonl, folder / ".incomplete" / f"result_tail_{time_ns()}")
        if active_marker is None:
            legacy = folder / "episode_results.json"
            rows = json.loads(legacy.read_text()) if legacy.exists() else []
            if jsonl.exists():
                rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
            for row in rows:
                recorded = row.get("reham_instruction_type_requested",
                                   row.get("v3_instruction_type_requested", row.get("instruction_type")))
                if recorded != instruction_type or override is not None:
                    raise ValueError(f"Cannot resume {folder}: existing instruction type {recorded!r}")
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(expected) + "\n")
            tmp.replace(marker)
    finally:
        os.close(fd)


def archive_unfinished_episode(scene_dir, run_index, instruction):
    """Called only for missing official result rows, before any run files are opened."""
    scene_dir = Path(scene_dir)
    stem = re.sub(r"[^\w\s]", "", instruction).replace(" ", "_")
    candidates = [
        scene_dir / f"run_{run_index}.hdf5", scene_dir / f"log_{run_index}_env0.json",
        scene_dir / f"{stem}_{run_index}.mp4", scene_dir / f"{stem}_{run_index}_viewport.mp4",
        scene_dir / f"reham_ep{run_index}",
        scene_dir / f"v3_trace_ep{run_index}",
    ]
    leftovers = [path for path in candidates if path.exists()]
    if leftovers:
        dest = scene_dir.parent / ".incomplete" / scene_dir.name / f"run_{run_index}_{time_ns()}"
        dest.mkdir(parents=True)
        for path in leftovers:
            path.rename(dest / path.name)
