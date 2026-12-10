#!/usr/bin/env python3
"""Preflight environment checker for ReHAM_Robolab.

Verifies Python dependencies, DROID robot geometry asset, RoboLab checkout and
Git LFS assets, Isaac Sim / Isaac Lab packages, CUDA GPU, SAM 3.1 import and
checkpoint, and OpenAI Responses API authentication.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ROBOLAB_DIR = ROOT / "third_party" / "RoboLab"
EXPECTED_ROBOLAB_COMMIT = "dc3383888b7279b4256312268a35a5f9046c44d3"

for p in (str(ROOT / "src"), str(ROBOLAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


class Reporter:
    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def ok(self, label: str, detail: str = "") -> None:
        suffix = f" — {detail}" if detail else ""
        print(f"[OK]   {label}{suffix}")

    def warn(self, label: str, detail: str = "") -> None:
        self.warnings += 1
        suffix = f" — {detail}" if detail else ""
        print(f"[WARN] {label}{suffix}")

    def fail(self, label: str, detail: str = "") -> None:
        self.failures += 1
        suffix = f" — {detail}" if detail else ""
        print(f"[FAIL] {label}{suffix}")


def check_python_and_core(rep: Reporter) -> None:
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 10):
        rep.ok("Python version", f"{ver} ({sys.executable})")
    else:
        rep.fail("Python version", f"{ver} (requires >= 3.10)")

    required = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("h5py", "h5py"),
        ("cv2", "opencv-python"),
        ("PIL", "Pillow"),
        ("trimesh", "trimesh"),
        ("rtree", "rtree"),
        ("gymnasium", "gymnasium"),
        ("jwt", "PyJWT[crypto]"),
        ("cryptography", "PyJWT[crypto]"),
        ("torch", "torch"),
        ("reham_robolab", "reham-robolab (pip install -e .)"),
        ("traceplan", "reham-robolab (pip install -e .)"),
    ]
    missing = []
    for mod, pkg in required:
        if importlib.util.find_spec(mod) is None:
            missing.append(f"{mod} ({pkg})")
    if missing:
        rep.fail("Core Python packages", "missing: " + ", ".join(missing))
    else:
        import numpy, torch
        rep.ok("Core Python packages", f"numpy {numpy.__version__}, torch {torch.__version__}")

    try:
        from reham_robolab.droid_model import DEFAULT_ASSET, DroidRobotModel
        if not DEFAULT_ASSET.is_file():
            rep.fail("DROID geometry asset", f"missing {DEFAULT_ASSET} (run scripts/build_droid_geometry.py)")
        else:
            rm = DroidRobotModel()
            rep.ok("DROID geometry asset", f"{DEFAULT_ASSET.name} ({len(rm.body_names)} bodies)")
    except Exception as exc:
        rep.fail("DROID geometry asset", str(exc))


def check_robolab_and_sim(rep: Reporter) -> None:
    if not ROBOLAB_DIR.exists():
        rep.fail("RoboLab checkout", f"missing {ROBOLAB_DIR}; run ./scripts/setup_env.sh")
    else:
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(ROBOLAB_DIR), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
            if commit == EXPECTED_ROBOLAB_COMMIT:
                rep.ok("RoboLab checkout", f"pinned commit {commit[:12]}")
            else:
                rep.warn("RoboLab checkout", f"at {commit[:12]} (tested with {EXPECTED_ROBOLAB_COMMIT[:12]})")
        except Exception:
            rep.warn("RoboLab checkout", f"present at {ROBOLAB_DIR} (not a git checkout)")

        usd = ROBOLAB_DIR / "assets" / "robots" / "franka_robotiq_2f_85_flattened.usd"
        if usd.is_file() and usd.stat().st_size > 1_000_000:
            rep.ok("RoboLab Git LFS assets", f"{usd.name} ({usd.stat().st_size / 1e6:.1f} MB)")
        else:
            rep.fail("RoboLab Git LFS assets",
                     f"{usd} missing or still a Git LFS pointer; install git-lfs and run `git -C third_party/RoboLab lfs pull`")

    sim_missing = [m for m in ("robolab", "isaacsim", "isaaclab") if importlib.util.find_spec(m) is None]
    if sim_missing:
        rep.fail("Simulator packages", "missing: " + ", ".join(sim_missing) + " (run ./scripts/setup_env.sh)")
    else:
        rep.ok("Simulator packages", "robolab, isaacsim, isaaclab importable")

    if shutil.which("ffmpeg"):
        rep.ok("ffmpeg", shutil.which("ffmpeg") or "found")
    else:
        rep.warn("ffmpeg", "not on PATH (required by RoboLab for episode video recording)")

    try:
        import torch
        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            rep.ok("CUDA GPU", f"{len(names)} device(s): {', '.join(names)}")
        elif os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            rep.warn("CUDA GPU", "hidden by CUDA_VISIBLE_DEVICES=''")
        else:
            rep.fail("CUDA GPU", "torch.cuda.is_available() is False")
    except Exception as exc:
        rep.fail("CUDA GPU", str(exc))


def check_sam3(rep: Reporter) -> None:
    try:
        importlib.import_module("sam3.model_builder")
        importlib.import_module("sam3.model.sam3_image_processor")
        importlib.import_module("sam3.model.sam3_multiplex_detector")
        rep.ok("SAM 3.1 package", "sam3 builder, multiplex detector & processor importable")
    except Exception as exc:
        rep.fail("SAM 3.1 package", f"failed to import sam3 ({exc}); run ./scripts/setup_env.sh")

    from reham_robolab.segment import DEFAULT_CKPT
    if DEFAULT_CKPT.is_file() and DEFAULT_CKPT.stat().st_size > 1_000_000_000:
        rep.ok("SAM 3.1 checkpoint", f"{DEFAULT_CKPT} ({DEFAULT_CKPT.stat().st_size / 1e9:.2f} GB)")
    elif DEFAULT_CKPT.is_file():
        rep.fail("SAM 3.1 checkpoint", f"{DEFAULT_CKPT} looks truncated ({DEFAULT_CKPT.stat().st_size} bytes)")
    else:
        rep.fail(
            "SAM 3.1 checkpoint",
            f"missing {DEFAULT_CKPT}; run `./scripts/setup_env.sh --weights-only` "
            "(requires Hugging Face access to https://huggingface.co/facebook/sam3.1) or set REHAM_SAM3_CHECKPOINT",
        )


def check_auth(rep: Reporter, *, strict: bool) -> None:
    if os.environ.get("OPENAI_API_KEY", "").strip():
        rep.ok("OpenAI authentication", "OPENAI_API_KEY is set")
        return
    try:
        from reham_robolab.chatgpt_auth import DEFAULT_STORE, TokenStore
        status = TokenStore(DEFAULT_STORE).status()
        if status.get("connected"):
            rep.ok("OpenAI authentication", f"ChatGPT OAuth connected ({DEFAULT_STORE})")
            return
    except Exception as exc:
        msg = f"OAuth store check failed: {exc}"
    else:
        msg = ("neither OPENAI_API_KEY nor a saved ChatGPT OAuth session is configured "
               "(export OPENAI_API_KEY='sk-...' or run `python scripts/chatgpt_login.py login`)")
    if strict:
        rep.fail("OpenAI authentication", msg)
    else:
        rep.warn("OpenAI authentication", msg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true",
                        help="Check only offline CPU unit-test prerequisites (skip RoboLab / Isaac Sim / GPU / SAM 3.1 / auth)")
    parser.add_argument("--skip-auth", action="store_true",
                        help="Warn instead of failing if OpenAI authentication is not configured yet")
    args = parser.parse_args(argv)

    rep = Reporter()
    check_python_and_core(rep)
    if not args.cpu_only:
        check_robolab_and_sim(rep)
        check_sam3(rep)
        check_auth(rep, strict=not args.skip_auth)

    print()
    if rep.failures == 0:
        print(f"Setup check PASSED ({rep.warnings} warning(s)).")
        return 0
    print(f"Setup check FAILED ({rep.failures} error(s), {rep.warnings} warning(s)).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
