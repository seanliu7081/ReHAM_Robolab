#!/usr/bin/env python3
"""Evaluate P2.2 through RoboLab's official runner, recorder, and scorer."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOLAB = ROOT / "third_party" / "RoboLab"
sys.path[:0] = [str(ROOT / "src"), str(ROBOLAB)]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "4")


def main(*, debug=False):
    import cv2  # noqa: F401 -- must be loaded before Isaac Lab
    from isaaclab.app import AppLauncher
    from robolab.constants import DEFAULT_OUTPUT_DIR, get_timestamp
    from robolab.eval.runner import add_common_eval_args, run_evaluation
    from reham_robolab.eval_output import ensure_instruction_protocol

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_eval_args(parser)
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
    parser.set_defaults(num_runs=1 if debug else 10, instruction_type=["default"])
    if debug:
        parser.set_defaults(task=["JugsOnShelfTask"])
        parser.add_argument("--instruction", help="Override the instruction for a debug episode")
        parser.add_argument("--no-video", action="store_true")
        parser.add_argument("--out", type=Path, help="Debug output directory")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs != 1 or args.enable_gt_state:
        parser.error("V3 TRACE requires --num-envs 1 and policy-legal observations")
    if args.instruction_type not in (["default"], ["vague"], ["specific"]):
        parser.error("--instruction-type expects one of default, vague, specific")
    if args.max_calls < 0 or args.max_wall < 0:
        parser.error("--max-calls and --max-wall must be nonnegative")
    from reham_robolab import config

    try:
        version, flags = config.resolve_cli(args.mode, args.features, args.harness_version, args.v9_flags)
        config.configure(version, flags)
    except ValueError as exc:
        parser.error(str(exc))
    if debug:
        if len(args.task) != 1 or args.num_runs != 1 or args.num_episodes_adaptive:
            parser.error("the debug entry runs one task and one episode")
        if args.out and args.output_folder_name:
            parser.error("choose either --out or --output-folder-name")
        if args.no_video:
            args.video_mode = "none"
        if args.out is not None:
            args.output_folder_name = str(args.out.resolve())
        elif args.output_folder_name is None:
            args.output_folder_name = str(ROOT / "runs" / f"{get_timestamp()}_{args.task[0]}_seed{args.seed}")
    if args.output_folder_name is None:
        suffix = "" if args.instruction_type == ["default"] else "_" + args.instruction_type[0]
        args.output_folder_name = f"{get_timestamp()}_reham{suffix}"
    folder = Path(DEFAULT_OUTPUT_DIR) / args.output_folder_name
    ensure_instruction_protocol(folder, args.instruction_type[0], getattr(args, "instruction", None))
    args.enable_cameras = True
    args.multi_gpu = False
    app = AppLauncher(args).app
    try:
        import robolab.constants
        from reham_robolab.env_builder import register_robolab_droid_envs
        from reham_robolab.eval_client import ReHAMInferenceClient, run_reham_episode

        robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args.enable_subtask
        register_robolab_droid_envs(task_dirs=args.task_dirs, task=args.task)
        if debug:
            from reham_robolab.eval_debug import run_debug_episode
            episode_runner = run_debug_episode
        else:
            episode_runner = run_reham_episode
        run_evaluation(args, policy="reham", client_factory=ReHAMInferenceClient,
                       episode_runner=episode_runner)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


if __name__ == "__main__":
    main()
