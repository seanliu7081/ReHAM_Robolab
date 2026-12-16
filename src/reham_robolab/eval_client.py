"""In-process, lockstep ReHAM policy for the official single-environment RoboLab episode loop."""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path

import numpy as np
import torch
try:
    from robolab.core.task.instruction import primary_instruction
    from robolab.eval.base_client import InferenceClient
except ModuleNotFoundError:  # Offline CPU-only environment without third_party/RoboLab
    def primary_instruction(instruction):
        if isinstance(instruction, str):
            return ("default", instruction)
        key = next(iter(instruction))
        return (key, instruction[key])

    class InferenceClient:  # pragma: no cover - minimal stub when RoboLab is absent
        def __init__(self):
            self._chunks = {}
            self._counters = {}
            self._eval_episode_idx = 0
            self._prepared_episode_idx = None

        def begin_episode(self, episode_idx):
            self._eval_episode_idx = episode_idx

        def end_episode(self):
            pass

from .exceptions import EpisodeStopped  # noqa: F401 -- defined with the harness exceptions (v3_trace catches it)


class PolicyEnvironment:
    """Robot/sensor handles and the action handoff. Scoring and stepping belong to RoboLab."""

    def __init__(self, env, publish):
        self.scene = env.scene
        self.device = env.device
        self.step = publish
        raw_max = getattr(env, "max_episode_length", None)
        self._max_episode_length = int(raw_max) if raw_max is not None else None

    @property
    def max_episode_length(self):
        return self._max_episode_length


def _synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _env_steps(env):
    return int(env.episode_length_buf[0].item())


class ReHAMInferenceClient(InferenceClient):
    open_loop_horizon = 1

    def __init__(self, args):
        super().__init__()
        self.args = args
        self._cv = threading.Condition()
        self._thread = None
        self._env = self._cfg = None
        self.rb = self.harness = None

    def bind_environment(self, env, env_cfg, scene_dir):
        if env.num_envs != 1:
            raise ValueError("ReHAM requires --num-envs 1 per simulator process")
        self._env, self._cfg = env, env_cfg
        self.scene_dir = Path(scene_dir)

    def begin_episode(self, episode_idx):
        super().begin_episode(episode_idx)
        self.run_dir = self.scene_dir / f"reham_ep{episode_idx}"
        self.start_time = time.monotonic()
        self._release_policy()
        self._issued = self._policy_actions = 0
        self._policy_turn = self._stopped = self._done = False
        self._action = self._error = self.exit_reason = None
        self.calibration = self._audit_calibration()
        self._thread = threading.Thread(target=self._worker, name=f"reham-{episode_idx}")
        self._thread.start()

    def _audit_calibration(self):
        return {"live_residual_audit": "skipped", "external_cameras": "authored_static_mounts",
                "wrist_camera": "encoder_fk_and_hand_eye", "robot_base": "configured_fixed_mount"}

    def requested_context_fields(self, available_fields, *, episode_idx):
        return "default" if "default" in available_fields else available_fields[0]

    def add_context(self, context, *, episode_idx):
        self.field, self.instruction = primary_instruction(context)

    def _run_policy(self):
        from .droid_sim import DroidSimRobot
        from .llm import AstraClient
        from .segment import Sam3Segmenter
        from .reham import ReHAMHarness, run_reham

        device = str(self._env.device)
        if device.startswith("cuda"):
            # CUDA's current device is thread-local, including bare "cuda" allocations in SAM.
            torch.cuda.set_device(device)
        policy_env = PolicyEnvironment(self._env, self._publish)
        self.rb = DroidSimRobot(policy_env, downsample_2x=True, fixed_base_from_config=True)
        astra = AstraClient(self.run_dir / "model", effort=self.args.effort,
                            max_calls=self.args.max_calls, model=self.args.model)
        seg = Sam3Segmenter(device=device)
        self.harness = ReHAMHarness(self.rb, self.instruction, self.run_dir, astra, seg,
                                    max_wall_s=self.args.max_wall, trace_device=device)
        self.harness.log("external_calibration_audit", calibration=self.calibration)
        from . import config
        if config.version() != "v8":
            self.harness.log("harness_version", **config.describe())
        # T1 infra: GPU warmup of TRACE once per process before the first real request (simulation paused, no steps)
        from .tracemotion import maybe_warm_trace
        maybe_warm_trace(device, log=self.harness.log)
        return run_reham(self.harness)

    def _worker(self):
        try:
            with self._cv:
                self._wait_for_turn()
            self.exit_reason = self._run_policy()
            if self.exit_reason == "model_error" and self.rb.steps == 0:
                error = getattr(self.harness, "model_error", None)
                if error is not None and error.infrastructure:
                    raise error
        except EpisodeStopped:
            self.exit_reason = "environment_terminated"
        except (MemoryError, OSError, torch.OutOfMemoryError) as exc:
            if self.rb is not None and self.rb.steps > 0 and self.harness is not None:
                self.exit_reason = "infrastructure_error"
                try:
                    self.harness.log("v3_infrastructure_error", error_type=type(exc).__name__, reason=str(exc))
                except Exception as log_error:
                    self._error = log_error
            else:
                self._error = exc
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                if self.harness is not None:
                    self.harness.close()
                if self.rb is not None:
                    _synchronize(self.rb.device)
            except BaseException as exc:
                if self._error is None:
                    self._error = exc
            finally:
                with self._cv:
                    self._done = True
                    self._cv.notify_all()

    def _wait_for_turn(self):
        self._cv.wait_for(lambda: self._policy_turn or self._stopped)
        if self._stopped:
            raise EpisodeStopped()

    def _publish(self, action):
        # Exactly one outstanding action. The official main loop alone calls env.step().
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        action = np.asarray(action, dtype=np.float32).reshape(8).copy()
        if not np.isfinite(action).all():
            raise ValueError("policy produced a non-finite joint action")
        _synchronize(self._env.device)
        with self._cv:
            self._action = action
            self._policy_turn = False
            self._cv.notify_all()
            self._wait_for_turn()
        # DroidSimRobot obtains fresh proprioception directly after this acknowledgement.
        return None, None, None, None, None

    def infer(self, obs, instruction, *, env_id=0):
        if env_id != 0:
            raise ValueError("unexpected env_id for single-environment ReHAM policy")
        steps = _env_steps(self._env)
        if steps != self._issued:
            raise RuntimeError(f"RoboLab step counter mismatch: simulator={steps}, published={self._issued}")
        with self._cv:
            if not self._done:
                _synchronize(self._env.device)
                self._policy_turn = True
                self._cv.notify_all()
                self._cv.wait_for(lambda: self._done or self._action is not None)
            if self._error is not None:
                raise self._error
            if self._done:
                self.rb.steps = steps
                action = self.rb.hold_action()
            else:
                action, self._action = self._action, None
                self._policy_actions += 1
            self._issued += 1
        return {"action": action, "viz": None}

    def reset(self, *, env_id=None):
        # Official run_episode calls reset in its finally, after stepping/recording.
        if self._thread is not None:
            with self._cv:
                self._stopped = True
                self._cv.notify_all()
            self._thread.join()
            self._thread = None
            if self.rb is not None:
                self.rb.steps = _env_steps(self._env)
        super().reset(env_id=env_id)

    def _release_policy(self):
        if self.harness is not None or self.rb is not None:
            # Harness, executor and TRACE hold references to one another. Collect
            # their model and sensor tensors before allocating another episode.
            self.harness = self.rb = None
            gc.collect()
            if str(self._env.device).startswith("cuda"):
                torch.cuda.empty_cache()

    def close(self):
        self.reset()
        self._release_policy()
        self._env = self._cfg = None

    def episode_metadata(self):
        if self._error is not None:
            raise self._error
        steps = _env_steps(self._env)
        if self._issued != steps or self.rb.steps != steps:
            raise RuntimeError(f"Unaligned final steps: published={self._issued}, robot={self.rb.steps}, env={steps}")
        if not self._env.all_terminated:
            raise RuntimeError("RoboLab exhausted the episode loop without freezing the environment")
        h = self.harness
        return {
            "reham_exit_reason": self.exit_reason,
            "policy_active_steps": self._policy_actions,
            "reham_steps": steps,
            "reham_model": self.args.model,
            "reham_effort": self.args.effort,
            "reham_instruction_type_requested": self.args.instruction_type[0],
            "reham_calibration": self.calibration,
            "astra": h.astra.stats(),
            "sam3": {"calls": h.seg.calls, "seconds": round(h.seg.seconds, 3)},
            "trace": h.tm.summary(),
            "wall_s": round(time.monotonic() - self.start_time, 3),
        }

    # The official ABC also supports remote chunk-based inference. This client
    # implements infer() directly using a local, single-action handoff.
    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("ReHAM uses in-process infer()")

    _extract_observation = _pack_request = _query_server = _unpack_response = _unsupported


def run_reham_episode(env, env_cfg, episode, client, **options):
    from robolab.constants import get_output_dir
    from robolab.eval.episode import run_episode

    if options.get("enable_gt_state"):
        raise ValueError("simulator ground-truth observations are disabled for ReHAM")
    from .eval_output import archive_unfinished_episode
    archive_unfinished_episode(get_output_dir(), episode, primary_instruction(env_cfg.instruction)[1])
    client.bind_environment(env, env_cfg, get_output_dir())
    try:
        results, messages, timing = run_episode(env, env_cfg, episode, client, **options)
    finally:
        # Also covers errors between prepare_episode and the official try/finally.
        if client._thread is not None:
            client.reset()
    metadata = client.episode_metadata()
    results[0].setdefault("episode_metadata", {}).update(metadata)
    return results, messages, timing
