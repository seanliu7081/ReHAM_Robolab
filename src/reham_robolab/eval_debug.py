"""Extra single-episode diagnostics. These run after official policy inference."""
import json
from pathlib import Path


class EpisodeEvaluator:
    @staticmethod
    def _extract_score(subtask_info):
        return float((subtask_info or {}).get("score") or 0.0)

    @staticmethod
    def result_step(result, physical_steps):
        value = result.get("step")
        return physical_steps if value is None else int(value)

    def write(self, folder, result, messages, client):
        history = []
        for step, per_env in enumerate(messages, start=1):
            if per_env and per_env[0]:
                entry = per_env[0]
                history.append({"step": step, "subtasks": entry, "score": self._extract_score(entry),
                                "status": entry.get("status"), "completed": entry.get("completed"),
                                "total": entry.get("total")})
        meta = result["episode_metadata"]
        args = client.args
        summary = {
            "task": args.task[0], "seed": args.seed, "instruction": client.instruction,
            "instruction_type": client.field, "model": args.model, "effort": args.effort,
            "policy": "reham", "robolab_success": result["success"],
            "robolab_env_results": [result], "robolab_step": self.result_step(result, client.rb.steps),
            "max_episode_length": int(client._env.max_episode_length),
            "exit_reason": meta.get("reham_exit_reason", meta.get("v3_exit_reason")),
            "policy_steps": meta["policy_active_steps"], "max_subtask_score": max((s["score"] for s in history), default=0.0),
            "last_subtask": history[-1] if history else None, "timing_s": client.harness.timing, **meta,
        }
        for name, data in (("summary.json", summary), ("subtask_history.json", history)):
            (folder / name).write_text(json.dumps(data, indent=2, default=str) + "\n")


def run_debug_episode(env, env_cfg, episode, client, **options):
    from .eval_client import run_reham_episode
    from robolab.constants import get_output_dir
    from robolab.core.task.instruction import primary_instruction

    if client.args.instruction is not None:
        field, _ = primary_instruction(env_cfg.instruction)
        env_cfg.instruction = {field: client.args.instruction}
    results, messages, timing = run_reham_episode(env, env_cfg, episode, client, **options)
    EpisodeEvaluator().write(Path(get_output_dir()).parent, results[0], messages, client)
    return results, messages, timing
