"""Exercise evaluation budgets with an offline model and a stationary robot."""
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reham_robolab import llm, reham
from reham_robolab.droid_model import DroidRobotModel


@pytest.mark.parametrize("calls,wall,expected,requests", [
    ({}, {}, "finished", 14),
    ({"max_calls": None}, {"max_wall_s": None}, "finished", 14),
    ({"max_calls": 0}, {"max_wall_s": 0}, "finished", 14),
    ({"max_calls": 2}, {}, "call_budget", 2),
    ({}, {"max_wall_s": 0.01}, "timeout", 0),
])
def test_model_and_wall_limits(tmp_path, monkeypatch, calls, wall, expected, requests):
    client = llm.AstraClient(tmp_path / "model", **calls)
    model = DroidRobotModel()
    robot = SimpleNamespace(steps=0, model=model, q=lambda: np.r_[model.init_q7, .04, -.04])
    harness = reham.ReHAMHarness(robot, "test", tmp_path, client, None, log_images=False, **wall)
    harness.scene = object()
    frame = SimpleNamespace(step=0)
    monkeypatch.setattr(harness, "capture_triplet", lambda: (frame, frame, frame))
    # A long period of thinking passes while the robot stays at step zero.
    monkeypatch.setattr(harness, "elapsed", lambda: 7200.)
    monkeypatch.setattr(reham, "ReHAMMotion", Mock(return_value=Mock(gripper_command="open")))
    monkeypatch.setattr(reham, "measure", lambda *a, captured_at_s: {
        "captured_at_s": captured_at_s, "elapsed_s": 0., "status": "ok", "results": [],
    })
    monkeypatch.setattr(reham.ReHAMProtocol, "request", lambda *a: client.call("test", "", [], {})[0])
    monkeypatch.setattr(client.creds, "access_token", lambda: "offline")

    def reply(request, timeout):
        assert timeout == 300
        answer = {"status": "finish" if len(client.calls) == 14 else "measure", "measurements": []}
        part = {"type": "output_text", "text": json.dumps(answer)}
        event = {"type": "response.completed", "response": {"output": [{"type": "message", "content": [part]}]}}
        return io.BytesIO(("data: " + json.dumps(event) + "\n\n").encode())

    monkeypatch.setattr(llm, "build_opener", lambda *a: SimpleNamespace(open=reply))
    try:
        assert reham.run_reham(harness) == expected
        assert harness.max_wall_s == (wall.get("max_wall_s") or None)
        assert client.stats()["max_calls"] == (calls.get("max_calls") or None)
        assert client.stats()["calls"] == requests
        assert robot.steps == 0
    finally:
        harness.close()


@pytest.mark.parametrize("script", ["eval_robolab", "launch_robolab_eval"])
@pytest.mark.parametrize("opts,expected", [
    ([], (0, 0.0)),
    (["--max-calls", "0", "--max-wall", "0"], (0, 0.0)),
    (["--max-calls", "2", "--max-wall", "0.01"], (2, .01)),
    (["--max-calls", "-1"], None),
    (["--max-wall", "-0.01"], None),
])
def test_cli_episode_budgets(tmp_path, monkeypatch, script, opts, expected):
    path = Path(__file__).resolve().parents[1] / "scripts" / (script + ".py")
    main = runpy.run_path(str(path))["main"]
    argv = [str(path), "--output-folder-name", str(tmp_path), *opts]
    captured = []
    if script == "eval_robolab":
        AppLauncher = pytest.importorskip("isaaclab.app").AppLauncher

        class StopBeforeSimulation(Exception):
            pass

        def capture(launcher, args):
            captured.append((args.max_calls, args.max_wall))
            raise StopBeforeSimulation

        monkeypatch.setattr(AppLauncher, "__init__", capture)
    else:
        argv.extend(["--gpus", "4"])
        monkeypatch.setitem(main.__globals__, "select_tasks", lambda *a: ["offline"])
        monkeypatch.setitem(main.__globals__, "gpu_ids", lambda *a: {"4": "offline"})
        monkeypatch.setitem(main.__globals__, "task_run",
                            lambda args, *a: captured.append((args.max_calls, args.max_wall)))
        monkeypatch.setitem(main.__globals__, "merge_results", lambda *a: None)
    monkeypatch.setattr(sys, "argv", argv)
    if expected is None:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
    else:
        if script == "eval_robolab":
            with pytest.raises(StopBeforeSimulation):
                main()
        else:
            main()
        assert captured == [expected]
