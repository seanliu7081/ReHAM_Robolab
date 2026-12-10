"""Offline regressions for the saved Astra request and local tabletop geometry."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from reham_robolab.eval_client import ReHAMInferenceClient
from reham_robolab.llm import AstraClient
from reham_robolab.perception import FREE, OCC, UNKNOWN, SceneMap
from reham_robolab.protocol import FORMAT_NAME, INSTRUCTIONS, ReHAMProtocol
from reham_robolab.reham import run_reham
from traceplan.support import support_distance


@pytest.mark.parametrize("horizon", [900, None], ids=["public_horizon", "legacy_robot"])
def test_execution_budget_and_effort_reach_http_and_log(tmp_path, horizon):
    q = np.zeros(9)
    rb = SimpleNamespace(q=lambda: q, joint_vel=lambda: q, model=Mock(), finger_opening=lambda: .04,
                         finger_joint_rad=lambda: .1, steps=802, grip_cmd=-1)
    if horizon is not None:
        rb.max_steps = horizon
    client = AstraClient(tmp_path, effort="low")
    h = SimpleNamespace(astra=client, instruction="move the item", rb=rb, log=Mock(), scene=object(),
                        log_images=False, max_wall_s=3000, elapsed=lambda: 2000.1234,
                        timing={"model": 1000.5678, "measure": 10.0123})
    proto = ReHAMProtocol(h)
    frame = SimpleNamespace(step=802, q=q, rgb=np.zeros((4, 4, 3), dtype=np.uint8))
    answer = {"status": "finish", "why": "finished", "obstacle_map": None, "segments": [], "measurements": []}
    completed = {"type": "response.completed", "response": {"output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps(answer)}]}]}}
    stream = io.BytesIO(("data: " + json.dumps(completed) + "\n\n").encode())
    with (patch("reham_robolab.reham.ReHAMMotion") as motion,
          patch("reham_robolab.reham.ReHAMProtocol", return_value=proto),
          patch.object(proto, "_calibration", return_value={"cameras": {"wrist": {"pose_source": "fk"}}}),
          patch.object(proto, "measured_pose", return_value=[]), patch.object(client.creds, "access_token", return_value="test"),
          patch("reham_robolab.llm.build_opener") as opener):
        opener.return_value.open.return_value = stream
        motion.return_value.gripper_command = "open"
        assert run_reham(h, frame, frame, frame) == "finished"
    req = opener.return_value.open.call_args.args[0]
    http, saved = json.loads(req.data), json.loads((tmp_path / f"01_{FORMAT_NAME}.request.json").read_text())
    remaining = 98 if horizon is not None else None
    for payload in http, saved:
        assert payload["instructions"] == INSTRUCTIONS
        assert "simulation clock is paused" in INSTRUCTIONS and "steps_remaining" in INSTRUCTIONS
        assert payload["reasoning"] == {"effort": "low"}
        fields = json.loads(payload["input"][-1]["content"][0]["text"])
        context = fields["context"]
        for block in fields, context:
            assert block["step"] == 802
            assert block["max_steps"] == horizon
            assert block["steps_remaining"] == remaining
        assert context["timing"] == {
            "control_hz": 15, "executed_steps": 802, "max_steps": horizon, "steps_remaining": remaining,
            "executed_s": 53.467, "execution_budget_s": 60.0 if horizon is not None else None,
            "execution_remaining_s": 6.533 if horizon is not None else None,
            "wall_s": 2000.123, "model_s": 1000.568, "tool_s": 10.012,
        }
        assert "steps_remaining" in context["capabilities"]["execution_clock"]
    assert json.loads(proto.history[-1]["content"])["steps_remaining"] == remaining
    assert client.calls[0]["effort"] == "low"


def test_official_policy_receives_readonly_horizon_and_static_mount(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOLAB_STATIC_CALIBRATION_ONLY", raising=False)
    args = SimpleNamespace(model="test", effort="low", max_calls=0, max_wall=0.0)
    client = ReHAMInferenceClient(args)
    env = SimpleNamespace(num_envs=1, scene={}, device="cpu", max_episode_length=np.int64(900))
    client.bind_environment(env, object(), tmp_path)
    client.run_dir, client.instruction = tmp_path, "move the item"
    client.calibration = client._audit_calibration()
    assert client.calibration["live_residual_audit"] == "skipped"
    with (patch("reham_robolab.droid_sim.DroidSimRobot") as robot,
          patch("reham_robolab.reham.ReHAMHarness"), patch("reham_robolab.reham.run_reham")):
        client._run_policy()
    (public_env,), options = robot.call_args
    assert options["fixed_base_from_config"] is True
    assert type(public_env.max_episode_length) is int
    assert public_env.max_episode_length == env.max_episode_length == 900
    with pytest.raises(AttributeError):
        public_env.max_episode_length = 800


def test_local_support_and_unseen_shelves():
    scene = SceneMap([0., 0., -.15], [.6, .4, .8], res=.01, table_z=0., table_xy=(.1, .3, .1, .3))
    # Isolate fusion of measured points. The mock projects grid samples out of view,
    # which also exercises the handling of occluded tall workspace regions in finalize.
    pts = np.array([[.205, .205, .007], [.205, .205, .012], [.45, .2, .002],
                    [.45, .2, -.08], [.45, .2, .48]])
    frame = SimpleNamespace(depth=np.ones((2, 5)), robot_mask=np.zeros((2, 5), bool),
                            project=lambda p: (np.full((len(p), 2), -1.), np.ones(len(p))),
                            backproject=lambda mask: (pts, np.c_[np.zeros(len(pts), int), np.arange(len(pts))]))
    scene.integrate(frame)
    scene.finalize()
    states = scene.state[tuple(scene.index(pts).T)]
    assert list(states) == [FREE, OCC, OCC, OCC, OCC]
    assert len(scene.cloud) == 4
    assert scene.state[tuple(scene.index([.45, .2, .46]))] == UNKNOWN
    assert scene.state[tuple(scene.index([.35, .3, .7]))] == UNKNOWN
    query = np.array([[.2, .2, .004], [.2, .2, -.008], [.33, .2, -.08], [.33, .2, .04]])
    np.testing.assert_allclose(scene.plane_distance(query), [.004, -.008, .03, .05])
    x = torch.tensor(query, requires_grad=True)
    distance = support_distance(x, scene.table_z, scene.table_xy)
    np.testing.assert_allclose(distance.detach().numpy(), scene.plane_distance(query))
    distance.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_robot_occlusion_does_not_carve_hidden_shelf():
    scene = SceneMap([0., 0., 0.], [.1, .1, .65], table_z=.04, table_xy=(0, .1, 0, .1))
    # Optical and world Z coincide. Every ray hits the robot at 30 cm, before the shelf.
    fr = SimpleNamespace(depth=np.full((3, 3), .30), robot_mask=np.ones((3, 3), bool),
                         project=lambda p: (np.ones((len(p), 2)), p[:, 2]),
                         backproject=lambda mask: (np.empty((0, 3)), np.empty((0, 2), int)))
    shelf = tuple(scene.index([.055, .055, .52]))
    scene.integrate(fr)
    scene.finalize()
    assert scene.state[tuple(scene.index([.055, .055, .2]))] == FREE
    assert scene.state[shelf] == UNKNOWN
    assert scene.obstacles(include_unknown=True)[shelf]
    assert not scene.obstacles(include_unknown=False)[shelf]
