from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from reham_robolab import reham
from reham_robolab.eval_client import EpisodeStopped
from reham_robolab.protocol import validate_contract


@pytest.fixture
def episode(monkeypatch):
    rb = SimpleNamespace(steps=0, max_steps=100, model=Mock(), finger_opening=lambda: .04)

    def hold(steps):
        rb.steps += steps
        return steps

    rb.step_hold = Mock(side_effect=hold)
    h = SimpleNamespace(
        rb=rb, astra=SimpleNamespace(calls=[]), log=Mock(), scene=object(),
        log_images=False, max_wall_s=None, elapsed=lambda: 0., timing={}, ledger=[], finished=False,
    )
    h.capture_triplet = lambda: tuple(
        SimpleNamespace(step=rb.steps, rgb=(view, rb.steps)) for view in ("left", "right", "wrist")
    )
    statuses = []

    def request(protocol, left, right, wrist, context):
        h.astra.calls.append(([fr.rgb for fr in (left, right, wrist)], context))
        status = statuses.pop(0)
        segments = []
        if status == "execute":
            segments = [{"object": None, "checkpoint": None, "candidates": [{"skill": "wait", "steps": 1}]}]
        return validate_contract(dict(status=status, why="review", obstacle_map=None,
                                      segments=segments, measurements=[]))

    def execute(segment):
        rb.steps += segment["candidates"][0]["max_steps"]
        return {"ok": True, "actions": 1, "reason": "wait_complete"}

    motion = Mock(gripper_command="open", execute=execute)
    monkeypatch.setattr(reham, "ReHAMMotion", lambda *args: motion)
    monkeypatch.setattr(reham.ReHAMProtocol, "request", request)
    monkeypatch.setattr(reham.ReHAMProtocol, "measured_pose", lambda self: [])
    return h, statuses


def test_finish_resamples_settled_views_and_execute_enables_another_review(episode):
    h, statuses = episode
    statuses.extend(["finish", "execute", "finish", "finish"])
    assert reham.run_reham(h) == "finished"
    assert h.finished
    assert h.rb.step_hold.call_args_list == [call(30), call(30)]
    reasons = ["initial_observation", "finish_settle_review", "batch_complete", "finish_settle_review"]
    assert len(h.astra.calls) == len(reasons)
    for (images, context), step, reason in zip(h.astra.calls, [0, 30, 31, 61], reasons):
        assert images == [(view, step) for view in ("left", "right", "wrist")]
        assert context["timing"]["steps_remaining"] == 100 - step
        feedback = context["feedback"]
        assert feedback["reason"] == reason
        if reason == "finish_settle_review":
            assert feedback["held_steps"] == 30
            assert feedback["held_s"] == 2.0
    assert sum(args[0] == "v3_finish_settle_review" for args, _ in h.log.call_args_list) == 2


@pytest.mark.parametrize("max_steps,expected_steps", [(None, 0), (0, 0), (7, 7), (30, 30)])
def test_finish_at_budget_boundary(episode, max_steps, expected_steps):
    h, statuses = episode
    h.rb.max_steps = max_steps
    statuses.append("finish")
    assert reham.run_reham(h) == "finished"
    assert h.finished
    assert h.rb.steps == expected_steps
    assert h.rb.step_hold.call_args_list == ([call(expected_steps)] if expected_steps else [])
    assert len(h.astra.calls) == 1


def test_environment_termination_during_settle_ends_without_review_request(episode):
    h, statuses = episode
    h.rb.step_hold.side_effect = EpisodeStopped
    statuses.append("finish")
    with pytest.raises(EpisodeStopped):
        reham.run_reham(h)
    assert len(h.astra.calls) == 1
    assert not h.finished


def test_blocked_ends_without_settling(episode):
    h, statuses = episode
    statuses.append("blocked")
    assert reham.run_reham(h) == "blocked"
    h.rb.step_hold.assert_not_called()
    assert not h.finished
