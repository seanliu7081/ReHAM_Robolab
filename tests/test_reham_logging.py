"""v9 M0 round 3 logging (events.jsonl only; under config.configure("v8") the events are exactly v8's).

- exec_timed for a TRACE path that run_timed did not return from: a StageFailure out of the drop check (grip_lost,
  gap_rise) or the episode end (EpisodeStopped), so the step accounting sees those steps;
- the segment the episode end cut: v3_segment_end with reason episode_end (and F2's partial v9_f2_contact), written
  while EpisodeStopped unwinds the policy thread, which it never stops.
The environment executed the action in flight when it stopped (eval_client: RoboLab steps the published action, then
ends the episode and releases the policy), so these records count it: step = rb.steps + 1.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from contact_plant import P_A, WallPlant, make_motion, make_robot, start_pose
from reham_robolab import tracemotion, reham, config
from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel
from reham_robolab.eval_client import EpisodeStopped as ClientEpisodeStopped
from reham_robolab.exceptions import EpisodeStopped, StageFailure
from reham_robolab.motion import ExecResult
from reham_robolab.protocol import validate_contract


class Log(list):
    """h.log stand-in that keeps (event, fields)."""

    def __call__(self, event, **fields):
        self.append((event, fields))

    def of(self, event):
        return [fields for name, fields in self if name == event]


def use(*flags):
    config.configure("v9", flags) if flags else config.reset()


def test_episode_stopped_is_one_class():
    assert ClientEpisodeStopped is EpisodeStopped and not issubclass(EpisodeStopped, Exception)


# ============================================================================== exec_timed of an unreturned path
def _trace_rig(monkeypatch, run):
    """TraceMotion.execute around a fake executor: run(rb) advances the robot's step count and returns or raises."""
    monkeypatch.setattr(tracemotion, "StepGuard", lambda *args, **kwargs: None)
    rb = SimpleNamespace(steps=40)
    h = SimpleNamespace(rb=rb, ex=SimpleNamespace(robot=rb, run_timed=lambda *args, **kwargs: run(rb)), cm=None,
                        held=None, _drop_check=None, detector=SimpleNamespace(guard=lambda kind: None, last={}),
                        log=Log(), _rec=lambda *args: None, _tick=lambda *args: None, carve_robot=lambda *args: None,
                        last_move=None)
    tm = tracemotion.TraceMotion.__new__(tracemotion.TraceMotion)
    tm.h, tm.counts, tm.defect = h, {"executions": 0}, (lambda *args: None)
    req = SimpleNamespace(request_id="0003_v3_transit", meta={"tag": "v3_transit"})
    resp = SimpleNamespace(timed=SimpleNamespace(q=np.zeros((3, 7))), stats={"stage": "fast_path"})
    return tm, req, resp, h


def _steps_then(n, exc):
    def run(rb):
        rb.steps += n
        raise exc
    return run


@pytest.mark.parametrize("flags", [(), ("F1",)])
def test_exec_timed_of_a_path_lost_to_grip_lost(monkeypatch, flags):
    use(*flags)
    failure = StageFailure("grip_lost", measured_gap_mm=1.6)
    tm, req, resp, h = _trace_rig(monkeypatch, _steps_then(7, failure))
    with pytest.raises(StageFailure) as caught:
        tm.execute(req, resp, None, 1.0, 0.0)
    assert caught.value is failure and tm.counts["executions"] == 0
    if not flags:
        assert not h.log                                       # v8: nothing
        return
    ((event, fields),) = h.log
    assert event == "exec_timed" and "step" not in fields       # the record's own step = rb.steps = last_step
    assert (fields["status"], fields["steps"], fields["first_step"], fields["last_step"]) == ("grip_lost", 7, 41, 47)
    assert fields["info"] == {"first_step": 41, "last_step": 47, "measured_gap_mm": 1.6}
    assert fields["returned"] is False and fields["request_id"] == "0003_v3_transit"


@pytest.mark.parametrize("flags", [(), ("F2",)])
def test_exec_timed_of_a_path_cut_by_the_episode_end(monkeypatch, flags):
    use(*flags)
    stop = EpisodeStopped()
    tm, req, resp, h = _trace_rig(monkeypatch, _steps_then(7, stop))
    with pytest.raises(EpisodeStopped) as caught:
        tm.execute(req, resp, None, 1.0, 0.0)
    assert caught.value is stop
    if not flags:
        assert not h.log
        return
    ((event, fields),) = h.log
    assert (fields["status"], fields["steps"], fields["first_step"], fields["last_step"], fields["step"]) == (
        "episode_end", 8, 41, 48, 48)                          # the 8th action was executed by the environment


@pytest.mark.parametrize("flags", [(), ("F1",)])
def test_exec_timed_of_a_returned_path_is_v8s(monkeypatch, flags):
    use(*flags)

    def run(rb):
        rb.steps += 5
        return ExecResult("guard_stop", 5, {"first_step": 41, "last_step": 45, "group": "arm"})

    tm, req, resp, h = _trace_rig(monkeypatch, run)
    assert tm.execute(req, resp, None, 1.0, 0.0).status == "guard_stop"
    ((event, fields),) = h.log
    assert event == "exec_timed" and fields == {"request_id": "0003_v3_transit", "status": "guard_stop", "steps": 5,
                                                "first_step": 41, "last_step": 45,
                                                "info": {"first_step": 41, "last_step": 45, "group": "arm"}}


# ======================================================================== the segment cut by the episode end
@pytest.fixture
def episode(monkeypatch):
    """run_reham with one agent batch of two contact segments; the first one runs 5 steps and the environment ends
    the episode on its 6th action."""
    rb = SimpleNamespace(steps=0, max_steps=100, model=Mock(), finger_opening=lambda: 0.0412)
    h = SimpleNamespace(rb=rb, astra=SimpleNamespace(calls=[]), log=Log(), scene=object(), log_images=False,
                        max_wall_s=None, elapsed=lambda: 0.0, timing={}, ledger=[], finished=False)
    h.capture_triplet = lambda: tuple(SimpleNamespace(step=rb.steps, rgb=None) for _ in range(3))
    stop = EpisodeStopped()

    def request(protocol, left, right, wrist, context):
        h.astra.calls.append(context)
        move = {"skill": "move_relative", "xyz_m": [0.0, 0.0, 0.03], "quaternion_wxyz": None, "profile": "contact"}
        return validate_contract(dict(status="execute", why="lift", obstacle_map=None, measurements=[],
                                      segments=[{"object": "mug", "checkpoint": None, "candidates": [move]},
                                                {"object": "mug", "checkpoint": None, "candidates": [move]}]))

    def execute(segment):
        rb.steps += 5
        motion._cut_candidate = 0
        raise stop

    motion = Mock(gripper_command="close", execute=execute, _cut_candidate=None)
    monkeypatch.setattr(reham, "ReHAMMotion", lambda *args: motion)
    monkeypatch.setattr(reham.ReHAMProtocol, "request", request)
    monkeypatch.setattr(reham.ReHAMProtocol, "measured_pose", lambda self: [0.5, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 0.1])
    return h, stop


@pytest.mark.parametrize("flags", [(), ("F5",)])
def test_episode_end_closes_the_running_segment(episode, flags):
    use(*flags)
    h, stop = episode
    with pytest.raises(EpisodeStopped) as caught:
        reham.run_reham(h)
    assert caught.value is stop and len(h.astra.calls) == 1   # propagated, nothing else ran
    starts, ends = h.log.of("v3_segment_start"), h.log.of("v3_segment_end")
    assert len(starts) == 1 and starts[0]["index"] == 0
    if not flags:
        assert not ends and [e for e, _ in h.log][-2:] == ["v3_contract", "v3_segment_start"]
        return
    (end,) = ends
    assert end["step"] == 6 and end["result"] == {"ok": False, "reason": "episode_end", "actions": 6, "candidate": 0}
    assert (end["queue"], end["index"], end["segment"]) == (starts[0]["queue"], 0, starts[0]["segment"])
    assert end["gap_mm"] == 41.2 and end["gripper_command"] == "close" and len(end["robot_pose_wxyz"]) == 8


@pytest.mark.parametrize("flags", [(), ("F2",), ("F5",)])
def test_contact_move_cut_by_the_episode_end_logs_f2s_partial_summary(flags):
    """Real ReHAMMotion.execute/_contact on the F2 CPU plant; the environment ends the episode on the 9th action of a
    30 mm contact move. Under v9 the segment's candidate is kept for the closing v3_segment_end and, with F2, the
    partial v9_f2_contact is logged with reason episode_end; the episode end propagates unchanged."""
    rm = DroidRobotModel()
    cm = DroidControllerModel(rm)
    use(*flags)
    plant = WallPlant(rm, start_pose(rm, P_A))
    plant_step, calls = plant.step, []

    def step(action):
        calls.append(1)
        if len(calls) == 9:
            raise EpisodeStopped()
        return plant_step(action)

    plant.step = step
    rb = make_robot(rm, plant)
    log = Log()
    motion = make_motion(rm, cm, rb, log)
    move = {"skill": "move_relative", "xyz_m": [0.0, 0.0, -0.03], "quaternion_wxyz": None, "profile": "contact",
            "gripper": "keep"}
    with pytest.raises(EpisodeStopped):
        motion.execute({"object": "obj", "candidates": [move]})
    assert rb.steps == 8
    if not flags:
        assert not log and getattr(motion, "_cut_candidate", None) is None
        return
    assert motion._cut_candidate == 0
    f2 = log.of("v9_f2_contact")
    if "F2" not in flags:
        assert not f2
        return
    (event,) = f2
    assert (event["step"], event["ok"], event["reason"], event["candidate"], event["skill"]) == (
        9, False, "episode_end", 0, "move_relative")
    assert event == {"step": 9, "skill": "move_relative", "candidate": 0, "ok": False, "reason": "episode_end",
                     **motion._f2_segment.summary()}
