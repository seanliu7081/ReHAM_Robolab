from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reham_robolab.droid_sim import DroidSimRobot
from reham_robolab.eval_client import EpisodeStopped


@pytest.fixture
def rb():
    robot = DroidSimRobot.__new__(DroidSimRobot)
    robot.model = SimpleNamespace(limits=np.tile([-1.0, 1.0], (7, 1)))
    robot.device = "cpu"
    robot.steps = 0
    robot.max_steps = 20
    robot.grip_cmd = 1
    robot.q = Mock(return_value=np.zeros(9))
    robot.eef_pose = lambda: (np.eye(3), np.zeros(3))
    robot.joint_vel = Mock(return_value=np.arange(9, dtype=float))
    robot._update_torque_observers = Mock()
    robot.on_step = Mock()
    robot.env = SimpleNamespace(step=Mock(return_value=("obs", 0., False, False, {})))
    robot._init_controller()
    return robot


def test_hold_preserves_last_compensated_target_through_sag_and_relatches(rb):
    rb._tau_load_ema[:] = 2.
    rb._send_joint_action(np.full(7, .02))
    compensated = rb.last_q_applied.astype(np.float32)
    assert np.all(compensated > rb.last_q_cmd)
    rb.q.reset_mock()
    np.testing.assert_array_equal(rb.hold_action(), np.r_[compensated, np.float32(1)])
    for sag in (.005, .01, .02):
        rb.q.return_value[:7] -= sag
        np.testing.assert_array_equal(rb.hold_action()[:7], compensated)
    assert rb.q.call_count == 1

    rb.grip_cmd = -1
    assert rb.hold_action()[7] == 0
    rb._send_joint_action(np.full(7, -.05))
    np.testing.assert_array_equal(rb.hold_action()[:7], rb.last_q_applied.astype(np.float32))
    assert rb.q.call_count == 2


def test_first_hold_bounds_interrupted_motion_and_obeys_soft_limits(rb):
    rb.q.return_value[:4] = [0., 0., .99, -.99]
    rb.last_q_applied[:4] = [.50, -.50, 1.1, -1.1]
    np.testing.assert_array_equal(rb.hold_action()[:4], np.array([.035, -.035, 1., -1.], np.float32))


def test_step_hold_respects_remaining_budget_and_updates_every_step(rb):
    rb.max_steps = 4
    rb.steps = 2
    rb.last_q_applied[:] = .025

    def step(action):
        np.testing.assert_array_equal(action.numpy()[0], np.array([.025] * 7 + [1.], np.float32))
        rb.q.return_value[:7] -= .01
        return "obs", 0., False, False, {}

    rb.env.step.side_effect = step
    observed_steps = []
    rb.on_step.side_effect = lambda robot, *_: observed_steps.append(robot.steps)
    assert rb.step_hold(30) == 2
    assert rb.step_hold() == 0
    assert rb.env.step.call_count == 2
    assert observed_steps == [3, 4]
    assert rb._update_torque_observers.call_count == 2
    for call in rb._update_torque_observers.call_args_list:
        np.testing.assert_array_equal(call.args[0], rb.joint_vel.return_value[:7])


def test_step_hold_propagates_official_episode_stop(rb):
    rb.env.step.side_effect = [rb.env.step.return_value, EpisodeStopped()]
    with pytest.raises(EpisodeStopped):
        rb.step_hold(30)
    assert rb.env.step.call_count == 2
    assert rb.steps == 1
    assert rb.on_step.call_count == 1
