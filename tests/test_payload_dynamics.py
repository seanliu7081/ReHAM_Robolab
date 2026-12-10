"""CPU-only joint-drive plant with an eccentric point mass and encoder/actuator readback."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel
from reham_robolab.droid_sim import DroidSimRobot
from reham_robolab.guard import ContactDetector, DETECT
from reham_robolab.levels import LADDER


class LoadedArm:
    def __init__(self, rm, mass):
        self.rm, self.mass = rm, mass
        self.data = SimpleNamespace(joint_pos=np.r_[rm.init_q7, 0.4][None],
                                    joint_vel=np.zeros((1, 8)), applied_torque=np.zeros((1, 8)))
        self.shelf_reaction = np.zeros(7)

    def step(self, action):
        q, v = self.data.joint_pos[0, :7], self.data.joint_vel[0, :7]
        target = action[0, :7].numpy()
        q_full = self.rm.full_q(q[None])
        J = self.rm.jacobian(q_full)[0]
        R, _ = self.rm.site_pose(q_full)
        offset = R[0] @ [0.22, 0.10, 0.06]
        # Center-of-mass translational Jacobian; also accounts for payload inertia.
        J_com = J[:3] + np.cross(J[3:].T, offset).T
        mass = self.mass if float(action[0, 7]) > 0 else 0.0
        M = np.diag(self.rm._eff_inertia) + mass * J_com.T @ J_com
        self.gravity = J_com.T @ [0.0, 0.0, 9.81 * mass]
        M_inv = np.linalg.inv(M)
        # Integrate the physical drive independently of the policy's analytic transition.
        dt = 1.0 / 1200.0
        for _ in range(80):
            drive = np.clip(400 * (target - q) - 80 * v, [-87] * 4 + [-12] * 3, [87] * 4 + [12] * 3)
            v += dt * (M_inv @ (drive - self.gravity - self.shelf_reaction))
            q += dt * v
        self.data.applied_torque[0, :7] = drive
        return None, None, False, False, {}


def make_robot(rm, plant):
    # The real actuator and observer use only these robot-owned channels.
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.model, rb.env, rb.robot = rm, plant, plant
    rb._arm_jidx, rb._finger_jidx = list(range(7)), 7
    rb.device, rb.grip_cmd, rb.steps, rb.on_step = "cpu", 1.0, 0, None
    rb._init_controller()
    return rb


@pytest.fixture(scope="module")
def rm():
    return DroidRobotModel()


@pytest.mark.parametrize("mass", [1.5, 2.0])
def test_eccentric_payload_static_and_turning(rm, mass):
    plant = LoadedArm(rm, mass)
    rb = make_robot(rm, plant)
    cm = DroidControllerModel(rm)
    detector = ContactDetector(cm)
    guard = detector.guard("contact")
    q0 = rm.init_q7.copy()
    # Transfer weight from the support to the closed gripper over 20 control intervals.
    for k in range(85):
        plant.mass = mass * min(1.0, k / 20)
        rb.step_joints(q0)
        assert guard(rb, None, None, k) is None
    np.testing.assert_allclose(rb.payload_torque, plant.gravity, atol=0.08)
    np.testing.assert_allclose(rb.q()[:7], q0, atol=0.0003)

    # Variable-speed movement, including wrist rotation and a change of direction.
    t = np.arange(91) * cm.dt
    amplitude = np.array([0.09, 0.025, 0.08, -0.025, 0.25, 0.18, 0.38])
    trajectory = q0 + (1 - np.cos(t * 2 * np.pi / t[-1]))[:, None] * amplitude / 2
    velocity = np.gradient(trajectory, cm.dt, axis=0, edge_order=2)
    accel = np.gradient(velocity, cm.dt, axis=0, edge_order=2)
    _, planned = rm.site_pose(rm.full_q(trajectory))
    errors, residuals = [], []
    for k in range(len(t) - 1):
        target = cm.joint_feedforward(0.5 * (trajectory[k] + trajectory[k + 1]),
                                      (trajectory[k + 1] - trajectory[k]) / cm.dt,
                                      0.5 * (accel[k] + accel[k + 1]))
        rb.step_joints(target)
        assert guard(rb, None, None, k) is None
        residuals.append(abs(detector.last["err"]))
        errors.append(np.linalg.norm(rb.eef_pose()[1] - planned[k + 1]))
    assert max(residuals) < DETECT["e_min"]
    assert max(errors) < LADDER["tube0"]
    # A sustained quasi-static contact push must never enter the load estimate.
    before = rb.payload_torque
    plant.shelf_reaction = np.array([2, 5, 3, -4, 4, 3, -4.])
    R, p = rb.eef_pose()
    for _ in range(30):
        rb.step(R, p)
    np.testing.assert_array_equal(rb.payload_torque, before)
    expected_hold = np.clip(rb.last_q_applied, rb.q()[:7] - .035, rb.q()[:7] + .035)
    np.testing.assert_allclose(rb.hold_action()[:7], np.clip(expected_hold, *rm.limits[:7].T))
    assert rb.hold_action()[7] == 1.
    rb.step_joints(q0, grip=-1.)
    np.testing.assert_array_equal(rb.last_tau_load, np.zeros(7))
    np.testing.assert_array_equal(rb.payload_torque, np.zeros(7))
    assert rb.hold_action()[7] == 0.


def test_contact_prediction_uses_clipped_applied_target_and_locked_load(rm):
    rb = make_robot(rm, LoadedArm(rm, 2.0))
    cm = DroidControllerModel(rm)
    nominal = rm.init_q7.copy()
    nominal[1] = rm.limits[1, 1]
    torque = np.array([0., 12., 0., 0., 0., 6., 0.])
    actual = rb.actuator_target(nominal, torque)
    equilibrium = actual - torque / cm.kp_q
    assert equilibrium[1] == pytest.approx(nominal[1] - 0.03)
    q1, v1 = cm.predict_joint_step(equilibrium, np.zeros(7), actual, torque)
    np.testing.assert_allclose(q1, equilibrium)
    np.testing.assert_allclose(v1, np.zeros(7))
    rb.robot.data.joint_pos[0, :7] = equilibrium
    rb.last_q_cmd, rb.last_q_applied, rb.last_tau_load = nominal, actual, torque
    detector = ContactDetector(cm)
    guard = detector.guard("contact")
    for k in range(4):
        assert guard(rb, None, None, k) is None
    assert detector.last["err"] < 1e-9
    # The same detector must still reject a sustained physically blocked command under load.
    rb.last_q_applied = actual.copy()
    rb.last_q_applied[1] -= 0.15
    rb._load_sample = np.full(7, 4.0)
    assert guard(rb, None, None, 4) == "contact"
    np.testing.assert_array_equal(rb.payload_torque, np.zeros(7))


def test_load_sampling_requires_stable_gap_slow_motion_and_slew(rm):
    rb = make_robot(rm, LoadedArm(rm, 1.5))
    rb.robot.data.applied_torque[0, :7] = 50.0
    for theta in [0.2, 0.4, 0.2, 0.4, 0.2]:
        rb.robot.data.joint_pos[0, 7] = theta
        rb._update_torque_observers(np.zeros(7))
        rb.accept_free_motion_step()
    np.testing.assert_array_equal(rb.payload_torque, np.zeros(7))
    for before, after in [(0.27, 0.27), (-0.06, 0.06)]:
        rb.robot.data.joint_vel[0, :7] = after
        for _ in range(5):
            rb._update_torque_observers(np.full(7, before))
            rb.accept_free_motion_step()
        np.testing.assert_array_equal(rb.payload_torque, np.zeros(7))
    rb.robot.data.joint_vel.fill(0)
    for _ in range(130):
        rb._update_torque_observers(np.zeros(7))
        rb.accept_free_motion_step()
    np.testing.assert_allclose(rb.payload_torque, [12.] * 4 + [6.] * 3, atol=1e-5)
