"""Tests for standoff_relay and limit_escape.

Offline replays of the v8 RoboLab-120 run (tests/data, rebuilt by scripts/v9_f35_extract_cases.py) through the
harness code itself, plus fake-robot tests in the style of the other tests. No GPU and no Isaac Sim: the robot is a
scripted fake, or the real DroidSimRobot on a static CPU plant. conftest.py resets the switches to v8 around each test.
"""
from __future__ import annotations

import dataclasses
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import limit_plant
from reham_robolab import limit_escape, config
from reham_robolab.body import JOINT_SLACK, make_arm_check
from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel
from reham_robolab.droid_sim import DroidSimRobot
from reham_robolab.exceptions import StageFailure
from reham_robolab.geometry import quat_wxyz_to_mat, rot_err
from reham_robolab.levels import GOAL_TOL
from reham_robolab.standoff_relay import StandoffRelay
from reham_robolab.tracemotion import TraceMotion
from reham_robolab.protocol import HAND_TO_SITE, ReHAMProtocol
from reham_robolab.reham import ReHAMMotion

DATA = Path(__file__).resolve().parent / "data"
F3_CASES = json.loads((DATA / "standoff_relay_cases.json").read_text())["cases"]
F5_DATA = json.loads((DATA / "limit_escape_steps.json").read_text())
LIMITS = np.asarray(F5_DATA["limits"], dtype=float)      # DROID arm limits = DroidRobotModel().limits[:7]
MID = np.array([0.0, 0.0, 0.0, -1.5, 0.0, 1.8, 0.0])     # an arm posture far from every limit
REJECT = {"ok": False, "reason": "target_exceeds_profile_envelope", "actions": 0}


def use(*flags):
    """Switch setting for the next run: no flags = the v8 harness."""
    if flags:
        config.configure("v9", flags)
    else:
        config.reset()


def gap(q):
    """Joint margins to the nearer limit (negative past it), as in ReHAMMotion._contact."""
    q = np.asarray(q, dtype=float)
    return np.minimum(q - LIMITS[:, 0], LIMITS[:, 1] - q)


class Log(list):
    """h.log stand-in that keeps (event, fields)."""

    def __call__(self, event, **fields):
        self.append((event, fields))

    def of(self, event):
        return [fields for name, fields in self if name == event]


# ============================================================================================ F3 standoff_relay
def _relay_of(case):
    """The relay _transit leaves after the logged standoff arrival (certified end, its approach, its standoff)."""
    end = SimpleNamespace(p=np.asarray(case["nominal_xyz_m"], dtype=float),
                          approach=np.asarray(case["approach"], dtype=float))
    return StandoffRelay.after_transit(end, case["standoff_m"])


def _replay_f3(case, *flags):
    """execute() on the logged next segment, from the logged pose after the standoff transit. The _contact and
    _transit stubs record what passed the envelope and stop without moving, so execute() tries every such candidate.
    Returns (indices let through, execute()'s result, motion)."""
    use(*flags)
    R0 = quat_wxyz_to_mat(np.asarray(case["start_hand_wxyz"], dtype=float)) @ HAND_TO_SITE
    p0 = np.asarray(case["start_xyz_m"], dtype=float)
    segment = {"candidates": case["candidates"], "object": None}
    tried = []

    def contact(c, R, p, name):
        tried.append(next(i for i, x in enumerate(segment["candidates"]) if x is c))
        return False, "stub_stop", {}

    def transit(goals, name):
        tried.extend(i for i, _, _ in goals)
        return False, "stub_stop", {}

    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = SimpleNamespace(steps=0, eef_pose=lambda: (R0.copy(), p0.copy()))
    m.bridge = ReHAMProtocol.__new__(ReHAMProtocol)
    m.bridge.hand_to_site = HAND_TO_SITE.copy()
    m.h, m._obstacle_stop = SimpleNamespace(log=Log()), None
    m._contact, m._transit = contact, transit
    m._standoff_relay = _relay_of(case)        # only F3 reads it
    result = m.execute(segment)
    return sorted(tried), result, m


def _is_contact_move(case):
    return case["chosen_skill"] == "move_to_pose" and case["chosen_profile"] == "contact"


def test_f3_fixture_matches_the_plan_ledger():
    moves = [c for c in F3_CASES if _is_contact_move(c)]
    assert (len(F3_CASES), len(moves)) == (65, 46)
    assert sum(c["v8_reason"] == "target_exceeds_profile_envelope" for c in moves) == 38


def test_f3_replays_the_v8_standoff_handoffs():
    """The 65 segments that followed a certified standoff arrival in the v8 RoboLab-120 run, through execute(): v8 and
    F5 alone reproduce the logged envelope verdict of every one; F3 lets 36 of the 38 refused contact move_to_pose
    segments through (remaining false rejections 2/46 = 4.3% < the M1 gate's 5%) and only ever adds contact
    move_to_pose candidates."""
    recovered, still = 0, set()
    for case in F3_CASES:
        refused = case["v8_reason"] == "target_exceeds_profile_envelope"
        v8_valid, v8_result, m8 = _replay_f3(case)
        assert (not v8_valid) == refused
        if refused:
            assert v8_result == REJECT
        assert not m8.h.log
        assert _replay_f3(case, "F5")[0] == v8_valid
        f3_valid, _, m3 = _replay_f3(case, "F3")
        added = set(f3_valid) - set(v8_valid)
        assert set(v8_valid) <= set(f3_valid)
        assert all(case["candidates"][i]["skill"] == "move_to_pose" and case["candidates"][i]["profile"] == "contact"
                   for i in added)
        (event,) = m3.h.log.of("v9_f3_relay")
        assert sorted(event["relayed"]) == sorted(added) and event["standoff_m"] == case["standoff_m"]
        assert m3._standoff_relay is None                     # consumed by this segment
        if refused and _is_contact_move(case):
            if f3_valid:
                recovered += 1
            else:
                still.add((case["task"], case["step"]))
    assert recovered == 36
    assert still == {("ClearOrganicObjectsTask", 2683), ("TakeMugsOffOfShelfTask", 679)}


def test_f3_two_residual_rejections_are_lateral_offset_and_rotation():
    cases = {(c["task"], c["step"]): c for c in F3_CASES}
    off_axis = cases[("ClearOrganicObjectsTask", 2683)]
    axial, lateral = _relay_of(off_axis).offset(off_axis["start_xyz_m"])
    assert lateral > GOAL_TOL[0] and lateral == pytest.approx(0.0425, abs=5e-4)
    flipped = cases[("TakeMugsOffOfShelfTask", 679)]
    relay = _relay_of(flipped)
    R0 = quat_wxyz_to_mat(np.asarray(flipped["start_hand_wxyz"], dtype=float)) @ HAND_TO_SITE
    p0 = np.asarray(flipped["start_xyz_m"], dtype=float)
    for c in flipped["candidates"]:
        if c["skill"] == "move_to_pose" and c["profile"] == "contact":
            R = quat_wxyz_to_mat(np.asarray(c["quaternion_wxyz"], dtype=float)) @ HAND_TO_SITE
            assert relay.accepts(np.asarray(c["xyz_m"], dtype=float), p0)      # the translation would pass ...
            assert np.linalg.norm(rot_err(R, R0)) > 3.1                          # ... the 0.5 rad rotation check not


def test_f3_relay_geometry():
    u = np.array([0.0, 0.0, -1.0])
    nominal = np.array([0.45, 0.0, 0.12])
    relay = StandoffRelay.after_transit(SimpleNamespace(p=nominal, approach=2.0 * u), 0.03)
    assert np.allclose(relay.approach, u) and relay.standoff_m == 0.03
    side = np.array([1.0, 0.0, 0.0])
    p0 = nominal - 0.03 * u                                   # the standoff arrival, 3 cm behind the contact pose
    assert relay.offset(p0) == pytest.approx((-0.03, 0.0))
    # v8 measures the span from p0 (0.11 m > 0.08 m); the relay from the nominal end, plus standoff + eps_relay
    assert relay.accepts(nominal + 0.08 * u, p0)
    assert not relay.accepts(nominal + 0.0801 * u, p0)                               # beyond 0.08 m of the end
    assert relay.accepts(nominal + 0.07 * u, nominal - 0.045 * u)                    # span 0.115 = 0.08 + 0.03 + 0.005
    assert not relay.accepts(nominal + 0.07 * u, nominal - 0.046 * u)                # span 0.116
    assert relay.accepts(nominal + 0.07 * u, p0 + GOAL_TOL[0] * side)                # lateral = GOAL_TOL[0]
    assert not relay.accepts(nominal + 0.07 * u, p0 + (GOAL_TOL[0] + 1e-4) * side)
    assert not relay.accepts(nominal + 0.07 * u, nominal + 0.001 * u)                # start past the nominal end
    assert relay.describe(p0) == {"nominal_xyz_m": nominal.tolist(), "standoff_m": 0.03,
                                  "start_axial_m": -0.03, "start_lateral_m": 0.0}
    end = SimpleNamespace(p=nominal, approach=u)
    for args in ((None, 0.02), (end, None), (end, 0.0), (SimpleNamespace(p=nominal, approach=None), 0.02),
                 (SimpleNamespace(p=nominal, approach=np.zeros(3)), 0.02)):
        assert StandoffRelay.after_transit(*args) is None


def test_trace_move_keeps_the_certified_standoff_of_its_end():
    tm = TraceMotion.__new__(TraceMotion)
    tm.h = SimpleNamespace(carve_robot=lambda: None)
    tm._snapshot = lambda tag: None
    tm.request = lambda *args: SimpleNamespace(ends=["nominal_end", "slide_end"])
    tm.valid = lambda *args: True
    tm.execute = lambda *args: SimpleNamespace(status="done")
    tm.plan = lambda *args: SimpleNamespace(result="certified", stats={}, end_index=1, standoff=0.02)
    assert tm.move([], "v3_transit").status == "done"
    assert (tm.last_end, tm.last_standoff) == ("slide_end", 0.02)
    tm.plan = lambda *args: SimpleNamespace(result="certified", stats={}, end_index=0)    # no standoff field
    tm.move([], "v3_transit")
    assert (tm.last_end, tm.last_standoff) == ("nominal_end", None)


HAND_DOWN = [0.0, 1.0, 0.0, 0.0]          # hand quaternion (wxyz) of a top-down approach: hand z = -world z
END = np.array([0.45, 0.0, 0.12])         # the transit's nominal contact pose
PUSH = END + 0.065 * np.array([0.0, 0.0, -1.0])     # a contact move 6.5 cm past it: 8.5 cm from a 2 cm standoff
FLIP = np.diag([-1.0, -1.0, 1.0])


class TransitRig:
    """ReHAMMotion running the real execute() and _transit on a fake arm and a fake TRACE. tm.move certifies the first
    slide end it is offered and leaves the hand on its standoff; _contact is a stub that records and does not move."""

    def __init__(self, standoff=0.02, held=None, gripper="open", opening=0.08, ik=None):
        self.standoff, self.fail, self.offered, self.contacts = standoff, None, [], []
        self.R = quat_wxyz_to_mat(np.asarray(HAND_DOWN, dtype=float)) @ HAND_TO_SITE
        self.pose = [self.R.copy(), np.array([0.45, 0.0, 0.35])]
        rb = SimpleNamespace(steps=0, grip_cmd=-1.0 if gripper == "open" else 1.0, q=lambda: np.r_[MID, 0.04, -0.04],
                             finger_opening=lambda: opening,
                             eef_pose=lambda: (self.pose[0].copy(), self.pose[1].copy()))
        rm = SimpleNamespace(limits=LIMITS, solve_ik=ik or (lambda R, p, q7, n_random, finger: MID[None]))
        self.tm = SimpleNamespace(last_end=None, last_standoff=None, move=self.move)
        m = ReHAMMotion.__new__(ReHAMMotion)
        m.h = SimpleNamespace(rm=rm, tm=self.tm, held=held, log=Log(), last_move="nothing certified")
        m.bridge = ReHAMProtocol.__new__(ReHAMProtocol)
        m.bridge.hand_to_site = HAND_TO_SITE.copy()
        m.rb, m.gripper_command, m.gaps, m._obstacle_stop = rb, gripper, deque(maxlen=5), None
        m._refresh, m._attach, m._contact = (lambda: None), (lambda name: True), self.contact
        self.m = m

    def move(self, ends, tag, **kwargs):
        self.tm.last_end = self.tm.last_standoff = None
        self.offered = list(ends)
        if self.fail == "none":
            return None
        if self.fail == "stage":
            raise StageFailure("trace_conflict")
        end = next(e for e in ends if e.standoff != 0.0)
        self.tm.last_end, self.tm.last_standoff = end, self.standoff
        self.pose[:] = [end.R.copy(), end.p - self.standoff * end.approach]
        return SimpleNamespace(status="done")

    def contact(self, c, R, p, name):
        self.contacts.append(np.asarray(p, dtype=float).copy())
        return True, "arrived", {}

    def run(self, skill, xyz=None, profile="contact", quaternion=None, gripper="keep"):
        c = {"skill": skill, "xyz_m": None if xyz is None else list(xyz), "quaternion_wxyz": quaternion,
             "profile": profile, "gripper": gripper}
        return self.m.execute({"candidates": [c], "object": None})

    def transit(self, xyz=END):
        return self.run("move_to_pose", xyz, profile="transit", quaternion=HAND_DOWN)


@pytest.mark.parametrize("flags", [("F3",), ("F3", "F5")])
def test_f3_relay_serves_the_next_contact_move_once(flags):
    use(*flags)
    rig = TransitRig()
    out = rig.transit()
    assert out["ok"] and set(out) == {"ok", "reason", "actions", "candidate", "target_xyz_m", "position_error_m"}
    relay = rig.m._standoff_relay
    assert np.allclose(relay.nominal_p, END) and np.allclose(relay.approach, [0, 0, -1]) and relay.standoff_m == 0.02
    assert np.allclose(rig.pose[1], END + [0.0, 0.0, 0.02])
    # 8.5 cm from the measured start: v8 refuses it, the relay measures 6.5 cm from the nominal end
    assert rig.run("move_to_pose", PUSH) == {"ok": True, "reason": "arrived", "actions": 0, "candidate": 0}
    assert len(rig.contacts) == 1 and np.allclose(rig.contacts[0], PUSH)
    assert rig.m._standoff_relay is None
    (event,) = rig.m.h.log.of("v9_f3_relay")
    assert event["relayed"] == [0] and event["start_axial_m"] == pytest.approx(-0.02)
    assert event["start_lateral_m"] == pytest.approx(0.0)
    # consumed: the same target again (the stub did not move the hand) gets v8's verdict
    assert rig.run("move_to_pose", PUSH) == REJECT and len(rig.contacts) == 1


def test_f3_relay_passes_through_segments_that_leave_the_hand_on_the_standoff():
    """Rev 6.3: set_gripper and wait segments pass the relay on while the hand stays within v8's arrival tolerance
    (2 mm, 0.04 rad) of the certified standoff; the first motion segment uses it up, and v9_f3_relay shows how many
    segments carried it."""
    use("F3")
    rig = TransitRig()
    rig.transit()
    assert rig.run("set_gripper", gripper="open")["ok"] and rig.run("wait")["ok"]
    assert rig.m._standoff_relay.carried == 2
    carry = rig.m.h.log.of("v9_f3_relay_carry")
    assert [(c["kept"], c["carried_segments"], c["skills"]) for c in carry] == [
        (True, 1, ["contact:set_gripper"]), (True, 2, ["contact:wait"])]
    assert carry[0]["position_error_m"] == pytest.approx(0.0) and carry[0]["rotation_error_rad"] == pytest.approx(0.0)
    assert rig.run("move_to_pose", PUSH) == {"ok": True, "reason": "arrived", "actions": 0, "candidate": 0}
    assert [(e["relayed"], e["carried_segments"]) for e in rig.m.h.log.of("v9_f3_relay")] == [([], 0), ([], 1), ([0], 2)]
    assert rig.m._standoff_relay is None and len(rig.m.h.log.of("v9_f3_relay_carry")) == 2   # a move is not a carrier
    assert rig.run("move_to_pose", PUSH) == REJECT                       # used up
    rig.transit()
    assert rig.run("move_relative", [0.0, 0.0, -0.085]) == REJECT       # relative moves keep v8's envelope ...
    assert rig.run("move_to_pose", PUSH) == REJECT                       # ... and use the relay up


@pytest.mark.parametrize("shift, turn, kept", [
    (0.0019, 0.0, True), (0.0021, 0.0, False),          # along -approach (e.g. an F0 retreat of the close)
    (0.0, 0.039, True), (0.0, 0.041, False),            # about the approach axis
])
def test_f3_relay_is_dropped_when_the_hand_left_the_standoff(shift, turn, kept):
    use("F3")
    rig = TransitRig()
    rig.transit()
    start = [rig.pose[0].copy(), rig.pose[1].copy()]

    def close(c, R, p, name):     # a set_gripper during which the hand rises / turns (the stub runs no steps)
        spin = quat_wxyz_to_mat(np.array([np.cos(turn / 2), 0.0, 0.0, np.sin(turn / 2)]))
        rig.pose[:] = [spin @ start[0], start[1] + shift * np.array([0.0, 0.0, 1.0])]
        return True, "stable_gap", {}
    rig.m._contact = close
    assert rig.run("set_gripper", gripper="close")["ok"]
    (carry,) = rig.m.h.log.of("v9_f3_relay_carry")
    assert carry["kept"] is kept and carry["position_error_m"] == pytest.approx(shift, abs=1e-9)
    assert carry["rotation_error_rad"] == pytest.approx(turn, abs=1e-6)
    rig.m._contact, rig.pose[:] = rig.contact, start                    # back on the standoff for the move
    assert (rig.run("move_to_pose", PUSH)["ok"]) is kept


def test_f3_takemugs_757_765_relay_survives_the_open():
    """Post-freeze smoke, TakeMugs 757/765 (diagnosis only; nothing here sets a constant): a transit with a closed
    empty hand arrived on its 3 cm standoff at 757, a set_gripper(open) followed (757-765), then a contact
    move_to_pose 81 mm from the measured hand. Frozen rule: the open used the relay up and v8 refused the move
    (1 extra agent call). Rev 6.3: the hand is 0.67 mm / 1.5 mrad from the certified standoff after the open, so the
    relay carries and accepts the move (51 mm from the nominal end, 0.22 rad rotation)."""
    use("F3")
    q_end = [0.26998968524110933, 0.0, 0.9628632145135708, 0.0]          # chosen transit candidate (hand wxyz)
    pose_765 = [0.37352856095117304, 0.07535315100377864, 0.38074841189850117,
                0.27005083789328627, 0.0006664988642115395, 0.9628457824419125, 0.0003161743494541479]
    R_end = quat_wxyz_to_mat(np.asarray(q_end)) @ HAND_TO_SITE
    end = SimpleNamespace(p=np.array([0.389, 0.076, 0.355]), approach=R_end[:, 2], R=R_end)
    R0 = quat_wxyz_to_mat(np.asarray(pose_765[3:])) @ HAND_TO_SITE
    p0 = np.asarray(pose_765[:3])
    log = Log()
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = SimpleNamespace(steps=757, eef_pose=lambda: (R0.copy(), p0.copy()))
    m.bridge = ReHAMProtocol.__new__(ReHAMProtocol)
    m.bridge.hand_to_site = HAND_TO_SITE.copy()
    m.h, m._obstacle_stop = SimpleNamespace(log=log), None
    m._contact = lambda c, R, p, name: (True, "stable_gap" if c["skill"] == "set_gripper" else "arrived", {})
    m._standoff_relay = StandoffRelay.after_transit(end, 0.03)
    opened = m.execute({"object": None, "candidates": [
        {"skill": "set_gripper", "xyz_m": None, "quaternion_wxyz": None, "gripper": "open", "profile": "contact"}]})
    assert opened["ok"]
    (carry,) = log.of("v9_f3_relay_carry")
    assert carry["kept"] and carry["position_error_m"] == pytest.approx(0.00067, abs=1e-5)
    assert carry["rotation_error_rad"] == pytest.approx(0.0015, abs=1e-4)
    move = {"skill": "move_to_pose", "xyz_m": [0.407, 0.079, 0.307], "profile": "contact", "gripper": "keep",
            "quaternion_wxyz": [0.3750086252975739, 0.0, 0.9270213217356027, 0.0]}
    assert np.linalg.norm(np.asarray(move["xyz_m"]) - p0) > 0.08          # outside v8's contact envelope
    assert m.execute({"object": None, "candidates": [move]})["ok"]
    relay_event = log.of("v9_f3_relay")[-1]
    assert relay_event["relayed"] == [0] and relay_event["carried_segments"] == 1
    assert relay_event["candidates"][0]["span_nominal_m"] == pytest.approx(0.0514, abs=1e-4)
    use()                                                                 # v8: the same move is refused
    m._standoff_relay = None
    assert m.execute({"object": None, "candidates": [move]}) == REJECT


@pytest.mark.parametrize("fail", ["none", "stage"])
def test_f3_no_relay_without_a_standoff_arrival(fail):
    use("F3")
    rig = TransitRig(standoff=0.0)
    assert rig.transit()["ok"] and rig.m._standoff_relay is None
    rig = TransitRig()
    rig.transit()
    rig.fail = fail
    out = rig.transit(END + [0.1, 0.0, 0.0])
    assert not out["ok"] and out["reason"] == ("no_path" if fail == "none" else "trace_conflict")
    assert rig.m._standoff_relay is None
    assert rig.run("move_to_pose", PUSH) == REJECT


@pytest.mark.parametrize("flags", [(), ("F5",)])
def test_f3_off_keeps_the_v8_envelope(flags):
    use(*flags)
    rig = TransitRig()
    assert rig.transit()["ok"] and getattr(rig.m, "_standoff_relay", None) is None
    assert rig.run("move_to_pose", PUSH) == REJECT and not rig.contacts
    assert not rig.m.h.log.of("v9_f3_relay")


# ============================================================================================== F5 limit_escape
def test_f5_release_and_brake_target():
    """A release needs the margin to grow by more than release_floor_rad (1e-4 rad, 2x the largest per-step J5 reading
    change of the settled arm in v8's holds) from a start within near_limit_rad (2 mrad)."""
    assert config.P_F5.release_floor_rad == 1e-4
    prev = np.array([-0.0003, 0.0006, 0.0020, 0.0021, 0.0010, 0.0005, -0.0003, 0.0010])
    now = np.array([-0.00015, 0.0006, 0.00215, 0.0030, 0.0009, 0.0005 + 5e-5, -0.00025, 0.0010 + 1.5e-5])
    assert limit_escape.released(prev, now).tolist() == [True, False, True, False, False, False, False, False]
    gap_now = np.array([0.0002, 0.0019, 0.0030, -0.0004])
    v8_target = np.array([0.0002, 0.0050, 0.0030, -0.0004])
    assert limit_escape.brake_target(gap_now, v8_target) == pytest.approx([0.0022, 0.0050, 0.0030, 0.0016])


def test_f5_escape_bias_points_inward_on_stuck_joints_only():
    q = MID.copy()
    q[1] = LIMITS[1, 0] + 0.001              # J2 1 mrad above its lower limit, predicted to gain 0.6 mrad: not stuck
    q[4] = LIMITS[4, 1] - 0.0003             # J5 0.3 mrad below its upper limit, predicted gain 0.3 mrad: stuck
    q[6] = LIMITS[6, 1] + 0.0006             # J7 0.6 mrad past its upper limit; the model clips the prediction to it
    prev = gap(q)
    pred = prev.copy()
    pred[1] += 0.0006
    pred[4] += 0.0003
    pred[6] = 0.0
    bias = limit_escape.escape_bias(q, LIMITS, prev, pred)
    assert bias == pytest.approx([0, 0, 0, 0, -0.008, 0, -0.008])
    assert (gap(q + bias)[[4, 6]] > prev[[4, 6]] + 0.0079).all()        # the command asks the margin to grow
    # (pred - prev = 0.6 mrad for J7 would read as progress; the gain counts from max(prev, 0))
    lower = q.copy()
    lower[4] = 0.0
    lower[1] = LIMITS[1, 0] - 0.0002
    assert limit_escape.escape_bias(lower, LIMITS, gap(lower), np.maximum(gap(lower), 0.0))[1] == 0.008
    assert limit_escape.escape_bias(MID, LIMITS, gap(MID), gap(MID)) is None


def test_f5_start_need_and_flip_condition():
    assert limit_escape.start_need(np.array([0.002, 0.03]), 0.001, 0.03) == pytest.approx([0.0005, 0.0005])
    assert limit_escape.start_need(np.array([0.004]), 0.005, 0.03) == pytest.approx([0.004])   # v8 need kept
    assert limit_escape.start_need(np.array([0.03]), 0.05, 0.03) == pytest.approx([0.03])
    assert limit_escape.flip_fallback(None, "open", False)
    assert not limit_escape.flip_fallback(None, "open", True)
    assert not limit_escape.flip_fallback(None, "close", False)
    assert not limit_escape.flip_fallback("mug", "open", False)


class ScriptedArm:
    """_contact's robot: on each step the joints follow advance(q7, q_bias), the hand goes where it is commanded."""

    def __init__(self, q7, advance):
        self.q7, self.advance = np.asarray(q7, dtype=float).copy(), advance
        self.R, self.p = np.eye(3), np.array([0.5, 0.0, 0.3])
        self.posture, self.steps, self.sent, self.margins = self.q7.copy(), 0, [], []

    def q(self):
        return np.r_[self.q7, 0.04, -0.04]

    def joint_vel(self):
        return np.zeros(9)

    def eef_pose(self):
        return self.R.copy(), self.p.copy()

    def wrench(self):
        return np.zeros(3), np.zeros(3)

    def finger_opening(self):
        return 0.08

    def step(self, R, p, grip=None, posture=None, **kwargs):
        self.sent.append(kwargs)
        self.q7 = np.asarray(self.advance(self.q7.copy(), kwargs.get("q_bias")), dtype=float)
        self.R, self.p = np.asarray(R, dtype=float), np.asarray(p, dtype=float)
        self.steps += 1
        self.margins.append(gap(self.q7))


def contact_rig(arm, model, after_step=None):
    """ReHAMMotion running the real _contact on `arm` in an empty scene. The controller model predicts model(q7, bias)
    for every displacement and posture; after_step(opening), in _gap_event's place, can end the segment after the
    first step's checks."""
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = arm
    m.h = SimpleNamespace(rm=SimpleNamespace(limits=LIMITS), cm=SimpleNamespace(dt=1.0 / 15.0), held=None, log=Log())
    m.gripper_command, m.gaps, m.gap_floor, m.grasp_name, m.close_pose = "open", deque(maxlen=5), None, None, None
    m._obstacle_stop, m.frames, m.biases = None, (), []

    def predictor(q, posture, bias=None):
        m.biases.append(bias)

        def predict(displacement):
            return model(np.asarray(q, dtype=float)[:7], bias)

        predict.posture_gain = np.zeros((7, 7))
        return predict

    clear = {"arm": (1.0, np.zeros(3), 0.005), "palm": (1.0, np.zeros(3), 0.003)}
    m._contact_predictor = predictor
    m._contact_checker = lambda: None
    m._contact_clearances = lambda checker, exclude, q, finger: dict(clear)
    m._self_collision = m._detach = lambda: None
    m._gap_event = after_step or (lambda opening: None)
    return m


def _holds(q7, bias):
    """Controller-model stand-in: the joints hold (plus any bias), clipped to the limits as predict_joint_step."""
    return np.clip(q7 + (0.0 if bias is None else bias), LIMITS[:, 0], LIMITS[:, 1])


def _replay_f5(row, *flags):
    use(*flags)
    arm = ScriptedArm(row["q_before"], lambda q7, bias: np.asarray(row["q_after"], dtype=float))
    m = contact_rig(arm, _holds, after_step=lambda opening: "replayed")
    hold = row["skill"] == "set_gripper"
    candidate = {"skill": "set_gripper", "gripper": "close"} if hold else {"skill": row["skill"]}
    R, p = arm.eef_pose()
    return m._contact(candidate, R, p + [0.02, 0.0, 0.0], None), arm, m


def test_f5_replays_the_42_v8_j5_deadlock_steps():
    """The 42 v8 post-step J5 stops that started within 2 mrad of the limit, replayed through _contact with the logged
    joints before and after the step: v8 and F3 alone stop all 42 on joint 5 with the logged margin; F5 sends the
    inward bias on J5 alone. 22 of the logged J5 margins grew, all by <= 0.015 mrad (v8 had no bias; the joint sat at
    its stop): the round-2 strict release let those 22 go on, the noise floor (0.1 mrad) releases none of them."""
    assert len(F5_DATA["steps"]) == 42
    grew = [gap(r["q_after"])[4] - gap(r["q_before"])[4] for r in F5_DATA["steps"]]
    assert sum(g > 0 for g in grew) == 22 and max(grew) < 1.6e-5 < config.P_F5.release_floor_rad
    freed = 0
    for row in F5_DATA["steps"]:
        prev, now = gap(row["q_before"]), gap(row["q_after"])
        assert prev[4] <= config.P_F5.near_limit_rad and row["logged_joint"] == 5
        for flags in ((), ("F3",)):
            (ok, why, detail), arm, m = _replay_f5(row, *flags)
            assert (ok, why, detail["joint"]) == (False, "joint_limit", 5)
            assert detail["margin_rad"] == pytest.approx(row["logged_margin_rad"], abs=1.5e-4)
            assert arm.sent == [{}] and set(m.biases) == {None} and not m.h.log
        (ok, why, detail), arm, m = _replay_f5(row, "F5")
        bias = arm.sent[0]["q_bias"]
        assert np.flatnonzero(bias).tolist() == [4] and abs(bias[4]) == config.P_F5.inward_bias_rad
        assert gap(np.asarray(row["q_before"]) + bias)[4] > prev[4]
        if now[4] > prev[4] + config.P_F5.release_floor_rad:
            freed += 1
            assert (ok, why) == (False, "replayed")
            (event,) = m.h.log.of("v9_f5_release")
            assert event["joints"] == [5] and event["stopped"] is False
        else:
            assert (ok, why, detail["joint"]) == (False, "joint_limit", 5)
            assert not m.h.log.of("v9_f5_release")
    assert freed == 0


DEAD_ZONE = 0.0025     # rad: the drive moves J5 only when its command sits farther than this from it
CREEP = 0.1            # ... and then by this fraction of the command error per step


def _dead_zone(q7, bias):
    """J5 behind a PD dead zone at its upper limit: its command is the DLS target (which clips 1 mrad inside the limit
    and otherwise holds J5) plus the bias; the other joints hold."""
    q = np.asarray(q7, dtype=float).copy()
    command = min(q[4], LIMITS[4, 1] - 0.001) + (0.0 if bias is None else bias[4])
    if abs(command - q[4]) > DEAD_ZONE:
        q[4] += CREEP * (command - q[4])
    return q


def _degrade_j2(advance):
    def step(q7, bias):
        q = advance(q7, bias)
        q[1] -= 0.001
        return q
    return step


def _pinned(j2_margin=None):
    q = MID.copy()
    q[4] = LIMITS[4, 1] + 0.0003              # panda_joint5 0.3 mrad past its limit, as in the v8 deadlocks
    if j2_margin is not None:
        q[1] = LIMITS[1, 0] + j2_margin
    return q


def _model(advance):
    return lambda q7, bias: np.clip(advance(q7, bias), LIMITS[:, 0], LIMITS[:, 1])


def _push(arm, m):
    R, p = arm.eef_pose()
    return m._contact({"skill": "move_to_pose"}, R, p + [0.02, 0.0, 0.0], None)


@pytest.mark.parametrize("flags", [(), ("F3",)])
def test_f5_off_pinned_wrist_deadlocks_as_v8(flags):
    use(*flags)
    arm = ScriptedArm(_pinned(), _dead_zone)
    m = contact_rig(arm, _model(_dead_zone))
    ok, why, detail = _push(arm, m)
    assert (ok, why, detail["joint"], detail["margin_rad"]) == (False, "joint_limit", 5, -0.0003)
    assert arm.steps == 1 and arm.sent == [{}] and not m.h.log


def test_f5_inward_bias_frees_a_pinned_wrist():
    """Scripted dead zone: v8 stops on the first step; F5 biases J5's command 8 mrad inward until J5 is 2 mrad
    clear, releases the step on which J5 rose but was still within 1 mrad, and the move arrives. The other joints
    never get a bias."""
    use("F5")
    arm = ScriptedArm(_pinned(), _dead_zone)
    m = contact_rig(arm, _model(_dead_zone))
    ok, why, _ = _push(arm, m)
    assert (ok, why) == (True, "arrived") and arm.steps == 5
    biased = [s["q_bias"] for s in arm.sent if "q_bias" in s]
    assert len(biased) == 3 and [sorted(s) for s in arm.sent[3:]] == [[], []]
    assert all(b == pytest.approx([0, 0, 0, 0, -0.008, 0, 0]) for b in biased)
    j5 = [mg[4] for mg in arm.margins]
    assert j5[0] < 0.001 and j5[2] > config.P_F5.near_limit_rad and np.all(np.diff(j5) >= 0)
    assert all((np.delete(mg, 4) >= np.delete(gap(MID), 4)).all() for mg in arm.margins)
    assert [e["joints"] for e in m.h.log.of("v9_f5_escape_bias")] == [[5]] * 3
    (release,) = m.h.log.of("v9_f5_release")
    assert release["joints"] == [5] and release["stopped"] is False


@pytest.mark.parametrize("flags", [(), ("F5",)])
def test_f5_never_lets_another_joint_degrade_below_10_mrad(flags):
    """J2 starts 10.5 mrad from its limit and a step takes it to 9.5 mrad. Predicted, the preview stops the move before
    any step; unpredicted, the step is stopped afterwards, on J2 under F5 although J5 itself was released."""
    use(*flags)
    arm = ScriptedArm(_pinned(0.0105), _degrade_j2(_dead_zone))
    m = contact_rig(arm, _model(_degrade_j2(_dead_zone)))
    ok, why, detail = _push(arm, m)
    assert (ok, why, detail["joint"], arm.steps) == (False, "joint_limit", 2, 0)
    assert detail["predicted_margin_rad"] == pytest.approx(0.0095)
    arm = ScriptedArm(_pinned(0.0105), _degrade_j2(_dead_zone))
    m = contact_rig(arm, _model(_dead_zone))
    ok, why, detail = _push(arm, m)
    assert (ok, why, arm.steps) == (False, "joint_limit", 1)
    if flags:
        assert detail["joint"] == 2 and detail["margin_rad"] == pytest.approx(0.0095)
        (release,) = m.h.log.of("v9_f5_release")
        assert release["joints"] == [5] and release["stopped"] is True
    else:
        assert detail["joint"] == 5 and not m.h.log


def test_f5_brake_posture_asks_a_pinned_joint_inward():
    """_brake_posture with J5 0.2 mrad from its limit, J5's coast margin 0.26 mrad and J4's posture coupled into J5:
    v8 is content to hold J5 (target = its margin); F5 moves J4's posture until J5 coasts to margin + 2 mrad, without
    taking any other joint below min(margin, 10 mrad)."""
    q = MID.copy()
    q[4] = LIMITS[4, 1] - 0.0002
    G = np.diag([0.05, 0.05, 0.05, 0.05, 1e-5, 0.05, 0.05])
    G[4, 3] = 0.01

    def predict(displacement):
        return q

    predict.posture_gain = G
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb, m.h = SimpleNamespace(joint_vel=lambda: np.zeros(9)), SimpleNamespace(cm=SimpleNamespace(dt=1.0 / 15.0))
    base = np.clip(q, LIMITS[:, 0] + 0.15, LIMITS[:, 1] - 0.15)
    brake = np.zeros(7, dtype=bool)
    brake[4] = True
    hold = base.copy()
    hold[4] = LIMITS[4, 0] + 0.15             # v8's brake posture of J5: the far side
    for flags in ((), ("F3",)):
        use(*flags)
        assert np.array_equal(m._brake_posture(q, LIMITS, base, brake, predict, q), hold)
    use("F5")
    step = m._brake_posture(q, LIMITS, base, brake, predict, q)
    coast = gap(q + G @ (step - base))
    assert gap(q + G @ (hold - base))[4] < 0.0003 and coast[4] == pytest.approx(gap(q)[4] + 0.002, abs=1e-8)
    assert np.flatnonzero(step != hold).tolist() == [3]
    assert (np.delete(coast, 4) >= np.minimum(np.delete(gap(q), 4), 0.010)).all()


class StaticPlant:
    """CPU stand-in for the Isaac articulation: keeps its joint state and records each joint-position action."""

    def __init__(self, q7):
        self.data = SimpleNamespace(joint_pos=np.r_[q7, 0.0][None], joint_vel=np.zeros((1, 8)),
                                    applied_torque=np.zeros((1, 8)))
        self.actions = []

    def step(self, action):
        self.actions.append(action[0].numpy().astype(float))
        return None, None, False, False, {}


def test_f5_bias_reaches_the_real_command_of_the_pinned_joint_only():
    """Real DroidSimRobot and DroidControllerModel: with J5 0.25 mrad past its limit the nominal preview predicts no
    escape, so escape_bias fires; the biased preview predicts a larger J5 margin and the same other joints, and the
    action the robot sends differs from the unbiased one by the bias alone, as the preview modelled it."""
    rm = DroidRobotModel()
    lim = rm.limits[:7]
    q7 = rm.init_q7.copy()
    q7[4] = lim[4, 1] + 0.00025
    plant = StaticPlant(q7)
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rb.model, rb.env, rb.robot = rm, plant, plant
    rb._arm_jidx, rb._finger_jidx = list(range(7)), 7
    rb.device, rb.grip_cmd, rb.steps, rb.on_step = "cpu", -1.0, 0, None
    rb._init_controller()
    cm = DroidControllerModel(rm)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb, m.h = rb, SimpleNamespace(cm=cm)
    q, posture = rb.q(), rb.posture.copy()
    R0, p0 = rb.eef_pose()
    nominal = m._contact_predictor(q, posture)(np.zeros(6))
    bias = limit_escape.escape_bias(q[:7], lim, gap(q[:7]), gap(nominal))
    assert bias == pytest.approx([0, 0, 0, 0, -0.008, 0, 0])
    biased = m._contact_predictor(q, posture, bias)(np.zeros(6))
    assert gap(biased)[4] > gap(nominal)[4] + 0.001
    np.testing.assert_array_equal(np.delete(biased, 4), np.delete(nominal, 4))
    rb.step(R0, p0, posture=posture)
    rb.step(R0, p0, posture=posture, q_bias=bias)
    plain, escape = plant.actions[0][:7], plant.actions[1][:7]
    np.testing.assert_allclose(escape - plain, bias, atol=1e-6)
    np.testing.assert_allclose(cm.predict_joint_step(q[:7], np.zeros(7), escape)[0], biased, atol=1e-6)


def _arm_check(start_margin, j5_margins, zone=0.05):
    """make_arm_check on a fake controller rollout along a 10 cm straight path: J5 starts start_margin from its upper
    limit, the rollout's J5 margins are j5_margins (it clips to >= 1 mrad), every other joint is mid-range and the
    arm is 1 m from everything."""
    n = len(j5_margins)
    Q = np.tile(MID, (n, 1))
    Q[:, 4] = LIMITS[4, 1] - np.asarray(j5_margins, dtype=float)
    q0 = MID.copy()
    q0[4] = LIMITS[4, 1] - start_margin
    h = SimpleNamespace(
        cm=SimpleNamespace(cfg={"limit_margin": 0.02}, rollout=lambda q, R, p, q_ref: (Q, np.zeros(n), np.zeros(n))),
        rm=SimpleNamespace(limits=LIMITS, points=SimpleNamespace(group=np.zeros(2, dtype=int)),
                           full_q=lambda Q, finger=0.04: Q, points_world=lambda qf, groups: np.zeros((len(qf), 2, 3))),
        checker=SimpleNamespace(pr=np.full(2, 0.01), attached=None,
                                point_clearance=lambda W, held, unknown: np.ones(W.shape[:2])),
        scene=SimpleNamespace(plane_distance=lambda W: np.ones(W.shape[:2])),
        rb=SimpleNamespace(q=lambda: np.r_[q0, 0.04, -0.04]))
    margins = {"guard": {"arm": 0.01}, "guard_plane": {"arm": 0.005}, "perception": 0.005, "v_min": 0.05,
               "tube0": 0.002, "tube_k": 0.0, "tube_w": 0.0, "w_min": 0.0}
    p = np.array([0.5, 0.0, 0.3]) + np.outer(np.linspace(0.0, 0.1, n), [1.0, 0.0, 0.0])
    return make_arm_check(h, margins, zone)(np.tile(np.eye(3), (n, 1, 1)), p, np.linspace(0.0, 1.0, n), Q)


def test_f5_trace_may_start_from_a_pinned_wrist():
    """J5 0.3 mrad past its limit: the rollout starts 1 mrad inside and leaves the limit at 8 mrad per sample. v8 asks
    2 mrad of the start zone and refuses at s = 0; F5 asks 0.5 mrad and certifies. Beyond the start zone (5 cm) the
    path still needs v8's 30 mrad."""
    leaving = 0.001 + 0.008 * np.arange(11)
    for flags in ((), ("F3",)):
        use(*flags)
        res = _arm_check(-0.0003, leaving)
        assert (res.ok, res.reason, res.at_t, res.detail["joint"]) == (False, "joint_limit", 0.0, 5)
    use("F5")
    assert _arm_check(-0.0003, leaving).ok
    slow = 0.001 + 0.004 * np.arange(11)                 # 21 mrad when it leaves the start zone
    res = _arm_check(-0.0003, slow)
    assert (res.ok, res.reason, res.detail["joint"]) == (False, "joint_limit", 5) and res.at_t == pytest.approx(0.5)


@pytest.mark.parametrize("dip, ok", [(0.0042, True), (0.0035, False)])
def test_f5_start_relief_never_asks_more_than_v8(dip, ok):
    """A 5 mrad start whose path dips by 0.8 or 1.5 mrad: v8 asks 4 mrad of the start zone; the plan's literal
    min(m_lim, L - 0.5 mrad) would ask 4.5 mrad and refuse the 4.2 mrad dip v8 certifies. F5 keeps v8's need there."""
    margins = np.r_[0.005, dip + 0.008 * np.arange(10)]
    for flags in ((), ("F5",)):
        use(*flags)
        res = _arm_check(0.005, margins)
        assert res.ok == ok
        if not ok:
            assert (res.reason, res.detail["joint"]) == ("joint_limit", 5) and res.at_t == pytest.approx(0.1)


UNSAFE = MID.copy()
UNSAFE[4] = LIMITS[4, 1] - 0.05                        # an IK solution 50 mrad from J5's limit (< JOINT_SLACK)


@pytest.mark.parametrize("flags, held, gripper, original, flip", [
    ((), None, "open", "safe", True),                  # v8: every empty-hand transit offers the q7 +- pi wrist
    ((), None, "close", "unsafe", True),
    (("F3",), None, "open", "safe", True),
    (("F5",), None, "open", "safe", False),            # F5: not while the requested wrist has a safe IK
    (("F5",), None, "open", "unsafe", True),           # fallback: open, empty and no IK keeping JOINT_SLACK ...
    (("F5",), None, "open", "none", True),             # ... or no IK at all
    (("F5",), None, "close", "unsafe", False),         # a closed hand never flips
    ((), "mug", "close", "unsafe", False),             # neither does a held object (v8 already)
    (("F5",), "mug", "close", "unsafe", False),
])
def test_f5_flipped_wrist_only_as_fallback(flags, held, gripper, original, flip):
    use(*flags)
    sols = {"safe": MID[None], "unsafe": UNSAFE[None], "none": np.zeros((0, 7))}[original]
    assert np.minimum(UNSAFE - LIMITS[:, 0], LIMITS[:, 1] - UNSAFE).min() < JOINT_SLACK

    def ik(R, p, q7, n_random, finger):
        return sols if np.allclose(R, rig.R) else MID[None]

    rig = TransitRig(held=held, gripper=gripper, opening=0.08 if gripper == "open" else 0.0, ik=ik)
    assert rig.transit()["ok"]
    kinds = {"flip" if np.allclose(e.R, rig.R @ FLIP) else "requested" for e in rig.offered}
    assert kinds == ({"requested", "flip"} if flip else {"requested"})
    assert len(rig.m.h.log.of("v9_f5_flip_fallback")) == (1 if flip and "F5" in flags else 0)


# =================================================================== v9 logging of F3 and F5 (M0 round 3, events only)
def test_f3_relay_log_gives_each_candidates_verdict():
    """v9_f3_relay carries the consuming segment's skills and, per candidate, v8's envelope verdict and the relay's four
    checks (StandoffRelay.verdict); over the 65 v8 hand-overs a contact move_to_pose outside v8's envelope was relayed
    exactly when the four checks and the rotation passed, and verdict() agrees with accepts() on every candidate."""
    checked = 0
    for case in F3_CASES:
        _, _, m3 = _replay_f3(case, "F3")
        (event,) = m3.h.log.of("v9_f3_relay")
        assert event["next_skills"] == [f'{c["profile"]}:{c["skill"]}' for c in case["candidates"]]
        assert [v["candidate"] for v in event["candidates"]] == list(range(len(case["candidates"])))
        relay, p0 = _relay_of(case), np.asarray(case["start_xyz_m"], dtype=float)
        for v, c in zip(event["candidates"], case["candidates"]):
            assert v["relayed"] == (v["candidate"] in event["relayed"])
            if c["profile"] == "contact" and c["skill"] == "move_to_pose" and not v["v8_envelope"]:
                p = np.asarray(c["xyz_m"], dtype=float)
                assert v["accepted"] == relay.accepts(p, p0) == all(
                    v[k] for k in ("span_nominal_ok", "span_total_ok", "axial_ok", "lateral_ok"))
                assert v["relayed"] == (v["accepted"] and v["rotation_ok"])
                checked += 1
            else:
                assert "accepted" not in v and not v["relayed"]
    assert checked == 39  # one per segment: the 38 refused ones and one whose other candidate passed v8's envelope
    cases = {(c["task"], c["step"]): c for c in F3_CASES}
    _, _, m3 = _replay_f3(cases[("ClearOrganicObjectsTask", 2683)], "F3")
    (event,) = m3.h.log.of("v9_f3_relay")
    off = [v for v in event["candidates"] if "accepted" in v]
    assert off and all(not v["lateral_ok"] and v["axial_ok"] for v in off)


def _flip_rig(chosen, fail=None):
    """TransitRig whose requested wrist has only an IK 50 mrad from J5's limit (no safe IK) and whose flipped wrist has a
    safe one; TRACE certifies the first slide end of the `chosen` wrist ("requested" or "flip")."""
    def ik(R, p, q7, n_random, finger):
        return UNSAFE[None] if np.allclose(R, rig.R) else MID[None]

    rig = TransitRig(ik=ik)

    def move(ends, tag, **kwargs):
        rig.tm.last_end = rig.tm.last_standoff = None
        rig.offered = list(ends)
        if fail == "none":
            return None
        if fail == "stage":
            raise StageFailure("trace_conflict")
        want = rig.R @ FLIP if chosen == "flip" else rig.R
        end = next(e for e in ends if e.standoff != 0.0 and np.allclose(e.R, want))
        rig.tm.last_end, rig.tm.last_standoff = end, rig.standoff
        if fail == "guard":
            raise StageFailure("guard_stop")
        rig.pose[:] = [end.R.copy(), end.p - rig.standoff * end.approach]
        return SimpleNamespace(status="done")

    rig.tm.move = move
    return rig


@pytest.mark.parametrize("chosen, fail, outcome", [
    ("flip", None, (True, True, "arrived")),
    ("requested", None, (False, False, "arrived")),
    ("flip", "guard", (True, False, "guard_stop")),
    ("flip", "none", (False, False, "no_path")),
    ("flip", "stage", (False, False, "trace_conflict")),
])
def test_f5_flip_log_has_both_ik_margins_and_the_outcome(chosen, fail, outcome):
    use("F5")
    rig = _flip_rig(chosen, fail)
    out = rig.transit()
    assert out["ok"] == (fail is None)
    (event,) = rig.m.h.log.of("v9_f5_flip_fallback")
    unsafe_margin = float(np.minimum(UNSAFE - LIMITS[:, 0], LIMITS[:, 1] - UNSAFE).min())
    assert event["candidate"] == 0 and "R" not in event
    assert event["original_ik_margin_rad"] == pytest.approx(unsafe_margin) and unsafe_margin < JOINT_SLACK
    assert event["flipped_ik_margin_rad"] == pytest.approx(gap(MID).min()) and event["flipped_safe_ik"]
    assert event["flipped_ik"] is True
    certified, arrived, result = outcome
    assert (event["certified"], event["executed"], event["arrived"], event["transit_result"]) == (
        certified, certified, arrived, result)


def test_f5_flip_comes_after_every_upright_end():
    """F5.2 (Rev 6.3; post-freeze smoke Keyboard 706): candidate 0's requested wrist has no IK keeping JOINT_SLACK,
    candidate 1's has one. Every upright end of both candidates is offered before candidate 0's flipped wrist, so a
    TRACE that passes over ends without a safe posture (first reachable end) takes candidate 1 upright; the flip is
    still offered (open, empty hand) and logged as not taken. v8 offers both wrists of each candidate in turn and takes
    candidate 0's flipped wrist."""
    yaw = 0.2
    q1 = (Rotation.from_rotvec([0.0, 0.0, yaw]) * Rotation.from_quat([1.0, 0.0, 0.0, 0.0])).as_quat()    # xyzw
    q1 = [q1[3], q1[0], q1[1], q1[2]]                                     # candidate 1: HAND_DOWN yawed 0.2 rad

    def run(*flags):
        use(*flags)

        def ik(R, p, q7, n_random, finger):
            return UNSAFE[None] if np.allclose(R, rig.R) else MID[None]

        rig = TransitRig(ik=ik)

        def move(ends, tag, **kwargs):     # first slide end whose IK seed keeps JOINT_SLACK
            rig.offered = list(ends)
            end = next(e for e in ends if e.standoff != 0.0 and gap(e.q).min() >= JOINT_SLACK)
            rig.tm.last_end, rig.tm.last_standoff = end, rig.standoff
            rig.pose[:] = [end.R.copy(), end.p - rig.standoff * end.approach]
            return SimpleNamespace(status="done")
        rig.tm.move = move
        cands = [{"skill": "move_to_pose", "xyz_m": list(END), "quaternion_wxyz": HAND_DOWN, "profile": "transit",
                  "gripper": "keep"},
                 {"skill": "move_to_pose", "xyz_m": list(END + [0.005, 0.0, 0.0]), "quaternion_wxyz": q1,
                  "profile": "transit", "gripper": "keep"}]
        out = rig.m.execute({"candidates": cands, "object": None})
        kinds = [(e.v3_index, "flip" if not any(np.allclose(e.R, r) for r in (rig.R, R1)) else "up")
                 for e in rig.offered]
        return out, kinds, rig

    R1 = quat_wxyz_to_mat(np.asarray(q1)) @ HAND_TO_SITE
    out, kinds, rig = run("F5")
    assert kinds == [(0, "up"), (0, "up"), (1, "up"), (1, "up"), (0, "flip"), (0, "flip")]
    assert out["ok"] and out["candidate"] == 1 and np.allclose(rig.pose[0], R1)      # upright: the camera stays up
    (event,) = rig.m.h.log.of("v9_f5_flip_fallback")
    assert (event["candidate"], event["upright_ends_before"], event["certified"], event["arrived"]) == (0, 4, False,
                                                                                                        False)
    assert event["original_ik_margin_rad"] < JOINT_SLACK <= event["flipped_ik_margin_rad"]
    out, kinds, rig = run()                                               # v8 order, unchanged
    assert kinds == [(0, "up"), (0, "up"), (0, "flip"), (0, "flip"), (1, "up"), (1, "up"), (1, "flip"), (1, "flip")]
    assert out["ok"] and out["candidate"] == 0 and np.allclose(rig.pose[0], rig.R @ FLIP)
    assert not rig.m.h.log.of("v9_f5_flip_fallback")


def test_f5_flip_log_with_no_ik_for_either_wrist():
    use("F5")
    rig = TransitRig(ik=lambda R, p, q7, n_random, finger: np.zeros((0, 7)))
    assert rig.transit()["ok"]
    (event,) = rig.m.h.log.of("v9_f5_flip_fallback")
    assert event["original_ik_margin_rad"] is None and event["flipped_ik_margin_rad"] is None
    assert event["flipped_safe_ik"] is False and event["flipped_ik"] is False and event["certified"] is False


# ================================================= F5 round 3: release noise floor on a PD plant (tests/limit_plant.py)
STRICT_F5 = dataclasses.replace(config.P_F5, release_floor_rad=0.0)   # the round-2 rule (gap > prev_gap), for contrast


def _plant_push(monkeypatch, flags, strict=False, **plant):
    """The real _contact on panda_joint5 of a PD drive pinned 0.3 mrad past its stop (limit_plant.J5Plant), a 2 cm move
    that needs no J5 motion. strict=True runs F5 with the round-2 release (no floor)."""
    use(*flags)
    if strict:
        monkeypatch.setattr(limit_escape.released, "__defaults__", (STRICT_F5,))
    pl = limit_plant.J5Plant(LIMITS, _pinned(), **plant)
    arm = ScriptedArm(pl.reading(), pl.advance)
    m = contact_rig(arm, limit_plant.model(LIMITS))
    return _push(arm, m), arm, m


def _gains(m):
    return [e["margin_rad"][0] - e["previous_margin_rad"][0] for e in m.h.log.of("v9_f5_release")]


@pytest.mark.parametrize("dead_zone", [0.0, 0.0026, 0.006, 0.0075])
def test_f5_bias_frees_a_pd_dead_zone_with_the_noise_floor(monkeypatch, dead_zone):
    """(i)+(ii): a PD dead zone (Coulomb friction) at J5's stop. v8 stops on the first step (the DLS hold target sits
    1.3 mrad inside; one PD step leaves J5 inside v8's 1 mrad zone). F5 with the floor arrives exactly as the strict
    rule does: every release it grants gains more than the floor (0.26 mrad at dz 7.5), and J5 ends > 1 mrad clear.
    v8's 12 dead-zone steps had commands 0-2.6 mrad inside."""
    (ok, why, detail), arm, m = _plant_push(monkeypatch, (), dead_zone=dead_zone)
    assert (ok, why, detail["joint"], arm.steps) == (False, "joint_limit", 5, 1)
    (ok, why, _), arm, m = _plant_push(monkeypatch, ("F5",), dead_zone=dead_zone)
    assert (ok, why) == (True, "arrived") and arm.margins[-1][4] > 0.001
    assert all(g > config.P_F5.release_floor_rad for g in _gains(m))
    (ok_s, why_s, _), arm_s, m_s = _plant_push(monkeypatch, ("F5",), strict=True, dead_zone=dead_zone)
    assert (ok_s, why_s) == (ok, why) and np.array_equal(arm_s.margins, arm.margins)


@pytest.mark.parametrize("dead_zone, strict_j5_mrad", [(0.0085, (0.0, 1.0)), (0.009, (-0.3, 0.0))])
def test_f5_floor_stops_where_the_bias_cannot_free_the_joint(monkeypatch, dead_zone, strict_j5_mrad):
    """Dead zone >= 8 mrad: the 8 mrad bias + 1 mrad clip cannot take J5 out of v8's 1 mrad zone (asymptote 9 mrad -
    dz). The floor ends the segment with v8's joint_limit result once J5's per-step gain falls below 0.1 mrad; the
    strict rule released every creeping step and "arrived" with J5 still in the zone (dz 9: still past the limit)."""
    (ok, why, detail), arm, m = _plant_push(monkeypatch, ("F5",), dead_zone=dead_zone)
    assert (ok, why, detail["joint"]) == (False, "joint_limit", 5) and set(detail) == {"joint", "q", "margin_rad"}
    assert arm.steps <= 4 and all(g > config.P_F5.release_floor_rad for g in _gains(m))
    (ok, why, _), arm, m = _plant_push(monkeypatch, ("F5",), strict=True, dead_zone=dead_zone)
    lo, hi = strict_j5_mrad
    assert (ok, why) == (True, "arrived") and lo < 1e3 * arm.margins[-1][4] < hi
    assert min(_gains(m)) < config.P_F5.release_floor_rad


@pytest.mark.parametrize("plant", [dict(load=12.0, jitter=2.5e-5), dict(load=12.0, creep=1e-5),
                                   dict(load=12.0, creep=5e-5)], ids=["jitter25urad", "creep10urad", "creep50urad"])
def test_f5_load_held_wrist_stops_on_the_first_biased_step_as_v8(monkeypatch, plant):
    """(iii): J5 held at its stop by an external load the bias cannot beat (12 N*m > kp * 9.3 mrad), read with a
    +-25 urad jitter (the first step reads as a 50 urad gain, the settled-noise max is 50 urad) or giving way by 10-50
    urad per step. With the floor the first biased step is not released: the segment ends on it with v8's own
    joint_limit result (same step count and dict as v8), so the bias never runs two steps without gain. The strict
    rule released the noise (2 steps) or every creeping step (the move "arrived" with J5 past its limit)."""
    (ok, why, v8_detail), arm, _ = _plant_push(monkeypatch, (), **plant)
    assert (ok, why, arm.steps) == (False, "joint_limit", 1)
    (ok, why, detail), arm, m = _plant_push(monkeypatch, ("F5",), **plant)
    assert (ok, why, arm.steps, detail) == (False, "joint_limit", 1, v8_detail)
    assert len(m.h.log.of("v9_f5_escape_bias")) == 1 and not m.h.log.of("v9_f5_release")
    (ok, why, _), arm, m = _plant_push(monkeypatch, ("F5",), strict=True, **plant)
    assert arm.steps >= 2 and m.h.log.of("v9_f5_release") and max(_gains(m)) < config.P_F5.release_floor_rad
    if "creep" in plant:
        assert (ok, why) == (True, "arrived") and all(mg[4] < 0.0 for mg in arm.margins)
