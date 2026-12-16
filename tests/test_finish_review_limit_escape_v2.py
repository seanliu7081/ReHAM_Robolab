"""v9 P2 finish_review and F6 limit_escape_v2 (analysis/reham_p1p2_20261211). No simulator, no model calls.

P2: the whole held object's lowest point (attached payload model + the RGB-D cluster at the pads, grown with a wider
link) for a closed hand that holds something, a clear-view retract of an open hand before the settle hold of a
tentative finish (orientation given, every decision logged, skipped when observed surface lies between the open pads),
the settle review's structured checklist and a lift rule scoped to objects the task leaves lifted or held (Stage-1
verification B2-B4, analysis/reham_p1p2_20261211/stage1/verify/VERIFY.md); the audit accepts the retract between a
finish and its settle hold.
F6: the 2-15 mrad band F5 leaves alone (inward brake target, orientation release of move_relative with a null
quaternion), TRACE's de-stacked 14 mrad joint margin with a monotonic retreat, and the payload cache across camera
occlusion.

Every change sits behind config.on("finish_review") / config.on("limit_escape_v2"); neither is in a preset.
"""
from __future__ import annotations

from collections import deque
import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from reham_robolab import config, limit_escape, protocol, reham
from reham_robolab.body import make_arm_check
from reham_robolab.geometry import rot_err, rotvec_to_mat
from reham_robolab.motion import Attached
from reham_robolab.protocol import HAND_TO_SITE, ReHAMProtocol, validate_contract
from reham_robolab.reham import FINISH_CHECKLIST, ReHAMMotion
from test_standoff_and_limits import LIMITS, MID, Log, ScriptedArm, contact_rig, gap
from test_thin_attach import EMPTY, R_TOP, THIN, _ThinScene, rim

ROOT = Path(__file__).resolve().parents[1]
P1_ON = "F0,F1,F2,F3,F4,F5,P1,T1"          # the `full` preset before P2 joined it (2026-12-11), as --features
STAGE1 = P1_ON + ",P2,F6"
FULL_HASH = "a02301a8"                     # `full` = F0-F5, P1, P2, T1 (P2 joined 2026-12-11)


def use(flags):
    if flags:
        config.configure("v9", flags)
    else:
        config.reset()


# ================================================================================================ switches
def test_new_switches_are_outside_every_preset_and_keep_every_preset_hash():
    """F6 and T2 stay outside every preset; P2 joined `full` on 2026-12-11 (user approval after Stage 2 and the
    P2-2/P2-3/P2-4 fixes), so only `full`'s hash moved: the pre-P2 `full` set keeps befbab08."""
    hashes = {}
    for mode in ("baseline", "execution", "full"):
        config.configure(*config.resolve_cli(mode=mode))
        hashes[mode] = config.params_hash()[:8]
        assert not {"F6", "T2"} & set(config.flags()) and not {"F6", "T2"} & set(config.params())
        assert ("P2" in config.flags()) == ("P2" in config.params()) == (mode == "full")
    assert hashes == {"baseline": "32bbca9e", "execution": "32bbca9e", "full": FULL_HASH}
    config.configure("v9", P1_ON)
    assert config.params_hash()[:8] == "befbab08"
    ver, flags = config.resolve_cli(features="finish_review,limit_escape_v2")
    assert (ver, flags) == ("v9", frozenset({"P2", "F6"}))
    config.configure(ver, flags)
    assert config.on("finish_review") and config.on("limit_escape_v2") and config.mode_name() == "custom"
    assert config.params()["P2"]["lift_clear_m"] == 0.12 and config.params()["F6"]["band_rad"] == 0.015
    config.configure(*config.resolve_cli(features=",".join(config.FEATURE_NAMES[f] for f in STAGE1.split(","))))
    assert config.feature_names()[-4:] == ("limit_escape_v2", "protocol_feedback", "finish_review", "trace_search")
    assert set(config.params()) == {"F0", "F1", "F2", "F3", "F4", "F5", "P1", "T1", "P2", "F6"}
    assert config.resolve_cli(features="trace_margins") == ("v9", frozenset({"T2"}))   # implemented, not in a preset


def test_prompt_addenda_only_behind_their_switches():
    base = protocol.instructions()
    use(P1_ON)
    full = protocol.instructions()
    assert full == protocol.INSTRUCTIONS + protocol.FEEDBACK_ADDENDUM and base == protocol.INSTRUCTIONS
    use(P1_ON + ",P2")
    assert protocol.instructions() == full + protocol.FINISH_REVIEW_ADDENDUM
    use(P1_ON + ",F6")
    assert protocol.instructions() == full + protocol.LIMIT_ESCAPE_V2_ADDENDUM
    use(STAGE1)
    text = protocol.instructions()
    assert text == full + protocol.FINISH_REVIEW_ADDENDUM + protocol.LIMIT_ESCAPE_V2_ADDENDUM
    addendum = protocol.FINISH_REVIEW_ADDENDUM
    assert ">= 0.12 m" in addendum and "0.11 m" in addendum and "0.20 m" in addendum and "0.06 m" in addendum
    # Stage-1 verification B2: the lift rule is scoped to an end state that leaves the object lifted or held
    assert "end state has an object lifted or held up" in addendum
    assert "only carries an object to another place needs only the clearance of its route" in addendum
    assert "observed surface lies between the open pads" in addendum and "orientation\nkept" in addendum
    assert "lifted or held has its whole lowest point >= 0.12 m" in " ".join(FINISH_CHECKLIST)
    assert "no view shows now" in FINISH_CHECKLIST[0]
    # Stage-1b verification P2-4: counted goals ("put three fruits on the plate") are complete with that many in place
    assert "when the task gives a number, that many are in it" in FINISH_CHECKLIST[0]
    assert "when the task gives a number, that many are in it" in " ".join(addendum.split())
    # general physical rules only: no task names, no simulator success notions
    lowered = (protocol.FINISH_REVIEW_ADDENDUM + protocol.LIMIT_ESCAPE_V2_ADDENDUM + " ".join(FINISH_CHECKLIST)).lower()
    assert not any(word in lowered for word in ("task_success", "score", "success", "subtask", "robolab", "predicate"))


def test_p2_addendum_numbers_come_from_the_frozen_params():
    other = dataclasses.replace(config.P_FINISH_REVIEW, lift_clear_m=0.2, retract_m=0.09, retract_low_m=0.25,
                                retract_near_m=0.05)
    text = protocol._finish_review_addendum(other)
    assert ">= 0.20 m" in text and "0.09 m" in text and "below 0.25 m" in text and "within 0.05 m" in text
    assert protocol._finish_review_addendum(config.P_FINISH_REVIEW) == protocol.FINISH_REVIEW_ADDENDUM


# ================================================================================ P2: whole-object lowest point
def test_p2_whole_object_lowest_point_joins_a_body_below_a_gap_the_pad_cluster_misses():
    """A held part (z_site -10..+30 mm) and, 10 mm further down, the body it carries (+40..+90 mm): v8's 8 mm pad
    cluster stops at the gap (P1's lowest_point_between_pads is the part's end), P2's 12 mm cluster reaches the body."""
    use(STAGE1)
    part, body = rim(top=-0.010, height=0.040), rim(top=0.040, height=0.050)
    scene = _ThinScene(THIN, [part, body])
    scene.observe()
    m, h = scene.motion, scene.h
    pads = m.held_heights()["lowest_point_between_pads"]
    whole = m.held_object_lowest()
    assert pads == pytest.approx(scene.pose[2] - 0.030 - h.visual_table_z, abs=0.006)
    assert whole == pytest.approx(scene.pose[2] - 0.090 - h.visual_table_z, abs=0.006) and whole < pads - 0.04
    scene.walls = [part]
    scene.observe()
    assert m.held_object_lowest() == pytest.approx(pads, abs=0.005)


def test_p2_whole_object_lowest_point_includes_the_attached_model_and_is_none_without_points():
    use(STAGE1)
    scene = _ThinScene(THIN, [])
    scene.observe()
    m, h = scene.motion, scene.h
    assert m.held_object_lowest() is None
    local = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.15]])  # 15 cm down the approach axis (top-down: world down)
    h.checker.attached = Attached(1, local, 0.0, local, np.array([0.0, 0.0, -1.0]))
    assert m.held_object_lowest() == pytest.approx(scene.pose[2] - 0.15 - h.visual_table_z, abs=1e-6)
    m.frames = ()
    assert m.held_object_lowest() == pytest.approx(scene.pose[2] - 0.15 - h.visual_table_z, abs=1e-6)


def test_p2_settle_review_field_only_with_the_gripper_closed_on_something():
    motion = SimpleNamespace(gripper_command="open", held_object_lowest=lambda: 0.08, holds_object=lambda: True)
    assert reham._settle_review_p2(motion) == {}
    motion.gripper_command = "close"
    assert reham._settle_review_p2(motion) == {"held_object_lowest_z_above_table_m": 0.08}
    motion.holds_object = lambda: False      # grip_lost or an empty close: a nearby object is not a held one
    assert reham._settle_review_p2(motion) == {}


@pytest.mark.parametrize("opening, held, thin_attached, run_certified, holds", [
    (EMPTY, None, False, None, False),        # empty close: the finger on its closed stop
    (THIN, None, False, False, False),        # a thin close that never certified (F4: not a hold)
    (THIN, None, True, None, True),           # certified thin attach
    (THIN, None, False, True, True),          # a HoldRun that has certified
    (0.0021, None, False, None, True),        # fingers stopped above the 2 mm shut gap: something is between them
    (EMPTY, 1, False, None, True),            # attached payload
])
def test_p2_holds_object_reads_only_proprioception_and_the_attach_state(opening, held, thin_attached, run_certified,
                                                                         holds):
    use(STAGE1)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.h, m.rb = SimpleNamespace(held=held), SimpleNamespace(finger_opening=lambda: opening)
    if thin_attached:
        m._thin_attached = True
    if run_certified is not None:
        m._thin_run = SimpleNamespace(certified=run_certified)
    assert m.holds_object() is holds


# ============================================================================ P2: clear-view retract on a finish
class _RetractRig:
    """ReHAMMotion with an open empty hand `height` above the visual table and observed surface `distance` away;
    _contact is replaced by a stub that rises the hand by `rise` in `steps` steps and returns `result`."""

    def __init__(self, height, distance, opening=0.0847, rise=0.11, steps=24, result=(True, "arrived", {}), slab=0):
        self.pose = np.array([0.45, 0.0, 0.10 + height])
        m = self.m = ReHAMMotion.__new__(ReHAMMotion)
        m.rb = SimpleNamespace(steps=100, eef_pose=lambda: (R_TOP.copy(), self.pose.copy()),
                               finger_opening=lambda: opening)
        m.h = SimpleNamespace(held=None, visual_table_z=0.10, log=Log())
        m.bridge = SimpleNamespace(hand_to_site=HAND_TO_SITE.copy())
        m.gripper_command = "open"
        m._hand_scene_distance = lambda R, p: distance
        self.slab_calls = []

        def slab_points(R, p, opening_):
            self.slab_calls.append(opening_)
            return np.zeros((slab, 3))

        m._pad_slab_points = slab_points
        self.calls = []

        def contact(candidate, R, p, name):
            self.calls.append((candidate, R.copy(), np.asarray(p, float).copy(), name))
            m.rb.steps += steps
            self.pose[2] += rise
            return result

        m._contact = contact


@pytest.mark.parametrize("height, distance, retracts", [
    (0.12, 0.50, True),       # low
    (0.30, 0.03, True),       # near observed surface (e.g. a bin wall)
    (0.30, 0.50, False),      # high and clear: nothing to do; the decision is logged (Stage-1 verification B4)
])
def test_p2_retract_only_when_the_open_hand_is_low_or_near(height, distance, retracts):
    use(STAGE1)
    rig = _RetractRig(height, distance, slab=4)   # 4 < slab_min_points: stray points, not an object between the pads
    out = rig.m.clear_view_retract(steps_left=500)
    if not retracts:
        assert out is None and not rig.calls and not rig.slab_calls and not rig.m.h.log.of("v9_p2_retract_start")
        (event,) = rig.m.h.log.of("v9_p2_clear_view_retract")
        assert event == {"skipped": "high_clear", "height_m": height, "surface_distance_m": distance}
        return
    (candidate, R, p, name), = rig.calls
    q = candidate.pop("quaternion_wxyz")
    assert candidate == {"skill": "move_relative", "profile": "contact", "gripper": "keep", "xyz_m": [0.0, 0.0, 0.11]}
    # the current hand orientation, given explicitly (B3): the bridge maps it back to the current grip-site rotation,
    # so F6's orientation release (null quaternions only) cannot turn the open hand
    assert len(q) == 4 and all(isinstance(x, float) for x in q)
    assert np.allclose(ReHAMProtocol.site_rotation(rig.m.bridge, q), R_TOP, atol=1e-9)
    assert np.allclose(R, R_TOP) and p == pytest.approx([0.45, 0.0, 0.10 + height + 0.11]) and name is None
    assert out == {"rise_m": 0.11, "steps": 24, "result": "arrived"} and rig.slab_calls == [0.0847]
    (start,), (end,) = rig.m.h.log.of("v9_p2_retract_start"), rig.m.h.log.of("v9_p2_clear_view_retract")
    assert start["requested_m"] == 0.11 and start["slab_points"] == 4 and end["steps"] == 24 and end["ok"] is True


def test_p2_retract_reports_a_guard_stop_and_never_runs_for_a_closed_or_holding_hand():
    use(STAGE1)
    rig = _RetractRig(0.05, 0.02, rise=0.031, steps=9, result=(False, "obstacle_clearance", {"body": "arm"}))
    assert rig.m.clear_view_retract(steps_left=500) == {"rise_m": 0.031, "steps": 9, "result": "obstacle_clearance"}
    for command, held in (("close", None), ("open", 1)):
        rig = _RetractRig(0.05, 0.02)
        rig.m.gripper_command, rig.m.h.held = command, held
        assert rig.m.clear_view_retract(steps_left=500) is None and not rig.calls and not rig.slab_calls
        (event,) = rig.m.h.log.of("v9_p2_clear_view_retract")
        assert event == {"skipped": "not_open_empty", "gripper": command, "holding": held is not None}


@pytest.mark.parametrize("kwargs, opening, slab, why, slab_points", [
    (dict(steps_left=500, release_settled=False), 0.0847, 9, "release_unsettled", None),
    (dict(steps_left=500), 0.05, 9, "fingers_not_open", None),
    (dict(steps_left=500), 0.0847, 5, "object_between_pads", 5),     # B3: an object wedged between the open pads
    (dict(steps_left=500), 0.0847, 30, "object_between_pads", 30),
    (dict(steps_left=119), 0.0847, 0, "step_budget", 0),    # P2-2: 30 settle + 90 rise steps (live rise: 65)
])
def test_p2_retract_is_skipped_when_rising_could_drag_or_the_budget_is_short(kwargs, opening, slab, why, slab_points):
    use(STAGE1)
    rig = _RetractRig(0.05, 0.02, opening=opening, slab=slab)
    assert rig.m.clear_view_retract(**kwargs) == {"skipped": why} and not rig.calls
    (event,) = rig.m.h.log.of("v9_p2_clear_view_retract")
    assert event["skipped"] == why and event["slab_points"] == slab_points
    assert not rig.m.h.log.of("v9_p2_retract_start")


def test_p2_retract_budget_covers_the_live_rise_and_the_settle_hold():
    """Stage-1b verification P2-2: the live rise took 65 steps, and the budget of 60 could cut the 30-step settle hold
    short, leaving the finish final without its review. Now the rise needs FINISH_SETTLE_STEPS + 90 steps left."""
    use(STAGE1)
    from reham_robolab.reham import FINISH_SETTLE_STEPS
    assert config.P_FINISH_REVIEW.retract_steps_left >= 65 + 20
    rig = _RetractRig(0.05, 0.02, opening=0.0847, slab=0)
    budget = FINISH_SETTLE_STEPS + config.P_FINISH_REVIEW.retract_steps_left
    assert rig.m.clear_view_retract(steps_left=budget) == {"rise_m": 0.11, "steps": 24, "result": "arrived"}
    rig = _RetractRig(0.05, 0.02, opening=0.0847, slab=0)
    assert rig.m.clear_view_retract(steps_left=budget - 1) == {"skipped": "step_budget"} and not rig.calls


def _open_slab_scene(walls):
    """_ThinScene with the hand open (P2's retract_open_min_m < 84.7 mm) and its pads left out of the renders (the robot
    mask removes them anyway; here they would only hide the slab from these closing-axis cameras)."""
    scene = _ThinScene(0.0847, walls)
    scene.pads = lambda: []
    scene.motion.gripper_command = "open"
    scene.observe()
    return scene


@pytest.mark.parametrize("wall, wedged", [
    ((-0.020, 0.020, -0.030, 0.030, -0.010, 0.030), True),     # a can wedged between the open pads
    ((-0.020, 0.020, -0.030, 0.030, 0.030, 0.060), False),     # beyond the fingertips (pad_z 19 mm + 4 mm)
    ((0.050, 0.055, -0.040, 0.040, -0.020, 0.030), False),     # a wall outside the +x pad
    ((-0.020, 0.020, 0.020, 0.050, -0.010, 0.030), False),     # beside the pads along y (pad_y 11 mm + 4 mm)
])
def test_p2_pad_slab_points_see_an_object_between_the_open_pads(wall, wedged):
    use(STAGE1)
    scene = _open_slab_scene([wall])
    m = scene.motion
    R, p = m.rb.eef_pose()
    n = len(m._pad_slab_points(R, p, 0.0847))
    assert (n >= config.P_FINISH_REVIEW.slab_min_points) is wedged and (wedged or n == 0)


def test_p2_pad_slab_points_empty_scene_and_no_frames():
    use(STAGE1)
    scene = _open_slab_scene([])
    m = scene.motion
    R, p = m.rb.eef_pose()
    assert len(m._pad_slab_points(R, p, 0.0847)) == 0
    m.frames = ()
    assert len(m._pad_slab_points(R, p, 0.0847)) == 0


@pytest.fixture
def episode(monkeypatch):
    """run_reham with a scripted agent (test_finish_settle_review's fixture) and a motion whose clear-view retract
    advances the robot by 20 steps."""
    rb = SimpleNamespace(steps=0, max_steps=400, model=Mock(), finger_opening=lambda: .08)

    def hold(steps):
        rb.steps += steps
        return steps

    rb.step_hold = Mock(side_effect=hold)
    h = SimpleNamespace(rb=rb, astra=SimpleNamespace(calls=[]), log=Log(), scene=object(), log_images=False,
                        max_wall_s=None, elapsed=lambda: 0., timing={}, ledger=[], finished=False)
    h.capture_triplet = lambda: tuple(SimpleNamespace(step=rb.steps, rgb=(view, rb.steps))
                                      for view in ("left", "right", "wrist"))
    statuses = []

    def request(protocol_, left, right, wrist, context):
        h.astra.calls.append(context)
        status = statuses.pop(0)
        segments = []
        if status == "execute":
            segments = [{"object": None, "checkpoint": None, "candidates": [{"skill": "wait", "steps": 1}]}]
        return validate_contract(dict(status=status, why="review", obstacle_map=None, segments=segments,
                                      measurements=[]))

    def retract(steps_left, release_settled=True):
        rb.steps += 20
        return {"rise_m": 0.11, "steps": 20, "result": "arrived"}

    motion = Mock(gripper_command="open", clear_view_retract=Mock(side_effect=retract),
                  held_object_lowest=Mock(return_value=0.13), held_heights=Mock(return_value={"grip_site": 0.3}),
                  holds_object=Mock(return_value=True), settle_hold=Mock(side_effect=lambda n: (rb.step_hold(n), None)))
    monkeypatch.setattr(reham, "ReHAMMotion", lambda *args: motion)
    monkeypatch.setattr(reham.ReHAMProtocol, "request", request)
    monkeypatch.setattr(reham.ReHAMProtocol, "measured_pose", lambda self: [])
    return h, statuses, motion


def test_p2_finish_retracts_then_settles_then_reviews_with_the_checklist(episode):
    use(STAGE1)
    h, statuses, motion = episode
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    motion.clear_view_retract.assert_called_once_with(400, True)
    motion.settle_hold.assert_called_once_with(30)   # P2-3: the hold reads the fingers (see the thin-hold tests below)
    assert h.rb.step_hold.call_args_list == [call(30)] and h.rb.steps == 50
    assert "thin_grip_lost_during_hold" not in h.astra.calls[1]["feedback"]
    review = h.astra.calls[1]["feedback"]
    assert review["reason"] == "finish_settle_review" and review["held_steps"] == 30
    assert review["clear_view_retract"] == {"rise_m": 0.11, "steps": 20, "result": "arrived"}
    assert review["checklist"] == list(FINISH_CHECKLIST)
    assert "held_object_lowest_z_above_table_m" not in review  # open hand
    (logged,) = h.log.of("v3_finish_settle_review")
    assert logged["feedback"] == {k: v for k, v in review.items()}


def test_p2_settle_review_of_a_closed_hand_adds_the_whole_object_height(episode):
    use(STAGE1)
    h, statuses, motion = episode
    motion.gripper_command = "close"
    motion.clear_view_retract.side_effect = lambda steps_left, release_settled=True: None
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    review = h.astra.calls[1]["feedback"]
    assert review["held_object_lowest_z_above_table_m"] == 0.13
    assert review["held_heights_above_table_m"] == {"grip_site": 0.3} and "clear_view_retract" not in review
    (extra,) = h.log.of("v9_p1_settle_review")
    assert extra == {"held_heights_above_table_m": {"grip_site": 0.3}, "held_object_lowest_z_above_table_m": 0.13}


def test_p2_settle_review_of_a_closed_empty_hand_has_no_object_height(episode):
    use(STAGE1)
    h, statuses, motion = episode
    motion.gripper_command = "close"
    motion.holds_object.return_value = False
    motion.clear_view_retract.side_effect = lambda steps_left, release_settled=True: None
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    review = h.astra.calls[1]["feedback"]
    assert "held_object_lowest_z_above_table_m" not in review and review["held_heights_above_table_m"]
    motion.held_object_lowest.assert_not_called()


@pytest.mark.parametrize("flags", [None, P1_ON, P1_ON + ",F6"])
def test_p2_off_finish_flow_is_unchanged(episode, flags):
    use(flags)
    h, statuses, motion = episode
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    motion.clear_view_retract.assert_not_called()
    motion.settle_hold.assert_not_called()
    assert h.rb.step_hold.call_args_list == [call(30)]
    review = h.astra.calls[1]["feedback"]
    assert "checklist" not in review and "clear_view_retract" not in review
    assert "thin_grip_lost_during_hold" not in review
    assert "held_object_lowest_z_above_table_m" not in review and h.rb.steps == 30


def test_p2_retract_that_ends_the_budget_finishes(episode):
    use(STAGE1)
    h, statuses, motion = episode
    h.rb.max_steps = 20
    statuses.append("finish")
    assert reham.run_reham(h) == "finished" and h.finished
    h.rb.step_hold.assert_not_called()


def test_p2_settle_review_reports_a_thin_grip_lost_during_the_hold(episode):
    use(STAGE1)
    h, statuses, motion = episode
    motion.gripper_command = "close"
    motion.holds_object.return_value = False   # the release detached the hold
    motion.clear_view_retract.side_effect = lambda steps_left, release_settled=True: None
    motion.settle_hold.side_effect = lambda n: (h.rb.step_hold(n), {"measured_gap_mm": 1.55, "hold_step": 15})
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    review = h.astra.calls[1]["feedback"]
    assert review["thin_grip_lost_during_hold"] == {"measured_gap_mm": 1.55, "hold_step": 15}
    assert review["held_steps"] == 30 and "held_object_lowest_z_above_table_m" not in review
    motion.held_object_lowest.assert_not_called()


# ======================================================= P2-3: a thin hold that slips during the finish settle hold
def _thin_hold(flags):
    """test_thin_attach's certified thin rim hold (lifted 12 mm, attached), with a robot whose step_hold advances the
    step counter and reads the next scripted finger opening per step (the last opening stays)."""
    use(flags)
    scene = _ThinScene(THIN, [rim()])
    scene.lift(0.012)
    scene.observe()
    m, h = scene.motion, scene.h
    assert m._attach("white mug") and h.held == 1 and m._thin_attached and m.holds_object()
    script = []

    def step_hold(n):
        done = 0
        for _ in range(n):
            if h.rb.steps >= h.rb.max_steps:
                break
            h.rb.steps += 1
            done += 1
            if script:
                scene.opening = script.pop(0)
        return done

    h.rb.step_hold, h.rb.max_steps = step_hold, h.rb.steps + 1000
    return scene, script


@pytest.mark.parametrize("flags", ["F4,P2", P1_ON + ",P2", STAGE1])
def test_p2_3_a_thin_hold_that_slips_during_the_settle_hold_is_released_before_the_review(flags):
    scene, script = _thin_hold(flags)
    m, h = scene.motion, scene.h
    start = h.rb.steps
    script.extend([THIN] * 10 + [EMPTY] * 20)   # the rim slips out after 10 hold steps: the fingers close on their stop
    held, lost = m.settle_hold(30)
    assert held == 30 and h.rb.steps == start + 30            # the hold itself is unchanged: 30 latched steps
    assert lost == {"measured_gap_mm": round(1e3 * EMPTY, 2), "hold_step": 15}   # F4's fifth reading on the stop
    assert h.held is None and h.checker.attached is None and not m._thin_attached and scene.flags == [True, False]
    (release,) = scene.named("v9_f4_thin_release")
    assert release == {"gap_mm": round(1e3 * EMPTY, 4), "readings": 5, "during": "finish_settle_hold"}
    # the settled review no longer reports the lost rim as held at the hand
    assert not m.holds_object() and reham._settle_review_p2(m) == {}


def test_p2_3_without_the_hold_readings_the_slipped_hold_was_reported_lifted():
    """The Stage-1b defect (P2-3) the fix closes: a bare rb.step_hold feeds no reading to the release rule."""
    scene, script = _thin_hold(STAGE1)
    m, h = scene.motion, scene.h
    script.extend([THIN] * 10 + [EMPTY] * 20)
    assert h.rb.step_hold(30) == 30
    assert h.held == 1 and m._thin_attached and m.holds_object()
    assert "held_object_lowest_z_above_table_m" in reham._settle_review_p2(m)


def test_p2_3_a_thin_hold_that_stays_is_kept_and_the_release_needs_five_consecutive_readings():
    scene, script = _thin_hold(STAGE1)
    m, h = scene.motion, scene.h
    script.extend([EMPTY] * 4 + [THIN] + [EMPTY] * 4 + [THIN] * 21)   # two stop runs of 4 readings, a pinch between
    assert m.settle_hold(30) == (30, None)
    assert h.held == 1 and m._thin_attached and m.holds_object() and not scene.named("v9_f4_thin_release")
    out = reham._settle_review_p2(m)
    assert set(out) == {"held_object_lowest_z_above_table_m"} and out["held_object_lowest_z_above_table_m"] is not None


def test_p2_3_settle_hold_stops_at_the_episode_budget_and_leaves_other_holds_to_the_frame_rule():
    scene, script = _thin_hold(STAGE1)
    m, h = scene.motion, scene.h
    h.rb.max_steps = h.rb.steps + 12
    script.extend([EMPTY] * 30)
    held, lost = m.settle_hold(30)
    assert held == 12 and lost == {"measured_gap_mm": round(1e3 * EMPTY, 2), "hold_step": 5}
    # a hand without a thin attach: the hold reads nothing (observe()'s <= 2 mm rule handles v8 holds on new frames)
    scene, script = _thin_hold(STAGE1)
    m = scene.motion
    m._thin_attached = False
    script.extend([EMPTY] * 30)
    assert m.settle_hold(30) == (30, None) and scene.h.held == 1 and not scene.named("v9_f4_thin_release")


# ================================================================================ P2: audit of the retract
SCRIPT = ROOT / "scripts/audit_robolab_eval.py"
_spec = importlib.util.spec_from_file_location("audit_robolab_eval_p2", SCRIPT)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
BASE = {"kind": "execution_feedback", "reason": "finish_settle_review", "held_steps": 30, "held_s": 2.0, "note": "n",
        "clear_view_retract": {"rise_m": 0.11, "steps": 20, "result": "arrived"}, "checklist": list(FINISH_CHECKLIST)}


def _audit(feedback=None, rise=20, logged_rise=True, review_step=317, finish_step=267, exit_reason="finished",
           n=317, extra_calls=True):
    row = {"episode_step": n, "policy_active_steps": n, "v3_exit_reason": exit_reason, "success": True}
    feedback = dict(BASE) if feedback is None else feedback
    events = [{"event": "v3_contract", "queue": 1, "step": 0, "answer": {"status": "execute"}},
              {"event": "v3_contract", "queue": 2, "step": finish_step, "answer": {"status": "finish"}},
              {"event": "v9_p2_retract_start", "step": finish_step, "height_m": 0.1}]
    if logged_rise:
        events.append({"event": "v9_p2_clear_view_retract", "step": finish_step + rise, "steps": rise,
                       "rise_m": 0.11, "result": "arrived", "ok": True})
    receipts = [{"call": 1, "step": 0, "feedback": {}}, {"call": 2, "step": finish_step, "feedback": {}}]
    if extra_calls:
        events += [{"event": "v3_finish_settle_review", "queue": 2, "step": review_step, "feedback": dict(BASE)},
                   {"event": "v3_contract", "queue": 3, "step": review_step, "answer": {"status": "finish"}}]
        receipts.append({"call": 3, "step": review_step, "feedback": feedback})
    errors = []
    holds, finish = audit.finish_audit(row, events, receipts, 1000, errors)
    return errors, holds, finish


def test_audit_accepts_a_retract_before_the_settle_hold():
    errors, holds, finish = _audit()
    assert errors == [] and holds == [(287, 317, "settle_before_review")]
    assert finish["reviews"] == [{"finish_call": 2, "review_call": 3, "start": 267, "end": 317,
                                  "fresh_views_matched": 3}]


def test_audit_rejects_a_review_whose_retract_steps_disagree():
    bad = {**BASE, "clear_view_retract": {"rise_m": 0.11, "steps": 19, "result": "arrived"}}
    assert any("inconsistent settled review" in e for e in _audit(feedback=bad)[0])
    assert any("inconsistent settled review" in e for e in _audit(review_step=297)[0])


def test_audit_episode_ending_during_the_retract_has_no_hold():
    errors, holds, finish = _audit(logged_rise=False, exit_reason="environment_terminated", n=280, extra_calls=False)
    assert errors == [] and holds == [] and finish["terminated_during_settle"][0]["end"] == 280
    errors, holds, _ = _audit(exit_reason="environment_terminated", n=300, extra_calls=False)
    assert errors == [] and holds == [(287, 300, "settle_until_terminal")]


# ==================================================================================== F6: brake band (pure)
def test_f6_brake_target_v2_asks_inward_across_the_band():
    gap_ = np.array([-0.0003, 0.0010, 0.0050, 0.0120, 0.0149, 0.0150, 0.0300])
    held = np.minimum(gap_, 0.010)                       # v8 at rest: keep the margin (10 mrad cap)
    out = limit_escape.brake_target_v2(gap_, held)
    assert out[:5] == pytest.approx(np.minimum(gap_[:5] + 0.002, 0.020))
    assert out[5:] == pytest.approx(held[5:])
    assert limit_escape.brake_target_v2(gap_, np.full(7, 0.05)) == pytest.approx(np.full(7, 0.05))
    # within F5's 2 mrad F6 asks what F5 asks
    f5 = limit_escape.brake_target(gap_, held)
    assert limit_escape.brake_target_v2(gap_, f5)[:2] == pytest.approx(f5[:2])


def test_f6_brake_posture_asks_a_dead_zone_joint_inward():
    """J5 6 mrad from its upper limit, J4's posture coupled into J5 (as F5's test): v8 and F5 hold J5's margin; F6
    moves J4's posture until J5 coasts 2 mrad further inside, without taking another joint below min(gap, 10 mrad)."""
    q = MID.copy()
    q[4] = LIMITS[4, 1] - 0.006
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
    hold[4] = LIMITS[4, 0] + 0.15
    for flags in (None, "F5"):
        use(flags)
        assert np.array_equal(m._brake_posture(q, LIMITS, base, brake, predict, q), hold)
    use("F5,F6")
    step = m._brake_posture(q, LIMITS, base, brake, predict, q)
    coast = gap(q + G @ (step - base))
    assert coast[4] == pytest.approx(gap(q)[4] + 0.002, abs=1e-8) and np.flatnonzero(step != hold).tolist() == [3]
    assert (np.delete(coast, 4) >= np.minimum(np.delete(gap(q), 4), 0.010)).all()


# ====================================================================== F6: orientation release in _contact
LAM = config.P_CONTACT_LEASH.lam
J_ARM = np.random.default_rng(7).normal(0.0, 0.6, (6, 7))
JP_ARM = J_ARM.T @ np.linalg.inv(J_ARM @ J_ARM.T + LAM ** 2 * np.eye(6))
UP = 1.0 if JP_ARM[4, 2] > 0 else -1.0    # world z direction that drives J5 up (toward its upper limit)


class LinearArm(ScriptedArm):
    """The joints move by the damped pseudo-inverse of a fixed grip-site Jacobian J_ARM applied to each commanded hand
    displacement (position, rotation vector), so the controller-model preview is exact."""

    def __init__(self, q7):
        super().__init__(q7, None)

    def step(self, R, p, grip=None, posture=None, **kwargs):
        self.sent.append(kwargs)
        twist = np.r_[np.asarray(p, float) - self.p, rot_err(np.asarray(R, float), self.R)]
        self.q7 = self.q7 + JP_ARM @ twist
        self.R, self.p = np.asarray(R, dtype=float), np.asarray(p, dtype=float)
        self.steps += 1
        self.margins.append(gap(self.q7))


def _release_rig(j5_margin):
    q = MID.copy()
    q[4] = LIMITS[4, 1] - j5_margin
    arm = LinearArm(q)
    m = contact_rig(arm, None)
    m.h.cm = SimpleNamespace(dt=1.0 / 15.0, coupling=lambda qq: (np.eye(6), J_ARM))

    def predictor(qq, posture, bias=None):
        def predict(displacement):
            out = np.asarray(qq, float)[:7] + JP_ARM @ np.asarray(displacement, float)
            return out + (0.0 if bias is None else bias)

        predict.posture_gain = np.zeros((7, 7))
        return predict

    m._contact_predictor = predictor
    return arm, m


def _lift(arm, m, dz=0.03, quaternion=None):
    R, p = arm.eef_pose()
    candidate = {"skill": "move_relative", "profile": "contact", "gripper": "keep", "xyz_m": [0.0, 0.0, UP * dz],
                 "quaternion_wxyz": quaternion}
    return m._contact(candidate, R, p + [0.0, 0.0, UP * dz], None)


@pytest.mark.parametrize("flags", [None, "F5", "F5,P2"])
def test_f6_off_a_dead_zone_joint_stops_the_move(flags):
    use(flags)
    arm, m = _release_rig(0.006)
    ok, why, detail = _lift(arm, m)
    assert (ok, why, detail["joint"]) == (False, "joint_limit", 5) and arm.steps == 0
    assert "orientation_released_rad" not in detail


def test_f6_orientation_release_frees_a_dead_zone_joint_and_reports_the_turn():
    use("F5,F6")
    arm, m = _release_rig(0.006)
    ok, why, detail = _lift(arm, m)
    assert (ok, why) == (True, "arrived")
    j5 = [mg[4] for mg in arm.margins]
    assert j5[:6] == pytest.approx([0.007, 0.008, 0.009, 0.010, 0.011, 0.012])   # 1 mrad inward per step
    turn = float(np.linalg.norm(rot_err(arm.R, np.eye(3))))
    assert 0.0 < turn <= config.P_F6.release_rot_max_rad + 1e-9
    assert detail["orientation_released_rad"] == pytest.approx(turn, abs=1e-3)
    assert arm.p[2] == pytest.approx(0.3 + UP * 0.03, abs=0.002)
    (event,) = m.h.log.of("v9_f6_orientation_release")
    assert event["joints"] == [5] and event["steps"] >= 1 and event["ok"] is True


def test_f6_orientation_release_needs_a_null_quaternion():
    use("F5,F6")
    arm, m = _release_rig(0.006)
    ok, why, detail = _lift(arm, m, quaternion=[1.0, 0.0, 0.0, 0.0])
    assert (ok, why, detail["joint"]) == (False, "joint_limit", 5) and not m.h.log.of("v9_f6_orientation_release")


def test_f6_orientation_release_stays_within_its_turn_budget(monkeypatch):
    """With the turn budget cut to 0.02 rad (default 0.30) an 8 cm lift needs more turn (0.033 rad unbounded): the
    release stops turning at the budget, the nominal steps then drive J5 back in and the move stops on J5 as v8's,
    with the turn so far reported."""
    use("F5,F6")
    monkeypatch.setattr(config, "P_LIMIT_ESCAPE_V2", dataclasses.replace(config.P_F6, release_rot_max_rad=0.02))
    arm, m = _release_rig(0.006)
    ok, why, detail = _lift(arm, m, dz=0.08)
    turn = float(np.linalg.norm(rot_err(arm.R, np.eye(3))))
    assert (ok, why, detail["joint"]) == (False, "joint_limit", 5) and turn <= 0.02 + 1e-9
    assert detail["orientation_released_rad"] == pytest.approx(turn, abs=1e-3) and arm.steps > 1


def test_f6_relief_rotation_math():
    q = MID.copy()
    q[4] = LIMITS[4, 1] - 0.006
    toward = np.zeros(7, bool)
    toward[4] = True
    command = np.r_[0.0, 0.0, UP * 0.005, 0.0, 0.0, 0.0]
    x = limit_escape.relief_rotation(J_ARM, LAM, q, LIMITS, command, toward, rot_cap=0.025)
    s = limit_escape.inward_sign(q, LIMITS)[4]
    assert s * (JP_ARM[4] @ np.r_[command[:3], x]) == pytest.approx(config.P_F6.release_step_rad, abs=1e-9)
    assert limit_escape.relief_rotation(J_ARM, LAM, q, LIMITS, command, toward, rot_cap=1e-4) == pytest.approx(
        x * 1e-4 / np.linalg.norm(x))
    J_flat = J_ARM.copy()
    J_flat[3:] = 0.0                                     # no rotation reaches any joint
    assert limit_escape.relief_rotation(J_flat, LAM, q, LIMITS, command, toward, rot_cap=0.025) is None
    assert limit_escape.release_joints(gap(q), gap(q) - 1e-4).tolist() == toward.tolist()


# ============================================================ F6: TRACE de-stacked joint margin, monotonic retreat
def _arm_check(start_margin, j5_margins, length=0.10, zone=0.05):
    """make_arm_check on a fake controller rollout along a straight path of `length` (as test_standoff_and_limits)."""
    n = len(j5_margins)
    Q = np.tile(MID, (n, 1))
    Q[:, 4] = LIMITS[4, 1] - np.asarray(j5_margins, dtype=float)
    q0 = MID.copy()
    q0[4] = LIMITS[4, 1] - start_margin
    lim = LIMITS
    h = SimpleNamespace(
        cm=SimpleNamespace(cfg={"limit_margin": 0.02}, lo=lim[:, 0] + 0.02, hi=lim[:, 1] - 0.02,
                           rollout=lambda q, R, p, q_ref: (Q, np.zeros(n), np.zeros(n))),
        rm=SimpleNamespace(limits=LIMITS, points=SimpleNamespace(group=np.zeros(2, dtype=int)),
                           full_q=lambda Q, finger=0.04: Q, points_world=lambda qf, groups: np.zeros((len(qf), 2, 3))),
        checker=SimpleNamespace(pr=np.full(2, 0.01), attached=None,
                                point_clearance=lambda W, held, unknown: np.ones(W.shape[:2])),
        scene=SimpleNamespace(plane_distance=lambda W: np.ones(W.shape[:2])),
        rb=SimpleNamespace(q=lambda: np.r_[q0, 0.04, -0.04]))
    margins = {"guard": {"arm": 0.01}, "guard_plane": {"arm": 0.005}, "perception": 0.005, "v_min": 0.05,
               "tube0": 0.002, "tube_k": 0.0, "tube_w": 0.0, "w_min": 0.0}
    p = np.array([0.5, 0.0, 0.3]) + np.outer(np.linspace(0.0, length, n), [1.0, 0.0, 0.0])
    return make_arm_check(h, margins, zone)(np.tile(np.eye(3), (n, 1, 1)), p, np.linspace(0.0, 1.0, n), Q)


def test_f6_trace_plans_14_mrad_from_a_limit_where_v8_needs_30():
    """A start 20 mrad from J5's limit and a path that stays at 16-20 mrad: v8 (and F5) count the start as a retreat
    and refuse the end (30 mrad); F6's de-stacked margin (10 + 4 mrad) certifies it as an ordinary path."""
    path = np.linspace(0.020, 0.016, 11)
    for flags in (None, "F5"):
        use(flags)
        res = _arm_check(0.020, path)
        assert (res.ok, res.reason, res.detail["joint"]) == (False, "joint_limit", 5)
    use("F5,F6")
    assert _arm_check(0.020, path).ok
    res = _arm_check(0.020, np.linspace(0.020, 0.013, 11))   # below 14 mrad: refused
    assert (res.ok, res.reason, res.detail["joint"]) == (False, "joint_limit", 5)


@pytest.mark.parametrize("end, ok", [(0.0081, True), (0.0075, False)])
def test_f6_short_retreat_may_end_inside_the_margin_when_the_joint_gains_3_mrad(end, ok):
    """A 4 cm move inside the start zone from J5 at 5 mrad: F5 needs the end at 30 mrad; F6 accepts an end 3 mrad
    further inside the joint's range (8 mrad) and refuses less."""
    path = np.linspace(0.005, end, 9)
    use("F5")
    assert not _arm_check(0.005, path, length=0.04).ok
    use("F5,F6")
    res = _arm_check(0.005, path, length=0.04)
    assert res.ok == ok
    if not ok:
        assert (res.reason, res.detail["joint"]) == ("joint_limit", 5) and res.at_t == pytest.approx(1.0)


def test_f6_retreat_leaving_the_start_zone_keeps_the_step_guard_margin():
    """Outside the start zone the end keeps the executor's 10 mrad guard and the path between keeps 14 mrad."""
    use("F5,F6")
    leave = np.array([0.005, 0.007, 0.009, 0.011, 0.013, 0.015, 0.016, 0.017, 0.016, 0.015, 0.0105])
    assert _arm_check(0.005, leave).ok
    res = _arm_check(0.005, np.r_[leave[:-1], 0.0095])
    assert (res.ok, res.reason) == (False, "joint_limit") and res.at_t == pytest.approx(1.0)


# ======================================================================= F6: payload cache across occlusion
def _certified(flags, walls):
    use(flags)
    scene = _ThinScene(THIN, walls)
    scene.lift()
    scene.observe()
    return scene


def test_f6_certified_thin_hold_with_no_visible_payload_carries_the_pad_slab():
    scene = _certified("F4,F6", [])
    m, h = scene.motion, scene.h
    assert m._attach("spatula handle") and h.held == 1 and m._thin_attached and scene.flags == [True]
    (event,) = scene.named("v9_f6_payload_cache")
    assert event["source"] == "thin_pad_slab" and event["trigger"] == "occluded" and event["thin"] is True
    local = h.checker.attached.pts_site
    assert np.abs(local[:, 0]).max() <= 0.5 * THIN + 1e-9 and np.abs(local[:, 1]).max() <= 0.011 + 1e-9
    assert not scene.named("v9_f4_thin_unmodelled")
    # F4 alone keeps v8's empty hand (test_thin_attach), so the transit then carries no payload model
    scene = _certified("F4", [])
    assert scene.motion._attach("spatula handle") and scene.h.held is None


def test_f6_a_wide_grip_whose_payload_hides_recalls_its_model_until_the_grip_ends():
    """A 14.3 mm close armed v8's hold and v8's attach modelled the payload; the model is dropped (e.g. gap_rise) and
    the payload then hides from every camera. v8 (and F6 after the grip ended: an open or a grip loss) refuses the
    transit (payload_not_visible); F6 recalls the model built for this grip."""
    use("F4,F6")
    scene = _ThinScene(0.0143, [rim()])
    m, h = scene.motion, scene.h
    m.gap_floor = 0.0143
    scene.observe()
    assert m._attach("white mug") and h.held == 1 and m._payload_cache is not None
    model = h.checker.attached
    m._detach()
    scene.walls = []
    scene.observe()
    assert m._attach("white mug") and h.held == 1 and h.checker.attached is model
    (event,) = scene.named("v9_f6_payload_cache")
    assert event["source"] == "cached_model" and event["object"] == "white mug" and event["thin"] is False
    m._detach()
    m._forget_payload_cache()
    assert not m._attach("white mug") and h.held is None
    use("F4")
    scene = _ThinScene(0.0143, [rim()])
    scene.motion.gap_floor = 0.0143
    scene.observe()
    assert scene.motion._attach("white mug")
    scene.motion._detach()
    scene.walls = []
    scene.observe()
    assert not scene.motion._attach("white mug") and not scene.named("v9_f6_payload_cache")


def test_f6_open_and_grip_loss_forget_the_cache():
    use("F4,F6")
    scene = _ThinScene(0.0143, [rim()])
    m = scene.motion
    m.gap_floor = 0.0143
    scene.observe()
    assert m._attach("white mug") and m._payload_cache is not None
    m.gaps = deque([0.0143] * 5, maxlen=5)
    assert m._gap_event(0.0015) == "grip_lost" and m._payload_cache is None
    arm = ScriptedArm(MID, lambda q7, bias: q7)
    rig = contact_rig(arm, lambda q7, bias: q7, after_step=lambda opening: "stopped")
    rig._payload_cache = {"name": "white mug"}
    assert rig._contact({"skill": "set_gripper", "gripper": "open"}, *arm.eef_pose(), None)[1] == "stopped"
    assert rig._payload_cache is None
