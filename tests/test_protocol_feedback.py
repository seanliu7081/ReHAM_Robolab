"""v9 P1 execution feedback (spec diagnostics/v9_m2_20261209/P1_SPEC.md, section B) and the F4 grip handover (section F).
No simulator, no model calls.

B1 measured_anchors, B2 segment_history target_xyz_m / stop, B3 finish_settle_review additions, B4 close_check, B5
thin_check, B6 joint_limit direction; F: a hold armed by v8's rule whose gap falls to <= 2 mm with the finger off its
closed stop is handed over to F4's thin rule instead of grip_lost (M1R finding 1).

Every agent-visible addition sits behind config.on("P1"); the handover behind config.on("F4"). Without them, results, commands,
events, requests and log lines are compared with the pre-P1 copy of reham.py (diagnostics/v9_m2_20261209/pre_p1).
"""
from collections import deque
import copy
import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import test_reham_integration as tm
from reham_robolab import thin_attach, reham, config
from reham_robolab.droid_model import dls_joint_target
from reham_robolab.exceptions import StageFailure
from reham_robolab.reham import P1_TARGET_KEY, ReHAMMotion
from test_held_and_carve import _HeldScene
from test_close_gate import OPEN, TOP_DOWN, _close, _cut_at, _Hand, _motion, _same_run, ramp
from test_thin_attach import EMPTY, THIN, _model, _pinch_motion, _RisingPinch, _ThinScene, gap_at, rim

ROOT = Path(__file__).resolve().parents[1]
ALL = "F0,F1,F2,F3,F4,F5"
ALL_P1 = ALL + ",P1"
P1_FIELDS = {"close_check", "hand_backed_off_mm", "thin_check", "limit", "hand_motion_toward_limit", P1_TARGET_KEY}


@functools.lru_cache(maxsize=1)
def _pre():
    """Optional archived pre-feedback snapshot for offline regression checks."""
    path = ROOT / "diagnostics" / "v9_m2_20261209" / "pre_p1" / "v3_trace.py"
    if not path.exists():
        pytest.skip(f"archived pre-feedback snapshot {path} is not present")
    spec = importlib.util.spec_from_file_location("reham_robolab._pre_p1_v3_trace", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _use(flags):
    if flags:
        config.configure("v9", flags)
    else:
        config.reset()


def _without_p1(result):
    return {k: v for k, v in result.items() if k not in P1_FIELDS}


# ============================================================================ F: F4 grip handover
def _v8_held(flags="F4"):
    """A part attached by v8's rule at 60 mm (test_held_and_carve._HeldScene), with the robot model's finger gap table
    and recorders for the robot's payload flag and the harness log."""
    _use(flags)
    scene = _HeldScene()
    rm, h = _model(), scene.h
    h.rm.pad_gaps, h.rm.pad_thetas, h.rm.theta_max = rm.pad_gaps, rm.pad_thetas, rm.theta_max
    scene.payload_flags, scene.events = [], []
    h.rb.set_payload_attached = scene.payload_flags.append
    h.rb.steps = 0
    h.log = lambda event, **kw: scene.events.append((event, kw))
    scene.observe(0)
    assert scene.motion._attach("part") and h.held == 1 and scene.motion.gap_floor == pytest.approx(0.060)
    return scene


def _named(scene, event):
    return [kw for e, kw in scene.events if e == event]


def test_f_off_stop_reading_hands_the_v8_hold_over_to_f4():
    """M1 PutTwoMugs 1226: v8 attach above 2 mm, then the fingers collapse onto the thin wall at 1.62 mm, 0.60 mrad off
    the stop. No grip_lost, no detach: the hold stays attached under F4's thin rule (robot payload flag on)."""
    scene = _v8_held()
    m, h = scene.motion, scene.h
    gap = gap_at(6.0e-4)
    assert gap == pytest.approx(0.00162, abs=1e-5) and thin_attach.off_stop(gap, h.rm)
    assert m._gap_event(gap) is None
    assert h.held == 1 and h.checker.attached is not None and h.objects[1].name == "part"
    assert m._thin_attached and m._thin_low == 0 and scene.payload_flags == [True]
    assert m.gap_floor == gap
    (handover,) = _named(scene, "v9_f4_grip_handover")
    assert handover == {"gap_mm": round(1e3 * gap, 4), "deficit_mrad": pytest.approx(0.6, abs=1e-4), "object": "part",
                        "previous_gap_floor_mm": 60.0, "attached": True}
    assert not _named(scene, "v3_detached")
    # A transit's drop check and the next observe at the pinch gap keep it (v8's L501 skips a thin-attached hold).
    assert m._transit_grip(SimpleNamespace(finger_opening=lambda: gap)) is False
    scene.opening = gap
    m.observe(*scene.frames(1))
    assert h.held == 1 and m.gap_floor == gap and len(_named(scene, "v9_f4_grip_handover")) == 1


def test_f_reading_at_the_stop_keeps_v8s_grip_lost():
    scene = _v8_held()
    m, h = scene.motion, scene.h
    assert m._gap_event(EMPTY) == "grip_lost"
    assert h.held is None and m.gap_floor is None and not scene.payload_flags
    assert not _named(scene, "v9_f4_grip_handover") and _named(scene, "v3_detached")


def test_f_release_after_release_readings_at_the_stop():
    scene = _v8_held()
    m, h = scene.motion, scene.h
    assert m._gap_event(THIN) is None and m._thin_attached
    n = config.P_F4.release_readings
    for _ in range(n - 1):
        assert m._gap_event(EMPTY) is None and h.held == 1
    assert m._gap_event(THIN) is None and m._thin_low == 0  # a pinch reading resets the count
    for _ in range(n - 1):
        assert m._gap_event(EMPTY) is None
    with pytest.raises(StageFailure) as stop:  # the n-th reading at the stop, inside a transit's drop check
        m._transit_grip(SimpleNamespace(finger_opening=lambda: EMPTY))
    assert stop.value.reason == "grip_lost"
    assert h.held is None and h.checker.attached is None and not m._thin_attached
    assert scene.payload_flags == [True, False]
    (release,) = _named(scene, "v9_f4_thin_release")
    assert release["readings"] == n


def test_f_gap_rise_after_the_handover():
    scene = _v8_held()
    m = scene.motion
    assert m._gap_event(THIN) is None
    assert m._gap_event(THIN + 0.0061) == "gap_rise"
    assert scene.h.held is None and not m._thin_attached and scene.payload_flags == [True, False]


@pytest.mark.parametrize("flags", [None, "F0,F1,F2,F3,F5", "F0,F1,F2,F3,F5,P1"])
def test_f_without_f4_the_off_stop_reading_is_v8s_grip_lost(flags):
    for module in (reham, _pre()):
        scene = _v8_held(flags)
        m = scene.motion
        m.__class__ = module.ReHAMMotion
        assert m._gap_event(THIN) == "grip_lost" and scene.h.held is None
        assert not scene.payload_flags and not _named(scene, "v9_f4_grip_handover")


def test_f_handover_before_the_payload_is_modelled_then_f4_certifies_it():
    """M1 StackWhiteMugs 241: the close returned stable_gap at 14.3 mm (gap floor set, no transit yet, so no payload
    model), and the lift collapsed the fingers onto the rim at 1.6 mm. The handover keeps the hold (attached=False),
    and the next transit's _attach models it at once (Rev 6.6), without waiting for F4's lift certification."""
    _use("F4,P1")
    scene = _ThinScene(0.0143, [rim()])
    m, h = scene.motion, scene.h
    m.gap_floor, m.grasp_name = 0.0143, "white mug"
    assert scene.steps(0.002, n=2, opening=THIN) is None
    (handover,) = scene.named("v9_f4_grip_handover")
    assert handover["attached"] is False and handover["object"] == "white mug"
    assert handover["previous_gap_floor_mm"] == 14.3 and m._thin_attached and scene.flags == [True]
    assert h.held is None and m.gap_floor == THIN
    # Rev 6.6: a handed-over hold counts as held under F4's thin rule before its HoldRun certifies; the thin check says
    # so, and the next transit-start _attach models it at once (no payload_not_visible refusal).
    assert m._thin_check() == {"fingers_off_closed_stop": True, "certified_hold": True}
    scene.observe()
    assert m._attach("white mug") and h.held == 1 and m._thin_attached
    assert scene.named("v9_f4_handover_attach") and not scene.named("v9_f4_thin_check")[-1]["certified"]
    scene.lift(0.011, n=11)
    assert m._thin_check() == {"fingers_off_closed_stop": True, "certified_hold": True} and h.held == 1
    assert scene.steps(n=config.P_F4.release_readings, opening=EMPTY) == "grip_lost" and h.held is None


@pytest.mark.parametrize("case", ["thin", "pinned_thin", "grasp_3mm"])
@pytest.mark.parametrize("flags", [None, ALL])
def test_f_grasp_sequences_without_the_handover_are_pre_p1_bit_for_bit(case, flags):
    """test_v9_merge's grasp sequences (close, lift, attach, side move) on the plant, current vs pre-P1 ReHAMMotion: same
    results, applied joint targets and events, except F4's handover where it acts (pinned_thin with F4 alone)."""
    runs = [_sequence(flags, case, cls) for cls in (None, _pre().ReHAMMotion)]
    tm._same(*runs)


def _sequence(flags, case, cls=None):
    fingers, stop = tm.GRASPS[case]
    _use(flags)
    rig = tm._attachable(tm.Rig(tm._pose_a()[0], fingers=fingers, theta_stop=stop(tm._models()[0])))
    if cls is not None:
        rig.m.__class__ = cls
    out = [rig.run("set_gripper", gripper="close"), rig.run("move_relative", [0.0, 0.0, 0.015]),
           (rig.m._attach("rim"), rig.m.h.held), rig.run("move_relative", [0.0, 0.015, 0.0])]
    return out, rig


def test_f_pinned_thin_lift_hands_over_only_with_f4():
    v8, _ = _sequence(None, "pinned_thin")
    assert v8[1]["reason"] == "grip_lost"
    out, rig = _sequence("F4", "pinned_thin")
    assert out[1]["reason"] == "arrived" and rig.of("v9_f4_grip_handover")
    # the pre-P1 class (the comparison above is sensitive to it) still reports grip_lost there
    pre, pre_rig = _sequence("F4", "pinned_thin", _pre().ReHAMMotion)
    assert not hasattr(pre_rig.m, "_grip_handover") and pre[1]["reason"] == "grip_lost"


# ============================================================================ B4: close_check
@pytest.mark.parametrize("hand, ok, reason, check", [
    (lambda: _Hand(width=EMPTY, support=0.0), True, "stable_gap", "closed_to_thin_range"),
    (lambda: _Hand(width=0.040, support=0.0), True, "stable_gap", "object_stop_confirmed"),
    (lambda: _Hand(width=OPEN), False, "segment_stall", "fingers_unmoved_unverified"),  # Bagels 70: wide flat object
    (lambda: _Hand(width=EMPTY, support=ramp(60.0)), False, "segment_stall", "no_object_stop"),
    (lambda: _Hand(width=EMPTY, support=0.0, ceiling=0.001), False, "segment_stall", "probe_blocked"),
])
def test_b4_close_check_after_an_f0_retreat(hand, ok, reason, check):
    v8_flow = _close(hand(), "F0")
    motion, result = _close(hand(), "F0,P1")
    _same_run((v8_flow[0], v8_flow[1]), (motion, (result[0], result[1], _without_p1(result[2]))))
    assert result[:2] == (ok, reason) and motion.events == v8_flow[0].events
    assert set(result[2]) - set(v8_flow[1][2]) == {"close_check", "hand_backed_off_mm"}
    assert result[2]["close_check"] == check
    assert result[2]["hand_backed_off_mm"] == round(1e3 * motion.rb.rise(), 1) and result[2]["hand_backed_off_mm"] > 0


def test_b4_unresolved_close_and_closes_without_a_retreat():
    hand = _Hand(width=EMPTY, support=0.0)
    _use("F0,P1")
    motion = _motion(hand)
    _cut_at(motion, hand, 10)
    ok, why, detail = motion._contact({"skill": "set_gripper", "gripper": "close"}, *hand.eef_pose(), "mug")
    assert (ok, why, detail["close_check"]) == (False, "self_collision", "unresolved")
    assert detail["hand_backed_off_mm"] == round(1e3 * hand.rise(), 1)
    # free fingers never retreat: no close_check, v8's result
    assert _close(_Hand(width=0.040), "F0,P1")[1] == (True, "stable_gap", {})
    # P1 without F0: no gate, no close_check
    assert _close(_Hand(width=EMPTY, support=0.0), "P1")[1] == (True, "stable_gap", {})


def test_b4_off_without_p1():
    for flags in ("F0", ALL.replace("F4,", "")):
        motion, result = _close(_Hand(width=OPEN), flags)
        assert result[:2] == (False, "segment_stall") and set(result[2]) == {"position_error_m", "orientation_error_rad"}


# ============================================================================ B6: joint_limit direction
def _expected_direction(q, j, upper):
    rm = _model()
    J = rm.jacobian(np.asarray(q, float)[None])[0]
    row = (1 if upper else -1) * (J.T @ np.linalg.inv(J @ J.T + config.P_F2.lam ** 2 * np.eye(6)))[j]
    t, r = row[:3] / np.linalg.norm(row[:3]), row[3:] / np.linalg.norm(row[3:])
    return np.round(t, 2).tolist(), np.round(r, 2).tolist()


def test_b6_post_step_guard_names_the_lower_limit_and_the_hand_motion():
    """_RisingPinch: J1 lands 0.5 mrad from its lower limit after a step (v8's post-step joint_limit guard)."""
    results = {}
    for flags in (None, "P1"):
        _use(flags)
        arm = _RisingPinch("joint_limit", at=2)
        m = _pinch_motion(arm)
        m.h.rm.jacobian = _model().jacobian
        R, p = arm.eef_pose()
        results[flags] = (m._contact({"skill": "move_relative"}, R, p + [0.0, 0.0, 0.04], None), arm)
    (ok, why, v8_detail), _ = results[None]
    (ok1, why1, detail), arm = results["P1"]
    assert (ok, why, set(v8_detail)) == (False, "joint_limit", {"joint", "q", "margin_rad"})
    assert (ok1, why1) == (ok, why) and _without_p1(detail) == v8_detail
    assert detail["limit"] == "lower" and detail["joint"] == 1
    t, r = _expected_direction(arm.q7, 0, upper=False)
    motion = detail["hand_motion_toward_limit"]
    assert motion == {"translation_dir": pytest.approx(t, abs=1e-12), "rotation_axis": pytest.approx(r, abs=1e-12)}
    assert abs(np.linalg.norm(motion["translation_dir"]) - 1) < 0.02 and abs(np.linalg.norm(motion["rotation_axis"]) - 1) < 0.02
    # The controller's own one-step DLS map: a small hand translation along translation_dir lowers q1, the opposite
    # raises it (posture = current q, so the null-space pull adds nothing).
    rm = _model()
    q7 = arm.q7.copy()
    q7[0] = rm.limits[0, 0] + 0.3
    R0, p0 = rm.site_pose(rm.full_q(q7[None]))
    d = np.asarray(_limit_direction(q7, 0)["hand_motion_toward_limit"]["translation_dir"])
    for sign in (1.0, -1.0):
        q_next = dls_joint_target(rm, q7, R0[0], p0[0] + sign * 0.002 * d, q7, lam=config.P_F2.lam, null_gain=0.0)
        assert np.sign(q_next[0] - q7[0]) == -sign


def _limit_direction(q7, j):
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.h = SimpleNamespace(rm=_model())
    return m._limit_direction(q7, j)


@pytest.mark.parametrize("joint, direction, side", [(7, (0.0, 1.0, 0.0), 1), (6, (0.0, 0.0, 1.0), 0)])
def test_b6_preview_joint_stop_on_the_plant(joint, direction, side):
    """test_v9_merge's preview case at pose A: +y drives joint 7 into its upper limit, +z joint 6 into its lower one.
    The stop's hand_motion_toward_limit points along the requested motion; the stop itself is v8's."""
    rm = tm._models()[0]
    lim, j = rm.limits[:7], joint - 1
    q0 = tm._pose_a()[0].copy()
    q0[j] = lim[j, 1] - 0.030 if side else lim[j, 0] + 0.030
    goal = rm.site_pose(rm.full_q(q0[None]))[1][0] + 0.05 * np.asarray(direction)
    runs = {}
    for flags in (None, ALL, ALL_P1):
        _use(flags)
        rig = tm.Rig(q0)
        runs[flags] = rig.run("move_to_pose", goal), rig
    v8, p1 = runs[None][0], runs[ALL_P1][0]
    assert (v8["reason"], v8["joint"]) == ("joint_limit", joint) and "predicted_margin_rad" in v8  # preview site
    assert _without_p1(p1) == _without_p1(runs[ALL][0])
    tm._same_actions(runs[ALL_P1][1], runs[ALL][1])
    assert p1["limit"] == ("upper" if side else "lower")
    d = np.asarray(p1["hand_motion_toward_limit"]["translation_dir"])
    assert d @ np.asarray(direction) > 0.3


def test_b6_null_block_and_negative_zero():
    assert reham._unit(np.zeros(3)) is None and reham._unit([1e-10, 0, 0]) is None
    assert reham._unit([0.0, -1e-6, 2.0]) == [0.0, 0.0, 1.0]
    assert str(reham._unit([0.0, -1e-6, 2.0])[1]) == "0.0"


# ============================================================================ B5 thin_check, B2 execute() target
def _close_motion(gap, flags, held=None, thin_attached=False):
    """execute() of one set_gripper(close) against fake encoders that settle at `gap` (as test_v9_f4._close_at)."""
    _use(flags)
    rm = _model()
    rb = SimpleNamespace(steps=0, posture=np.zeros(7), q=lambda: np.zeros(9), finger_opening=lambda: gap,
                         wrench=lambda: (np.zeros(3), np.zeros(3)), joint_vel=lambda: np.zeros(7),
                         eef_pose=lambda: (np.eye(3), np.array([0.4, 0.0, 0.3])))
    rb.step = lambda R, p, grip, posture: setattr(rb, "steps", rb.steps + 1)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = rb
    m.h = SimpleNamespace(rm=SimpleNamespace(limits=np.tile([-2., 2.], (7, 1)), pad_gaps=rm.pad_gaps,
                                             pad_thetas=rm.pad_thetas, theta_max=rm.theta_max, tip_max_x=rm.tip_max_x),
                          held=held, held_width=None, checker=SimpleNamespace(attached=None), log=lambda *a, **k: None)
    m._obstacle_stop = m.gap_floor = None
    m.gripper_command, m.grasp_name, m.close_pose = "open", None, None
    m.gaps = deque(maxlen=5)
    m._thin_attached = thin_attached
    m._self_collision = lambda: None
    m._contact_predictor = lambda q, posture, bias=None: lambda displacement: q[:7]
    candidate = {"skill": "set_gripper", "xyz_m": None, "quaternion_wxyz": None, "gripper": "close",
                 "profile": "contact"}
    return m, m.execute({"object": "spatula", "candidates": [candidate]})


@pytest.mark.parametrize("gap, off_stop", [(THIN, True), (EMPTY, False)])
def test_b5_thin_check_on_a_thin_close(gap, off_stop):
    """M1R finding 3 (WoodSpatula): an exit at ~1.6 mm with a held blade read as empty. The check needs P1 and F4."""
    base = _close_motion(gap, "F4")[1]
    m, result = _close_motion(gap, "F4,P1")
    assert result["thin_check"] == {"fingers_off_closed_stop": off_stop, "certified_hold": False}
    assert result.pop(P1_TARGET_KEY) is None  # set_gripper: no target
    assert _without_p1(result) == base and P1_TARGET_KEY not in base and "thin_check" not in base
    assert "thin_check" not in _close_motion(gap, "P1")[1]  # F4 off
    # an attached thin hold (F4's rule, payload model) is certified
    assert _close_motion(THIN, "F4,P1", held=1, thin_attached=True)[1]["thin_check"]["certified_hold"] is True
    # above 2 mm or with an open command: nothing
    assert "thin_check" not in _close_motion(0.003, "F4,P1")[1]
    m.gripper_command = "open"
    assert m._thin_check() is None


def test_b5_b2_on_the_plant_grasp_sequence():
    """thin rim on the plant with F0-F5 + P1: the close reports an uncertified thin hold, the 15 mm lift a certified run
    (and its target), the attach makes it a held payload; the motion is F0-F5's bit for bit."""
    out, rig = _sequence(ALL_P1, "thin")
    ref, ref_rig = _sequence(ALL, "thin")
    tm._same_actions(rig, ref_rig)
    close, lift, attach, side = out
    assert close["thin_check"] == {"fingers_off_closed_stop": True, "certified_hold": False}
    assert lift["thin_check"] == {"fingers_off_closed_stop": True, "certified_hold": True}
    assert attach == (True, 1) and side["thin_check"]["certified_hold"] is True
    assert close[P1_TARGET_KEY] is None
    for got, want in zip((close, lift, side), (ref[0], ref[1], ref[3])):
        assert _without_p1(got) == want
    # move_relative target = segment-entry grip site + displacement, 1 mm
    q0 = tm._pose_a()[0]
    _use(ALL_P1)
    rig = tm.Rig(q0)
    p0 = rig.rb.eef_pose()[1]
    result = rig.run("move_relative", [0.0, 0.0, 0.02])
    assert result[P1_TARGET_KEY] == [round(float(x), 3) + 0.0 for x in p0 + [0.0, 0.0, 0.02]]
    goal = p0 + [0.01, 0.0, 0.0]
    assert rig.run("move_to_pose", goal)[P1_TARGET_KEY] == [round(float(x), 3) + 0.0 for x in goal]


# ============================================================================ stop details helper
def test_b2_stop_details_keeps_scalars_and_short_lists():
    result = {"ok": False, "reason": "segment_stall", "actions": 22, "candidate": 0, "position_error_m": 0.0123456,
              "orientation_error_rad": np.float64(0.2), "entry_xyz_m": [0.1, 0.2, 0.30004], "stop_q": [0.0] * 9,
              "detail": {"tag": "x"}, "flag": np.bool_(True), "body": "palm", "missing": None, "n": np.int64(3),
              "thin_check": {"fingers_off_closed_stop": True}, P1_TARGET_KEY: [1, 2, 3], "neg": -1e-7}
    assert reham._stop_details(result) == {
        "position_error_m": 0.0123, "orientation_error_rad": 0.2, "flag": True,
        "body": "palm", "n": 3, "neg": 0.0}  # entry_xyz_m, request and target_xyz_m are skipped since Rev 6.6
    assert str(reham._stop_details({"neg": -1e-7})["neg"]) == "0.0"
    assert reham._stop_details({"ok": False, "reason": "no_path", "actions": 0, "detail": {}}) == {}


# ============================================================================ run_reham: B1, B2, B3
def _segment(sid, skill, xyz=None, gripper=None, profile="contact"):
    return {"id": sid, "object": "mug", "checkpoint": "none", "checkpoint_object": None,
            "candidates": [{"skill": skill, "xyz_m": xyz, "quaternion_wxyz": None, "profile": profile,
                            "gripper": gripper}]}


def _answer(status, segments=(), measurements=()):
    return {"status": status, "why": "test", "obstacle_map": None, "segments": list(segments),
            "measurements": list(measurements)}


def _point(rid, xyz, ok=True, kind="point"):
    item = {"id": rid, "kind": kind, "view": "external_left", "frame_id": 0, "status": "ok" if ok else "unavailable"}
    if ok and kind == "point":
        item["point_world_m"] = list(xyz)
    return item


class _FakeMotion:
    """ReHAMMotion for run_reham: scripted execute() results (with the private P1 target when P1 is on, as the real
    execute() adds it), held_heights() from a fixed pad cluster."""

    def __init__(self, rb, results):
        self.rb, self.results, self.gripper_command = rb, list(results), "open"
        self.observed = 0

    def observe(self, *frames):
        self.observed += 1

    def set_obstacles(self, snapshot):
        pass

    def execute(self, segment):
        result, command, target, steps = self.results.pop(0)
        self.rb.steps += steps
        if command is not None:
            self.gripper_command = command
        result = copy.deepcopy(result)
        if config.on("P1"):
            result[P1_TARGET_KEY] = target
        return result

    def held_heights(self):
        return {"grip_site": 0.123, "lowest_point_between_pads": 0.05}


def _run_episode(monkeypatch, module, flags):
    """measure (3 points, one unavailable, 1 segment) -> measure (8 more points) -> execute (move ok, set_gripper(open)
    stalls) -> execute (move ok) -> finish -> settle review -> finish."""
    _use(flags)
    clock = iter(np.arange(1000.0, 2000.0, 0.5))
    monkeypatch.setattr(module, "monotonic", lambda: float(next(clock)))
    rb = SimpleNamespace(steps=0, max_steps=900, model=Mock(), finger_opening=lambda: 0.0016,
                         eef_pose=lambda: (np.eye(3), np.array([0.41, -0.02, 0.33])))

    def hold(steps):
        rb.steps += steps
        return steps

    rb.step_hold = Mock(side_effect=hold)
    logs, requests, measure_calls = [], [], []
    h = SimpleNamespace(rb=rb, astra=SimpleNamespace(calls=[]), log=lambda event, **kw: logs.append((event, kw)),
                        scene=object(), log_images=False, max_wall_s=None, elapsed=lambda: 0.0, timing={}, ledger=[],
                        finished=False, seg=None, visual_table_z=0.1)
    h.capture_triplet = lambda: tuple(SimpleNamespace(step=rb.steps, rgb=None) for _ in range(3))
    answers = [
        _answer("measure", measurements=[{"id": "m1"}]),
        _answer("measure", measurements=[{"id": "m2"}]),
        _answer("execute", [_segment("s1", "move_relative", [0.0, 0.0, 0.05]),
                            _segment("s2", "set_gripper", gripper="open"),
                            _segment("s3", "move_relative", [0.0, 0.0, 0.10])]),
        _answer("execute", [_segment("s4", "move_relative", [0.0, 0.0, 0.10])]),
        _answer("finish"),
        _answer("finish"),
    ]
    measurements = [
        [_point("p1", [0.412345, -0.10004, 0.1234]), _point("p2", None, ok=False), _point("seg", None, kind="segment"),
         _point("p3", [0.5, 0.0, 0.2])],
        [_point(f"q{i}", [0.3 + 0.01 * i, 0.0, 0.15]) for i in range(8)],
    ]
    stall = {"ok": False, "reason": "segment_stall", "actions": 22, "candidate": 0, "position_error_m": 0.0123456,
             "orientation_error_rad": 0.05, "entry_xyz_m": [0.41, -0.02, 0.33], "detail": {"x": 1}}
    results = [({"ok": True, "reason": "arrived", "actions": 10, "candidate": 0, "position_error_m": 0.001}, "close",
                [0.41, -0.02, 0.38], 10),
               (stall, "open", None, 22),
               ({"ok": True, "reason": "arrived", "actions": 9, "candidate": 0}, "close", [0.41, -0.02, 0.48], 9)]
    motion = _FakeMotion(rb, results)

    def request(protocol, left, right, wrist, context):
        requests.append(copy.deepcopy(context))
        h.astra.calls.append(None)
        return answers.pop(0)

    def fake_measure(frames, requests_, frame_id, segmenter, *, captured_at_s=None, **kw):
        measure_calls.append(sorted(kw))
        items = measurements.pop(0)
        for item in items:
            item["frame_id"] = frame_id
        return {"frame_id": frame_id, "captured_at_s": captured_at_s, "status": "ok", "results": items,
                "elapsed_s": 0.25}

    monkeypatch.setattr(module, "ReHAMMotion", lambda *args: motion)
    monkeypatch.setattr(module, "measure", fake_measure)
    monkeypatch.setattr(module.ReHAMProtocol, "request", request)
    monkeypatch.setattr(module.ReHAMProtocol, "measured_pose", lambda self: [1.0, 0.0, 0.0, 0.0, 0.41, -0.02, 0.33])
    assert module.run_reham(h) == "finished"
    return requests, logs, measure_calls, h


@pytest.mark.parametrize("flags", [None, ALL])
def test_run_without_p1_is_pre_p1_byte_identical(monkeypatch, flags):
    ours = _run_episode(monkeypatch, reham, flags)
    theirs = _run_episode(monkeypatch, _pre(), flags)
    assert repr(ours[0]) == repr(theirs[0]) and repr(ours[1]) == repr(theirs[1]) and ours[2] == theirs[2]
    assert repr(ours[3].ledger) == repr(theirs[3].ledger)
    assert all("measured_anchors" not in r for r in ours[0]) and ours[2] == [[], []]
    assert not any(event.startswith("v9_p1") for event, _ in ours[1])


def test_run_with_p1_anchors_history_and_settle_review(monkeypatch):
    requests, logs, measure_calls, h = _run_episode(monkeypatch, reham, ALL_P1)
    assert measure_calls == [["grip_site_xyz", "table_z"]] * 2
    # B1: ok point results only, 1 mm, newest last, at most anchors_max
    assert requests[0]["measured_anchors"] == []
    assert requests[1]["measured_anchors"] == [{"id": "p1", "xyz_m": [0.412, -0.1, 0.123], "frame_id": 0},
                                               {"id": "p3", "xyz_m": [0.5, 0.0, 0.2], "frame_id": 0}]
    anchors = requests[2]["measured_anchors"]
    assert len(anchors) == config.P_P1.anchors_max == 8
    assert [a["id"] for a in anchors] == [f"q{i}" for i in range(8)]
    # B2: history targets and the interrupted segment's stop; the private key never reaches log, evidence or history
    history = requests[3]["segment_history"]
    assert [e["segment_id"] for e in history] == ["s1", "s2"]
    assert history[0]["target_xyz_m"] == [0.41, -0.02, 0.38] and "stop" not in history[0]
    assert history[1]["target_xyz_m"] is None
    assert history[1]["stop"] == {"position_error_m": 0.0123, "orientation_error_rad": 0.05}
    evidence = requests[3]["feedback"]["evidence"]
    assert evidence["reason"] == "segment_stall" and P1_TARGET_KEY not in evidence
    ends = [kw for event, kw in logs if event == "v3_segment_end"]
    assert len(ends) == 3 and all(P1_TARGET_KEY not in kw["result"] for kw in ends)
    assert all(P1_TARGET_KEY not in str(kw) for _, kw in logs)
    # B3: the settle review carries the held heights (gripper closed) and the stalled release
    review = requests[5]["feedback"]
    assert review["reason"] == "finish_settle_review"
    assert review["held_heights_above_table_m"] == {"grip_site": 0.123, "lowest_point_between_pads": 0.05}
    assert review["last_release"] == {"reason": "segment_stall",
                                      "note": "the release did not settle; moving away may drag the released object"}
    (p1_log,) = [kw for event, kw in logs if event == "v9_p1_settle_review"]
    assert p1_log == {k: review[k] for k in ("held_heights_above_table_m", "last_release")}
    (settle_log,) = [kw for event, kw in logs if event == "v3_finish_settle_review"]
    assert "last_release" not in settle_log["feedback"]  # added on the settled views, logged as v9_p1_settle_review


def test_settle_review_fields_follow_the_gripper_and_the_latest_open():
    motion = SimpleNamespace(gripper_command="open", held_heights=lambda: {"grip_site": 0.2})
    assert reham._settle_review_p1(motion, None) == {}
    assert reham._settle_review_p1(motion, {"ok": True, "reason": "stable_gap"}) == {}
    assert reham._settle_review_p1(motion, {"ok": False, "reason": "wrist_force_jump"})["last_release"][
        "reason"] == "wrist_force_jump"
    motion.gripper_command = "close"
    assert reham._settle_review_p1(motion, None) == {"held_heights_above_table_m": {"grip_site": 0.2}}


def test_held_heights_from_the_pad_cluster_above_the_visual_table():
    _use(ALL_P1)
    scene = _ThinScene(THIN, [rim(top=-0.010)])
    scene.observe()
    m, h = scene.motion, scene.h
    out = m.held_heights()
    assert out["grip_site"] == round(scene.pose[2] - h.visual_table_z, 3)
    pts = m._pad_component(*h.rb.eef_pose(), THIN)
    assert len(pts) and out["lowest_point_between_pads"] == round(float(pts[:, 2].min()) - h.visual_table_z, 3)
    scene.walls = []
    scene.observe()
    assert m.held_heights()["lowest_point_between_pads"] is None
    m.frames = ()
    assert m.held_heights()["lowest_point_between_pads"] is None
