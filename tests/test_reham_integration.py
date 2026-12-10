"""v9 M0 merge (diagnostics/v9_m0_20261208/MERGE.md): the F0-F5 switches on one robot, alone and all together.

Every segment runs through the real ReHAMMotion.execute() / _contact, with the real DroidSimRobot actuator and force
observer on tests/contact_plant.py's CPU plant (no GPU, no Isaac). A switch whose mechanism a segment never reaches must leave
it bit-identical to v8, and F0-F5 together must equal the switches that do act. Also the merge-time interactions:
F0's retreat runs on its own lead with or without F2 (M0 round 2, notes2/f0v2.md; replaces round 1's back-off on F2's
contact leash), F2 with F5 at a pinned wrist, F3's relay into a real F2 contact move with an F0 close in between, and an
F0-gated thin close that F4 attaches (v8 L1129, _attach).
M0 round 3 merge (diagnostics/v9_m0_20261208/MERGE2.md): grasp sequences (close, contact lift, attach at the transit
start, contact side move) for each switch alone and all together, with F0's retreat, F2's holding rule and F4's
proprioceptive certification in one sequence; F4's hold run through an F0 retreat; the shared 2 mm floor of F2's
holding rule, F4's thin class and v8.
"""
from collections import deque
from dataclasses import replace
import functools
from types import SimpleNamespace

import numpy as np
import pytest

import contact_plant
from reham_robolab import contact_leash, thin_attach, config
from reham_robolab.close_gate import TipAdvance, gate_scope
from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel

ALL = ("F0", "F1", "F2", "F3", "F4", "F5")
ALONE = [(flag,) for flag in ALL]
DOWN = np.array([0.0, 0.0, -1.0])
REJECT = {"ok": False, "reason": "target_exceeds_profile_envelope", "actions": 0}


@functools.lru_cache(maxsize=None)
def _models():
    rm = DroidRobotModel()
    return rm, DroidControllerModel(rm)


@functools.lru_cache(maxsize=None)
def _pose_a():
    """contact_plant's pose A: the start joints, grip-site rotation and position (approach axis R[:, 2] points down)."""
    rm = _models()[0]
    q0 = contact_plant.start_pose(rm, contact_plant.P_A)
    R, p = rm.site_pose(rm.full_q(q0[None]))
    return q0, R[0], p[0]


def _use(flags):
    if flags:
        config.configure("v9", flags)
    else:
        config.reset()


class FingerPlant(contact_plant.WallPlant):
    """WallPlant plus a finger joint. Under a close command the fingers close 0.15 rad per step while they are free:
    "stuck" never, "free" always, "pinned" once the grip site is >= 1 mm above its start height (plan §2.0's
    mechanism: a hand resting on a contact pins the fingers until it lifts). They stop at theta_stop (finger joint,
    rad; theta_max = an empty close on the stop, a little less = something thin pinched between the pads)."""

    def __init__(self, rm, q0, fingers="stuck", theta_stop=0.5, **kwargs):
        super().__init__(rm, q0, **kwargs)
        self.fingers, self.theta_stop = fingers, theta_stop
        self.z0 = self._site_z(q0)

    def _site_z(self, q7):
        return float(self.rm.site_pose(self.rm.full_q(np.asarray(q7, float)[None]))[1][0][2])

    def step(self, action):
        out = super().step(action)
        free = {"stuck": False, "free": True}.get(self.fingers)
        if free is None:
            free = self._site_z(self.data.joint_pos[0, :7]) >= self.z0 + 0.001
        if float(action[0, 7]) > 0 and free:
            self.data.joint_pos[0, 7] = min(self.data.joint_pos[0, 7] + 0.15, self.theta_stop)
        return out


class Rig:
    """ReHAMMotion (contact_plant.make_motion: empty scene) around the plant robot, with an event log, the applied joint
    targets of every step, and the commanded lead (q before the step, p_goal - p) of every command."""

    def __init__(self, q0, fingers="stuck", wall_z=None, sticky=False, theta_stop=0.5):
        rm, cm = _models()
        self.plant = FingerPlant(rm, q0, fingers, theta_stop, wall_z=wall_z, sticky=sticky)
        self.rb = rb = contact_plant.make_robot(rm, self.plant)
        self.actions, self.leads, self.events = [], [], []
        rb.on_step = lambda robot, *args: self.actions.append(robot.last_q_applied.copy())
        step = rb.step

        def record(R, p, **kwargs):
            self.leads.append((rb.q().copy(), np.asarray(p, float) - rb.eef_pose()[1]))
            return step(R, p, **kwargs)

        rb.step = record
        self.m = contact_plant.make_motion(rm, cm, rb, log=lambda event, **kw: self.events.append((event, kw)))
        self.m.grasp_name = self.m.close_pose = None
        self.m._refresh = lambda: None

    def run(self, skill, xyz=None, gripper="open", profile="contact"):
        c = {"skill": skill, "xyz_m": None if xyz is None else [float(x) for x in xyz], "quaternion_wxyz": None,
             "profile": profile, "gripper": gripper}
        return self.m.execute({"object": None, "candidates": [c]})

    def named(self, prefix="v9_"):
        return [event for event, _ in self.events if event.startswith(prefix)]

    def of(self, event):
        return [kw for name, kw in self.events if name == event]

    def lead_steps(self):
        return [float(np.linalg.norm(d)) for _, d in self.leads]


def _same(a, b):
    """Same agent-visible result, same applied joint targets bit for bit, same v9 events."""
    (ra, xa), (rb, xb) = a, b
    assert ra == rb
    assert len(xa.actions) == len(xb.actions)
    assert all(np.array_equal(u, v) for u, v in zip(xa.actions, xb.actions))
    assert xa.named() == xb.named()


# ------------------------------------------------------------------------------- each switch alone, all together
def _move(flags, goal, wall_z=None):
    _use(flags)
    rig = Rig(_pose_a()[0], wall_z=wall_z, sticky=wall_z is not None)
    return rig.run("move_to_pose", goal), rig


@pytest.mark.parametrize("wall", [False, True])
def test_contact_move_each_switch_alone_and_all_together(wall):
    """A contact move_to_pose 3 cm down in free space, or 6 cm down onto a sticky wall 3 cm below. Only F2 acts on it:
    F0, F1, F3, F4 and F5 alone are v8 bit for bit, and F0-F5 together are F2 alone bit for bit."""
    p0 = _pose_a()[2]
    goal, wall_z = (p0 + 0.06 * DOWN, p0[2] - 0.03) if wall else (p0 + 0.03 * DOWN, None)
    runs = {flags: _move(flags, goal, wall_z) for flags in [()] + ALONE + [ALL]}
    v8 = runs[()]
    assert v8[0]["reason"] == ("segment_stall" if wall else "arrived") and not v8[1].named()
    for flags in ALONE:
        if flags != ("F2",):
            _same(runs[flags], v8)
    f2 = runs[("F2",)]
    assert f2[1].named() == ["v9_f2_contact"] and len(f2[1].actions) != len(v8[1].actions)
    if not wall:
        assert f2[0]["ok"] and f2[0]["actions"] < v8[0]["actions"]
    # MERGE2: the free move stays on the free lead, the wall move reaches F2's touch and contact leash
    (summary,) = f2[1].of("v9_f2_contact")
    assert (summary["first_touch_step"] is not None) == wall and (summary["contact_steps"] > 0) == wall
    _same(runs[ALL], f2)


def _close(flags, fingers):
    _use(flags)
    rig = Rig(_pose_a()[0], fingers=fingers)
    return rig.run("set_gripper", gripper="close"), rig


@pytest.mark.parametrize("fingers", ["stuck", "pinned", "free"])
def test_close_from_open_each_switch_alone_and_all_together(fingers):
    """set_gripper(close) from an open gripper. v8 returns stable_gap at step 12 whether or not the fingers moved.
    Only F0 acts on it (F2 leaves holds to v8, and F0's retreat runs on its own lead), so F0-F5 together are F0 alone
    bit for bit."""
    runs = {flags: _close(flags, fingers) for flags in [()] + ALONE + [ALL]}
    v8 = runs[()]
    assert (v8[0]["ok"], v8[0]["reason"], v8[0]["actions"]) == (True, "stable_gap", 12)
    for flags in ALONE:
        if flags != ("F0",):
            _same(runs[flags], v8)
    f0_result, f0 = runs[("F0",)]
    if fingers == "free":
        _same(runs[("F0",)], v8)
    elif fingers == "stuck":
        assert (f0_result["ok"], f0_result["reason"], f0_result["actions"]) == (False, "segment_stall", 16)
        assert f0.named() == ["v9_f0_backoff", "v9_f0_fail"]
        (backoff,) = f0.of("v9_f0_backoff")
        # the first retreat command: fingertips a clearance above where they rested (no advance yet)
        assert backoff["rise_target_mm"] == pytest.approx(backoff["h_sup_mm"] + 1e3 * config.P_F0.clearance_m, abs=0.01)
        assert f0.lead_steps()[6] == pytest.approx(1e-3 * (backoff["rise_target_mm"] - backoff["h_tip_mm"]), abs=2e-5)
    else:
        assert (f0_result["ok"], f0_result["reason"]) == (True, "stable_gap") and f0_result["actions"] > 12
        # Rev 6.3: the fingers stop on the object (~33 mm) after the retreat; the probe confirms the stop
        assert f0.named() == ["v9_f0_backoff", "v9_f0_relieved", "v9_f0_probe", "v9_f0_released"]
        (released,) = f0.of("v9_f0_released")
        assert released["confirmed"] and released["exit_kind"] == "object_stop" and released["scope"] == "open_command"
        assert max(f0.lead_steps()) <= config.P_F0.retreat_lead_m + 1e-9
    _same(runs[ALL], runs[("F0",)])


# ------------------------------------------------------------------------------------------- merge interactions
def test_f0_retreat_runs_on_its_own_lead_with_or_without_f2(monkeypatch):
    """M0 round 2 (notes2/f0v2.md §5): the retreat hold runs on F0's own per-step lead (retreat_lead_m = v8's 5 mm
    set_gripper hold lead), not on F2's contact leash (round 1's merge rule is gone). With F_steady lowered to 10 N,
    L_contact (F2 round 2: rotation-free K) at pose A is about 2 mm, yet F0 + F2 equals F0 alone bit for bit and some
    retreat command exceeds it. [MERGE2: f0v2's test with f2isaac's 10 N, notes MERGE2.md]"""
    monkeypatch.setattr(config, "P_CONTACT_LEASH", replace(config.P_CONTACT_LEASH, F_steady_N=10.0))
    q0, R0, _ = _pose_a()
    rm = _models()[0]
    L0 = contact_leash.leash_lengths(rm.jacobian(rm.full_q(q0[None]))[0], -R0[:, 2])[1]
    assert L0 < 0.0025
    f0 = _close(("F0",), "pinned")
    f02 = _close(("F0", "F2"), "pinned")
    _same(f02, f0)
    _same(_close(ALL, "pinned"), f0)
    assert max(f0[1].lead_steps()) <= config.P_F0.retreat_lead_m + 1e-9 and max(f0[1].lead_steps()) > L0
    assert (f0[0]["ok"], f0[0]["reason"]) == (True, "stable_gap")
    # F2 alone never reaches a set_gripper hold; F0 alone ignores F2's constants
    _same(_close(("F2",), "pinned"), _close((), "pinned"))
    monkeypatch.undo()
    _same(_close(("F0",), "pinned"), f0)


@pytest.mark.parametrize("direction, mechanism", [((1.0, 0.0, 0.0), "v9_f5_escape_bias"),
                                                  ((0.0, 0.0, 1.0), "v9_f5_release")])
def test_f2_and_f5_at_a_pinned_wrist(direction, mechanism):
    """panda_joint5 0.25 mrad past its upper limit, contact move 3 cm. v8 stops on joint 5 after one step and F5 frees it
    (the escape bias or the strict release). F2 alone stops like v8 in both directions (its 6 mm first free step does not
    take joint 5 1 mrad inside its limit), F2 + F5 arrive faster than F5 alone with the same F5 mechanism. F5's biased
    command does not trip F2's touch test (the progress prediction uses the applied target), and F0-F5 together are
    F2 + F5 bit for bit."""
    rm = _models()[0]
    q0 = _pose_a()[0].copy()
    q0[4] = rm.limits[4, 1] + 0.00025
    start = rm.site_pose(rm.full_q(q0[None]))[1][0]
    goal = start + 0.03 * np.asarray(direction)

    def run(flags):
        _use(flags)
        rig = Rig(q0)
        return rig.run("move_to_pose", goal), rig

    runs = {flags: run(flags) for flags in [(), ("F2",), ("F5",), ("F2", "F5"), ALL]}
    v8 = runs[()][0]
    assert (v8["ok"], v8["reason"], v8["joint"], v8["actions"]) == (False, "joint_limit", 5, 1)
    f2, f5, f25 = runs[("F2",)], runs[("F5",)], runs[("F2", "F5")]
    assert (f5[0]["ok"], f5[0]["reason"]) == (True, "arrived") and f5[1].named("v9_f5") == [mechanism]
    assert (f2[0]["ok"], f2[0]["reason"], f2[0]["joint"], f2[0]["actions"]) == (False, "joint_limit", 5, 1)
    assert (f25[0]["ok"], f25[0]["reason"]) == (True, "arrived") and f25[1].named("v9_f5") == [mechanism]
    assert f25[0]["actions"] < f5[0]["actions"]
    (summary,) = f25[1].of("v9_f2_contact")
    assert summary["first_touch_step"] is None and summary["free_ratio_min"] > config.P_F2.touch_ratio
    _same(runs[ALL], f25)


@pytest.mark.parametrize("joint, direction, side, inside", [(7, (0.0, 1.0, 0.0), 1, 0.030), (7, (0.0, 1.0, 0.0), 1, 0.015),
                                                            (6, (0.0, 0.0, 1.0), 0, 0.030)])
def test_f2_free_lead_is_still_caught_by_the_joint_limit_preview(joint, direction, side, inside):
    """F2's free lead (up to 6 mm, v8 5 mm) driving a joint into its limit: _contact's one-step joint preview still
    scales the command at the 10 mrad bound and the move stops on that joint (joint_limit), with no less margin than
    v8 leaves; F5 adds nothing here (F2 + F5 == F2 bit for bit), and neither do the other switches (MERGE2: F0-F5 ==
    F2 bit for bit)."""
    rm = _models()[0]
    lim = rm.limits[:7]
    j = joint - 1
    q0 = _pose_a()[0].copy()
    q0[j] = lim[j, 1] - inside if side else lim[j, 0] + inside  # pose A: +y drives joint 7 up, +z drives joint 6 down
    start = rm.site_pose(rm.full_q(q0[None]))[1][0]
    goal = start + 0.05 * np.asarray(direction)
    out = {}
    for flags in [(), ("F2",), ("F2", "F5"), ALL]:
        _use(flags)
        rig = Rig(q0)
        result = rig.run("move_to_pose", goal)
        qs = np.array([q for q, _ in rig.leads] + [rig.rb.q()])[:, :7]
        out[flags] = (result, rig, np.minimum(qs[:, j] - lim[j, 0], lim[j, 1] - qs[:, j]).min())
    v8, f2, f25 = out[()], out[("F2",)], out[("F2", "F5")]
    assert max(f2[1].lead_steps()) > 0.0055  # F2's free lead is longer than v8's 5 mm here
    for result, _, margin in (v8, f2):
        assert (result["ok"], result["reason"], result["joint"]) == (False, "joint_limit", joint)
        assert margin >= 0.010
    assert f2[2] >= v8[2] - 0.001
    _same(f25[:2], f2[:2])
    _same(out[ALL][:2], f2[:2])


class StandoffTrace:
    """Fake TRACE for _transit: certifies the first slide end it is offered, stops `standoff` short of it along the
    approach axis, and leaves the plant robot at rest there (an IK teleport)."""

    def __init__(self, rig, standoff=0.02):
        self.rig, self.standoff = rig, standoff
        self.last_end = self.last_standoff = None

    def move(self, ends, tag, **kwargs):
        rm, rb = _models()[0], self.rig.rb
        end = next(e for e in ends if e.standoff != 0.0)
        self.last_end, self.last_standoff = end, self.standoff
        q = rm.solve_ik(end.R, end.p - self.standoff * end.approach, rb.q()[:7], n_random=16)[0]
        self.rig.plant.data.joint_pos[0, :7], self.rig.plant.data.joint_vel[:] = q, 0.0
        rb._init_controller()
        return SimpleNamespace(status="done")


def _relay(flags, between=None):
    """Transit to pose A's position with a certified 2 cm standoff, optionally one segment in between, then a contact
    move_to_pose 6.5 cm past the nominal end (8.5 cm from the measured start)."""
    _use(flags)
    q0, R0, p0 = _pose_a()
    rig = Rig(q0)
    rig.m.h.tm, rig.m.h.last_move = StandoffTrace(rig), "nothing certified"
    transit = rig.run("move_to_pose", p0, profile="transit")
    assert (transit["ok"], transit["reason"]) == (True, "arrived")
    assert transit["position_error_m"] == pytest.approx(0.02, abs=1e-4)
    assert (getattr(rig.m, "_standoff_relay", None) is not None) == ("F3" in flags)
    if between is not None:
        rig.run(*between)
    rig.actions.clear()
    return rig.run("move_to_pose", p0 + 0.065 * R0[:, 2]), rig


def test_f3_relay_into_a_real_contact_move_with_every_switch():
    """The relay serves the next contact move, which runs on the real _contact: v8 law under F3 alone, F2's lead under
    F2 + F3, and F0-F5 together equal F2 + F3 bit for bit. Rev 6.3: a segment in between that does not move the hand
    passes the relay on while the hand stays within v8's arrival tolerance (2 mm, 0.04 rad) of the certified standoff;
    here an F0-gated close that fails with stuck fingers after its retreat (rise target h_sup + c = 2 mm) leaves the
    site 1.93 mm from it, so the move is relayed. A motion segment in between uses the relay up, and the move gets
    v8's envelope verdict again."""
    assert _relay(())[0] == REJECT
    f3, f23 = _relay(("F3",)), _relay(("F2", "F3"))
    for result, rig in (f3, f23):
        assert (result["ok"], result["reason"]) == (True, "arrived")
        (relay,) = rig.of("v9_f3_relay")
        assert relay["relayed"] == [0] and relay["start_axial_m"] == pytest.approx(-0.02, abs=1e-4)
        assert rig.m._standoff_relay is None
    assert f23[0]["actions"] < f3[0]["actions"] and f23[1].of("v9_f2_contact")
    _same(_relay(ALL), f23)
    result, rig = _relay(ALL, between=("set_gripper", None, "close"))
    assert (result["ok"], result["reason"]) == (True, "arrived")
    assert rig.named("v9_f0") == ["v9_f0_backoff", "v9_f0_fail"]
    (carry,) = rig.of("v9_f3_relay_carry")
    assert carry["kept"] and carry["position_error_m"] == pytest.approx(0.00193, abs=2e-5)
    assert [(e["relayed"], e["carried_segments"]) for e in rig.of("v9_f3_relay")] == [([], 0), ([0], 1)]
    result, rig = _relay(ALL, between=("move_relative", [0.0, 0.0, 0.003]))
    assert result == REJECT and not rig.of("v9_f3_relay_carry")
    assert [e["relayed"] for e in rig.of("v9_f3_relay")] == [[]]


class ThinHand:
    """Fake hand for set_gripper on test_thin_attach's thin-rim scene: the pads close 15 mm per step to the thin-rim gap and
    the hand holds still."""

    def __init__(self, scene, gap, R):
        self.scene, self.gap, self.R = scene, gap, R
        self.steps, self.posture = 0, np.zeros(7)
        self.payload_torque = np.zeros(7)
        self.set_payload_attached = scene.flags.append

    def q(self):
        return np.zeros(9)

    def joint_vel(self):
        return np.zeros(9)

    def wrench(self):
        return np.zeros(3), np.zeros(3)

    def finger_opening(self):
        return self.scene.opening

    def eef_pose(self):
        return self.R.copy(), self.scene.pose.copy()

    def step(self, R, p, grip=None, posture=None, **kwargs):
        self.steps += 1
        if grip is not None and grip > 0:
            self.scene.opening = max(self.gap, self.scene.opening - 0.015)


@pytest.mark.parametrize("flags", [(), ("F0",), ("F4",), ("F0", "F4"), ALL])
def test_f0_gated_thin_close_then_f4_thin_attach(flags):
    """A close from open onto a 1.4 mm mug rim settles at 1.6 mm. F0's gate sees the fingers move, so the close returns
    v8's stable_gap; v8 L1129 leaves gap_floor unset at <= 2 mm. A transit right after the close keeps v8's empty hand;
    after a 12 mm lift with the finger off its stop F4 (only) attaches the rim, and a thin grip at <= 2 mm is then not
    grip_lost (round-2 rule, notes2/f4mask.md §7)."""
    from test_thin_attach import R_TOP, THIN, _ThinScene, rim

    _use(flags)
    scene = _ThinScene(0.0847, [rim()])
    m, h = scene.motion, scene.h
    m.rb = h.rb = ThinHand(scene, THIN, R_TOP)
    h.rm.limits = np.tile([-2.0, 2.0], (7, 1))
    m.gripper_command, m.gaps, m._obstacle_stop = "open", deque(maxlen=5), None
    m._self_collision = lambda: None
    m._contact_predictor = lambda q, posture, bias=None: (lambda displacement: q[:7])
    result = m._contact({"skill": "set_gripper", "gripper": "close"}, R_TOP, scene.pose.copy(), "white mug")
    assert result == (True, "stable_gap", {}) and m.rb.steps == 12
    assert scene.opening == THIN and m.gap_floor is None
    assert not [e for e, _ in scene.events if e.startswith("v9_f0_")]
    scene.observe()
    assert m._attach("white mug") and h.held is None and m.gap_floor is None and not scene.flags
    scene.lift(0.012)  # contact-lift steps: the hand rises, one _gap_event reading per step
    scene.observe()
    assert m._attach("white mug")
    if "F4" in flags:
        assert h.held == 1 and m._thin_attached and scene.flags == [True] and m.gap_floor == pytest.approx(THIN)
        assert m._gap_event(THIN) is None and h.held == 1
    else:
        assert h.held is None and m.gap_floor is None and not scene.flags


# ------------------------------------------------------- MERGE2 (M0 round 3): grasp sequences, F0 x F2 x F4 interactions
def _theta_at_gap(gap):
    """Finger joint (rad) at a pad opening, from the model's gap table (exact inverse of opening_from_theta)."""
    rm = _models()[0]
    return float(np.interp(gap, rm.pad_gaps[::-1], rm.pad_thetas[::-1]))


# fingers, finger stop: a 1.4 mm rim pinched at 1.60 mm (0.46 mrad off the stop), the same rim after a pin, a close that
# settles at 3 mm (a grasp to v8: above its 2 mm floor), and an empty close after a pin (on the stop)
GRASPS = {
    "thin": ("free", lambda rm: rm.theta_max - 4.6e-4),
    "pinned_thin": ("pinned", lambda rm: rm.theta_max - 4.6e-4),
    "grasp_3mm": ("free", lambda rm: _theta_at_gap(0.003)),
    "pinned_empty": ("pinned", lambda rm: rm.theta_max),
}


def _attachable(rig):
    """v8's attach body on the plant rig with stubbed perception: SAM returns nine points in the slot between the pads
    (grip-site y -10..10 mm, z 0..20 mm), the pad component none, and the scene bookkeeping does nothing. F4's
    certification never reads them; they only give v8's attach something to model."""
    m, h, rb = rig.m, rig.m.h, rig.rb
    h.gripper_geom = {"pad_z": (-0.019, 0.019), "pad_y": 0.011, "pad_inner_open": 0.04}
    h.id_map, h.objects = {}, {}
    h.table_xy, h.visual_table_z = (0.1, 0.7, -0.3, 0.3), 0.0
    h.scene = SimpleNamespace(lo=np.array([0.0, -0.5, -0.1]), finalize=lambda: None)
    h._clear_vacated = h._clear_held_ghost = h._forget_free = lambda *args: None
    local = np.array([[0.0, y, z] for y in (-0.01, 0.0, 0.01) for z in (0.0, 0.01, 0.02)])

    def object_points(name, refs, holding=False):
        R, p = rb.eef_pose()
        return p + local @ R.T

    m._object_points = object_points
    m._pad_component = lambda R, p, opening, max_radius=None: np.empty((0, 3))
    return rig


def _grasp(flags, case, lift=0.015):
    """set_gripper(close) from open at pose A -> contact lift `lift` -> _attach (what a transit start does) -> contact
    side move 15 mm. Returns ([close, lift, (attach returned, h.held), side], rig); rig.marks = actions after each
    segment, rig.openings = finger opening after each segment."""
    fingers, stop = GRASPS[case]
    _use(flags)
    rig = _attachable(Rig(_pose_a()[0], fingers=fingers, theta_stop=stop(_models()[0])))
    rig.marks, rig.openings, out = [], [], []
    for step in (lambda: rig.run("set_gripper", gripper="close"), lambda: rig.run("move_relative", [0.0, 0.0, lift]),
                 lambda: (rig.m._attach("rim"), rig.m.h.held), lambda: rig.run("move_relative", [0.0, 0.015, 0.0])):
        out.append(step())
        rig.marks.append(len(rig.actions))
        rig.openings.append(rig.rb.finger_opening())
    return out, rig


def _same_actions(xa, xb, upto=None):
    """Same applied joint targets bit for bit (the first `upto` of them)."""
    a, b = xa.actions[:upto], xb.actions[:upto]
    assert len(a) == len(b) and all(np.array_equal(u, v) for u, v in zip(a, b))


def _segments(out):
    """The three segment results (close, lift, side), without the attach entry."""
    return [out[0], out[1], out[3]]


@pytest.mark.parametrize("case", ["thin", "pinned_thin", "grasp_3mm"])
def test_grasp_sequence_each_switch_alone_and_all_together(case):
    """close -> contact lift 15 mm -> attach (a transit start) -> contact side move 15 mm through the real execute() /
    _contact on the plant, v8, each switch alone, the acting combinations and F0-F5 (MERGE2.md step 6).
    thin: free fingers pinch a rim at 1.60 mm. F0, F1, F3, F5 alone are v8 bit for bit. F2 runs both moves on its free
    lead (a <= 2 mm close is v8's empty hand). F4 moves like v8 and certifies the hold at the attach (rise >= lift_m
    during the lift); F2 + F4: the attached hand then gets v8's law from F2's holding rule; F0-F5 == F2 + F4.
    pinned_thin: the fingers stay pinned until the hand rises 1 mm. v8 returns stable_gap with them held open (gap_floor
    84.7 mm) and its lift ends in grip_lost once they shut; F2 alone reads the held-open fingers as a grasp (v8's law on
    the lift, F2 on the side move after the grip_lost); F4 alone hands the shut-on-the-rim grip over to its thin rule
    (Rev 6.6 section F) instead of grip_lost, but its lift after the shut is too short to certify.
    F0 retreats, the fingers close on the rim, the lift arrives; with F4 the run starts during the retreat, so it
    certifies with more rise than the lift alone. F0-F5 == F0 + F2 + F4.
    grasp_3mm: a close that settles at 3 mm is a grasp to v8 (attached at the transit start) and to F2's holding rule:
    every switch moves like v8 bit for bit; F2 only logs v9_f2_off_holding on both moves."""
    combos = {"thin": [("F2", "F4")], "pinned_thin": [("F0", "F4"), ("F0", "F2", "F4")], "grasp_3mm": []}[case]
    runs = {flags: _grasp(flags, case) for flags in [()] + ALONE + combos + [ALL]}
    (v8, rig8) = runs[()]
    close8, lift8, attach8, side8 = v8
    assert (close8["ok"], close8["reason"], close8["actions"]) == (True, "stable_gap", 12) and not rig8.named()
    assert side8["reason"] == "arrived"
    f2, f4 = runs[("F2",)], runs[("F4",)]
    f2_off = [kw for kw in f2[1].of("v9_f2_off_holding")]
    if case == "thin":
        assert rig8.openings[0] == pytest.approx(0.0016, abs=1e-5) and lift8["reason"] == "arrived"
        assert attach8 == (True, None)  # v8: a close at <= 2 mm is an empty hand
        for flags in [("F0",), ("F1",), ("F3",), ("F5",)]:
            _same(runs[flags], (v8, rig8))
        # F2: both moves on the free lead, faster than v8's 5 mm lead
        assert f2[1].named() == ["v9_f2_contact", "v9_f2_contact"] and f2[0][2] == (True, None)
        assert f2[0][1]["actions"] < lift8["actions"] and f2[0][3]["actions"] < side8["actions"]
        # F4: v8's motion bit for bit; the hold is certified at the attach and modelled by v8's attach body
        assert _segments(f4[0]) == _segments(v8) and f4[0][2] == (True, 1)
        _same_actions(f4[1], rig8)
        (check,) = f4[1].of("v9_f4_thin_check")
        assert check["certified"] and check["rise_mm"] >= 1e3 * config.P_F4.lift_m and f4[1].named() == ["v9_f4_thin_check"]
        assert f4[1].m._thin_attached and f4[1].rb._payload_attached
        # F2 + F4: F2's close and lift bit for bit, the certified attach, then v8's law for the held rim (no F2 segment)
        f24 = runs[("F2", "F4")]
        _same_actions(f24[1], f2[1], upto=f2[1].marks[1])
        assert f24[1].named() == ["v9_f2_contact", "v9_f4_thin_check", "v9_f2_off_holding"]
        assert f24[0][2] == (True, 1) and f24[1].of("v9_f2_off_holding")[0]["attached"] is True
        assert f24[1].m._f2_segment is None and f24[0][3]["reason"] == "arrived"
        _same(runs[ALL], f24)
    elif case == "pinned_thin":
        assert rig8.openings[0] == pytest.approx(0.08469, abs=1e-4)  # v8: stable_gap with the gripper held open
        assert (lift8["ok"], lift8["reason"]) == (False, "grip_lost") and attach8 == (True, None)
        for flags in [("F1",), ("F3",), ("F5",)]:
            _same(runs[flags], (v8, rig8))
        # F2 alone: the lift starts "close" with the fingers 84.7 mm open -> holding rule -> v8's law bit for bit
        assert _segments(f2[0])[:2] == _segments(v8)[:2]
        _same_actions(f2[1], rig8, upto=rig8.marks[1])
        assert f2[1].named() == ["v9_f2_off_holding", "v9_f2_contact"] and f2_off[0]["attached"] is False
        assert f2_off[0]["gap_mm"] == pytest.approx(84.69, abs=0.01)
        # F4 alone (Rev 6.6 section F grip handover): the fingers shut on the rim off their stop during the lift, so
        # v8's grip_lost becomes a handover to F4's thin rule and the lift arrives (v8's commands up to the shut). The
        # run kept from the shut has only ~4 mm of rise (< lift_m), but a handed-over hold is a hold under F4's thin
        # rule already, so the transit-start attach models it at once (Rev 6.6; before, v8 refused the gap floor over
        # a <= 2 mm close with payload_not_visible).
        assert f4[0][0] == close8 and f4[0][1]["reason"] == "arrived" and f4[0][2] == (True, 1)
        assert len(f4[1].of("v9_f4_handover_attach")) == 1
        _same_actions(f4[1], rig8, upto=rig8.marks[1])
        (handover,) = f4[1].of("v9_f4_grip_handover")
        assert handover["gap_mm"] == pytest.approx(1.6, abs=0.01) and handover["attached"] is False
        (check,) = f4[1].of("v9_f4_thin_check")
        assert not check["certified"] and 0.0 < check["rise_mm"] < 1e3 * config.P_F4.lift_m
        # F0: retreat, the fingers shut on the 1.6 mm rim (Rev 6.3: closed-empty exit, no probe), the lift arrives
        f0 = runs[("F0",)]
        assert f0[1].named() == ["v9_f0_backoff", "v9_f0_relieved", "v9_f0_released"]
        assert (f0[0][0]["ok"], f0[0][0]["reason"]) == (True, "stable_gap") and f0[0][0]["actions"] > 12
        assert f0[1].openings[0] == pytest.approx(0.0016, abs=1e-5) and f0[0][1]["reason"] == "arrived"
        # F0 + F4: the run starts during the retreat; it certifies with more rise than the 15 mm lift gives
        f04 = runs[("F0", "F4")]
        _same_actions(f04[1], f0[1])
        (check,) = f04[1].of("v9_f4_thin_check")
        assert check["certified"] and check["rise_mm"] > 15.0 and f04[0][2] == (True, 1)
        # F0 + F2 + F4: F2 on the lift (the fingers shut at 1.6 mm), certified, v8's law on the side move
        f024 = runs[("F0", "F2", "F4")]
        assert f024[1].named() == ["v9_f0_backoff", "v9_f0_relieved", "v9_f0_released", "v9_f2_contact",
                                   "v9_f4_thin_check", "v9_f2_off_holding"]
        assert f024[0][2] == (True, 1) and f024[1].m._f2_segment is None
        _same(runs[ALL], f024)
    else:
        assert rig8.openings[0] == pytest.approx(0.003, abs=1e-6) and lift8["reason"] == "arrived"
        assert attach8 == (True, 1)  # v8's own attach (> 2 mm, settled)
        for flags in ALONE:
            result, rig = runs[flags]
            assert result == v8
            _same_actions(rig, rig8)
            assert rig.named() == (["v9_f2_off_holding"] * 2 if flags == ("F2",) else [])
        assert [kw["attached"] for kw in f2_off] == [False, True]
        _same(runs[ALL], f2)


@pytest.mark.parametrize("case", ["pinned_thin", "pinned_empty"])
def test_f4_hold_run_through_an_f0_retreat(case):
    """MERGE2 interaction 7b. F4 reads the finger on every contact step, F0's retreat steps included. A rim pinched
    during the retreat starts the run there, but the retreat alone does not reach lift_m (here the fingers shut ~9 mm
    into it; in Isaac they ride the support, so it is only c + the lag); the following lift certifies, counting the
    retreat's rise. An empty pinned close (finger on its stop) never starts a run, through the retreat and the lift.
    A re-close is v8's close->close path (gate_scope None at 1.6 mm, MERGE2 7c) and keeps the run; set_gripper(open)
    clears it."""
    _use(("F0", "F4"))
    fingers, stop = GRASPS[case]
    rig = _attachable(Rig(_pose_a()[0], fingers=fingers, theta_stop=stop(_models()[0])))
    close = rig.run("set_gripper", gripper="close")
    assert (close["ok"], close["reason"]) == (True, "stable_gap") and rig.named()[-1] == "v9_f0_released"
    run = rig.m._thin_run
    if case == "pinned_empty":
        assert run.readings == 0 and rig.rb.finger_opening() == pytest.approx(0.0015471, abs=1e-7)
    else:
        assert run.readings > 0 and 0.0 < run.rise < config.P_F4.lift_m and not run.certified
    assert rig.run("move_relative", [0.0, 0.0, 0.015])["reason"] == "arrived"
    assert gate_scope(rig.m.gripper_command, rig.rb.finger_opening(), TipAdvance.of(_models()[0])) is None
    readings = run.readings
    assert rig.run("set_gripper", gripper="close")["reason"] == "stable_gap"
    assert run.readings == (0 if case == "pinned_empty" else readings + 12) and rig.named("v9_f0") == [
        "v9_f0_backoff", "v9_f0_relieved", "v9_f0_released"]
    assert rig.m._attach("rim")
    (check,) = rig.of("v9_f4_thin_check")
    if case == "pinned_empty":
        assert not check["certified"] and check["readings"] == 0 and rig.m.h.held is None
    else:
        assert check["certified"] and check["rise_mm"] > 15.0 and rig.m.h.held == 1
    rig.run("set_gripper", gripper="open")
    assert rig.m._thin_run.readings == 0 and rig.m.h.held is None and not rig.rb._payload_attached


@pytest.mark.parametrize("gap_mm, holding", [(1.95, False), (2.05, True)])
def test_f2_holding_rule_and_f4_thin_class_share_v8s_2mm_floor(gap_mm, holding):
    """MERGE2 interaction 7e. F2's holding rule (command "close" and opening > 2 mm), v8's empty-hand floor (_attach,
    _gap_event: <= 2 mm) and F4's thin class (<= thin_gap_m = 2 mm) split closes at the same opening, so a close that
    settles in (2, 4] mm is a grasp to all three: F2 off (v8's law), v8's attach, F4 not involved; at <= 2 mm F2 treats
    the hand as empty until F4 certifies a hold (h.held set, then F2 off)."""
    rm, gap = _models()[0], 1e-3 * gap_mm
    assert config.P_F4.thin_gap_m == 0.002
    assert thin_attach.off_stop(gap, rm) == (not holding) and (gap <= 0.002) == (not holding)
    _use(ALL)
    rig = Rig(_pose_a()[0], fingers="stuck")
    rig.plant.data.joint_pos[0, 7] = _theta_at_gap(gap)
    rig.m.gripper_command = "close"
    assert rig.rb.finger_opening() == pytest.approx(gap, abs=1e-9)
    assert rig.run("move_relative", [0.0, 0.0, 0.012])["reason"] == "arrived"
    assert rig.named() == (["v9_f2_off_holding"] if holding else ["v9_f2_contact"])
