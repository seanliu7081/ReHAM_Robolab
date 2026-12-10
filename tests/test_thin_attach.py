"""v9 F4 thin_attach, round-2 rule (diagnostics/v9_m0_20261208/notes2/f4mask.md §7; plan Rev 6.1 §2.4 intent and the
M0 F4 gate: no attach for a nearby empty close, no false detach of a held rim). No GPU, no Isaac.

A close that settles at or below v8's 2 mm floor attaches only when proprioception certifies a hold: the finger joint is
off its closed stop and, during one uninterrupted run of such readings, the hand rose >= lift_m. The payload model then
comes from v8's own attach. The hold is released when the finger is back at its stop on release_readings readings.

The camera scenes are synthetic: two pinhole cameras look along the closing axis at thin walls and at the closed pads,
which the robot mask covers. Here they only supply v8's payload model; the certification never reads them.
"""
from collections import deque
import functools
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab import thin_attach, config
from reham_robolab.droid_model import DroidRobotModel
from reham_robolab.droid_sim import Frame
from reham_robolab.exceptions import StageFailure
from reham_robolab.motion import Checker
from reham_robolab.perception import SceneMap
from reham_robolab.reham import HELD_MAX_RADIUS, ReHAMHarness, ReHAMMotion
from test_held_and_carve import _HeldScene
from test_payload_dynamics import LoadedArm, make_robot

# DroidRobotModel.gripper_geometry at init_q7 (pad_inner_open simplified so q[7] - q[8] is the opening).
GEOM = {"pad_z": (-0.019, 0.019), "pad_y": 0.011, "pad_inner_open": 0.04}
# Closed pad tips in the grip-site frame (collision samples): inner face at half the opening, outer face 7.2 mm,
# |y| <= 11 mm, z from -5.5 to 32.5 mm (the pads sweep 13.5 mm forward when they close).
PAD_OUTER_X, PAD_Y, PAD_Z = 0.0072, 0.011, (-0.0055, 0.0325)
# Top-down grasp, as at init_q7: x_site = world +y (closing axis), y_site = world +x, z_site = world down.
R_TOP = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
K = np.array([[300., 0., 100.], [0., 300., 80.], [0., 0., 1.]])
CAM_D, CAM_Z = 0.30, 0.03  # cameras 0.30 m away on either side, level with z_site = 30 mm
# Empty close = the finger on its stop (DroidRobotModel.opening_from_theta(theta_max), asserted below; v8 logs it rounded
# as 1.550 mm). A thin-rim close: v8 logged 1.570-1.630 mm; 1.6 mm is 0.46 mrad off the stop.
EMPTY, THIN = 0.0015471035531940533, 0.0016


@functools.lru_cache(maxsize=None)
def _model():
    return DroidRobotModel()


def gap_at(deficit):
    """Pad opening with the finger `deficit` rad off its closed stop (the model's gap table)."""
    rm = _model()
    return float(rm.opening_from_theta(rm.theta_max - deficit))


def rim(t=0.0014, half_width=0.040, top=0.0, height=0.095):
    """A thin mug wall (site-frame box) through the slot between the pads, held at its rim."""
    return (-t / 2, t / 2, -half_width, half_width, top, top + height)


def wall_beside_pad(gap, t=0.005):
    """A cup wall `gap` outside the +x pad's outer face, facing the closing axis."""
    return (PAD_OUTER_X + gap, PAD_OUTER_X + gap + t, -0.040, 0.040, -0.020, 0.095)


class _ThinScene:
    def __init__(self, opening=THIN, walls=()):
        self.pose = np.array([0.40, 0.0, 0.30])
        self.opening = opening
        self.walls = list(walls)
        self.hidden = []  # site-frame (y0, y1, z0, z1) windows whose wall pixels the robot mask also claims
        self.flags, self.events, self.step = [], [], 0
        model = _model()
        h = ReHAMHarness.__new__(ReHAMHarness)
        h.table_xy = (0.10, 0.70, -0.30, 0.30)
        h.table_z = h.visual_table_z = 0.10
        h.scene = SceneMap([0.15, -0.25, 0.08], [0.65, 0.25, 0.50], res=0.01, table_z=h.table_z, table_xy=h.table_xy)
        h.scene.out_of_view_free_z = 0.22
        h.gripper_geom = dict(GEOM)
        h.objects, h.id_map = {}, {}
        h.held = h.held_width = h.recorder = None
        h.rm = SimpleNamespace(points=SimpleNamespace(group=np.array([]), radius=np.array([])),
                               site_pose=lambda q: (np.repeat(R_TOP[None], len(q), axis=0), q[:, :3]),
                               pad_gaps=model.pad_gaps, pad_thetas=model.pad_thetas, theta_max=model.theta_max)
        h.rb = SimpleNamespace(eef_pose=lambda: (R_TOP.copy(), self.pose.copy()), finger_opening=lambda: self.opening,
                               payload_torque=np.zeros(7), set_payload_attached=self.flags.append, steps=0)
        h.checker = Checker(h.rm, h.scene, h.objects)
        h.carve_robot = lambda: None
        h.log = lambda event, **kw: self.events.append((event, kw))
        h.seg = SimpleNamespace(detect=lambda rgb, query: [])
        self.h = h
        m = self.motion = ReHAMMotion.__new__(ReHAMMotion)
        m.h, m.rb, m.frames = h, h.rb, ()
        m.gripper_command = "close"
        m.grasp_name = m.close_pose = m.gap_floor = None
        m.gaps = deque([opening] * 5, maxlen=5)
        m._held_radius = HELD_MAX_RADIUS

    def pads(self):
        x = 0.5 * self.opening
        return [(x, PAD_OUTER_X, -PAD_Y, PAD_Y, *PAD_Z), (-PAD_OUTER_X, -x, -PAD_Y, PAD_Y, *PAD_Z)]

    def frames(self):
        self.step += 1
        rows, cols = np.indices((160, 200))
        un, vn = (cols + 0.5 - K[0, 2]) / K[0, 0], (rows + 0.5 - K[1, 2]) / K[1, 1]
        out = []
        for name, s in (("external_left", -1), ("external_right", 1), ("wrist", -1)):
            T = np.eye(4)
            T[:3, :3] = np.column_stack([(-s, 0., 0.), (0., 0., -1.), (0., -s, 0.)])
            T[:3, 3] = self.pose + [0., s * CAM_D, -CAM_Z]
            depth = np.full(rows.shape, np.nan)
            robot = np.zeros(rows.shape, bool)
            boxes = [(b, False) for b in self.walls] + [(b, True) for b in self.pads()]
            for (x0, x1, y0, y1, z0, z1), is_robot in boxes:
                d = CAM_D - s * (x1 if s > 0 else x0)  # the face toward this camera
                y, z = -s * d * un, CAM_Z + d * vn  # site-frame y and z of the ray at that depth
                hit = (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1) & ~(d >= depth)
                depth[hit], robot[hit] = d, is_robot
                if not is_robot:
                    for wy0, wy1, wz0, wz1 in self.hidden:
                        robot |= hit & (y >= wy0) & (y <= wy1) & (z >= wz0) & (z <= wz1)
            q = np.r_[self.pose, np.zeros(4), self.opening / 2, -self.opening / 2]
            out.append(Frame(name, np.zeros((*rows.shape, 3), np.uint8), depth.astype(np.float32), K, T, robot,
                             self.step, q))
        return out

    def observe(self):
        self.motion.observe(*self.frames())

    def steps(self, dz=0.0, n=1, opening=None):
        """n control steps as _contact runs them: the robot steps (the hand moves dz in total), then one _gap_event
        reading per step. Returns the last _gap_event result."""
        m, why = self.motion, None
        for _ in range(n):
            if opening is not None:
                self.opening = opening
            self.pose[2] += dz / n
            m.rb.steps += 1
            why = m._gap_event(m.rb.finger_opening())
        return why

    def lift(self, dz=0.012, n=12):
        return self.steps(dz, n)

    def named(self, event):
        return [kw for e, kw in self.events if e == event]


def _attached_thin(walls=None, lift=0.012):
    config.configure("v9", "F4")
    scene = _ThinScene(THIN, [rim()] if walls is None else walls)
    scene.lift(lift)
    scene.observe()
    assert scene.motion._attach("white mug")
    return scene


# ---------------------------------------------------------------------------------------------------- helpers
def test_deficit_reads_the_finger_off_its_stop_from_the_model_gap_table():
    rm = _model()
    assert EMPTY == rm.opening_from_theta(rm.theta_max)
    assert thin_attach.deficit(EMPTY, rm) == 0.0 and thin_attach.deficit(0.0010, rm) == 0.0
    for d in (1e-6, 1e-5, 4.6e-4, 2.88e-3):
        assert thin_attach.deficit(gap_at(d), rm) == pytest.approx(d, abs=1e-12)
    assert thin_attach.deficit(THIN, rm) == pytest.approx((THIN - EMPTY) / 0.11388, rel=1e-3)  # 0.46 mrad
    # Hold threshold 1e-5 rad = 1.1 um of gap; the thin class ends at v8's 2 mm floor (v8's own attach above it).
    assert thin_attach.off_stop(gap_at(1.01e-5), rm) and not thin_attach.off_stop(gap_at(0.99e-5), rm)
    assert thin_attach.off_stop(0.0020, rm) and not thin_attach.off_stop(0.00201, rm)
    assert thin_attach.at_stop(EMPTY, rm) and thin_attach.at_stop(gap_at(0.99e-5), rm)
    assert not thin_attach.at_stop(gap_at(1.01e-5), rm) and not thin_attach.at_stop(THIN, rm)


def test_the_real_finger_readout_puts_an_empty_close_exactly_on_the_stop():
    """DroidSimRobot reads Isaac's float32 finger joint, clips it to theta_max and maps it through the model's table."""
    rm = _model()
    rb = make_robot(rm, LoadedArm(rm, 0.0))
    for joint, deficit in ((np.float32(np.pi / 4), 0.0), (np.float32(0.7853982) + np.float32(1e-6), 0.0),
                           (np.float32(rm.theta_max - 4.6e-4), 4.6e-4)):
        rb.robot.data.joint_pos[0, 7] = joint
        assert thin_attach.deficit(rb.finger_opening(), rm) == pytest.approx(deficit, abs=1e-7)
    rb.robot.data.joint_pos[0, 7] = np.float32(np.pi / 4)
    assert thin_attach.deficit(rb.finger_opening(), rm) == 0.0 and rb.finger_opening() == EMPTY


def test_hold_run_needs_an_uninterrupted_rise_off_the_stop():
    rm, run = _model(), thin_attach.HoldRun()
    # Pinched, pressed 5 mm down, then up: 9.9 mm above the run's lowest point is not enough, 10.1 mm is.
    for step, z in enumerate((0.300, 0.297, 0.295, 0.300, 0.3049)):
        assert not run.read(step, z, THIN, rm)
    assert run.rise == pytest.approx(0.0099) and run.readings == 5
    assert run.read(5, 0.3051, THIN, rm) and run.certified
    assert run.read(5, 0.3051, THIN, rm)  # a second reading at the same step (the transit start) keeps the run
    assert run.record() == {"deficit_mrad": pytest.approx(0.4645, abs=1e-3), "rise_mm": 10.1, "readings": 7,
                            "certified": True}
    # One reading at the stop ends the run; the hand's height before it no longer counts.
    assert not run.read(6, 0.3100, EMPTY, rm) and run.readings == 0 and not run.certified
    assert not run.read(7, 0.3150, THIN, rm) and run.rise == 0.0
    # A step the harness did not read (an unattached transit) breaks the run as well.
    assert not run.read(9, 0.3400, THIN, rm) and run.readings == 1 and run.rise == 0.0
    assert not run.read(10, 0.3440, THIN, rm) and run.rise == pytest.approx(0.004)
    # An open command or a gap above v8's 2 mm floor ends it too.
    assert not run.read(11, 0.3600, THIN, rm, closed=False) and run.readings == 0
    assert not run.read(12, 0.3700, 0.0021, rm) and run.readings == 0
    assert not run.read(13, 0.3800, THIN, rm) and not run.read(None, 0.3900, THIN, rm) and run.readings == 1


# ------------------------------------------------------------------------- (a) thin rim held and lifted -> attach
@pytest.mark.parametrize("top", [-0.010, 0.0, 0.020])
def test_a_thin_rim_attaches_once_the_hand_has_risen_off_the_stop(top):
    config.configure("v9", "F4")
    scene = _ThinScene(THIN, [rim(top=top)])
    h, m = scene.h, scene.motion
    scene.observe()
    # Right after the close (no lift yet) the hand is v8's empty hand.
    assert m._attach("white mug") and h.held is None and m.gap_floor is None and not scene.flags
    first, = scene.named("v9_f4_thin_check")
    assert not first["certified"] and first["readings"] == 1
    assert first["deficit_mrad"] == pytest.approx(0.4645, abs=1e-3)
    scene.lift(0.009, n=9)
    scene.observe()
    assert m._attach("white mug") and h.held is None  # 9 mm: not yet
    scene.lift(0.002, n=2)
    scene.observe()
    assert m._attach("white mug")
    assert h.held == 1 and h.checker.attached is not None and h.objects[1].name == "white mug"
    assert m._thin_attached and scene.flags == [True] and m.gap_floor == pytest.approx(THIN)
    check = scene.named("v9_f4_thin_check")[-1]
    assert check["certified"] and check["rise_mm"] == pytest.approx(11.0) and check["readings"] == 14
    attached, = scene.named("v3_attached")  # v8's own payload model: the pad component through the rim
    assert attached["source"] == "RGBD_pad_component" and attached["gap_mm"] == pytest.approx(1.6)
    assert m._contact_checker().free_near is None  # L802 is v8: an attached hand gets no free_near


def test_a_rise_measured_from_the_lowest_point_of_the_pinch():
    """A pinched hand that first pushes down 8 mm (e.g. a keyboard edge) and then rises 10 mm certifies, although it is
    only 2 mm above where it closed."""
    config.configure("v9", "F4")
    scene = _ThinScene(THIN, [rim()])
    scene.steps(-0.008, n=4)
    scene.lift(0.0101, n=10)
    scene.observe()
    assert scene.motion._attach("white mug") and scene.h.held == 1
    assert scene.named("v9_f4_thin_check")[-1]["rise_mm"] == pytest.approx(10.1)


def test_a_certified_hold_without_payload_points_stays_an_empty_hand():
    """Nothing visible beyond the pads: v8's attach would return payload_not_visible; F4 keeps v8's empty hand."""
    config.configure("v9", "F4")
    scene = _ThinScene(THIN, walls=[])
    scene.lift()
    scene.observe()
    assert scene.motion._attach("white mug")
    assert scene.h.held is None and not scene.flags and not getattr(scene.motion, "_thin_attached", False)
    assert scene.named("v9_f4_thin_check")[-1]["certified"]
    unmodelled, = scene.named("v9_f4_thin_unmodelled")
    assert unmodelled == {"object": "white mug", "sam_points": 0, "pad_points": 0}


# --------------------------------------------------- (b) empty closes and presses never attach (false attach = 0)
@pytest.mark.parametrize("gap", [0.002, 0.001])
def test_b_empty_close_beside_a_cup_wall_does_not_attach(gap):
    """The plan's case: an empty close 1-2 mm from a cup wall. The finger sits on its stop, so no lift makes it a hold,
    although v8's pad seed box (8.8 mm) reaches the wall when it is within 1.6 mm of the pad face."""
    config.configure("v9", "F4")
    scene = _ThinScene(EMPTY, [wall_beside_pad(gap)])
    m, h = scene.motion, scene.h
    scene.lift(0.030, n=10)
    scene.observe()
    assert bool(len(m._pad_component(R_TOP, scene.pose, EMPTY))) == (PAD_OUTER_X + gap <= 0.5 * EMPTY + 0.008)
    assert m._attach("white mug")  # empty hand, as in v8
    assert h.held is None and h.checker.attached is None and m.gap_floor is None
    assert not scene.flags and not getattr(m, "_thin_attached", False)
    check, = scene.named("v9_f4_thin_check")
    assert check == {"gap_mm": pytest.approx(1.5471), "deficit_mrad": 0.0, "rise_mm": 0.0, "readings": 0,
                     "certified": False}
    assert m._contact_checker().free_near is None


def test_b_a_press_of_the_closed_fingers_never_attaches():
    """Closed fingertips pressed on a surface also lift the finger off its stop (v8: up to 0.24 mrad; Isaac table scrape
    0.78 mrad), but the press ends within a few mm of rise. Neither pressing down, nor rising off the press, nor a new
    press higher up after an unread transit certifies."""
    config.configure("v9", "F4")
    scene = _ThinScene(EMPTY, [rim()])
    m, h = scene.motion, scene.h
    press = gap_at(2.4e-4)
    scene.steps(-0.010, n=5, opening=press)  # pressing down
    assert m._attach("white mug") and h.held is None
    scene.steps(0.004, n=2, opening=press)  # rising, still pressed (finger compliance)
    scene.steps(0.030, n=10, opening=EMPTY)  # off the surface: the finger is back on its stop
    scene.steps(0.0, n=1, opening=press)  # pressed again, 30 mm higher
    assert m._attach("white mug") and h.held is None
    m.rb.steps += 30  # an unattached transit: the harness does not read the fingers
    scene.pose[2] += 0.050
    scene.steps(0.0, n=1, opening=press)
    assert m._attach("white mug") and h.held is None and not scene.flags
    assert [c["certified"] for c in scene.named("v9_f4_thin_check")] == [False] * 3
    assert [c["rise_mm"] for c in scene.named("v9_f4_thin_check")] == [0.0, 0.0, 0.0]


def test_b_a_pinch_that_rises_across_an_unread_transit_waits_for_a_read_lift():
    """v8 transits an unattached hand without reading the fingers, so a rise there does not count; the next contact
    lift does (v8 in-sample: every first certification came after a move_relative lift)."""
    config.configure("v9", "F4")
    scene = _ThinScene(THIN, [rim()])
    m, h = scene.motion, scene.h
    scene.observe()
    assert m._attach("white mug") and h.held is None
    m.rb.steps += 40
    scene.pose[2] += 0.080
    scene.observe()
    assert m._attach("white mug") and h.held is None
    scene.lift(0.012)
    scene.observe()
    assert m._attach("white mug") and h.held == 1


# ---------------------------------------------------------------- (c) no false detach of a held rim (= 0 required)
def test_c_held_rim_survives_observes_and_transit_without_load_or_visible_points():
    """Before the first transit the load estimate is 0 (plan §2.4 item 3), and the robot mask may hide the payload: the
    release reads only the finger, so neither detaches the rim."""
    scene = _attached_thin()
    h, m = scene.h, scene.motion
    scene.walls = []  # nothing visible beyond the pads
    for _ in range(4):
        scene.observe()
        assert h.held == 1
    assert scene.h.rb.payload_torque.sum() == 0.0
    for gap in (THIN, 0.00158, gap_at(1.01e-5)):  # transit drop checks at pinch gaps
        assert m._transit_grip(SimpleNamespace(finger_opening=lambda: gap)) is False
    assert h.held == 1 and m.gap_floor == pytest.approx(gap_at(1.01e-5))
    # Contact steps (e.g. a place) at the pinch gap keep it, and so do observes.
    assert scene.steps(-0.02, n=6) is None and h.held == 1
    scene.observe()
    assert h.held == 1 and m._thin_attached and scene.flags == [True]
    assert not scene.named("v9_f4_thin_release") and not scene.named("v3_detached")


def test_c_release_needs_five_readings_back_on_the_stop():
    scene = _attached_thin()
    h, m = scene.h, scene.motion
    assert scene.steps(n=4, opening=EMPTY) is None and h.held == 1 and m._thin_low == 4
    assert scene.steps(n=1, opening=THIN) is None and m._thin_low == 0  # a pinch reading resets the count
    assert scene.steps(n=4, opening=gap_at(0.5e-5)) is None and h.held == 1
    with pytest.raises(StageFailure) as stop:  # fifth reading inside a transit's drop check
        m._transit_grip(SimpleNamespace(finger_opening=lambda: EMPTY))
    assert stop.value.reason == "grip_lost"
    assert h.held is None and h.checker.attached is None and not h.objects
    assert not m._thin_attached and scene.flags == [True, False]
    release, = scene.named("v9_f4_thin_release")
    assert release["readings"] == 5
    # A new hold needs a new lift.
    scene.steps(n=3, opening=THIN)
    scene.observe()
    assert m._attach("white mug") and h.held is None
    scene.lift()
    scene.observe()
    assert m._attach("white mug") and h.held == 1 and scene.flags == [True, False, True]


def test_c_contact_steps_report_grip_lost_on_the_fifth_reading():
    scene = _attached_thin()
    assert scene.steps(n=4, opening=EMPTY) is None
    assert scene.steps(n=1, opening=EMPTY) == "grip_lost" and scene.h.held is None


def test_c_gap_rise_still_reports_a_thin_grip_loss():
    scene = _attached_thin()
    m = scene.motion
    with pytest.raises(StageFailure) as stop:
        m._transit_grip(SimpleNamespace(finger_opening=lambda: THIN + 0.0061))
    assert stop.value.reason == "gap_rise"
    assert scene.h.held is None and not m._thin_attached and scene.flags == [True, False]


def test_c_opening_the_gripper_clears_the_robot_flag():
    scene = _attached_thin()
    m = scene.motion
    m._detach()
    assert scene.flags == [True, False] and not m._thin_attached
    m._detach()  # a second detach (e.g. set_gripper open) does not touch the robot again
    assert scene.flags == [True, False]


# ------------------------------------------------- (d) the seven 2 mm / 4 mm sites are v8 when not thin-attached
def test_d_L501_and_L789_normal_attach_keeps_v8_loss_rules():
    config.configure("v9", "F4")
    scene = _HeldScene()
    m, h = scene.motion, scene.h
    rm = _model()
    h.rm.pad_gaps, h.rm.pad_thetas, h.rm.theta_max = rm.pad_gaps, rm.pad_thetas, rm.theta_max
    scene.observe(0)
    assert m._attach("part") and h.held == 1 and not getattr(m, "_thin_attached", False)
    # Rev 6.6 section F: v8's grip_lost stands for a reading with the finger at its closed stop; an off-stop reading
    # <= 2 mm (e.g. 1.9 mm, 3.1 mrad off) is handed over to F4's thin rule (tests/test_v9_p1_feedback.py).
    assert m._gap_event(EMPTY) == "grip_lost" and h.held is None  # L789
    # L501 (observe): the same split since Rev 6.6. At the closed stop v8's detach stands ...
    scene = _HeldScene()
    m, h = scene.motion, scene.h
    h.rm.pad_gaps, h.rm.pad_thetas, h.rm.theta_max = rm.pad_gaps, rm.pad_thetas, rm.theta_max
    scene.observe(0)
    assert m._attach("part")
    scene.opening = EMPTY
    m.observe(*scene.frames(1))  # L501
    assert h.held is None and m.gap_floor is None
    # ... and a reading <= 2 mm with the finger off its stop is handed over to F4's thin rule instead (section F)
    scene = _HeldScene()
    m, h = scene.motion, scene.h
    h.rm.pad_gaps, h.rm.pad_thetas, h.rm.theta_max = rm.pad_gaps, rm.pad_thetas, rm.theta_max
    scene.observe(0)
    assert m._attach("part")
    scene.opening = 0.002
    m.observe(*scene.frames(1))
    assert h.held == 1 and m._thin_attached and m.gap_floor == 0.002


def test_d_L681_L802_empty_or_unsettled_thin_close_is_v8():
    config.configure("v9", "F4")
    scene = _ThinScene(EMPTY)
    scene.observe()
    m, h = scene.motion, scene.h
    assert m._attach("white mug") and h.held is None and m.gap_floor is None  # L681-682 empty hand
    assert not scene.named("v9_f4_thin_check")[0]["certified"]
    assert m._contact_checker().free_near is None  # L802
    # An unlifted thin close with a stale gap floor keeps v8's early return (a closed hand reported as not visible).
    scene = _ThinScene(THIN, [rim()])
    scene.observe()
    scene.motion.gaps = deque([0.0016, 0.0016, 0.0016, 0.0016, 0.0026], maxlen=5)
    scene.motion.gap_floor = 0.005
    assert not scene.motion._attach("white mug") and scene.h.held is None
    assert not scene.named("v9_f4_thin_check")[0]["certified"]
    # Above 2 mm the v8 attach path and v8's own pad box run unchanged, with no F4 check.
    scene = _HeldScene()
    scene.observe(0)
    config.reset()
    v8_free = scene.motion._contact_checker().free_near
    config.configure("v9", "F4")
    f4_free = scene.motion._contact_checker().free_near
    np.testing.assert_array_equal(v8_free[0][0], f4_free[0][0])


def _close_at(gap):
    """set_gripper(close) against fake encoders that settle at `gap` (as tests/test_gripper_and_payload_volume.py)."""
    model = _model()
    rb = SimpleNamespace(steps=0, posture=np.zeros(7), q=lambda: np.zeros(9), finger_opening=lambda: gap,
                         wrench=lambda: (np.zeros(3), np.zeros(3)), joint_vel=lambda: np.zeros(7),
                         eef_pose=lambda: (np.eye(3), np.zeros(3)))
    rb.step = lambda R, p, grip, posture: setattr(rb, "steps", rb.steps + 1)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = rb
    m.h = SimpleNamespace(rm=SimpleNamespace(limits=np.tile([-2., 2.], (7, 1)), pad_gaps=model.pad_gaps,
                                             pad_thetas=model.pad_thetas, theta_max=model.theta_max),
                          held=None, held_width=None, checker=SimpleNamespace(attached=None))
    m._obstacle_stop = m.gap_floor = None
    m.gaps = deque(maxlen=5)
    m._self_collision = lambda: None
    m._contact_predictor = lambda q, posture: lambda displacement: q[:7]
    return m, m._contact({"skill": "set_gripper", "gripper": "close"}, np.eye(3), np.zeros(3), "mug")


@pytest.mark.parametrize("version", ["v8", "v9"])
@pytest.mark.parametrize("gap", [EMPTY, THIN])
def test_d_L1129_thin_or_empty_close_never_arms_grip_lost(version, gap):
    if version == "v9":
        config.configure("v9", "F4")
    m, result = _close_at(gap)
    assert result == (True, "stable_gap", {}) and m.gap_floor is None
    run = getattr(m, "_thin_run", None)  # F4 reads every step of a thin close (and nothing else changes)
    assert (run is not None and run.readings == m.rb.steps > 0) == (version == "v9" and gap == THIN)
    assert m._gap_event(gap) is None and m._gap_event(0.0) is None


@pytest.mark.parametrize("opening, held, waits", [(EMPTY, None, 0), (THIN, 1, 0), (0.020, None, 4)])
def test_d_L1309_settle_wait_is_v8(opening, held, waits):
    config.configure("v9", "F4")
    calls = []
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.h = SimpleNamespace(held=held)
    m.rb = SimpleNamespace(finger_opening=lambda: opening, eef_pose=lambda: (np.eye(3), np.zeros(3)),
                           q=lambda: np.zeros(9))
    m.gripper_command, m.grasp_name, m._thin_attached = "close", "mug", held is not None
    m.gaps = deque([opening, opening + 0.001] * 2 + [opening], maxlen=5)  # unsettled
    m._contact = lambda candidate, R, p, name: calls.append(candidate["skill"]) or (True, "wait_elapsed", {})
    m._refresh = lambda: None
    m._attach = lambda name: False
    result = m._transit([], "mug")
    assert len(calls) == waits
    assert result[1] == ("gripper_unsettled" if waits else "payload_not_visible")


# --------------------------------------------------------------------------- (e) switch off -> v8 in all
def test_e_v8_default_treats_the_lifted_thin_rim_as_an_empty_hand():
    assert config.version() == "v8"
    scene = _ThinScene(THIN, [rim()])
    scene.lift()
    scene.observe()
    m, h = scene.motion, scene.h
    assert m._attach("white mug") and h.held is None and m.gap_floor is None  # v8 L681-682
    assert m._contact_checker().free_near is None  # v8 L802
    assert m._gap_event(THIN) is None
    assert not scene.flags and not any(e.startswith("v9_") for e, _ in scene.events)
    assert getattr(m, "_thin_run", None) is None  # v8 never reads the run
    # The same scene attaches under F4 only.
    config.configure("v9", "F0,F1,F2,F3,F5")
    scene = _ThinScene(THIN, [rim()])
    scene.lift()
    scene.observe()
    assert scene.motion._attach("white mug") and scene.h.held is None


def test_e_other_switches_leave_a_thin_grip_to_v8_loss_rules():
    scene = _attached_thin()
    m, h = scene.motion, scene.h
    config.configure("v9", "F0,F1,F2,F3,F5")  # F4 off after the attach: every site is v8 again
    assert m._gap_event(THIN) == "grip_lost" and h.held is None
    assert scene.flags == [True]  # v8 _detach never touches the robot flag (droid_sim ignores it without F4)


# --------------------------------------------------------------------------- (f) droid_sim payload flag
@pytest.fixture(scope="module")
def rm():
    return DroidRobotModel()


def _thin_robot(rm):
    rb = make_robot(rm, LoadedArm(rm, 0.0))
    rb.robot.data.joint_pos[0, 7] = np.interp(THIN, rm.pad_gaps[::-1], rm.pad_thetas[::-1])
    assert rb.finger_opening() == pytest.approx(THIN, abs=1e-6)
    rb.robot.data.applied_torque[0, :7] = [1.2, 0.8, 0.4, 0.6, 0.2, 0.1, 0.05]
    return rb


def _transit_steps(rb, n):
    for _ in range(n):
        rb._update_torque_observers(np.zeros(7))
        rb.accept_free_motion_step()
    return rb.payload_torque


@pytest.mark.parametrize("version, flag, loaded", [("v8", False, False), ("v8", True, False),
                                                   ("v9", False, False), ("v9", True, True)])
def test_f_only_a_certified_thin_attach_estimates_load_at_thin_gaps(rm, version, flag, loaded):
    if version == "v9":
        config.configure("v9", "F4")
    rb = _thin_robot(rm)
    assert rb._payload_attached is False
    rb.set_payload_attached(flag)
    tau = _transit_steps(rb, 80)  # 5 steps fill the gap window, then the EMA (0.12 per sample) converges
    if loaded:
        np.testing.assert_allclose(tau, rb.robot.data.applied_torque[0, :7], rtol=0.01)
        assert np.linalg.norm(tau) > 1.0
    else:
        np.testing.assert_array_equal(tau, np.zeros(7))


def test_f_clearing_the_flag_zeroes_the_estimate_and_the_harness_drives_it(rm):
    config.configure("v9", "F4")
    rb = _thin_robot(rm)
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = rb
    m._set_payload_flag(True)
    assert rb._payload_attached is True
    assert np.linalg.norm(_transit_steps(rb, 40)) > 1.0
    m._set_payload_flag(False)
    rb._update_torque_observers(np.zeros(7))
    np.testing.assert_array_equal(rb.payload_torque, np.zeros(7))
    # Above 4 mm the v8 sampler runs with or without the flag.
    rb.robot.data.joint_pos[0, 7] = 0.4
    assert rb.finger_opening() > 0.004
    assert np.linalg.norm(_transit_steps(rb, 40)) > 1.0


# ------------------------------------------------- (g) Rev 6.3: a guard-stopped step still gives its finger reading
class _RisingPinch:
    """_contact's robot for a thin pinch: the hand goes where it is commanded (5 mm per step up), the fingers sit
    0.46 mrad off their stop (THIN). `guard` makes step `at` trip one post-step guard of _contact."""

    def __init__(self, guard=None, at=2):
        rm = _model()
        self.limits = rm.limits[:7]
        self.q7 = 0.5 * (self.limits[:, 0] + self.limits[:, 1])
        self.R, self.p = R_TOP.copy(), np.array([0.40, 0.0, 0.30])
        self.steps, self.posture, self.force = 0, self.q7.copy(), np.zeros(3)
        self.guard, self.at = guard, at

    def q(self):
        return np.r_[self.q7, 0.0008, -0.0008]

    def joint_vel(self):
        return np.zeros(9)

    def eef_pose(self):
        return self.R.copy(), self.p.copy()

    def wrench(self):
        return self.force.copy(), np.zeros(3)

    def finger_opening(self):
        return THIN

    def step(self, R, p, grip=None, posture=None, **kwargs):
        self.R, self.p = np.asarray(R, float), np.asarray(p, float)
        self.steps += 1
        if self.steps == self.at and self.guard == "joint_limit":
            self.q7[0] = self.limits[0, 0] + 0.0005          # J1 0.5 mrad from its limit: v8's post-step stop
        if self.steps == self.at and self.guard == "wrist_force_jump":
            self.force = np.array([0.0, 0.0, 30.0])           # > 25 N in one step


def _pinch_motion(arm):
    rm = _model()
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.rb = arm
    m.h = SimpleNamespace(rm=SimpleNamespace(limits=rm.limits, pad_gaps=rm.pad_gaps, pad_thetas=rm.pad_thetas,
                                             theta_max=rm.theta_max),
                          cm=SimpleNamespace(dt=1.0 / 15.0), held=None, log=lambda event, **kw: None)
    m.gripper_command, m.gaps, m.gap_floor, m.grasp_name, m.close_pose = "close", deque(maxlen=5), None, None, None
    m._obstacle_stop, m.frames = None, ()
    clear = {"arm": (1.0, np.zeros(3), 0.005), "palm": (1.0, np.zeros(3), 0.003)}
    m._contact_predictor = lambda q, posture, bias=None: (lambda displacement: np.asarray(q, float)[:7])
    m._contact_checker = lambda: None
    m._contact_clearances = lambda checker, exclude, q, finger: dict(clear)
    m._refresh = lambda: setattr(m, "frames", (SimpleNamespace(step=arm.steps),))
    tripped = lambda: arm.steps >= arm.at  # noqa: E731
    obstacle = {"body": "palm", "clearance_m": 0.001}
    m._contact_obstacle = lambda *args: dict(obstacle) if arm.guard == "obstacle_clearance" and tripped() else {}
    m._self_collision = lambda: "robot_self_collision" if arm.guard == "robot_self_collision" and tripped() else None
    return m


@pytest.mark.parametrize("guard", ["joint_limit", "obstacle_clearance", "robot_self_collision", "wrist_force_jump"])
@pytest.mark.parametrize("version", ["v8", "v9"])
def test_g_a_guard_stopped_step_still_gives_its_finger_reading(version, guard):
    """A thin pinch lifted 5 mm per step: the first move is stopped by a post-step guard on its 2nd step, the next move
    rises on. v8 (and v9 before Rev 6.3) skipped the guard-stopped step's reading, so the next reading saw a gap in the
    step counter and restarted the run: 0 mm of rise kept. F4 now reads that step, the run goes on and certifies
    (10 mm over 3 readings). The agent-visible results are v8's either way."""
    if version == "v9":
        config.configure("v9", "F4")
    arm = _RisingPinch(guard, at=2)
    m = _pinch_motion(arm)
    R, p = arm.eef_pose()
    first = m._contact({"skill": "move_relative"}, R, p + [0.0, 0.0, 0.04], None)
    assert (first[0], first[1], arm.steps) == (False, guard, 2)
    run = getattr(m, "_thin_run", None)
    if version == "v8":
        assert run is None
    else:
        assert (run.readings, run.step, run.rise) == (2, 2, pytest.approx(0.005))
    arm.guard, arm.q7[0], arm.force = None, arm.posture[0], np.zeros(3)   # the next move runs free
    R, p = arm.eef_pose()
    second = m._contact({"skill": "move_relative"}, R, p + [0.0, 0.0, 0.005], None)
    assert second[:2] == (True, "arrived") and m.gap_floor is None and m.h.held is None
    if version == "v8":
        assert getattr(m, "_thin_run", None) is None
    else:
        assert run.readings == arm.steps and run.certified and run.rise == pytest.approx(0.010)
