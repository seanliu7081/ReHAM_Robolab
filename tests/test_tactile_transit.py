"""A certified transit stop, through the executor, sensor feedback and next map."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from reham_robolab.exceptions import StageFailure
from reham_robolab.motion import Attached, Checker, Executor
from reham_robolab.perception import FREE, OCC, UNKNOWN, SceneMap
from reham_robolab.tactile import MeasuredRobotSweep
from reham_robolab.reham import ReHAMHarness, _ReHAMTransit
from traceplan.contract import Spheres


class TranslatingLinks:
    """Three separated surface strips and a rigidly carried fourth strip."""
    body_names = ("forearm", "gripper_base", "finger_tip")
    limits = np.tile([-1., 1.], (7, 1))
    local = np.array([[0., -.01, 0.], [0., .01, 0.], [.004, .01, .004]])

    def __init__(self):
        box = trimesh.creation.box([.012, .020, .012])
        self.body_meshes = [[(box.vertices, box.faces)] for _ in self.body_names]
        groups = np.repeat(np.arange(3), len(self.local))
        self.points = SimpleNamespace(local=[self.local] * 3, body=groups, group=groups,
                                      radius=np.full(len(groups), .001))

    def full_q(self, q, finger=.02):
        return np.atleast_2d(q)

    def fk(self, q):
        q = np.atleast_2d(q)
        rotations = np.broadcast_to(np.eye(3), (len(q), 3, 3, 3))
        positions = np.tile(np.array([[.10, .15, .22], [.24, .15, .22], [.32, .15, .22]]), (len(q), 1, 1))
        positions[:, :, 1] += q[:, 0, None]
        positions[:, :, 0] += q[:, 1, None]
        return rotations, positions

    def points_world(self, q, groups):
        _, p = self.fk(q)
        return np.concatenate([p[:, g, None, :] + self.local for g in groups], axis=1)

    def site_pose(self, q, R=None, P=None):
        R, P = self.fk(q) if R is None else (R, P)
        return R[:, 2], P[:, 2]


def stopped_transit(blind_group, status="contact", signal=True, covered_group=None, out_of_map=False,
                    initial_encoder=0.):
    h = ReHAMHarness.__new__(ReHAMHarness)
    h.rm = rm = TranslatingLinks()
    h.scene = scene = SceneMap([0., 0., .1], [.44 if out_of_map else .55, .30, .36], res=.005, table_z=0.)
    scene.state[:] = FREE
    scene.seen[:] = True
    x = dict(arm=.10, palm=.24, finger=.32, payload=.48)
    # A visible foreground occluder can leave UNKNOWN behind it even inside a camera frustum.
    offset = .04 if status == "tube_exit" else 0.
    blind = abs(scene.centers[:, 0] - (x[blind_group] + offset)) < .03
    scene.state.flat[blind] = UNKNOWN
    if covered_group is not None:
        scene.add_surface([[x[covered_group] + offset, .193, .22]])
    scene.finalize()
    h.free_mem = np.ones(scene.shape, bool)
    h.held, h.objects, h.id_map = 1, {}, {}
    h.checker = Checker(rm, scene, h.objects)
    h.checker.boxes = ()
    shape = rm.local + [.16, 0., 0.]
    h.checker.attached = Attached(1, shape, 0., shape)
    q = np.zeros(9)
    q[7:] = [.02, -.02]
    h.rb = rb = SimpleNamespace(steps=0, sensorless=True, q=lambda: q.copy(), joint_vel=lambda: np.zeros(9))
    rb.eef_pose = lambda: tuple(x[0] for x in rm.site_pose(q[None]))

    def step_joints(cmd, posture):
        q[:7] = posture
        if rb.steps == 0:
            q[1] += offset
        rb.steps += 1

    rb.step_joints = step_joints
    h.detector = detector = SimpleNamespace(last={})

    def guard(reason):
        detector.last = {}  # `tube_exit` must evaluate this step before the three braking steps.
        def run_detector(*args):
            detector.last = {"err": .007 if signal else .001, "thr": .0022}
            return reason if signal else None
        return run_detector

    detector.guard = guard
    h.cm = SimpleNamespace(joint_feedforward=lambda q, qd, qdd: q)
    h.log = lambda *args, **kwargs: None
    h._tick = h._rec = h.carve_robot = lambda *args: None
    h._drop_check = lambda rb: False
    h.ex = Executor(rb, rm)
    h.motion_v3 = SimpleNamespace(box_revision=0)
    tm = _ReHAMTransit(h, device="cpu")
    qs = np.zeros((3, 7))
    qs[:, 0] = [0., .01, .02]
    rotations, positions = rm.site_pose(qs)
    timed = SimpleNamespace(q=qs, t=np.array([0., .05, .1]), R=rotations, p=positions, tube=np.full(3, .006))
    body = Spheres(np.array([[0., 0., 0.]]), np.array([.001]), np.array([1]))
    req = SimpleNamespace(meta={"tag": "test"}, request_id="test", bodies=body)

    def execute(expected=status):
        q[:7] = 0.
        q[3] = initial_encoder
        rb.steps = 0
        snap = tm._snapshot("test")
        resp = SimpleNamespace(timed=timed, stats={"stage": "fast_path"}, valid_while={"scene_version": snap.version})
        with pytest.raises(StageFailure) as exc:
            tm.execute(req, resp, snap, None, .02)
        assert exc.value.reason == expected
        return exc.value.info["detail"]

    return h, tm, timed, execute


@pytest.mark.parametrize(("group", "name"), [("arm", "forearm"), ("palm", "gripper_base"),
                                             ("finger", "finger_tip"), ("payload", "payload")])
def test_contact_feedback_and_next_snapshot_contain_the_blind_moving_surface(group, name):
    h, tm, _, execute = stopped_transit(group)
    before = tm._snapshot("test").version
    detail = execute()
    assert detail["contact_group"] == group and detail["contact_body"] == name
    assert detail["contact_detector"]["err"] > detail["contact_detector"]["thr"]
    assert detail["contact_localization"] == "blind_moving_surface_estimate"
    assert set(detail["contact_near_by_group"]) == {"arm", "palm", "finger", "payload"}
    assert h.last_move["approx_contact_xyz_m"] == detail["approx_contact_xyz_m"]
    assert detail["tactile_patch_points"] == 49
    center = np.asarray(detail["approx_contact_xyz_m"])
    assert abs(center[1] - .173) < 1e-6  # stop after 10 mm, leading face +10 mm, patch +3 mm
    snap = tm._snapshot("test")
    ix = tuple(h.scene.index(center))
    assert snap.version > before and snap.occ[ix] and not h.free_mem[ix]
    assert np.ptp(h.scene.cloud, axis=0)[[0, 2]] == pytest.approx([.03, .03])


def test_other_link_near_mapped_object_does_not_hide_blind_forearm_or_duplicate_a_patch():
    h, tm, timed, execute = stopped_transit("arm", covered_group="finger")
    detail = execute()
    assert detail["contact_body"] == "forearm" and detail["tactile_patch_points"] == 49
    assert detail["contact_near_by_group"]["finger"]["distance_m"] < .025
    count = len(h.scene.cloud)
    again, patch = tm._contact_front(timed, detail, .02)
    assert again["contact_body"] == "forearm" and patch is None
    # If commanded again, the preceding patch is already in the certified path guard.
    execute(expected="guard_stop")
    assert len(h.scene.cloud) == count


@pytest.mark.parametrize("signal", [True, False])
def test_tube_exit_requires_a_current_contact_residual(signal):
    h, _, _, execute = stopped_transit("payload", status="tube_exit", signal=signal)
    h.scene.seen[:] = False
    old = h.scene.cloud_version
    detail = execute()
    assert h.detector.last == {"err": .007 if signal else .001, "thr": .0022}
    assert ("contact_body" in detail) == signal
    assert (h.scene.cloud_version > old) == signal


def test_known_surface_and_unmappable_front_do_not_generate_blind_geometry():
    h, _, _, execute = stopped_transit("arm", covered_group="arm")
    initial = h.scene.cloud.copy()
    detail = execute()
    assert detail["contact_near"]["distance_m"] < .025 and detail["tactile_patch_points"] == 0
    np.testing.assert_array_equal(h.scene.cloud, initial)
    h, _, _, execute = stopped_transit("payload", out_of_map=True)
    assert execute()["tactile_patch_points"] == 0 and not len(h.scene.cloud)


def test_inferred_solid_without_a_surface_sample_is_not_contact_coverage():
    h, tm, timed, _ = stopped_transit("arm")
    q_stop = np.zeros(9)
    q_stop[0], q_stop[7:] = .01, [.02, -.02]
    center = [.10, .173, .22]
    cell = tuple(h.scene.index(center))
    assert h.scene.state[cell] == UNKNOWN and not len(h.scene.cloud)
    h.scene.inferred[cell] = True
    h.scene._touch()
    assert h.checker.point_clearance(np.array([center]), unknown=False)[0] < .025
    detail, patch = tm._contact_front(timed, {"step": 1, "stop_q": q_stop}, .02)
    assert detail["contact_group"] == "arm" and len(patch) == 49


def swept_palm_fixture(prior_x, width):
    h, tm, _, execute = stopped_transit("arm", initial_encoder=.07)
    # At the measured start the palm occupied a different place than in the
    # certificate. Once it moves away the forearm approaches the same region.
    box = trimesh.creation.box([width, .066, .070])
    h.rm.body_meshes[1] = [(box.vertices, box.faces)]
    fk = h.rm.fk

    def measured_fk(q):
        rot, pos = fk(q)
        displacement = np.array([prior_x-.24, .023, .002])
        pos[:, 1] += np.atleast_2d(q)[:, 3, None] / .07 * displacement
        return rot, pos

    h.rm.fk = measured_fk
    return h, tm, execute


def test_measured_previous_link_volume_rules_out_static_front_after_it_moves_away():
    h, _, execute = swept_palm_fixture(.102, .080)
    detail = execute()
    assert detail["contact_localization"] == "uncertain_after_measured_sweep"
    assert detail["swept_front_points"] > 0 and detail["approx_contact_xyz_m"] is None
    assert detail["tactile_patch_points"] == 0 and not len(h.scene.cloud)
    assert "measured_q" not in detail and "measured_q" not in h.last_move


def test_patch_edges_inside_a_previously_measured_link_are_excluded_point_by_point():
    h, _, execute = swept_palm_fixture(.139, .060)
    detail = execute()
    assert detail["contact_body"] == "forearm" and 0 < detail["tactile_patch_points"] < 49
    x = h.scene.cloud[:, 0]
    assert x.min() < .10 and x.max() < .116


def test_swept_forearm_hypothesis_still_allows_an_unswept_payload_front():
    h, _, execute = swept_palm_fixture(.102, .080)
    h.scene.state.flat[np.abs(h.scene.centers[:, 0]-.48) < .03] = UNKNOWN
    detail = execute()
    assert detail["swept_front_points"] > 0
    assert detail["contact_group"] == "payload" and detail["tactile_patch_points"] > 0


def test_measured_free_outside_current_frustum_is_not_a_tactile_blind_region():
    h, _, _, execute = stopped_transit("arm")
    h.scene.state[:] = FREE
    h.scene.seen[:] = False
    assert execute()["tactile_patch_points"] == 0 and not len(h.scene.cloud)


def test_closed_concave_link_does_not_rule_out_points_in_its_through_hole():
    ring = trimesh.creation.annulus(r_min=.012, r_max=.04, height=.05)
    model = SimpleNamespace(body_meshes=[[(ring.vertices, ring.faces)]])
    sweep = MeasuredRobotSweep(model)
    poses = (np.eye(3)[None, None], np.zeros((1, 1, 3)))
    assert sweep.contains([[0, 0, 0], [.027, 0, 0]], poses).tolist() == [False, True]


def test_half_cell_surface_band_resolves_shallow_penetration_using_only_closed_faces():
    box = trimesh.creation.box([.06, .06, .06])
    points = [[.0275, 0, 0], [.0298, 0, 0], [.0308, 0, 0]]
    poses = (np.eye(3)[None, None], np.zeros((1, 1, 3)))
    solid = MeasuredRobotSweep(SimpleNamespace(body_meshes=[[(box.vertices, box.faces)]]))
    assert solid.contains(points, poses).tolist() == [True, False, False]
    open_faces = box.faces[:-1]
    open_shell = MeasuredRobotSweep(SimpleNamespace(body_meshes=[[(box.vertices, open_faces)]]))
    assert not open_shell.contains(points, poses).any()
