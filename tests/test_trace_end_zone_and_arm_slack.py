"""Two certificate fixes, on analytic scenes (CPU, no Isaac).

1. Arm slack: the arm check's clearance comes minus guard + perception (body.make_arm_check), like the dense report's
   slack of the hand groups, and certify passes it to the retimer as it is. It used to add tube0 + tube_k v_min
   (+9.25 mm on the LADDER), as if the tube had been taken out already.
2. Contact ends: end_test lets the fingers touch the contact entity, so the zone rule's end floor of the fingers'
   clearance term can be their overlap with it. That floor used to apply to every obstacle near the end (the
   certificate passed a straight line with a finger 2.4 mm inside a neighbouring box) and to the step guard. Now
   zone-rule companions (search.contact_companions) and the guard's second finger check hold the fingers to
   everything but the entity by their own end clearance.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reham_robolab.guard import StepGuard
from reham_robolab.levels import LADDER, LIMITS, tube
from reham_robolab.tracemotion import TraceMotion
from traceplan import synthetic as S
from traceplan.certify import certify
from traceplan.contract import GROUPS, ArmResult, EndCandidate, Term, contact_exempt
from traceplan.diagnose import quote_entry
from traceplan.program import Program, run_program_tests
from traceplan.search import contact_companions
from traceplan.service import TraceService, _Plan
from traceplan.spline import SE3Spline

# ------------------------------------------------------------------------------------------------- 1. arm slack


def test_certify_passes_the_arm_slack_as_it_is():
    """At the arm check's clearance floor (guard + tube(v_min) + perception, 25.15 mm on the LADDER) the arm slack
    is tube(v_min) = 10.15 mm, so the arm moves at (10.15 - 8) / 25 = 0.086 m/s and its tube fits the slack.
    With the old + tube0 + tube_k v_min the slack read 19.40 mm: v_max (0.40 m/s) and an 18 mm tube."""
    n = 64
    p = np.c_[np.linspace(0.0, 0.30, n), np.zeros(n), np.full(n, 0.3)]
    R, q = np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 7))
    arm_slack = np.full(n, tube(LADDER, LADDER["v_min"]))
    obj = SimpleNamespace(flags={}, dense_report=lambda th, m: {"rows": [], "slack": {"finger": np.ones(n)}, "p": p,
                                                                 "R": R, "ts": np.linspace(0, 1, n),
                                                                 "slow": np.zeros(n, bool)})
    arm = lambda R_, p_, s_, q_ref: ArmResult(True, q, clearance=arm_slack)   # noqa: E731
    req = SimpleNamespace(margins=LADDER, limits=LIMITS, start_q=np.zeros(7))
    ok, cert = certify(obj, None, req, SimpleNamespace(src=None, q=None), arm, n=n)
    assert ok
    np.testing.assert_array_equal(cert["slack"], arm_slack)
    T = cert["timed"]
    v_cap = (arm_slack[0] - LADDER["tube0"]) / LADDER["tube_k"]
    assert v_cap == pytest.approx(0.086)
    assert T.speed.max() <= v_cap + 1e-9
    assert T.tube.max() <= arm_slack[0] + 1e-9


# ------------------------------------------------------------------------------------- 2. contact-end zone floors
P0, PE = np.array([0.5, -0.06, 0.40]), np.array([0.5, 0.0, 0.10])
# between the open fingers; its x faces cut 6.8 mm into the inner finger spheres at the end pose
TARGET = {"id": "target", "center": [0.5, 0.0, 0.06], "half": [0.042, 0.03, 0.05]}
# beside the right finger: 1.7 mm from it at the end, 2.4 mm inside it on the straight line 23 mm before the end
NEIGHBOUR = {"id": "neighbour", "center": [0.556, -0.03325, 0.104], "half": [0.012, 0.01675, 0.014]}
HAND = S.default_hand(0.08)
FINGER = HAND.groups == GROUPS.index("finger")


def contact_scene(boxes, unknown=()):
    snap = S.box_scene(boxes=boxes, unknown=unknown)
    sc = S._scene("contact", snap, P0, PE)
    end = EndCandidate(S.R_DOWN, PE.copy(), q=np.zeros(7), approach=np.array([0.0, 0, -1]), standoff=0.0,
                       entity="target")
    return sc, snap, end


def finger_clearance(snap, P, exclude):
    """Smallest finger-sphere clearance (m) at each grip-site position of P (orientation R_DOWN)."""
    X = np.asarray(P, float).reshape(-1, 1, 3) + HAND.centers[FINGER] @ S.R_DOWN.T
    d = snap.exact(X.reshape(-1, 3), exclude, False).reshape(X.shape[:2]) - HAND.radii[FINGER]
    return d.min(1)


def clearance_term(tid, body, field, role="safety"):
    return Term(tid, "clearance", {"body": body, "field": field, "margin": 0.02, "zone": 0.05}, "ineq", role,
                sigma=0.002, src="perception", level="strict" if role == "require" else None,
                relax_to="slow" if role == "require" else None, param="margin", unit="m")


def test_contact_exempt_is_end_tests_rule():
    snap = S.box_scene(boxes=[TARGET])
    assert contact_exempt(snap, "target", True) == "target"
    assert contact_exempt(snap, "target", False) is None              # no approach: not a contact end
    assert contact_exempt(snap, None, True) is None
    assert contact_exempt(snap, "ghost", True) is None                # fields select an entity by its label
    assert contact_exempt(snap, "target", True, held=("target",)) is None


def test_contact_companions():
    fing = clearance_term("clear_finger", "finger", {"exclude": ["cup"]})
    (c,) = contact_companions(fing, HAND, "target")
    assert c.id == "clear_finger_except_target" and c.args["parent"] == "clear_finger"
    assert c.args["body"] == "finger" and c.args["field"]["exclude"] == ["cup", "target"]
    assert (c.role, c.sigma, c.args["margin"], c.args["zone"]) == (fing.role, fing.sigma, 0.02, 0.05)
    assert fing.args["field"]["exclude"] == ["cup"]                      # the request's term is not touched
    known = clearance_term("known_finger", "finger", {"exclude": [], "unknown": True}, role="require")
    (k,) = contact_companions(known, HAND, "target")
    assert k.args["field"] == {"exclude": ["target"], "unknown": True} and (k.level, k.relax_to) == ("strict", "slow")
    # a whole-body term: the fingers without the entity, every other group by its own end clearance
    whole = contact_companions(clearance_term("lang0", "all", {"exclude": []}, role="require"), HAND, "target")
    assert [t.id for t in whole] == ["lang0_except_target", "lang0_palm", "lang0_link"]
    assert [t.args["body"] for t in whole] == ["finger", "palm", "link"]
    assert all(t.args["field"]["exclude"] == [] for t in whole[1:])
    # nothing to split: other groups, entity-only fields, the entity already left out, other primitives
    assert contact_companions(clearance_term("clear_palm", "palm", {"exclude": []}), HAND, "target") == []
    assert contact_companions(clearance_term("lang1", "all", {"only": "target"}), HAND, "target") == []
    assert contact_companions(clearance_term("c", "finger", {"exclude": ["target"]}), HAND, "target") == []
    plane = Term("plane_finger", "plane_clearance", {"body": "finger", "z": 0.0, "margin": 0.02}, "ineq", "safety")
    assert contact_companions(plane, HAND, "target") == []


def test_contact_end_floors_come_from_their_own_geometry():
    """The fingers' term keeps the overlap with the target as its end clearance; its companion's end clearance is
    the fingers' distance to the neighbour. A free end (no approach) gets no companion."""
    sc, snap, end = contact_scene([TARGET, NEIGHBOUR])
    req = S.make_request(sc, mode="straight", ends=[end])
    plan = _Plan(TraceService({"device": "cpu"}), req, snap, S.trivial_arm_check, None, 0.0)
    terms = {t.id: t for t in plan.candidate(0, end).program.terms}
    assert terms["clear_finger"].args["c_end"] == pytest.approx(-0.0068, abs=2e-4)
    assert terms["clear_finger_except_target"].args["c_end"] == pytest.approx(0.0017, abs=2e-4)
    assert terms["clear_finger_except_target"].args["c_start"] > 0.05
    free = EndCandidate(S.R_DOWN, PE.copy(), q=np.zeros(7), entity="target")
    assert not any("_except_" in t.id for t in plan.candidate(0, free).program.terms)


def test_standoff_with_clear_endpoints_skips_companion_construction(monkeypatch):
    sc, snap, end = contact_scene([TARGET])
    end = replace(end, standoff=0.08)
    clear = clearance_term("clear_finger", "finger", {})
    known = clearance_term("known_finger", "finger", {"unknown": True}, role="require")
    req = S.make_request(sc, ends=[end], terms=[clear, known])
    plan = _Plan(TraceService({"device": "cpu"}), req, snap, S.trivial_arm_check, None, 0.0)
    monkeypatch.setattr("traceplan.service.contact_companions", lambda *args: pytest.fail("both floors are inactive"))
    compiled = plan.candidate(0, end).program.terms
    assert [t.id for t in compiled] == [clear.id, known.id]
    assert all(min(t.args["c_start"], t.args["c_end"]) >= t.args["margin"] + 0.001 for t in compiled)


def test_companion_must_raise_the_floor_at_the_active_endpoint():
    # The target is closest at the start, in clear space. Only the neighbour lowers the end floor.
    target = dict(TARGET, center=np.asarray(TARGET["center"]) + P0 - PE - [0.0, 0.0, 0.06])
    sc, snap, end = contact_scene([target, NEIGHBOUR])
    t = clearance_term("clear_finger", "finger", {})
    c_start, c_end = finger_clearance(snap, [P0, PE], ())
    u_start, u_end = finger_clearance(snap, [P0, PE], ("target",))
    assert u_start > c_start >= t.args["margin"] + 0.001
    assert u_end == pytest.approx(c_end) and c_end < t.args["margin"] + 0.001
    req = S.make_request(sc, ends=[end], terms=[t])
    plan = _Plan(TraceService({"device": "cpu"}), req, snap, S.trivial_arm_check, None, 0.0)
    assert [term.id for term in plan.candidate(0, end).program.terms] == [t.id]


@pytest.mark.parametrize("shadow_at_end", [False, True])
def test_known_finger_only_needs_an_excluded_grid_for_an_active_target_shadow(shadow_at_end):
    near = {"center": [0.555, 0.0, 0.11], "half": [0.025, 0.02, 0.02]}
    far = {"center": [0.7, 0.2, 0.11], "half": [0.025, 0.02, 0.02]}
    (near if shadow_at_end else far)["shadow_of"] = "target"
    sc, snap, end = contact_scene([TARGET], unknown=[near, far])
    snap.exact = None
    end = replace(end, p=PE + [0.0023, 0.0017, 0.0021])
    term = clearance_term("known_finger", "finger", {"unknown": True}, role="require")
    req = S.make_request(sc, ends=[end], terms=[term])
    plan = _Plan(TraceService({"device": "cpu"}), req, snap, S.trivial_arm_check, None, 0.0)
    candidate = plan.candidate(0, end)
    parent, *companions = candidate.program.terms
    assert parent.args["c_end"] < term.args["margin"] + 0.001 <= parent.args["c_start"]
    if not shadow_at_end:
        assert ("sdf", ("target",), None, True) not in snap._trace_cache

    # Compare with the full unblurred grid after checking which grids compilation allocated.
    (excluded,) = contact_companions(term, req.bodies, "target")
    c_end = plan.group_clear(excluded, candidate.end())
    if shadow_at_end:
        (companion,) = companions
        assert companion.id == excluded.id and c_end > parent.args["c_end"] + 1e-6
        assert companion.args["c_end"] == pytest.approx(c_end, abs=1e-9)
        assert companion.args["c_start"] == pytest.approx(plan.group_clear(excluded, plan.start), abs=1e-9)
    else:
        assert companions == [] and c_end == pytest.approx(parent.args["c_end"], abs=1e-9)


def test_repel_fusion_can_activate_an_endpoint_floor():
    sc, snap, end = contact_scene([TARGET])
    end = replace(end, standoff=0.045)
    t = replace(clearance_term("lang0_clearance", "finger", {}, role="require"), entity="target", effect="repel")
    req = S.make_request(sc, ends=[end], terms=[t])
    plan = _Plan(TraceService({"device": "cpu"}), req, snap, S.trivial_arm_check, None, 0.0)
    candidate = plan.candidate(0, end)
    parent, companion = candidate.program.terms
    assert t.args["margin"] + 0.001 <= parent.args["c_end"] < parent.args["margin"] + 0.001
    assert companion.args["parent"] == t.id and companion.args["margin"] == parent.args["margin"]
    assert companion.args["c_end"] > parent.args["c_end"] + 1e-6
    assert candidate.flags[companion.id] == candidate.flags[t.id]


def test_contact_end_does_not_cut_into_a_neighbour():
    """The straight line used to be certified with a finger 2.4 mm inside the neighbour (the end zone's floor was
    the fingers' 6.8 mm overlap with the target). Now only the companion's floor binds and refuses it; without the
    neighbour the same contact end, overlap included, still certifies on the straight line."""
    sc, snap, end = contact_scene([TARGET, NEIGHBOUR])
    line = PE + np.linspace(0.0, 1.0, 400)[:, None] * (P0 - PE)
    near = np.linalg.norm(line - PE, axis=1) < 0.05
    assert finger_clearance(snap, line[near], ("target",)).min() < -0.002          # the line cuts into the neighbour
    svc = TraceService({"device": "cpu"})
    resp = svc.plan(S.make_request(sc, mode="straight", ends=[end]), snap, S.trivial_arm_check)
    assert resp.result != "certified"
    assert [r["term"] for r in resp.report if r["max_violation"] > 1.0] == ["clear_finger_except_target"]

    sc, snap, end = contact_scene([TARGET])
    resp = svc.plan(S.make_request(sc, mode="straight", ends=[end]), snap, S.trivial_arm_check)
    assert resp.result == "certified" and resp.stats["stage"] == "fast_path"
    assert finger_clearance(snap, resp.timed.p[-1:], ())[0] == pytest.approx(-0.0068, abs=2e-4)


def test_conflict_quote_names_the_request_term():
    known = clearance_term("known_finger", "finger", {"exclude": [], "unknown": True}, role="require")
    (k,) = contact_companions(known, HAND, "target")
    q = quote_entry(k, {"r_max": 0.003})
    assert q["term"] == "known_finger" and q["needed"] == pytest.approx(0.02 - 0.003)


def test_program_error_on_companions_drops_the_parent_request_term_once():
    sc, snap, end = contact_scene([TARGET])
    parent = replace(clearance_term("lang0_clearance_all", "all", {}, role="require"), src="language")
    req = S.make_request(sc, ends=[end], terms=[parent])
    # Give just the generated finger, palm and link companions an out-of-range tolerance.
    companions = [replace(t, sigma=1.0) for t in contact_companions(parent, req.bodies, "target")]
    program = Program([parent, *companions])
    findings = run_program_tests(program, snap, lambda: SE3Spline(S.R_DOWN, P0, S.R_DOWN, PE, 4, False,
                                                                 device="cpu", dtype=torch.float64),
                                 req.bodies, np.random.default_rng(0))
    assert [f["term"] for f in findings if f["test"] == "range"] == [parent.id]
    assert all(f["term"] == parent.id for f in findings)

    stage_term = {"prim": parent.prim, "of": "all", "level": parent.level, "role": parent.role}
    stage = {"id": "carry", "terms": [stage_term]}
    h = SimpleNamespace(cur_stage=stage, dropped_terms=[])
    TraceMotion(h).drop(req, findings)
    assert stage["terms"] == []
    assert h.dropped_terms == [{"stage": "carry", **stage_term, "findings": findings}]


class _PointArm:
    """rm stand-in: q[:3] is the grip-site position (orientation R_DOWN); one arm point far from everything."""
    limits = np.tile([-10.0, 10.0], (9, 1))
    points = SimpleNamespace(group=np.array([0]))

    def full_q(self, Q, finger=None):
        return np.asarray(Q, float)

    def site_pose(self, Q):
        Q = np.asarray(Q, float)
        return np.repeat(S.R_DOWN[None], len(Q), 0), Q[:, :3].copy()

    def points_world(self, Q, groups=None):
        return np.full((len(Q), 1, 3), 5.0)


def test_step_guard_holds_the_fingers_to_the_rest_near_a_contact_end():
    _, snap, _ = contact_scene([TARGET, NEIGHBOUR])
    h = SimpleNamespace(rm=_PointArm(), checker=SimpleNamespace(pr=np.array([0.01])),
                        rb=SimpleNamespace(q=lambda: np.zeros(9)))
    q = lambda p: np.r_[p, np.zeros(4)]                                # noqa: E731
    timed = SimpleNamespace(p=np.array([P0, PE]), R=np.array([S.R_DOWN, S.R_DOWN]), q=np.array([q(P0), q(PE)]))
    req = SimpleNamespace(bodies=HAND)
    line = PE + np.linspace(0.0, 0.16, 200)[:, None] * (P0 - PE)       # the last 5 cm of the straight line
    c = finger_clearance(snap, line, ("target",))
    deep = line[int(np.argmin(c))]
    assert c.min() < -0.002 and np.linalg.norm(deep - PE) < 0.05
    old = StepGuard(h, snap, req, timed, LADDER, 0.05)                  # what the guard did: the overlap floors all
    assert old.check(q(deep)) is None
    guard = StepGuard(h, snap, req, timed, LADDER, 0.05, contact="target")
    stop = guard.check(q(deep))
    assert stop["group"] == "finger_except_target"
    assert stop["clearance"] == pytest.approx(c.min(), abs=1e-6) and stop["need"] == pytest.approx(0.0007, abs=2e-4)
    assert guard.check(q(PE)) is None                                   # the end itself, overlap and all
    assert guard.check(q(P0)) is None
