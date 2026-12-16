"""v9 T1 (trace_search) on analytic scenes (CPU, no Isaac): TRACE's search by pose and the harness's side of it.

TRACE (request option meta["pose_search"], service._Plan.pose_search):
- ends with the same pose share one straight line and one search; an arm rejection retries the pose's other postures;
- the full request skips the straight lines the straight request failed (meta["straight_failed"]);
- planner seeds are certified before any search, each distinct path once per pose;
- one clock for the whole call: the first pose always starts, a later one only if it can finish;
- the failure report: a pose blocked by unseen space only first, else the smallest total violation.
Harness (tracemotion): IK answers are reused within one snapshot, and the planner path goes to every matching end.
"""
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from reham_robolab import config
from reham_robolab import tracemotion as TM
from reham_robolab.tracemotion import TraceMotion
from traceplan import synthetic as S
from traceplan.contract import ArmResult, EndCandidate
from traceplan.service import TraceService, _Plan, path_key, pose_key
from traceplan.solvers import exploit, explore

FAST = {"device": "cpu", "search": {"n_samples": 16, "explore_iters": (1, 1, 1, 1), "exploit_iters": (1, 1, 1, 1)}}
OPT = {"seeds": 2, "posture_retry": 2, "start_slack": 0.8}
P0, PE = np.array([0.35, -0.20, 0.30]), np.array([0.40, 0.20, 0.30])
# a wall across every straight line from P0 to the ends below
WALL = {"id": "wall", "center": [0.38, 0.0, 0.30], "half": [0.20, 0.02, 0.30]}


def scene(boxes=()):
    return S._scene("pose_search", S.box_scene(boxes=list(boxes)), P0, PE)


def end(p=PE, q0=0.0):
    return EndCandidate(S.R_DOWN, np.asarray(p, float).copy(), q=np.r_[q0, np.zeros(6)])


class Arm:
    """Arm check stand-in: ok(q_ref) decides; records the last posture of every reference it was asked about."""

    def __init__(self, ok):
        self.ok, self.calls = ok, []

    def __call__(self, R, p, s, q_ref):
        q_ref = np.asarray(q_ref, float)
        self.calls.append(q_ref[-1].copy())
        if self.ok(q_ref):
            return ArmResult(True, q_ref)
        return ArmResult(False, q_ref, "arm_clearance", 0.5, -0.01)


def plan(sc, ends, arm, mode="trace", budget_ms=10000.0, **meta):
    req = S.make_request(sc, mode=mode, ends=ends, budget_ms=budget_ms, meta={"pose_search": dict(OPT), **meta})
    return TraceService(FAST).plan(req, sc["snap"], arm)


def test_one_straight_line_per_pose_and_the_posture_retry():
    """Two ends with one pose: one straight line, then its arm check with each posture until one passes."""
    ends = [end(q0=0.0), end(q0=1.0)]
    assert pose_key(SimpleNamespace(R=ends[0].R, p=ends[0].p, approach=None, entity=None, window=None)) == \
        pose_key(SimpleNamespace(R=ends[1].R, p=ends[1].p + 1e-9, approach=None, entity=None, window=None))
    arm = Arm(lambda q: q[-1, 0] >= 0.5)                 # only the second posture reaches
    resp = plan(scene(), ends, arm, mode="straight")
    assert resp.result == "certified" and resp.stats["stage"] == "fast_path" and resp.end_index == 1
    assert resp.stats["n_poses"] == 1 and resp.stats["candidates_tried"] == 1
    assert [q[0] for q in arm.calls] == [0.0, 1.0]
    # every posture rejected: the straight request reports the ends it tried, for the full request to skip
    resp = plan(scene(), ends, Arm(lambda q: False), mode="straight")
    assert resp.result != "certified" and resp.stats["straight_failed"] == [0, 1]


def test_seeds_come_first_once_per_path_and_failed_straight_lines_are_skipped():
    n = 20
    Q = np.linspace(np.zeros(7), np.r_[0.0, 0.7, np.zeros(5)], n)           # q[1] marks the seed's posture
    P = np.linspace(P0, PE, n) + np.c_[np.zeros((n, 2)), 0.05 * np.sin(np.linspace(0, np.pi, n))]
    Rp = np.repeat(S.R_DOWN[None], n, 0)
    ends = [replace(end(q0=q0), q_path=Q, p_path=P, R_path=Rp) for q0 in (0.0, 1.0)]
    assert path_key(ends[0]) == path_key(ends[1])
    seed_only = lambda q: q[-1, 1] >= 0.5                 # noqa: E731  (the seed's own posture reference)
    arm = Arm(lambda q: False)
    resp = plan(scene(), ends, arm, straight_failed=[0, 1])
    assert resp.result != "certified" and len(arm.calls) >= 1
    assert sum(q[1] >= 0.5 for q in arm.calls) >= 1       # the seed was checked
    arm = Arm(seed_only)
    resp = plan(scene(), ends, arm, straight_failed=[0, 1])
    assert resp.result == "certified" and resp.stats["stage"] == "seed" and resp.end_index == 0
    assert resp.stats["levels_run"] == 0 and len(arm.calls) == 1          # before any search, one check per path
    # without the skip list the straight line comes first (it uses the end's seed as its posture reference)
    resp = plan(scene(), ends, Arm(seed_only))
    assert resp.stats["stage"] == "fast_path"


def test_one_clock_the_first_pose_starts_and_later_ones_must_fit():
    """A budget smaller than the setup: the first pose still runs (its search is cut at once and its best path
    certified), the second does not start, and the answer is no_path with the searched pose listed."""
    ends = [end(), end(p=PE + [0.06, 0.0, 0.0])]
    resp = plan(scene([WALL]), ends, Arm(lambda q: True), budget_ms=1.0, keep_ends=2)
    assert resp.result == "no_path" and resp.stats["budget_exhausted"] and resp.stats["n_poses"] == 2
    (p,) = resp.stats["poses"]
    assert p["ends"] == [0] and p["cut"] and p["levels_run"] == 0 and p["blocked_by"] == "terms"


def test_failure_report_prefers_unseen_space_then_the_smallest_violation():
    sc = scene()
    req = S.make_request(sc, ends=[end()])
    pl = _Plan(TraceService({"device": "cpu"}), req, sc["snap"], None, None, time.perf_counter())
    prog = SimpleNamespace(terms=[SimpleNamespace(id="known", args={"field": {"unknown": True}}),
                                  SimpleNamespace(id="clear", args={"field": {}})])
    c = [SimpleNamespace(index=i, program=prog) for i in range(3)]
    row = lambda t, v: {"term": t, "role": "safety", "max_violation": v}             # noqa: E731
    fail = lambda c, rows, arm=None: {"group": [c], "fail": (c, None, None, None, rows, arm),  # noqa: E731
                                      "levels_run": 4, "cut": False, "ms": 1.0}
    blocked, unseen = fail(c[0], [row("clear", 1.5)]), fail(c[1], [row("known", 9.0)])
    armed = fail(c[2], [row("clear", 0.5)], {"ok": False, "reason": "joint_limit", "at_t": 0.3})
    assert pl.report_pose([blocked, unseen, armed])[0] is c[1]           # unseen only, despite the largest violation
    assert [p["unseen_only"] for p in pl.stats["poses"]] == [False, True, False]
    assert pl.report_pose([fail(c[1], [row("clear", 3.0)]), blocked])[0] is c[0]   # the smaller violation wins
    assert pl.report_pose([blocked, armed])[0] is c[2] and pl.stats["arm"]["end"] == 2   # an arm rejection: none
    assert pl.stats["poses"][1]["blocked_by"] == "arm" and pl.stats["poses"][1]["arm"] == "joint_limit"


def test_solvers_stop_at_the_deadline():
    J = lambda x: (x ** 2).sum(-1)                         # noqa: E731
    th = torch.ones(2, 6, dtype=torch.float64)
    cfg = {"layout": (1, 3, 3)}
    past = {**cfg, "deadline": time.perf_counter() - 1.0}
    gen = lambda: torch.Generator().manual_seed(0)          # noqa: E731
    assert torch.equal(explore("mppi", J, th, 2560, gen(), past), th)
    assert (J(explore("mppi", J, th, 2560, gen(), cfg)) < J(th)).all()
    assert torch.equal(exploit("lbfgs", J, th, 20, {"deadline": past["deadline"]}), th)
    assert (J(exploit("lbfgs", J, th, 20, {})) < J(th)).all()


# ------------------------------------------------------------------------------------------------------ harness
def test_ik_answers_are_reused_within_one_snapshot(monkeypatch):
    solved = []

    def make_ik(h, finger):
        def ik(R, p, q_seed=None):
            solved.append(np.asarray(p, float))
            return True, np.r_[p, np.zeros(4)]
        return ik

    class Svc:
        def plan(self, req, snap, arm, ik):
            return SimpleNamespace(result="no_path", stats={}, valid_while=None, standoff=None, end_index=None,
                                   quote=None, look_at=None, findings=None,
                                   ik=[ik(np.eye(3), np.array([0.4, 0.0, 0.3])) for _ in range(2)])

    monkeypatch.setattr(TM, "make_ik_check", make_ik)
    monkeypatch.setattr(TM, "make_arm_check", lambda *a: None)
    h = SimpleNamespace(log=lambda *a, **k: None, _tick=lambda *a: None)
    tm = TraceMotion(h)
    tm._svc = Svc()

    def req():
        return SimpleNamespace(request_id="r", meta={"tag": "t"}, ends=[], mode="trace", scene_version=0, terms=[])
    tm.plan(req(), None, 0.04)
    assert len(solved) == 2                                # switch off (no cache): every call solves
    solved.clear()
    tm._ik_cache = {}                                      # move() sets this per snapshot when T1 is on
    first = tm.plan(req(), None, 0.04)
    first.ik[0][1][0] = 99.0                              # an answer handed out is not the cached one
    r2 = req()
    second = tm.plan(r2, None, 0.04)
    assert len(solved) == 1 and second.ik[0][1][0] == 0.4 and second.ik[1][1][0] == 0.4
    assert [c[0] for c in r2.meta["callbacks"]] == ["ik", "ik"]          # still recorded for replay


def test_planner_path_goes_to_every_matching_end():
    qa, qb = np.r_[0.1, np.zeros(6)], np.r_[0.5, np.zeros(6)]
    rm = SimpleNamespace(full_q=lambda Q, finger: Q, site_pose=lambda Q: (np.repeat(np.eye(3)[None], len(Q), 0),
                                                                           np.asarray(Q)[:, :3]))
    planner = SimpleNamespace(set_relax=lambda *a, **k: None, goal_relax=None,
                              plan=lambda q0, goals, *a, **k: (np.array([q0, goals[0]]), "rrt"))
    h = SimpleNamespace(rb=SimpleNamespace(q=lambda: np.zeros(9)), planner=planner, rm=rm, log=lambda *a, **k: None,
                        _tick=lambda *a: None, _lift_heights=lambda *a: None)

    def ends():
        return [EndCandidate(S.R_DOWN, PE, q=qa), EndCandidate(S.R_DOWN, PE, q=qb), EndCandidate(S.R_DOWN, PE, q=qa)]

    e = ends()
    TraceMotion(h).add_seeds(e, 0.04, None, False)
    assert [x.q_path is not None for x in e] == [True, False, False]          # v8 and v9 without T1: the nearest only
    config.configure("v9", "trace_search")
    e = ends()
    TraceMotion(h).add_seeds(e, 0.04, None, False)
    assert [x.q_path is not None for x in e] == [True, False, True] and e[2].q_path is e[0].q_path
