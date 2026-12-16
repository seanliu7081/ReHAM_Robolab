"""T2 (trace_margins): one near-miss retry of a failed TRACE planning flow at tier 2.

Off (every preset, the Stage-1 set), nothing changes: requests, arm checks and step guards are built from LADDER,
LIMITS / LIMITS_HOLDING and BODY themselves. On, the first attempt of every segment is still built that way; only a
flow that would give up with a strict near-miss runs once more on the same snapshot with the tier-2 ladder, payload
cover and limits, and the step guard of the retried path keeps the live ladder.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from reham_robolab import body, config, levels, trace_margins
from reham_robolab import tracemotion as TM
from reham_robolab.body import BODY, payload_spheres
from reham_robolab.levels import LADDER, LIMITS, LIMITS_HOLDING, SAFETY_SIGMA, tube
from reham_robolab.motion import Attached
from reham_robolab.tracemotion import TraceMotion
from traceplan.contract import GROUPS
from traceplan.retime import retime

STAGE1 = ("close_gate,self_clearance,contact_leash,standoff_relay,thin_attach,limit_escape,protocol_feedback,"
          "trace_search,finish_review,limit_escape_v2")
FULL_HASH = "a02301a8"                     # `full` = F0-F5, P1, P2, T1 (P2 joined 2026-12-11)
# the strict trigger table of the offline replay (t2_replay/synthesis/check_tier2.py): tier-1 -> tier-2 drop, mm
REPLAY_DROP = {"clear_payload": 8.5, "clear_finger": 7, "clear_palm": 9, "clear_link": 10, "plane_link": 10,
               "plane_payload": 4, "plane_palm": 4, "plane_finger": 4, "known_payload": 2.5, "known_palm": 3,
               "known_finger": 1, "known_link": 4}


def t2_on():
    config.configure("v9", STAGE1 + ",trace_margins")


# --------------------------------------------------------------------------------------------------- switch
def test_switch_is_implemented_outside_every_preset_and_keeps_the_hashes():
    assert config.parse_flags("trace_margins") == frozenset({"T2"}) == config.parse_flags("T2")
    assert config.resolve_cli(features="trace_margins") == ("v9", frozenset({"T2"}))
    assert all("T2" not in flags for _, flags in config.MODES.values())
    for mode, digest in (("baseline", "32bbca9e"), ("execution", "32bbca9e"), ("full", FULL_HASH)):
        config.configure(mode)
        assert config.params_hash()[:8] == digest and "T2" not in config.params()
    config.configure("v9", "F0,F1,F2,F3,F4,F5,P1,T1")   # full before P2 (2026-12-11)
    assert config.params_hash()[:8] == "befbab08"
    config.configure("v9", STAGE1)
    # P2 after the Stage-1 verification (2e173852, the code Stage 1b and Stage 2 ran) and the Stage-2 minor fixes
    # P2-2 (retract_steps_left 60 -> 90) and P2-4 (counted-goal inventory wording)
    assert config.params_hash()[:8] == "23653576" and "T2" not in config.params()
    t2_on()
    assert config.params()["T2"] == {k: getattr(config.P_TRACE_MARGINS, k)
                                     for k in config.TraceMarginsParams.__dataclass_fields__}
    assert config.mode_name() == "custom" and config.feature_names()[-1] == "trace_margins"
    assert config.P_T2 is config.P_TRACE_MARGINS and config.T2Params is config.TraceMarginsParams


# --------------------------------------------------------------------------------------------------- tier-2 tables
def test_tier2_tables_carry_the_params_and_leave_the_live_tables_alone():
    before = (repr(LADDER), repr(LIMITS), repr(LIMITS_HOLDING), repr(BODY))
    P = config.P_TRACE_MARGINS
    m = trace_margins.ladder()
    assert m is not LADDER and m["guard"] is not LADDER["guard"] and m["guard_plane"] is not LADDER["guard_plane"]
    assert m["guard"] == {"arm": .006, "palm": .005, "finger": .004, "link": .006, "payload": .0025}
    assert m["guard_plane"] == {"arm": .009, "palm": .008, "finger": .004, "link": .009, "payload": .003}
    assert (m["perception"], m["tube0"]) == (P.perception_m, P.tube0_m) == (.003, .004)
    assert {k: m[k] for k in ("tube_k", "v_min", "tube_w", "w_min", "look_floor")} == \
        {k: LADDER[k] for k in ("tube_k", "v_min", "tube_w", "w_min", "look_floor")}
    assert trace_margins.body() == {**BODY, "payload": .012, "payload_r": .005}
    assert trace_margins.limits() == {**LIMITS, "v_max": .20, "a_max": .25} == LIMITS_HOLDING
    m["guard"]["arm"] = 1.0                                   # a reader's copy: the next one is fresh
    assert trace_margins.ladder()["guard"]["arm"] == P.guard_arm_m
    assert (repr(LADDER), repr(LIMITS), repr(LIMITS_HOLDING), repr(BODY)) == before


def test_margins_and_drops_follow_safety_terms_and_reproduce_the_replayed_trigger():
    h = SimpleNamespace(scene=SimpleNamespace(table_z=0.0), rm=SimpleNamespace(root_p=np.zeros(3)))
    m2 = trace_margins.ladder()
    for m in (LADDER, m2):
        terms = {t.id: t for t in levels.safety_terms(h, "carry", m, levels.ZONE, holding="mug")}
        for tid in (t for t in terms if t.split("_")[0] in ("clear", "plane", "known")):
            assert trace_margins.safety_margin(tid, m) == pytest.approx(terms[tid].args["margin"], abs=1e-12)
        assert terms["clear_finger"].sigma == SAFETY_SIGMA
    assert {t: round(trace_margins.drop_mm(t), 6) for t in REPLAY_DROP} == REPLAY_DROP
    assert trace_margins.drop_mm("plane_arm") is None or "plane_arm" not in REPLAY_DROP
    for other in ("reach", "smooth_pos", "lang0_clearance_bowl", "clear_bowl", "known", ""):
        assert trace_margins.drop_mm(other) is None and trace_margins.safety_margin(other, LADDER) is None
    # the calibrated numbers: payload clearance 22.15 -> 13.65 mm, link 27.15 -> 17.15 mm, arm 25.15 -> 15.15 mm
    assert trace_margins.safety_margin("clear_payload", LADDER) == pytest.approx(.02215)
    assert trace_margins.safety_margin("clear_payload", m2) == pytest.approx(.01365)
    assert trace_margins.safety_margin("clear_link", m2) == pytest.approx(.01715)
    assert trace_margins.arm_margins(LADDER) == pytest.approx((.02515, .02515))
    assert trace_margins.arm_margins(m2) == pytest.approx((.01515, .01515))


@pytest.mark.parametrize("why, near", [
    ({"kind": "arm", "reason": "arm_clearance", "detail": {"clearance": 0.0152}}, True),
    ({"kind": "arm", "reason": "arm_clearance", "detail": {"clearance": 0.01515}}, True),
    ({"kind": "arm", "reason": "arm_clearance", "detail": {"clearance": 0.0151}}, False),
    ({"kind": "arm", "reason": "arm_clearance", "detail": {"clearance": 0.02, "plane": True}}, True),
    ({"kind": "arm", "reason": "arm_clearance", "detail": {"clearance": -0.004}}, False),   # penetration
    ({"kind": "arm", "reason": "arm_clearance", "detail": {}}, False),
    ({"kind": "arm", "reason": "joint_limit", "detail": {"joint": 7, "q": 2.9, "margin": -0.01}}, False),
    ({"kind": "arm", "reason": "unreachable", "detail": {"err_p": 0.02}}, False),
    ({"kind": "path_blocked", "term": "clear_payload", "short_mm": 8.5}, True),
    ({"kind": "path_blocked", "term": "clear_payload", "short_mm": 8.6}, False),
    ({"kind": "path_blocked", "term": "clear_finger", "short_mm": 0.4}, True),
    ({"kind": "path_blocked", "term": "known_finger", "short_mm": 1.0}, True),
    ({"kind": "path_blocked", "term": "known_finger", "short_mm": 1.1}, False),
    ({"kind": "path_blocked", "term": "plane_palm", "short_mm": 4.0}, True),
    ({"kind": "path_blocked", "term": "plane_link", "short_mm": 10.0}, True),
    ({"kind": "path_blocked", "term": "plane_link", "short_mm": 10.1}, False),
    ({"kind": "path_blocked", "term": "reach", "short_mm": 0.1}, False),
    ({"kind": "path_blocked", "term": "lang0_clearance_bowl", "short_mm": 0.1}, False),
    ({"kind": "path_blocked", "term": "clear_payload", "short_mm": None}, False),
    ({"kind": "end_blocked", "body": "finger", "overlap_mm": 1.0}, False),
    ({"kind": "no_arm_posture", "where": "at the end pose"}, False),
    ({"kind": "no_path", "stage": "search", "budget_exhausted": True}, False),
    ({}, False),
    (None, False),
])
def test_strict_near_miss_rule(why, near):
    assert trace_margins.near_miss(why) is near


def test_tier2_payload_cover_holds_every_sample_with_the_smaller_floor():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.03, 0.03, (400, 3)) * np.array([1.0, 1.0, 0.3])
    att = Attached(1, pts, 0.0)
    live, t2 = payload_spheres(att), payload_spheres(att, trace_margins.body())
    assert np.array_equal(live.radii, payload_spheres(att, BODY).radii)
    assert live.radii.min() >= BODY["payload_r"] - 1e-12 and t2.radii.min() >= .005 - 1e-12
    assert (t2.groups == GROUPS.index("payload")).all() and t2.radii.max() < live.radii.max()
    d = np.linalg.norm(pts[:, None] - t2.centers[None], axis=2) - t2.radii[None]
    assert (d.min(1) <= 1e-9).all()


def test_tier2_limits_cap_an_empty_path_at_the_holding_speed():
    n = 40
    p = np.c_[np.linspace(0, 0.3, n), np.zeros(n), np.full(n, 0.3)]
    R, q, s = np.repeat(np.eye(3)[None], n, 0), np.zeros((n, 7)), np.linspace(0, 1, n)
    m2 = trace_margins.ladder()
    cfg = lambda m, lim: {**{k: m[k] for k in ("tube0", "tube_k", "v_min", "tube_w", "w_min")}, **lim}
    live = retime(p, R, q, s, np.full(n, 1.0), cfg(LADDER, LIMITS))
    t2 = retime(p, R, q, s, np.full(n, 1.0), cfg(m2, trace_margins.limits()))
    assert live.speed.max() > 0.2 + 1e-3 and t2.speed.max() <= 0.2 + 1e-9
    # the executed tube is the tier-2 one: tube0 4 mm at rest, under the live 8 mm everywhere on a tight path
    tight = retime(p, R, q, s, np.full(n, m2["tube0"] + 1e-3), cfg(m2, trace_margins.limits()))
    assert tight.tube.min() == pytest.approx(m2["tube0"]) and tight.tube.max() < LADDER["tube0"]


# --------------------------------------------------------------------------------------------------- request / plan / guard
def _stub(monkeypatch, holding):
    seen = {}

    def safety(h, phase, margins, zone, held):
        seen["safety"] = margins
        return []

    def payload(att, cfg=BODY):
        seen["payload_cfg"] = cfg
        return body.Spheres(np.zeros((1, 3)), np.full(1, 0.01), np.full(1, GROUPS.index("payload")))

    monkeypatch.setattr(TM, "safety_terms", safety)
    monkeypatch.setattr(TM, "compile_terms", lambda *a, **k: [])
    monkeypatch.setattr(TM, "hand_spheres", lambda rm, finger: body.Spheres(np.zeros((1, 3)), np.full(1, 0.01),
                                                                            np.full(1, GROUPS.index("palm"))))
    monkeypatch.setattr(TM, "payload_spheres", payload)
    monkeypatch.setattr(TM, "entity_of", lambda h, held: "mug")
    h = SimpleNamespace(held="mug" if holding else None, cur_stage=None, checker=SimpleNamespace(attached=object()),
                        rm=None, rb=SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3)), q=lambda: np.zeros(9)))
    return TraceMotion(h, device="cpu"), seen


@pytest.mark.parametrize("holding", [False, True])
@pytest.mark.parametrize("setting", ["full", "stage1", "t2"])
def test_tier1_requests_are_the_live_ones_in_every_setting(monkeypatch, holding, setting):
    {"full": lambda: config.configure("full"), "stage1": lambda: config.configure("v9", STAGE1), "t2": t2_on}[setting]()
    tm, seen = _stub(monkeypatch, holding)
    req = tm.request(SimpleNamespace(version=3), [], "transit", 0.04, None, None, False, "trace")
    assert req.margins is LADDER and seen["safety"] is LADDER and "tier" not in req.meta
    lim = LIMITS_HOLDING if holding else LIMITS
    assert {k: req.limits[k] for k in lim} == lim
    if holding:
        assert seen["payload_cfg"] is BODY


@pytest.mark.parametrize("holding", [False, True])
def test_tier2_requests_carry_the_tier2_ladder_cover_and_limits(monkeypatch, holding):
    t2_on()
    tm, seen = _stub(monkeypatch, holding)
    req = tm.request(SimpleNamespace(version=3), [], "transit", 0.04, None, None, False, "straight",
                     extra_meta={"straight_failed": [1]}, tier=2)
    assert req.margins == trace_margins.ladder() and seen["safety"] is req.margins
    assert req.meta["tier"] == 2 and req.meta["straight_failed"] == [1] and req.mode == "straight"
    assert {k: req.limits[k] for k in trace_margins.limits()} == trace_margins.limits()
    assert req.limits["v_max"] == .20 and req.limits["a_max"] == .25
    assert ("payload_cfg" in seen) is holding
    if holding:
        assert seen["payload_cfg"] == trace_margins.body()


@pytest.mark.parametrize("t2", [False, True])
def test_arm_check_uses_the_request_ladder_and_the_step_guard_stays_live(monkeypatch, t2):
    if t2:
        t2_on()
    got = []

    def arm_check(h, margins, zone, finger):
        got.append(margins)
        return None

    class Svc:
        def plan(self, req, snap, arm, ik):
            return SimpleNamespace(result="no_path", stats={}, valid_while=None, standoff=None, end_index=None,
                                   quote=None, look_at=None, findings=None)

    monkeypatch.setattr(TM, "make_arm_check", arm_check)
    monkeypatch.setattr(TM, "make_ik_check", lambda h, finger: None)
    logs = []
    h = SimpleNamespace(log=lambda *a, **k: logs.append((a, k)), _tick=lambda *a: None)
    tm = TraceMotion(h, device="cpu")
    tm._svc = Svc()
    m2 = trace_margins.ladder()
    for margins, tier in ((LADDER, None), (m2, 2)):
        meta = {"tag": "t", **({"tier": tier} if tier else {})}
        tm.plan(SimpleNamespace(request_id="r", meta=meta, ends=[], mode="trace", scene_version=0, terms=[],
                                margins=margins), None, 0.04)
    assert got[0] is LADDER and (got[1] is m2) is t2 and (got[1] is LADDER) is (not t2)
    requests = [k for a, k in logs if a[0] == "trace_request"]
    assert "tier" not in requests[0] and requests[1]["tier"] == 2

    class Guard:
        def __init__(self, h, snap, req, timed, margins, zone, contact=None):
            got.append(margins)
            raise RuntimeError("stop after the guard")

    monkeypatch.setattr(TM, "StepGuard", Guard)
    monkeypatch.setattr(TraceMotion, "_contact_entity", lambda self, req, resp, snap: None)
    with pytest.raises(RuntimeError, match="stop after the guard"):
        tm.execute(SimpleNamespace(meta={"tag": "t", "tier": 2}, margins=m2), SimpleNamespace(timed=None), None,
                   None, 0.04)
    assert got[-1] is LADDER


# --------------------------------------------------------------------------------------------------- move()
def _resp(result, row=None, arm=None, stage="search"):
    st = {"stage": stage, "straight_failed": [0]}
    if arm is not None:
        st["arm"] = arm
    return SimpleNamespace(result=result, stats=st, look_at={}, report=[row] if row else [], quote=None,
                           findings=None, end_index=0 if result == "certified" else None, standoff=None)


def _row(term, short_mm, level=None):
    return {"term": term, "role": "safety", "level": level, "max_violation": 3.0, "at_t": 0.4, "at": None,
            "r_max": 1e-3 * short_mm + SAFETY_SIGMA, "sigma": SAFETY_SIGMA}


class _Fake(TraceMotion):
    """move() over a scripted planner: one response per request, in order."""

    def __init__(self, script, statuses=("done",)):
        self.logs = []
        h = SimpleNamespace(carve_robot=lambda: None, log=lambda *a, **k: self.logs.append((a[0], k)),
                            last_move=None, nearest_obstacle=lambda x: {"object": "shelf"}, reobserve=lambda: None)
        super().__init__(h, device="cpu")
        self.script, self.statuses = list(script), list(statuses)
        self.reqs, self.executed, self.seeds = [], [], 0

    def _snapshot(self, tag):
        return SimpleNamespace(version=1)

    def request(self, snap, ends, tag, finger, entity, approach, slow, mode, keep_ends=None, extra_meta=None, tier=1):
        self.n += 1
        req = SimpleNamespace(request_id=f"{self.n:04d}_{tag}", mode=mode, tier=tier, ends=ends, terms=[],
                              meta={"tag": tag, **(extra_meta or {}), **({"tier": 2} if tier == 2 else {})})
        self.reqs.append(req)
        return req

    def plan(self, req, snap, finger):
        return self.script.pop(0)

    def add_seeds(self, ends, finger, seed_goal, goal_near):
        self.seeds += 1

    def valid(self, req, resp, snap):
        return True

    def execute(self, req, resp, snap, grip, finger):
        self.executed.append(req)
        return SimpleNamespace(status=self.statuses.pop(0))

    def reactions(self):
        return [k["reaction"] for a, k in self.logs if a == "trace_reaction"]


NEAR = _row("clear_payload", 5.0)        # within the 8.5 mm drop
FAR = _row("clear_payload", 12.0)        # beyond it


@pytest.mark.parametrize("setting", ["full", "stage1"])
def test_off_a_near_miss_gives_up_as_before(setting):
    config.configure("full") if setting == "full" else config.configure("v9", STAGE1)
    tm = _Fake([_resp("no_path", NEAR), _resp("no_path", NEAR)])
    assert tm.move(["end"], "v3_transit") is None
    assert [(r.mode, r.tier) for r in tm.reqs] == [("straight", 1), ("trace", 1)]
    assert tm.reactions() == ["next_candidate"] and tm.h.last_move["status"] == "no_path"
    assert tm.h.last_move["why"]["term"] == "clear_payload" and tm.h.last_move["why"]["short_mm"] == 5.0


def test_on_a_near_miss_retries_the_flow_at_tier2_and_executes_its_certificate():
    t2_on()
    tm = _Fake([_resp("no_path", NEAR), _resp("no_path", NEAR), _resp("no_path", NEAR), _resp("certified")])
    res = tm.move(["end"], "v3_transit")
    assert res.status == "done" and tm.last_end == "end"
    assert [(r.mode, r.tier) for r in tm.reqs] == [("straight", 1), ("trace", 1), ("straight", 2), ("trace", 2)]
    assert tm.reqs[3].meta["straight_failed"] == [0] and tm.seeds == 1      # seeds once per move, reused by tier 2
    assert tm.executed == [tm.reqs[3]]
    retry = [k for a, k in tm.logs if a == "trace_reaction" and k["reaction"] == "t2_retry"]
    assert len(retry) == 1 and retry[0]["id"] == tm.reqs[3].request_id and retry[0]["after"] == tm.reqs[1].request_id
    assert retry[0]["result"] == "certified" and retry[0]["why_t2"] is None
    assert retry[0]["why"]["term"] == "clear_payload"


def test_on_a_tier2_straight_certificate_skips_the_tier2_trace_request():
    t2_on()
    tm = _Fake([_resp("no_path", NEAR), _resp("no_path", NEAR), _resp("certified", stage="fast_path")])
    assert tm.move(["end"], "v3_transit").status == "done"
    assert [(r.mode, r.tier) for r in tm.reqs] == [("straight", 1), ("trace", 1), ("straight", 2)]
    assert tm.executed == [tm.reqs[2]]


@pytest.mark.parametrize("resp", [
    _resp("no_path", FAR),
    _resp("no_path", arm={"reason": "joint_limit", "at_t": 0.5, "detail": {"joint": 7, "q": 2.89, "margin": -.01}}),
    _resp("no_path", arm={"reason": "arm_clearance", "at_t": 0.5, "detail": {"clearance": -0.002}}),
    _resp("no_path", stage="search"),
])
def test_on_anything_but_a_strict_near_miss_gives_up_as_before(resp):
    t2_on()
    tm = _Fake([_resp("no_path", FAR), resp])
    assert tm.move(["end"], "v3_transit") is None
    assert [r.tier for r in tm.reqs] == [1, 1] and tm.reactions() == ["next_candidate"]


def test_on_an_arm_near_miss_retries():
    t2_on()
    arm = {"reason": "arm_clearance", "at_t": 0.5, "detail": {"clearance": 0.018, "plane": False}}
    tm = _Fake([_resp("no_path", arm=arm), _resp("no_path", arm=arm), _resp("no_path"), _resp("certified")])
    assert tm.move(["end"], "v3_transit").status == "done"
    assert [r.tier for r in tm.reqs] == [1, 1, 2, 2]


def test_on_a_failed_retry_gives_up_with_the_tier1_refusal():
    t2_on()
    tm = _Fake([_resp("no_path", NEAR), _resp("no_path", NEAR), _resp("no_path", FAR),
                _resp("no_path", _row("clear_finger", 3.0))])
    assert tm.move(["end"], "v3_transit") is None
    assert [r.tier for r in tm.reqs] == [1, 1, 2, 2] and tm.reactions() == ["t2_retry", "next_candidate"]
    retry = next(k for a, k in tm.logs if a == "trace_reaction" and k["reaction"] == "t2_retry")
    assert retry["result"] == "no_path" and retry["why_t2"]["term"] == "clear_finger"
    lm = tm.h.last_move
    assert lm["request"] == tm.reqs[1].request_id and lm["why"]["term"] == "clear_payload"
    assert lm["why"]["short_mm"] == 5.0


def test_on_one_retry_per_move_and_none_for_a_retreat():
    t2_on()
    # the tier-2 path stops; the re-request after the stop misses again: no second retry
    end = SimpleNamespace(q_path=None, p_path=None, R_path=None)
    tm = _Fake([_resp("no_path", NEAR), _resp("no_path", NEAR), _resp("no_path", NEAR), _resp("certified"),
                _resp("no_path", NEAR), _resp("no_path", NEAR)], statuses=("tube_exit",))
    assert tm.move([end], "v3_transit") is None
    assert [r.tier for r in tm.reqs] == [1, 1, 2, 2, 1, 1] and tm.seeds == 2     # the stop cleared the seeds
    assert tm.reactions() == ["t2_retry", "reobserve_rerequest", "next_candidate"]
    tm = _Fake([_resp("no_path", NEAR), _resp("no_path", NEAR)])
    assert tm.move(["end"], "v3_transit", retreat=True) is None
    assert [r.tier for r in tm.reqs] == [1, 1] and tm.reactions() == ["fallback"]


def test_on_unseen_space_is_looked_at_and_relaxed_before_any_retry():
    t2_on()
    unseen = _row("known_payload", 2.0, level="strict")
    tm = _Fake([_resp("no_path", unseen), _resp("no_path", unseen),          # pass 1: relax to slow
                _resp("no_path", unseen), _resp("no_path", unseen),          # pass 2 (slow): now the retry
                _resp("no_path"), _resp("certified")])
    tm.look_unseen = lambda at, approach=None: False
    assert tm.move(["end"], "v3_transit").status == "done"
    assert [r.tier for r in tm.reqs] == [1, 1, 1, 1, 2, 2]
    assert tm.reactions() == ["relax", "t2_retry"]
