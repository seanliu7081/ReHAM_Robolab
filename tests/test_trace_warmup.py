"""T1 infra (P1/P2 Stage 0): the one-shot TRACE warmup at eval-process start (tracemotion.warm_trace).

- once per process and device, logged as trace_warmup; a failure is logged, never raised;
- behind trace_search only, so baseline and execution are untouched;
- policy-blind and RNG-neutral: a later real request certifies the same path with or without the warmup before it.
"""
import numpy as np

from reham_robolab import config
from reham_robolab import tracemotion as TM
from traceplan import synthetic as S
from traceplan.service import TraceService

FAST = {"device": "cpu", "search": {"n_samples": 16, "explore_iters": (1, 1, 1, 1), "exploit_iters": (1, 1, 1, 1)}}


class Log:
    def __init__(self):
        self.rows = []

    def __call__(self, event, **kw):
        self.rows.append((event, kw))


def _fresh(monkeypatch):
    monkeypatch.setattr(TM, "_warmed", set())


def test_warmup_runs_a_full_search_once_per_device(monkeypatch):
    _fresh(monkeypatch)
    log = Log()
    rec = TM.warm_trace("cpu", log=log, svc_cfg=FAST)
    # S2's box blocks the straight line, so the search stage runs (live: certified on the GPU; the CPU test search
    # config may end it no_path)
    assert rec["result"] in ("certified", "no_path") and rec["stage"] == "search" and rec["ms"] > 0
    assert log.rows == [("trace_warmup", rec)]
    assert TM.warm_trace("cpu", log=log, svc_cfg=FAST) is None and len(log.rows) == 1


def test_warmup_failure_is_logged_not_raised(monkeypatch):
    _fresh(monkeypatch)
    monkeypatch.setitem(TM.WARMUP, "scene", "no_such_scene")
    log = Log()
    rec = TM.warm_trace("cpu", log=log, svc_cfg=FAST)
    assert rec["result"] == "error" and "no_such_scene" in rec["error"]
    assert log.rows[0][0] == "trace_warmup"


def test_warmup_only_with_trace_search(monkeypatch):
    _fresh(monkeypatch)
    calls = []
    monkeypatch.setattr(TM, "warm_trace", lambda device, log=None: calls.append(device) or {"device": device})
    for mode in ("baseline", "execution"):
        config.configure(mode)
        assert TM.maybe_warm_trace("cpu") is None
    assert calls == []
    config.configure("full")
    assert TM.maybe_warm_trace("cpu") == {"device": "cpu"} and calls == ["cpu"]


def test_warmup_leaves_later_requests_unchanged(monkeypatch):
    _fresh(monkeypatch)
    sc = S.standard_scenes()["S3"]          # certifies by search under the CPU test config

    def real():
        req = S.make_request(sc, request_id="real", seed=7, budget_ms=10000.0, mode="trace",
                             meta={"pose_search": {"seeds": 2, "posture_retry": 2, "start_slack": 0.8}})
        resp = TraceService(FAST).plan(req, sc["snap"], S.trivial_arm_check)
        return resp.result, resp.timed.p

    before = real()
    TM.warm_trace("cpu", svc_cfg=FAST)
    after = real()
    assert before[0] == after[0] == "certified"
    np.testing.assert_array_equal(before[1], after[1])
