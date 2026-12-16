"""v9 chassis switches, combined checks (PLAN rev 2 step 5.2, shared chores of PLAN 2). This file holds the rows that
can be written at step 1, those of F7 `self_collision_escape`; steps 2 (F8) and 3 (F9) add their rows, and step 5
completes the list (a)-(k). CPU only, no simulator: the F7 rigs are tests/test_self_collision_escape.py's (the real
_contact / execute() on contact_plant.WallPlant, started from the logged stop states).

F7 rows:
- (h) test_event_prefixes_and_decisions: every F7 event logged through the real ReHAMHarness.log has the prefix
  v9_f7_, a documented name, an allowed `decision`, no reserved key, and `step` = rb.steps at log time;
- (i) test_agent_fields_legal: every rig result passes audit_robolab_eval.private_matches and protocol._public, and the
  F7 fields it carries are F7_FEEDBACK_KEYS, all documented in protocol.CHASSIS_FEEDBACK_FIELDS;
- (j) test_prompt_unchanged: instructions() and _capabilities() under full equal those under full + F7;
- (k) test_switch_logs_never_replace_episode_end: F7's switch logs (the R7 contact segment log that
  _chassis_segment_log runs through switch_safe, the transit log) forced to raise while an EpisodeStopped or a
  StageFailure propagates.

F8 rows (step 2; the rig is tests/test_zone_guard_align.py's f8_exec: TraceMotion.execute over a real StepGuard):
- (h) test_f8_event_prefixes_and_decisions; (i) test_f8_agent_fields_legal; (j) test_prompt_unchanged covers full + F8
  and full + F7 + F8; (k) test_f8_log_never_replaces_episode_end.

F9 rows (step 3; the rigs are tests/test_limit_pin_escape.py's: the real _contact on PullPlant, a real StepGuard with
the pinned-start grace, a minimal _transit whose TRACE move raises):
- (h) test_f9_event_prefixes_and_decisions; (i) test_f9_agent_fields_legal; (j) test_prompt_unchanged covers full + F9
  and full + F7 + F8 + F9; (k) test_f9_logs_never_replace_episode_end.

Step 5 rows (F7, F8 and F9 together; the rows above stay):
- (a) test_all_off_byte_identical: every subset of {F7, F8, F9} on top of full, the off switches' entry points
  poisoned: contact scenarios, F9's pinned pushes, StepGuard dicts, TraceMotion.execute's run_timed / detector / check
  calls and the events depend only on the switches each rig can engage;
- (b) test_hash_anchors; (c) test_feature_order_and_names;
- (d) test_stepguard_check_order: F9's joint relief and F8's zone relief on one check, F8 stop dicts, F9 first;
- (e) test_contact_step_gate_order: PLAN 1.5's site order with F7 and F9 on (L11a before L12, one L16 per step);
- (f) test_f7_never_scales_f9_biased_step (R2); (g) test_q_bias_sum_and_coast (R1, R4, R8 with DECISIONS D27.1);
- (k) test_switch_logs_never_replace_episode_end_all_on: _chassis_segment_log and _log_f8 forced to raise with all
  three on; the eval client's exit stays environment_terminated, a StageFailure keeps its reason."""
import importlib.util
import io
import itertools
import json
import re
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_self_collision_escape as F7T  # the F7 rig helpers (tests/ is on sys.path, as for contact_plant)
import test_zone_guard_align as F8T      # the F8 rig helpers
import test_limit_pin_escape as F9T      # the F9 rig helpers
from reham_robolab import body as body_mod
from reham_robolab import config
from reham_robolab import guard as guard_mod
from reham_robolab import limit_escape, limit_pin, self_escape
from reham_robolab import reham as reham_mod
from reham_robolab.droid_model import DroidControllerModel, DroidRobotModel, DroidSelfCollisionCheck
from reham_robolab.exceptions import EpisodeStopped, StageFailure
from reham_robolab.guard import StepGuard
from reham_robolab.levels import LADDER
from reham_robolab.motion import ExecResult
from reham_robolab.reham import ReHAMHarness, ReHAMMotion, _ReHAMTransit
from reham_robolab.tracemotion import TraceMotion
from traceplan import synthetic as S

approx = pytest.approx

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_robolab_eval.py"
_spec = importlib.util.spec_from_file_location("audit_robolab_eval", SCRIPT)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

SWITCH_PREFIX = {"F7": "v9_f7_", "F8": "v9_f8_", "F9": "v9_f9_"}
RESERVED = {"t", "step", "event"}
# F7 rigs (F7T.SEG / F7T.FB) and their switches: a lead-up with a scaled step, an escape from inside the band along the
# agent-visible direction, a refused descent, a wrist turn refused inside the band, a set_gripper close allowed inside
# the band, a retreat stopped after one action, the S2 1145 hold (S2 runs with F6; round 1: hold_worse; DECISIONS D32:
# completes with every hold brake-scaled)
CASES = (("lead_1296", F7T.F7_RIG), ("to2369_fb", F7T.F7_RIG), ("to1741_descent", F7T.F7_RIG),
         ("pm1331_wrist", F7T.F7_RIG), ("pm1331_close", F7T.F7_RIG), ("tm657_retreat", F7T.F7_RIG),
         ("s2_1145_wait", F7T.S2_RIG))


@pytest.fixture(scope="module")
def rm():
    return DroidRobotModel()


@pytest.fixture(scope="module")
def sg(rm):
    return DroidSelfCollisionCheck(rm)


@pytest.fixture(scope="module")
def cm(rm):
    return DroidControllerModel(rm)


def _harness(r, rm, cm):
    """Replace the rig's stub harness by a real ReHAMHarness (its log writes JSON lines with step = rb.steps), with a
    spy on log keeping rb.steps at each call."""
    from reham_robolab.reham import ReHAMHarness

    hh = ReHAMHarness.__new__(ReHAMHarness)
    hh.t0, hh.rb, hh._events = time.time(), r.rb, io.StringIO()
    hh.rm, hh.cm, hh.held, hh.held_width, hh.checker = rm, cm, None, None, r.motion.h.checker
    r.motion.h = hh
    at, log = [], hh.log

    def spy(event, **fields):
        at.append(int(r.rb.steps))
        return log(event, **fields)

    hh.log = spy
    return hh, at


def _records(hh):
    return [json.loads(line) for line in hh._events.getvalue().splitlines()]


def _case(rm, cm, sg, name, flags, xyz=None):
    """One rig run of F7T.SEG[name] / F7T.FB[name] logged through the real harness -> namespace(r, s, recs, at, xyz)."""
    with F7T._f7(flags):
        if name in F7T.FB:
            r = F7T._rig(rm, cm, sg, F7T.FB[name])
            cand, quat = {"skill": "move_relative"}, None
            if xyz is None:
                xyz = (0.02 * F7T._feedback_dir(r)).tolist()
        else:
            state, cand, xyz0, quat = F7T.SEG[name]
            r = F7T._rig(rm, cm, sg, state)
            xyz = xyz0 if xyz is None else xyz
        hh, at = _harness(r, rm, cm)
        s = F7T._segment(r, cand, xyz, quat)
    return SimpleNamespace(r=r, s=s, recs=_records(hh), at=at, xyz=xyz, hh=hh)


def _escalated(rm, cm, sg):
    """F7T._escalated's execute() run (TO 1741 descent refused at 0 actions, then a transit group returning no_path)
    logged through the real harness -> (rig, result, records, rb.steps at each log call, harness)."""
    with F7T._f7():
        r = F7T._rig(rm, cm, sg, "full_toolorg_1741")
        hh, at = _harness(r, rm, cm)
        r.motion._transit = lambda goals, name: (False, "no_path", {"detail": "nothing certified"})
        _, cand, xyz, _ = F7T.SEG["to1741_descent"]
        _, p0 = r.rb.eef_pose()
        out = r.motion.execute({"object": "obj", "candidates": [
            dict(cand, xyz_m=xyz, quaternion_wxyz=None, profile="contact"),
            {"skill": "move_to_pose", "xyz_m": (p0 + [0.0, 0.0, 0.1]).tolist(), "quaternion_wxyz": None,
             "profile": "transit"}]})
    return r, out, _records(hh), at, hh


def _check_records(recs, at, start=None):
    """(h) on one run's records -> the F7 event names seen."""
    assert len(recs) == len(at)
    seen = set()
    for rec, st in zip(recs, at):
        assert set(rec) >= RESERVED and not any(k.endswith("_kw") for k in rec), rec
        assert rec["step"] == st, rec
        name = rec["event"]
        assert name != "v9_switch_log_error", rec
        if not name.startswith(SWITCH_PREFIX["F7"]):
            assert not name.startswith("v9_f7"), name
            continue
        assert name in F7T.F7_EVENT_FIELDS, name
        assert rec["decision"] in F7T.F7_DECISIONS[name], (name, rec["decision"])
        if start is not None and "seg_step" in rec:
            assert rec["step"] - start == rec["seg_step"], rec
        seen.add(name)
    return seen


def test_event_prefixes_and_decisions(rm, cm, sg):
    """(h), F7 rows: every F7 event of the contact rigs and of the candidate loop (execute(), escalation and feedback),
    logged through the real ReHAMHarness.log, has the prefix v9_f7_, is a documented F7 event (F7_EVENT_FIELDS) with an
    allowed `decision`, carries no reserved key (no `<key>_kw` rename either), its `step` is rb.steps when it was logged
    and seg_step the segment's step count then; no switch-log error is recorded; with F7 off no v9_f7 event is logged."""
    seen = set()
    for name, flags in CASES:
        c = _case(rm, cm, sg, name, flags)
        assert getattr(c.hh, "switch_log_errors", None) is None
        got = _check_records(c.recs, c.at, c.s.start)
        assert "v9_f7_segment" in got, (name, got)                   # segment_start: zone starts only
        seen |= got
        off = _case(rm, cm, sg, name, tuple(f for f in flags if f != "F7"), xyz=c.xyz)
        assert not any(rec["event"].startswith("v9_f7") for rec in off.recs), name
        assert _check_records(off.recs, off.at) == set()
    _, out, recs, at, hh = _escalated(rm, cm, sg)
    assert out["reason"] == "robot_self_collision" and getattr(hh, "switch_log_errors", None) is None
    seen |= _check_records(recs, at)
    assert {"v9_f7_segment_start", "v9_f7_allowed", "v9_f7_scaled", "v9_f7_brake_scaled", "v9_f7_stopped",
            "v9_f7_segment", "v9_f7_escalated", "v9_f7_feedback"} <= seen, seen


def test_agent_fields_legal(rm, cm, sg):
    """(i), F7 rows: every rig result (the contact runs' results and the candidate loop's execute() result with an
    escalated self refusal) has no private evaluator key (audit_robolab_eval.private_matches is empty) and passes
    protocol._public with its F7 fields kept; the F7 fields a result carries (self_*, hand_escape_*) are F7_FEEDBACK_KEYS,
    present only on robot_self_collision results, and CHASSIS_FEEDBACK_FIELDS documents each one and each self_stop
    value. (The S2 1145 hold no longer refuses, DECISIONS D32: the refusals here are preview_enter_zone and
    worse_than_coast; DECISIONS D36's self_escalated_candidates is a list of {candidate, reason, self_stop}.)"""
    from reham_robolab.protocol import CHASSIS_FEEDBACK_FIELDS, _public
    from reham_robolab.reham import F7_FEEDBACK_KEYS

    assert set(F7_FEEDBACK_KEYS) <= set(CHASSIS_FEEDBACK_FIELDS)
    stops = set(re.findall(r"[a-z_]+", CHASSIS_FEEDBACK_FIELDS["self_stop"][2]))
    results = []
    for name, flags in CASES:
        c = _case(rm, cm, sg, name, flags)
        results.append(dict(c.s.detail, ok=c.s.ok, reason=c.s.reason))
    results.append(_escalated(rm, cm, sg)[1])
    refused = [res for res in results if res.get("self_stop") is not None]
    assert len(refused) >= 4 and {res["self_stop"] for res in refused} >= {"worse_than_coast", "preview_enter_zone"}
    (esc,) = [res for res in refused if "self_escalated_candidates" in res]
    assert esc["self_escalated_candidates"] == [{"candidate": 1, "reason": "no_path", "self_stop": None}]
    for res in results:
        assert list(audit.private_matches(res)) == [], res
        pub = _public(res)
        f7 = {k for k in res if k.startswith(("self_", "hand_escape_"))}
        assert f7 <= set(F7_FEEDBACK_KEYS) and f7 <= set(pub), f7 - set(F7_FEEDBACK_KEYS)
        if res["reason"] != "robot_self_collision":
            assert not f7, res
        elif res.get("self_stop") is not None:
            assert res["self_stop"] in stops, res["self_stop"]


@pytest.mark.parametrize("extra", [("F7",), ("F8",), ("F7", "F8"), ("F9",), ("F7", "F8", "F9")])
def test_prompt_unchanged(extra):
    """(j), F7, F8 and F9 rows: the agent prompt, instructions() and _capabilities(), under full equals the prompt under
    full + F7, full + F8, full + F7 + F8, full + F9 and full + F7 + F8 + F9 (no prompt text change, DECISIONS D2; PLAN
    0.6; F9's addendum stays out while prompt_addendum is False)."""
    from reham_robolab.protocol import ReHAMProtocol, instructions

    proto = ReHAMProtocol.__new__(ReHAMProtocol)
    try:
        config.configure("full")
        base = instructions(), json.dumps(proto._capabilities(), sort_keys=True)
        config.configure("v9", config.MODES["full"][1] + extra)
        assert all(config.on(f) for f in extra)
        assert (instructions(), json.dumps(proto._capabilities(), sort_keys=True)) == base
    finally:
        config.reset()


def _raiser(name):
    def fn(*args, **kwargs):
        raise RuntimeError("forced")

    fn.__name__ = name
    return fn


def _raising(exc):
    def execute(self, *args):
        raise exc

    return execute


def test_switch_logs_never_replace_episode_end(rm, cm, sg, monkeypatch):
    """(k), F7 rows: with F7's R7 contact segment log (_f7_segment_log, run by _chassis_segment_log through switch_safe)
    forced to raise, an EpisodeStopped (environment_terminated) and a StageFailure (grip_lost) raised by a robot step
    inside _contact propagate as the same objects with their reason, the log error is recorded once, and the normal path
    still returns its result; with the F7 transit log forced to raise, a drop-check StageFailure and an EpisodeStopped
    from TraceMotion.execute propagate unchanged and each records the log error."""
    from reham_robolab.reham import ReHAMMotion, _ReHAMTransit
    from reham_robolab.tracemotion import TraceMotion

    monkeypatch.setattr(ReHAMMotion, "_f7_segment_log", _raiser("_f7_segment_log"))
    for exc in (EpisodeStopped("environment_terminated"), StageFailure("grip_lost", measured_gap_mm=3.1)):
        with F7T._f7():
            r = F7T._rig(rm, cm, sg, "s1b_takemugs_638")                  # 29.5 mm from self contact
            step = r.rb.step

            def stopping(*args, _e=exc, **kwargs):
                if r.rb.steps == 2:
                    raise _e
                return step(*args, **kwargs)

            r.rb.step = stopping
            R0, p0 = r.rb.eef_pose()
            with pytest.raises(type(exc)) as got:
                r.motion._contact({"skill": "move_relative", "quaternion_wxyz": None}, R0, p0 + [0.0, 0.0, 0.02],
                                  "obj")
        assert got.value is exc and r.rb.steps == 2
        if isinstance(exc, StageFailure):
            assert got.value.reason == "grip_lost"
        (err,) = r.motion.h.switch_log_errors
        assert err == {"name": "_f7_segment_log", "error": "RuntimeError: forced"}
        assert r.ev.of("v9_switch_log_error") == [err] and not r.ev.of("v9_f7_segment")
    with F7T._f7():
        r = F7T._rig(rm, cm, sg, "s1b_takemugs_638")
        R0, p0 = r.rb.eef_pose()
        ok, why, _ = r.motion._contact({"skill": "move_relative", "quaternion_wxyz": None}, R0, p0 + [0.0, 0.0, 0.01],
                                       "obj")
    assert (ok, why) == (True, "arrived") and len(r.motion.h.switch_log_errors) == 1
    monkeypatch.undo()

    # transit: the F7 transit log forced to raise while TraceMotion.execute raises
    q_end = F7T.q9_of("full_toolorg_1741")
    rb = SimpleNamespace(steps=7, q=lambda: q_end.copy())
    h = SimpleNamespace(rm=rm, rb=rb)
    h.log = F7T._Events(rb)
    t = _ReHAMTransit.__new__(_ReHAMTransit)
    t.h = h
    path = np.linspace(F7T.q9_of("full_toolorg_2369")[:7], q_end[:7], 6)
    req, resp = SimpleNamespace(request_id="r3"), SimpleNamespace(timed=SimpleNamespace(q=path))
    monkeypatch.setattr(_ReHAMTransit, "_f7_transit_log", _raiser("_f7_transit_log"))
    try:
        config.configure("v9", ("F7",))
        for exc in (StageFailure("grip_lost", measured_gap_mm=3.1), EpisodeStopped("environment_terminated")):
            monkeypatch.setattr(TraceMotion, "execute", _raising(exc))
            with pytest.raises(type(exc)) as got:
                t.execute(req, resp, None, -1.0, 0.04)
            assert got.value is exc
        assert h.switch_log_errors == [{"name": "_f7_transit_log", "error": "RuntimeError: forced"}] * 2
        assert not h.log.of("v9_f7_transit")
    finally:
        config.reset()


# ================================================================================================ F8 rows (step 2)
@pytest.fixture(scope="module")
def block():
    from traceplan import synthetic as S

    return S.box_scene(boxes=[F8T.BLOCK])


def test_f8_event_prefixes_and_decisions(block, monkeypatch):
    """(h), F8 rows: every event of an F8 transit (two relieved steps, a zone stop) logged through the real
    ReHAMHarness.log: the F8 ones have the prefix v9_f8_, a documented name (PLAN step 2 table) with its decision and
    no reserved key or rename, `step` = rb.steps when logged; no other v9_ prefix; nothing v9_f8 with F8 off (full)."""
    config.configure("v9", config.MODES["full"][1] + ("F8",))
    r = F8T.f8_exec(monkeypatch, block)
    assert r.tm.execute(r.req, r.resp, None, 1.0, 0.04).status == "guard_stop"
    recs = F8T.f8_records(r.hh)
    assert len(recs) == len(r.at) and getattr(r.hh, "switch_log_errors", None) is None
    seen = set()
    for rec, st in zip(recs, r.at):
        assert set(rec) >= RESERVED and not any(k.endswith("_kw") for k in rec) and rec["step"] == st, rec
        if rec["event"].startswith("v9_"):
            assert rec["event"].startswith(SWITCH_PREFIX["F8"]), rec["event"]
            F8T._check_f8_record(rec)
            seen.add(rec["event"])
    assert seen == {"v9_f8_relief", "v9_f8_zone_stop", "v9_f8_zone_summary"}
    config.configure("full")
    off = F8T.f8_exec(monkeypatch, block)
    assert off.tm.execute(off.req, off.resp, None, 1.0, 0.04).status == "guard_stop"
    assert not any(rec["event"].startswith("v9_f8") for rec in F8T.f8_records(off.hh))
    config.reset()


def test_f8_agent_fields_legal(block, monkeypatch):
    """(i), F8 rows: a zone guard_stop's info (what reaches the agent nested in the transit's evidence) has no private
    evaluator key, its F8 fields are exactly zone / need_v8 / plan_clearance / allowance (documented in
    CHASSIS_FEEDBACK_FIELDS under zone_guard_align), and v8's stop info has none of them."""
    from reham_robolab.protocol import CHASSIS_FEEDBACK_FIELDS

    keys = {"zone", "need_v8", "plan_clearance", "allowance"}
    assert all(CHASSIS_FEEDBACK_FIELDS[k][0] == "zone_guard_align" for k in keys)
    config.configure("v9", config.MODES["full"][1] + ("F8",))
    r = F8T.f8_exec(monkeypatch, block)
    info = r.tm.execute(r.req, r.resp, None, 1.0, 0.04).info
    assert list(audit.private_matches(info)) == [] and keys <= set(info)
    assert set(info) - keys == {"first_step", "step", "last_step", "group", "clearance", "need"}
    config.configure("full")
    off = F8T.f8_exec(monkeypatch, block)
    assert not keys & set(off.tm.execute(off.req, off.resp, None, 1.0, 0.04).info)
    config.reset()


def test_f8_log_never_replaces_episode_end(block, monkeypatch):
    """(k), F8 rows: with _log_f8 forced to raise, an EpisodeStopped (environment_terminated) and a drop-check
    StageFailure (grip_lost) raised by run_timed inside an F8 transit propagate from TraceMotion.execute as the same
    objects with their reason; the log error is recorded once (h.switch_log_errors, v9_switch_log_error) and no v9_f8
    record is written; unforced, the same runs log the buffered records and the exception still propagates."""
    from reham_robolab.tracemotion import TraceMotion

    config.configure("v9", config.MODES["full"][1] + ("F8",))
    for forced in (True, False):
        for exc in (EpisodeStopped("environment_terminated"), StageFailure("grip_lost", measured_gap_mm=3.1)):
            with monkeypatch.context() as mp:
                if forced:
                    mp.setattr(TraceMotion, "_log_f8", _raiser("_log_f8"))
                r = F8T.f8_exec(mp, block, exc=exc)
                with pytest.raises(type(exc)) as got:
                    r.tm.execute(r.req, r.resp, None, 1.0, 0.04)
            assert got.value is exc
            if isinstance(exc, StageFailure):
                assert got.value.reason == "grip_lost"
            recs = F8T.f8_records(r.hh)
            f8 = [rec for rec in recs if rec["event"].startswith("v9_f8")]
            if forced:
                assert r.hh.switch_log_errors == [{"name": "_log_f8", "error": "RuntimeError: forced"}]
                assert [rec["event"] for rec in recs if rec["event"] == "v9_switch_log_error"] == \
                    ["v9_switch_log_error"] and not f8
            else:
                assert getattr(r.hh, "switch_log_errors", None) is None and len(f8) == 4
                (summ,) = [rec for rec in f8 if rec["event"] == "v9_f8_zone_summary"]
                assert summ["status"] == ("episode_end" if isinstance(exc, EpisodeStopped) else "grip_lost")
    config.reset()


# ================================================================================================ F9 rows (step 3)
# F9's contact rigs (PullPlant pins: freed, exhausted, declined, self-band refusal, hold release, static waiver) and its
# StepGuard grace rigs (relieved -> freed; grace_expired). F9 alone: the contact rig's stand-in robot model carries no
# Jacobian, so P1's limit direction (full) cannot run there; the transit rows run on top of full.
F9_PUSHES = (dict(plant=dict(pull=0.010, load=20.0)), dict(plant=dict(pull=0.010, load=60.0)),
             dict(plant=dict(pull=0.010, load=20.0), v_j=-0.006),
             dict(plant=dict(pull=0.010, load=20.0), self_d=lambda q7: 0.0155 - 0.3 * F9T.inward5(q7)),
             dict(plant=dict(pull=0.010, load=20.0), v_j=lambda q: 0.02 if F9T.inward5(q) < 0.015 else -0.03),
             dict(plant=dict(load=20.0), wait=3))


def _f9_contact(flags, run):
    """One F9T rig push (or wait) logged through the real ReHAMHarness.log -> (result, records, rb.steps at each log
    call, harness)."""
    from reham_robolab.reham import ReHAMHarness

    arm, m = F9T.pin_rig(F9T.PullPlant(F9T._pinned(), **run["plant"]), flags, v_j=run.get("v_j", 0.02),
                         self_d=run.get("self_d"))
    hh = ReHAMHarness.__new__(ReHAMHarness)
    hh.t0, hh.rb, hh._events = time.time(), arm, io.StringIO()
    hh.rm, hh.cm, hh.held = m.h.rm, m.h.cm, None
    m.h = hh
    at, log = [], hh.log

    def spy(event, **fields):
        at.append(int(arm.steps))
        return log(event, **fields)

    hh.log = spy
    out = F9T._wait(arm, m, run["wait"]) if "wait" in run else F9T._push(arm, m, dx=0.06)
    return out, _records(hh), at, hh


def _f9_guard(checks):
    """A real StepGuard with the pinned-start grace (J5 0.3 mrad past its limit) whose F9 records go through the real
    ReHAMHarness.log; rb.steps advances with each check -> (stop dicts, records, rb.steps at each log call, guard)."""
    from reham_robolab.reham import ReHAMHarness

    start = F9T._pinned()
    g, _ = F9T.guard_rig(start, F9T.pinned_plan(-0.0003))
    rb = SimpleNamespace(steps=11)
    hh = ReHAMHarness.__new__(ReHAMHarness)
    hh.t0, hh.rb, hh._events = time.time(), rb, io.StringIO()
    at, log = [], hh.log

    def spy(event, **fields):
        at.append(int(rb.steps))
        return log(event, **fields)

    hh.log = spy
    g.f9_h = hh
    out = []
    for q in checks:
        rb.steps += 1
        out.append(g.check(F9T.q9(q)))
    return out, _records(hh), at, g


F9_GUARD_RUNS = ([F9T._pinned(), F9T._pinned(), F9T.at_margin(0.006), F9T.at_margin(0.02)], [F9T._pinned()] * 5)


def _check_f9_records(recs, at):
    """(h) on one run's records -> the F9 event names seen."""
    assert len(recs) == len(at)
    seen = set()
    for rec, st in zip(recs, at):
        assert set(rec) >= RESERVED and not any(k.endswith("_kw") for k in rec) and rec["step"] == st, rec
        name = rec["event"]
        assert name != "v9_switch_log_error", rec
        if name.startswith("v9_"):
            assert name.startswith(SWITCH_PREFIX["F9"]), name
            decision, fields = F9T.SCHEMA[name]
            assert rec["decision"] == decision and fields <= set(rec), (name, fields - set(rec))
            if decision in ("allowed", "relieved"):
                assert isinstance(rec["v8_would_stop"], bool), rec
            seen.add(name)
    return seen


def test_f9_event_prefixes_and_decisions():
    """(h), F9 rows: every event of the F9 contact rigs and StepGuard grace rigs, logged through the real
    ReHAMHarness.log, has the prefix v9_f9_ (no other v9_ prefix), is one of F9_DESIGN 2.6's 13 events with its
    decision and fields, v8_would_stop on allowed / relieved records, no reserved key or rename, and `step` = rb.steps
    when it was logged; no switch-log error; with F9 off the same rigs log no v9_f9 event."""
    seen = set()
    for run in F9_PUSHES:
        out, recs, at, hh = _f9_contact(("F9",), run)
        assert getattr(hh, "switch_log_errors", None) is None
        seen |= _check_f9_records(recs, at)
        off = _f9_contact(("F5",), run)
        assert not any(rec["event"].startswith("v9_f9") for rec in off[1])
    for checks in F9_GUARD_RUNS:
        config.configure("v9", config.MODES["full"][1] + ("F9",))
        _, recs, at, g = _f9_guard(checks)
        assert getattr(g.f9_h, "switch_log_errors", None) is None
        seen |= _check_f9_records(recs, at)
    # v9_f9_hold: with DECISIONS D47's residual hold law the freed rigs' hold bias follows the rig's load (it moves
    # >= 1 mrad, so the hold record is logged and checked here); F9_DESIGN 2.5's law (hold_residual False) keeps it at
    # the freeing level in these rigs (hold record: test_limit_pin_escape test 20)
    want = set(F9T.SCHEMA) - (set() if config.P_LIMIT_PIN_ESCAPE.hold_residual else {"v9_f9_hold"})
    assert seen == want, want ^ seen
    config.reset()


def test_f9_agent_fields_legal():
    """(i), F9 rows: every F9 rig result (contact: freed, not_freed, declined, refused, released, waived; transit:
    StepGuard's pinned-start stop dict and its feedback) has no private evaluator key, passes protocol._public with its
    F9 fields kept, and every F9 field it carries is documented in CHASSIS_FEEDBACK_FIELDS under limit_pin_escape (with
    pin_escape and pin_reason values named there); with F9 off the contact results carry none."""
    from reham_robolab.protocol import CHASSIS_FEEDBACK_FIELDS, _public

    keys = {k for k, v in CHASSIS_FEEDBACK_FIELDS.items() if v[0] == "limit_pin_escape"}
    assert keys == {"pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape", "pin_max_bias_rad",
                    "pin_refused_by", "pinned_start", "start_margin_rad", "pin_reason", "joint"}
    contact = {k for k in keys if k.startswith("pin") and k not in ("pinned_start", "pin_reason")}
    results, escapes = [], set()
    for run in F9_PUSHES:
        (ok, why, detail), *_ = _f9_contact(("F9",), run)
        results.append(dict(detail, ok=ok, reason=why))
        escapes.add(detail.get("pin_escape"))
        off = _f9_contact(("F5",), run)[0][2]
        assert not contact & set(off), off
    assert escapes >= {"freed", "not_freed", "declined", "refused", "waived"}, escapes
    config.configure("v9", config.MODES["full"][1] + ("F9",))
    stops, _, _, g = _f9_guard(F9_GUARD_RUNS[1])
    results += [stops[-1], g.f9_feedback()]
    config.reset()
    for res in results:
        assert list(audit.private_matches(res)) == [], res
        f9 = {k for k in res if k in keys}
        assert f9 and f9 <= set(_public(res)), res
        if "pin_escape" in res:
            assert res["pin_escape"] in CHASSIS_FEEDBACK_FIELDS["pin_escape"][2], res["pin_escape"]
        if "pin_reason" in res:
            assert res["pin_reason"] in CHASSIS_FEEDBACK_FIELDS["pin_reason"][2], res["pin_reason"]


def _f9_transit(monkeypatch, exc):
    """ReHAMMotion._transit with no IK solution and a TRACE move that raises exc (one end per goal)."""
    from reham_robolab.reham import ReHAMMotion

    m = ReHAMMotion.__new__(ReHAMMotion)
    m.h = SimpleNamespace(held=1, rm=SimpleNamespace(limits=F9T.LIMITS, solve_ik=lambda *a, **k: np.zeros((0, 7))),
                          tm=SimpleNamespace(move=_raiser("move")), objects={}, id_map={}, log=F9T.Log())
    monkeypatch.setattr(m.h.tm, "move", lambda *a, **k: (_ for _ in ()).throw(exc))
    m.rb = SimpleNamespace(finger_opening=lambda: 0.03, q=lambda: np.r_[F9T.MID, 0.03, -0.03],
                           eef_pose=lambda: (np.eye(3), np.zeros(3)), grip_cmd=1.0)
    m.gripper_command, m.gaps, m.gap_floor, m.grasp_name, m._obstacle_stop = "close", [], None, None, None
    m._refresh = lambda: None
    m._attach = lambda name: True
    return m


def test_f9_logs_never_replace_episode_end(monkeypatch):
    """(k), F9 rows: with F9's R7 segment log (_f9_segment_log, run by _chassis_segment_log through switch_safe)
    forced to raise, an EpisodeStopped (environment_terminated) and a StageFailure (grip_lost) raised by a robot step of
    an F9-armed contact segment propagate as the same objects with their reason, the log error is recorded once and no
    v9_f9_segment is written (unforced: one, reason raised:<reason>); a transit guard_stop StageFailure whose detail
    carries the pin fields keeps its reason, and its info is the promoted copy (PLAN 1.6), or exc.info itself when
    _promote_pin_fields is forced to raise (the error recorded once); exc.info is never mutated; an EpisodeStopped
    from the TRACE move propagates."""
    from reham_robolab import reham
    from reham_robolab.reham import ReHAMMotion

    for forced in (True, False):
        for exc in (EpisodeStopped("environment_terminated"), StageFailure("grip_lost", measured_gap_mm=3.1)):
            with monkeypatch.context() as mp:
                if forced:
                    mp.setattr(ReHAMMotion, "_f9_segment_log", _raiser("_f9_segment_log"))
                arm, m = F9T.pin_rig(F9T.PullPlant(F9T._pinned(), pull=0.010, load=20.0), ("F9",))
                step = arm.step

                def stopping(*args, _e=exc, **kwargs):
                    if arm.steps == 2:                       # J5 armed at step 1; the step of the 60 mrad bias
                        raise _e
                    return step(*args, **kwargs)

                arm.step = stopping
                with pytest.raises(type(exc)) as got:
                    F9T._push(arm, m)
            assert got.value is exc and arm.steps == 2 and m.h.log.of("v9_f9_escalate")
            if isinstance(exc, StageFailure):
                assert got.value.reason == "grip_lost"
            segs = m.h.log.of("v9_f9_segment")
            if forced:
                assert m.h.switch_log_errors == [{"name": "_f9_segment_log", "error": "RuntimeError: forced"}]
                assert len(m.h.log.of("v9_switch_log_error")) == 1 and not segs
            else:
                reason = "raised:" + ("EpisodeStopped" if isinstance(exc, EpisodeStopped) else "grip_lost")
                assert getattr(m.h, "switch_log_errors", None) is None and [s["reason"] for s in segs] == [reason]
    detail = {"group": "joint_limit", "clearance": -0.0013, "need": 0.0, "joint": 5, "pinned_start": True,
              "start_margin_rad": -0.0003, "pin_reason": "grace_expired", "grace_steps": 4, "pin": "joint 5 pinned",
              "pinned_joint": 5, "pinned_limit": "upper", "pinned_margin_rad": -0.0003, "pin_escape": "still_pinned"}
    config.configure("v9", config.MODES["full"][1] + ("F9",))
    try:
        for forced in (True, False):
            exc = StageFailure("guard_stop", request="0007_v3_transit", detail=dict(detail))
            frozen = json.dumps(exc.info, sort_keys=True)
            with monkeypatch.context() as mp:
                if forced:
                    mp.setattr(reham, "_promote_pin_fields", _raiser("_promote_pin_fields"))
                m = _f9_transit(mp, exc)
                ok, why, info = m._transit([(0, np.eye(3), np.array([0.5, 0.0, 0.3]))], None)
            assert (ok, why) == (False, "guard_stop") and json.dumps(exc.info, sort_keys=True) == frozen
            if forced:
                assert info is exc.info and m.h.switch_log_errors == [
                    {"name": "_promote_pin_fields", "error": "RuntimeError: forced"}]
            else:
                assert info is not exc.info and getattr(m.h, "switch_log_errors", None) is None
                assert {k: info[k] for k in reham.PIN_KEYS} == {k: detail[k] for k in reham.PIN_KEYS}
        m = _f9_transit(monkeypatch, EpisodeStopped("environment_terminated"))
        with pytest.raises(EpisodeStopped):
            m._transit([(0, np.eye(3), np.array([0.5, 0.0, 0.3]))], None)
    finally:
        config.reset()




# ================================================================================================ step 5 rows
# PLAN step 5.2 (a)-(g) and the combined (k), F7, F8 and F9 together (the F7, F8 and F9 rows above stay). Rigs:
# - F7T's WallPlant contact rig (real _contact, real SegmentGuard and ContactPin) on full + the switches;
# - F9T's PullPlant contact rig (real ContactPin; P1's limit direction needs a robot-model Jacobian the stand-in lacks,
#   so its base is F5): where F7 must be on there, a scripted SegmentGuard stand-in (the stand-in robot model has no
#   self-collision geometry);
# - a real StepGuard on F8T.BLOCK whose start pins J5 (_ComboRm: grip site (q1, q2, q3), DROID arm limits);
# - TraceMotion.execute (and _ReHAMTransit / ReHAMMotion._transit) over a scripted run_timed on that guard.
F789 = ("F7", "F8", "F9")
SUBSETS = [c for n in range(4) for c in itertools.combinations(F789, n)]
FULL = config.MODES["full"][1]
# full + each subset of {F7, F8, F9} (b); the F9 NOTES recorded full+F8 e2ec0cd3, full+F9 648c93cb, full+F7+F8
# 632e8d63 and full+F7+F8+F9 698630da
FULL_PLUS = {(): "a02301a8", ("F7",): "195d413b", ("F8",): "e2ec0cd3", ("F9",): "648c93cb", ("F7", "F8"): "632e8d63",
             ("F7", "F9"): "2cd806fc", ("F8", "F9"): "8bc00f1d", ("F7", "F8", "F9"): "698630da"}


def test_hash_anchors():
    """(b): PLAN 0.4's seven anchors hold, with no F7 / F8 / F9 params in params(); on top of full, each of the 8
    subsets of {F7, F8, F9} has its own hash (8 distinct values, the empty subset is full's a02301a8, no other subset
    equals an anchor), and exactly the subset's params enter params()."""
    try:
        for (mode, flags), h in F9T.ANCHORS.items():
            config.configure(mode, flags)
            assert config.params_hash()[:8] == h and not set(F789) & set(config.params()), (mode, flags)
        got = {}
        for sub in SUBSETS:
            config.configure("v9", FULL + sub)
            got[sub] = config.params_hash()[:8]
            assert [f for f in F789 if f in config.params()] == list(sub)
        assert got == FULL_PLUS and len(set(got.values())) == 8
        assert not (set(got.values()) - {got[()]}) & set(F9T.ANCHORS.values())
    finally:
        config.reset()


def test_feature_order_and_names():
    """(c): FLAGS ends ("T2", "F7", "F8", "F9"); their names are self_collision_escape, zone_guard_align and
    limit_pin_escape (each parses to its flag); all three are implemented and none is in a MODES preset."""
    assert config.FLAGS[-4:] == ("T2", "F7", "F8", "F9")
    names = {"F7": "self_collision_escape", "F8": "zone_guard_align", "F9": "limit_pin_escape"}
    for flag, name in names.items():
        assert config.FEATURE_NAMES[flag] == name and config.parse_flags(name) == {flag} == config.parse_flags(flag)
        assert flag in config.IMPLEMENTED
        assert not any(flag in flags for _, flags in config.MODES.values())


# ------------------------------------------------------------------------------------- the pinned-start StepGuard rig
class _ComboRm(F9T._JointRm):
    """StepGuard rm stand-in: DROID arm limits (F9T._JointRm) with the grip site at (q1, q2, q3) (orientation R_DOWN),
    so a J5 pinned past its upper limit and an in-zone finger clearance over F8T.BLOCK coexist; the one arm point is
    far from everything; no IK solution (ReHAMMotion._transit's ends carry no seed)."""

    def site_pose(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float))
        return np.repeat(S.R_DOWN[None], len(Q), 0), Q[:, :3].copy()

    def solve_ik(self, *args, **kwargs):
        return np.zeros((0, 7))


class _SelfStub(F9T._SelfStub):
    """F9T._SelfStub (25 mm everywhere) with distance_many, for F7's transit record."""

    def distance_many(self, Q, cap=0.06):
        return np.full(len(np.atleast_2d(Q)), min(0.025, cap)), None


C0 = 0.002                       # the start's finger clearance over the block (F8T test 2's 2 mm anchor)
PIN5 = F9T.UPPER5 + 0.0003       # J5 0.3 mrad past its upper limit: a type-a pinned start


def _combo_timed(block):
    """F8T test 2's plan over the block (sample 2 at the start-zone floor C0 - 3 mm) with J5 starting at PIN5 and
    moving inward 20 mrad per sample."""
    P = F8T.block_path(block, [C0, C0, C0 - 0.003, C0, C0] + [0.02] * 26)
    K = len(P)
    Q = np.tile(F9T.MID, (K, 1))
    Q[:, :3] = P
    Q[:, F9T.J5] = PIN5 - 0.02 * np.arange(K)
    return SimpleNamespace(p=P, R=np.repeat(S.R_DOWN[None], K, 0), q=Q, t=np.arange(K) / 15.0,
                           tube=np.full(K, 0.004))


def _combo_q(timed, i, depth, j5=PIN5):
    """A measured state: plan sample i's grip site `depth` m deeper, J5 at j5 (q9, fingers 4 cm)."""
    q = timed.q[i].copy()
    q[2] -= depth
    q[F9T.J5] = j5
    return F9T.q9(q)


def _combo_states(timed):
    """run_timed's checks k = 0, 1, 2: at plan sample 1 (J5 pinned); 1.5 mm below the floor sample (v8 stops it on
    the joint and on the finger: F9's and F8's reliefs are both needed); 2.5 mm below it (F8's zone stop)."""
    return [_combo_q(timed, 1, 0.0), _combo_q(timed, 2, 0.0015), _combo_q(timed, 2, 0.0025)]


def _combo_guard(block, timed, log, align, pin):
    """A real StepGuard on the combo plan (h.rb.q() is the pinned start); align / pin as TraceMotion.execute passes
    them (F9's self check: 25 mm everywhere)."""
    h = SimpleNamespace(rm=_ComboRm(), checker=SimpleNamespace(pr=np.array([0.01])),
                        rb=SimpleNamespace(steps=20, q=lambda: F9T.q9(timed.q[0])), log=log)
    req = SimpleNamespace(bodies=F8T.HAND, start_q=timed.q[0].copy(), request_id="0011_v3_transit")
    kw = {} if align is None else {"align": align}
    if pin is not None:
        kw.update(pin=pin, self_check=_SelfStub())
    return StepGuard(h, block, req, timed, LADDER, F8T.ZONE, **kw), h, req


def test_stepguard_check_order(block):
    """(d), PLAN 1.4 with F8 and F9 on: StepGuard.check runs F9's joint rule (PE-12) first, then F8's zone contract.
    At a pinned start (J5 0.3 mrad past its limit) 1.5 mm below the certified floor sample, v8 and the F8-only guard
    stop on joint_limit and the F9-only guard on the finger (v8's need); with both on, F9's joint relief and F8's zone
    relief each apply and log on that one check (v9_f9_start_relief live; v9_f8_relief from the buffered record by
    TraceMotion._log_f8 after the run). 2.5 mm below, F9 relieves the joint and F8 stops: the stop dict carries F8's
    fields only (zone, need_v8, plan_clearance, allowance). With J5 below its floor, F9 stops before F8 is reached:
    F9's fields only, no F8 record."""
    P8, P9 = config.P_ZONE_GUARD_ALIGN, config.P_LIMIT_PIN_ESCAPE
    timed = _combo_timed(block)
    q_rel, q_stop = _combo_states(timed)[1:]
    g0, _, _ = _combo_guard(block, timed, F9T.Log(), None, None)
    assert g0.check(q_rel) == F8T.v8_check(g0, q_rel) and g0.check(q_rel)["group"] == "joint_limit"
    assert _combo_guard(block, timed, F9T.Log(), P8, None)[0].check(q_rel, 1)["group"] == "joint_limit"
    stop9 = _combo_guard(block, timed, F9T.Log(), None, P9)[0].check(q_rel)
    assert stop9["group"] == "finger" and stop9["need"] == approx(C0 - 0.001)
    # both on: one check, both reliefs
    log = F9T.Log()
    g, h, req = _combo_guard(block, timed, log, P8, P9)
    order, f9j, f8c = [], g._f9_joint, g._f8_check
    g._f9_joint = lambda *a: (order.append("F9"), f9j(*a))[1]
    g._f8_check = lambda *a: (order.append("F8"), f8c(*a))[1]
    assert g.index_aware and g.check(q_rel, 1) is None
    assert order[0] == "F9" and len(order) > 1 and set(order[1:]) == {"F8"}
    (rel9,) = log.of("v9_f9_start_relief")
    assert (rel9["decision"], rel9["n"], rel9["joints"]) == ("allowed", 1, [5])
    assert [(r["kind"], r["check"], r["k"], r["k1"]) for r in g.f8_events] == [("relief", "finger", 1, 2)]
    TraceMotion._log_f8(SimpleNamespace(h=h), req, g, 21, "done")
    assert [name for name, _ in log] == ["v9_f9_start_relief", "v9_f8_relief", "v9_f8_zone_summary"]
    (rel8,) = log.of("v9_f8_relief")
    assert (rel8["decision"], rel8["v8_would_stop"], rel8["at_step"], rel8["check"]) == ("relieved", True, 22, "finger")
    # F9 relieves, F8 stops: F8's fields only
    log = F9T.Log()
    g, _, _ = _combo_guard(block, timed, log, P8, P9)
    stop = g.check(q_stop, 1)
    assert set(stop) == {"group", "clearance", "need", "zone", "need_v8", "plan_clearance", "allowance"}
    assert (stop["group"], stop["zone"]) == ("finger", "start") and [n for n, _ in log] == ["v9_f9_start_relief"]
    assert [r["kind"] for r in g.f8_events] == ["zone_stop"]
    # J5 below its floor (-0.9 mrad): F9's stop, F8 never reached
    log = F9T.Log()
    g, _, _ = _combo_guard(block, timed, log, P8, P9)
    stop = g.check(_combo_q(timed, 2, 0.0015, j5=F9T.UPPER5 + 0.0012), 1)
    assert set(stop) == {"group", "clearance", "need", "joint", "pinned_start", "start_margin_rad", "pin_reason",
                         "grace_steps"}
    assert stop["pin_reason"] == "below_floor" and [n for n, _ in log] == ["v9_f9_start_stop"]
    assert not g.f8_events and g.f8_stats["zone_steps"] == 0


# ---------------------------------------------------------------------------------- TraceMotion.execute over the rig
def _exec_rig(timed, states, exc=None, cls=TraceMotion):
    """TraceMotion.execute (or _ReHAMTransit.execute) over a scripted run_timed that checks the StepGuard execute
    builds from the switches (on the combo plan), logged through the real ReHAMHarness.log. calls: run_timed's keyword
    names, the detector's guard() arguments, each guard.check call's form. exc: raised by the run at its first stop."""
    rb = SimpleNamespace(steps=40, q=lambda: F9T.q9(timed.q[0]), finger_opening=lambda: 0.03, grip_cmd=1.0,
                         eef_pose=lambda: (np.eye(3), timed.p[0].copy()))
    calls = {"run_timed": [], "detector": [], "check": []}

    def run(T, guard=None, **kwargs):
        calls["run_timed"].append(sorted(["T", "guard", *kwargs]))
        first = rb.steps + 1
        info = {"first_step": first}
        for k, q in enumerate(states):
            rb.steps += 1
            aware = getattr(guard, "index_aware", False)
            calls["check"].append("check(q, k)" if aware else "check(q)")
            bad = guard.check(q, k) if aware else guard.check(q)
            if bad is not None:
                if exc is not None:
                    raise exc
                info.update(step=min(k + 1, len(T.p) - 1), last_step=rb.steps, **bad)
                return ExecResult("guard_stop", rb.steps - first + 1, info)
        info.update(last_step=rb.steps)
        return ExecResult("done", rb.steps - first + 1, info)

    hh = ReHAMHarness.__new__(ReHAMHarness)
    hh.t0, hh.rb, hh._events = time.time(), rb, io.StringIO()
    hh.rm, hh.checker, hh.motion_v3 = _ComboRm(), SimpleNamespace(pr=np.array([0.01])), SimpleNamespace(
        self_guard=_SelfStub())
    hh.ex = SimpleNamespace(robot=rb, run_timed=run)
    hh.cm, hh.held, hh._drop_check, hh.last_move = None, None, None, None
    hh.detector = SimpleNamespace(guard=lambda kind, **kw: calls["detector"].append([kind, sorted(kw)]), last={})
    hh._rec = hh._tick = hh.carve_robot = (lambda *args: None)
    tm = cls.__new__(cls)
    tm.h, tm.counts, tm.defect = hh, {"executions": 0}, (lambda *args: None)
    req = SimpleNamespace(request_id="0011_v3_transit", meta={"tag": "v3_transit"}, mode="trace", bodies=F8T.HAND,
                          start_q=timed.q[0].copy())
    return SimpleNamespace(tm=tm, req=req, resp=SimpleNamespace(timed=timed, stats={"stage": "search"}), hh=hh, rb=rb,
                           calls=calls)


# ------------------------------------------------------------------------------------------------ (a) off parts
class _Poisoned(BaseException):
    """An off switch's code ran (a BaseException: no switch_safe or `except Exception` swallows it)."""


def _poison(name):
    def fn(*args, **kwargs):
        raise _Poisoned(name)

    fn.__name__ = name
    return fn


PIN_METHODS = ("_f9_log", "_f9_segment_log", "_pin_detail", "_pin_jacobian", "_pin_joint_rate", "_pin_clearances",
               "_pin_self_distance", "_pin_payload_self", "_pin_settle", "_pin_hand_shift", "_pin_gates")
OFF_PARTS = {   # the entry points of each switch's code (classes, methods, module helpers)
    "F7": [(ReHAMMotion, n) for n in ("_f7_guard", "_f7_feedback", "_f7_segment_log", "_f7_log", "_f7_finger_target",
                                       "_f7_brake_alpha", "_f7_brake_search", "_f7_relief_gate", "_f7_ratchet_log",
                                       "_f7_escalation")]
    + [(_ReHAMTransit, "_f7_transit_log"), (TraceMotion, "_f7_trace_log")]
    + [(self_escape, n) for n in ("SegmentGuard", "WristResidual", "ReliefRatchet", "escape_line_search")]
    + [(body_mod, n) for n in ("_f7_self_term", "_f7_count", "_f7_ik_prefer")],
    "F8": [(StepGuard, n) for n in ("_f8_init", "_f8_check", "_f8_contract", "_f8_zc", "_f8_arm_split", "_plan_clear")]
    + [(guard_mod, n) for n in ("f8_box", "f8_out_depth", "f8_depth_limit")]
    + [(TraceMotion, "_log_f8"), (TraceMotion, "_f8_plan_log"), (body_mod, "_f8_arm_close")],
    "F9": [(StepGuard, n) for n in ("_f9_init", "_f9_joint", "_f9_event", "_f9_stop", "f9_feedback")]
    + [(ReHAMMotion, n) for n in PIN_METHODS] + [(limit_pin, "ContactPin"), (reham_mod, "_promote_pin_fields")],
}


# shared by F7 and F9: the R7 record helper and q_zero_home's builder (F7's relief gate; F9's L12a)
SHARED_F7_F9 = [(ReHAMMotion, "_chassis_segment_log"), (ReHAMMotion, "_f7_compose")]


def _poison_off(mp, on):
    """Poison every entry point of the switches not in `on`, and the parts F7 and F9 share when both are off."""
    for sw in F789:
        if sw not in on:
            for owner, name in OFF_PARTS[sw]:
                mp.setattr(owner, name, _poison(f"{sw}:{name}"))
    if "F7" not in on and "F9" not in on:
        for owner, name in SHARED_F7_F9:
            mp.setattr(owner, name, _poison(f"F7F9:{name}"))


def _canon(x):
    return json.dumps(F9T._plain(x), sort_keys=True)


WALL_CASES = ("lead_1296", "pm1331_close", "tm657_wait")      # F7 scales then stops; F0 + F7 close; a wait in the zone
PULL_RUNS = (dict(plant=dict(pull=0.010, load=20.0)), dict(plant=dict(pull=0.010, load=60.0)),
             dict(plant=dict(load=20.0), wait=3))           # F9: freed; not freed (exhausted); static waiver


def _wall_record(rm, cm, sg, name, flags):
    """One F7T contact segment on full + flags -> its sent commands, measured states, result and events."""
    config.configure("v9", flags)
    state, cand, xyz, quat = F7T.SEG[name]
    r = F7T._rig(rm, cm, sg, state)
    sent, step = [], r.rb.step

    def spy(*args, **kwargs):
        sent.append([args, kwargs])
        return step(*args, **kwargs)

    r.rb.step = spy
    s = F7T._segment(r, cand, xyz, quat)
    return {"result": [s.ok, s.reason, s.detail], "sent": sent, "traj": r.traj,
            "events": [[e, st, f] for e, st, f in r.ev]}


def _pull_record(flags, run):
    """One F9T PullPlant push (or wait) on F5 + flags (the scripted SegmentGuard stand-in when F7 is on, always clear;
    an off F9's instance stubs poisoned) -> sent commands, postures, states, result and events."""
    arm, m = F9T.pin_rig(F9T.PullPlant(F9T._pinned(), **run["plant"]), flags)
    if "F7" in flags:
        f7 = F9T._FakeF7([], m.h.log)
        m._f7_guard = lambda skill: f7
        m._f7_feedback = lambda f, q, stop, d_pred=None: {"self_stop": stop}
        m._f7_resid = SimpleNamespace(update=lambda *a, **k: None)
    if "F9" not in flags:
        for name in PIN_METHODS:
            if name in vars(m):
                setattr(m, name, _poison(f"F9:{name}"))
    out = F9T._wait(arm, m, run["wait"]) if "wait" in run else F9T._push(arm, m, dx=0.06)
    return {"result": out, "sent": arm.sent, "postures": arm.postures, "states": arm.states,
            "events": [[e, f] for e, f in m.h.log]}


def _guard_record(block, flags):
    """The combo StepGuard built as TraceMotion.execute builds it on full + flags, checked as run_timed checks it
    (k only for an index-aware guard) on the three combo states and a mid-path state -> dicts, events, F8/F9 state."""
    config.configure("v9", flags)
    timed = _combo_timed(block)
    log = F9T.Log()
    g, _, _ = _combo_guard(block, timed, log, config.P_ZONE_GUARD_ALIGN if config.on("zone_guard_align") else None,
                           config.P_LIMIT_PIN_ESCAPE if config.on("limit_pin_escape") else None)
    states = _combo_states(timed) + [_combo_q(timed, 12, 0.0, j5=timed.q[12][F9T.J5])]
    dicts = [g.check(q, k) if g.index_aware else g.check(q) for k, q in enumerate(states)]
    return {"dicts": dicts, "events": [[e, f] for e, f in log], "index_aware": g.index_aware,
            "attrs": sorted(a for a in vars(g) if a.startswith(("f8_", "f9_", "_f8", "_plan", "_timed", "_K"))),
            "v8": [F8T.v8_check(g, q) for q in states], "v8_joint": [F9T.v8_joint(g, q) for q in states]}


def _exec_record(block, flags):
    """TraceMotion.execute on the combo rig on full + flags -> status, info, run_timed / detector / check calls and
    the logged records (without t)."""
    config.configure("v9", flags)
    timed = _combo_timed(block)
    x = _exec_rig(timed, _combo_states(timed))
    res = x.tm.execute(x.req, x.resp, block, 1.0, 0.04)
    return {"status": res.status, "info": res.info, "calls": x.calls,
            "events": [{k: v for k, v in rec.items() if k != "t"} for rec in _records(x.hh)]}


def _names(rec):
    """Event names of one rig record."""
    return [e["event"] if isinstance(e, dict) else e[0] for e in rec["events"]]


def _drop_f7(rec):
    return dict(rec, events=[e for e in rec["events"] if not e[0].startswith("v9_f7")])


def test_all_off_byte_identical(rm, cm, sg, block, monkeypatch):
    """(a), for every subset S of {F7, F8, F9} on top of full (the PullPlant rig: on top of F5), with every entry point
    of the switches outside S poisoned (raising a BaseException, so nothing swallows it): no off code runs, no off
    switch's event is logged, and each rig's record restricted to the switches it can engage equals the record with
    the off parts absent:
    - contact scenarios (F7T WallPlant: a scaled lead-up stopped by F7, an F0 + F7 close, a wait in the zone): sent
      commands, measured states, results and events depend on F7 alone (F8 has no contact code; F9 does not engage
      there): record(S) == record(S & {F7});
    - F9's pinned pushes (freed, exhausted, static waiver): sent commands (q_bias), postures, states, results and the
      events other than v9_f7 (the stand-in F7's segment record) depend on F9 alone: record(S) == record(S & {F9});
    - StepGuard dicts and events depend on S & {F8, F9}; with both off they are v8's (F8T.v8_check, verbatim), with F9
      off its joint stops are v8's (F9T.v8_joint); the guard holds no F8 state when F8 is off, no F9 state when F9 is
      off, and is index-aware only with F8;
    - TraceMotion.execute: run_timed gets the same keyword arguments for every S; check(q, k) only with F8; the
      detector's guard("contact") gets hold_pinned only with F9; status, info and records depend on S & {F8, F9}."""
    recs = {}
    for sub in SUBSETS:
        with monkeypatch.context() as mp:
            _poison_off(mp, set(sub))
            recs[sub] = {
                "wall": {n: _wall_record(rm, cm, sg, n, FULL + sub) for n in WALL_CASES},
                "pull": [_pull_record(("F5",) + sub, run) for run in PULL_RUNS],
                "guard": _guard_record(block, FULL + sub),
                "exec": _exec_record(block, FULL + sub)}
            config.reset()
    for sub in SUBSETS:
        r = recs[sub]
        off = [SWITCH_PREFIX[sw] for sw in F789 if sw not in sub]
        events = [n for w in r["wall"].values() for n in _names(w)] + [n for p in r["pull"] for n in _names(p)] + \
            _names(r["guard"]) + _names(r["exec"])
        assert not [n for n in events if n.startswith(tuple(off)) or n == "v9_switch_log_error"], sub
        f7, f9, f89 = (tuple(f for f in sub if f in keep) for keep in (("F7",), ("F9",), ("F8", "F9")))
        for n in WALL_CASES:
            assert _canon(r["wall"][n]) == _canon(recs[f7]["wall"][n]), (sub, n)
        for a, b in zip(r["pull"], recs[f9]["pull"]):
            assert _canon(_drop_f7(a)) == _canon(_drop_f7(b)), sub
        assert _canon(r["guard"]) == _canon(recs[f89]["guard"]) and _canon(r["exec"]) == _canon(recs[f89]["exec"])
        g = r["guard"]
        assert g["index_aware"] == ("F8" in sub)
        assert bool([a for a in g["attrs"] if not a.startswith("f9_")]) == ("F8" in sub), (sub, g["attrs"])
        assert bool([a for a in g["attrs"] if a.startswith("f9_")]) == ("F9" in sub), (sub, g["attrs"])
        if "F9" not in sub:
            assert [d for d, v in zip(g["dicts"], g["v8_joint"]) if v is not None] == \
                [v for v in g["v8_joint"] if v is not None]
        calls = r["exec"]["calls"]
        assert calls["run_timed"] == recs[()]["exec"]["calls"]["run_timed"]
        assert set(calls["check"]) == {"check(q, k)" if "F8" in sub else "check(q)"}
        assert calls["detector"] == [["contact", ["hold_pinned"] if "F9" in sub else []]]
    assert _canon(recs[()]["guard"]["dicts"]) == _canon(recs[()]["guard"]["v8"])
    # the rigs reach the switches' code when on: the F7 rows differ, F9 engages, F8 and F9 change the guard's dicts
    assert _canon(recs[("F7",)]["wall"]) != _canon(recs[()]["wall"])
    assert any(n.startswith("v9_f9_") for p in recs[("F9",)]["pull"] for n in _names(p))
    guard = {s: _canon(recs[s]["guard"]["dicts"]) for s in ((), ("F8",), ("F9",), ("F8", "F9"))}
    assert guard[("F8",)] == guard[()] != guard[("F9",)] != guard[("F8", "F9")]   # pinned start: the joint rule first
    assert _canon(recs[("F8", "F9")]["exec"]) != _canon(recs[("F9",)]["exec"])


# ------------------------------------------------------------------------- (e)-(g): the contact step with F7 and F9 on
GATE_RANK = {"S1": 0.1, "S0c": 0.15, "S2": 0.2, "L1": 1, "L2": 2, "L4": 4, "L6": 6, "L7": 7, "L11": 11,
             "L11a": 11.5, "L12": 12, "L12b": 12.1, "L12g": 12.2, "L12s": 12.3, "L12a": 12.5, "L15": 15, "L16": 16,
             "L18": 18, "rb.step": 18.5, "L19": 19, "L22r": 20.5, "L21": 21, "L23": 23, "L24": 24, "L26": 26}


class _Hooks(list):
    """PLAN 1.5 site labels in call order; inside quiet() (a hooked helper's own inner calls) nothing is recorded."""
    depth = 0

    def hit(self, label):
        if not self.depth:
            self.append(label)

    @contextmanager
    def quiet(self):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    def chunks(self):
        """Split at each loop head (L1): [segment start, step 1, step 2, ...]."""
        out = [[]]
        for label in self:
            if label == "L1":
                out.append([])
            out[-1].append(label)
        return out


class _GateF7(F9T._FakeF7):
    """F9T._FakeF7 (scripted verdicts, (q_pred, coast) per preview) with hooks S2 / L4 / L16 / L21, a relief when
    relief_rad > 0 (posture J1 + 1 mrad), and a counted scale() (always 0.5) with scaled()."""

    def __init__(self, hooks, log, verdicts=(), relief_rad=0.0):
        super().__init__(verdicts, log)
        self.hooks, self.scales = hooks, []
        self.P = SimpleNamespace(relief_rad=relief_rad, min_scale=0.25)

    def start(self, q, finger):
        self.hooks.hit("S2")
        return None

    def relief(self, q_full, J, lam):
        self.hooks.hit("L4")
        r = np.asarray(q_full, float)[:7].copy()
        r[0] += 0.001
        return r

    def preview(self, q_full, q_pred, coast, relief_rad=0.0):
        self.hooks.hit("L16")
        return super().preview(q_full, q_pred, coast, relief_rad)

    def scale(self, fn):
        self.scales.append(np.asarray(fn(0.5), float).copy())
        return 0.5

    def scaled(self, scale, joint_blocked=False, obstacle_stop=False):
        self.last = {"scaled": scale, "joint_blocked": joint_blocked, "obstacle_stop": obstacle_stop}

    def measured(self, q):
        self.hooks.hit("L21")
        return None


def _gate_rig(mp, flags, plant_kw, q0=None, verdicts=(), relief_rad=0.0, poison_compose=False):
    """F9T.pin_rig (the real _contact) on PullPlant (J5 pinned unless q0) with flags; the _GateF7 stand-in when F7 is on
    (its wrist residual update hooked as L22r, D32's search counted and refused, a relief gate stand-in that keeps the
    relief with the real _f7_compose's home when relief_rad > 0). Hooks: ContactPin S1 / L1 / L2 / L6 / L12b / L12s / L18
    / L24, _brake_posture L7, F5's escape_bias L11 and released L23, _pin_joint_rate L12, _pin_gates L12g, _f7_compose
    L12a, _contact_clearances S0c / L15 / L26 (segment start / before / after rb.step), rb.step and the posture restore
    L19. Per step k (rb.steps after it): f5[k] F5's bias, f9[k] (F9's bias (7,), phase) when staged, l15[k] the
    arguments of the pre-step clearance calls (check_obstacle: q_pred, then its coast), zeros[k] the step's last q_zero
    (_contact_run's own predict(0) before L15, outside _f7_compose), compose [steps that built q_zero_home], targets
    [the hand target sent]."""
    hooks = _Hooks()
    x = SimpleNamespace(hooks=hooks, f5={}, f9={}, l15={}, zeros={}, compose=[], targets=[], search=[], stepped=False,
                        started=False)

    def step_no():
        return x.arm.steps + 1

    class Arm(F9T.PinArm):
        @property
        def posture(self):
            return self.__dict__["_posture"]

        @posture.setter
        def posture(self, value):
            if "_posture" in self.__dict__:
                hooks.hit("L19")
            self.__dict__["_posture"] = value

        def step(self, R, p, *args, **kwargs):
            hooks.hit("rb.step")
            x.stepped = True
            x.targets.append(np.asarray(p, float).copy())
            return super().step(R, p, *args, **kwargs)

        def wrench(self):
            if sys._getframe(1).f_code.co_name == "_contact_run":    # the step's last read (after L26): next step
                x.stepped = False
            return super().wrench()

    class Pin(limit_pin.ContactPin):
        def __init__(self, *args, **kwargs):
            hooks.hit("S1")
            super().__init__(*args, **kwargs)

        def begin_step(self):
            hooks.hit("L1")
            return super().begin_step()

        def armed(self):
            hooks.hit("L2")
            return super().armed()

        def l6(self, *args):
            hooks.hit("L6")
            return super().l6(*args)

        def next_bias(self, v_j):
            hooks.hit("L12b")
            return super().next_bias(v_j)

        def stage(self, b, gate):
            hooks.hit("L12s")
            f9 = np.zeros(7)
            f9[self.j] = self.s * b
            x.f9[step_no()] = (f9, self.phase)
            return super().stage(b, gate)

        def sent(self, *args, **kwargs):
            hooks.hit("L18")
            return super().sent(*args, **kwargs)

        def post_step(self, *args, **kwargs):
            hooks.hit("L24")
            return super().post_step(*args, **kwargs)

    real_bias, real_released = limit_escape.escape_bias, limit_escape.released

    def escape_bias(*args, **kwargs):
        hooks.hit("L11")
        out = x.f5[step_no()] = real_bias(*args, **kwargs)
        return out

    def released(*args, **kwargs):
        hooks.hit("L23")
        return real_released(*args, **kwargs)

    mp.setattr(F9T, "PinArm", Arm)
    mp.setattr(limit_pin, "ContactPin", Pin)
    mp.setattr(limit_escape, "escape_bias", escape_bias)
    mp.setattr(limit_escape, "released", released)
    plant = F9T.PullPlant(F9T._pinned() if q0 is None else np.asarray(q0, float), **plant_kw)
    x.arm, x.m = arm, m = F9T.pin_rig(plant, flags)
    m.h.cm.coupling = lambda q: (np.zeros((6, 6)), np.c_[np.eye(6), np.zeros(6)])     # J_cur for F7's relief
    m.h.cm.lam = 0.05
    real_brake, real_rate, real_gates, real_compose = m._brake_posture, m._pin_joint_rate, m._pin_gates, m._f7_compose
    real_clear, real_pred = m._contact_clearances, m._contact_predictor

    def brake(*args, **kwargs):
        hooks.hit("L7")
        return real_brake(*args, **kwargs)

    def rate(*args):
        hooks.hit("L12")
        return real_rate(*args)

    def gates(*args):
        hooks.hit("L12g")
        with hooks.quiet():
            return real_gates(*args)

    def compose(*args, **kwargs):
        hooks.hit("L12a")
        x.compose.append(step_no())
        with hooks.quiet():
            return real_compose(*args, **kwargs)

    def clearances(checker, exclude, q, finger):
        if not hooks.depth:
            if not x.started:                       # a moving segment's first clearance: initial / previous
                x.started = True
                hooks.hit("S0c")
            elif x.stepped:
                hooks.hit("L26")
            else:
                hooks.hit("L15")
                x.l15.setdefault(step_no(), []).append(q)
        return real_clear(checker, exclude, q, finger)

    def predictor(q, posture, bias=None):
        p = real_pred(q, posture, bias)

        def predict(d):
            out = p(d)
            # the step's q_zero: a predict(0) of _contact_run itself (not joint_preview's scaled call) before L15
            if (not hooks.depth and not np.any(d) and step_no() not in x.l15
                    and sys._getframe(1).f_code.co_name == "_contact_run"):
                x.zeros[step_no()] = out
            return out

        predict.posture_gain = p.posture_gain
        return predict

    m._brake_posture, m._pin_joint_rate, m._pin_gates = brake, rate, gates
    m._f7_compose = _poison("_f7_compose") if poison_compose else compose
    m._contact_clearances, m._contact_predictor = clearances, predictor
    if "F7" in flags:
        f7 = x.f7 = _GateF7(hooks, m.h.log, verdicts, relief_rad)
        m._f7_guard = lambda skill: f7
        m._f7_feedback = lambda f, q, stop, d_pred=None: {"self_stop": stop}
        m._f7_resid = SimpleNamespace(update=lambda *a, **k: hooks.hit("L22r"))

        def search(*args, **kwargs):
            x.search.append(step_no())
            raise RuntimeError("D32 brake search reached")

        def relief_gate(f7_, q_full, limits, prev_gap, posture_home, q_bias, moving, displacement, joint_preview,
                        checker, exclude, relieved):
            hooks.hit("L11a")
            with hooks.quiet():
                home = real_compose(q_full, limits, prev_gap, posture_home, q_bias, moving)
            return {"state": relieved, "applied": f7_.P.relief_rad, "home": home, "base": None,
                    "log": {"decision": "relieved", "relief_scale": 1.0, "dropped_by": None}}

        m._f7_brake_search, m._f7_relief_gate = search, relief_gate
    return x


def _ordered(chunk):
    ranks = [GATE_RANK[label] for label in chunk]
    return ranks == sorted(ranks)


def test_contact_step_gate_order(monkeypatch):
    """(e), PLAN 1.5 with F7 and F9 on (F5 on too, its L11 / L23 sit between theirs; F8 on, it has no contact code):
    hooks on the sites record S1 < S2 at the segment start and per step L1 < L2 < L4 < L6 < L7 < L11 < L11a < L12
    (intent rate, next_bias, G1/G2 gates, stage) < L12a < L15 < L16 < L18 < rb.step < L19 < L21 < L23 < L24 < L26, with
    the wrist residual update (R10) right before the measured check L21 (F7 NOTES deviation 7: PLAN lists it at L22);
    every moving step that is sent has exactly one L16. (1) Relief on (the stand-in's relief_rad > 0; DECISIONS D1
    revised builds it off by default): every sent moving step carries L4 and L11a, L11a before F9's L12 on the biased
    steps, and q_zero_home comes from the relief gate (no L12a build). (2) Relief off: no L4 / L11a; L12a builds
    q_zero_home once per F9-biased step, after F9's stage and before L15. (3) A wait on the pin: one hold-site L16 per
    step, before rb.step, and no F9 pre-step."""
    flags = ("F5", "F7", "F8", "F9")
    runs = {}
    for relief in (0.001, 0.0):
        with monkeypatch.context() as mp:
            x = _gate_rig(mp, flags, dict(pull=0.010, load=20.0), relief_rad=relief)
            x.result = F9T._push(x.arm, x.m, dx=0.06)
            config.reset()
        runs[relief] = x
    with monkeypatch.context() as mp:
        w = _gate_rig(mp, flags, dict(load=20.0))
        w.result = F9T._wait(w.arm, w.m, 3)
        config.reset()
    for x in (*runs.values(), w):
        start, *steps = x.hooks.chunks()
        assert start == (["S1", "S0c", "S2"] if x is not w else ["S1", "S2"]), start
        assert all(_ordered(c) for c in steps), [c for c in steps if not _ordered(c)]
        sent = [c for c in steps if "rb.step" in c]
        assert len(sent) == x.arm.steps and all(c.count("L16") == 1 for c in sent)
        assert all(c.count("L16") <= 1 for c in steps) and not x.search
    for relief, x in runs.items():
        assert x.result[:2] == (True, "arrived")
        sent = [c for c in x.hooks.chunks()[1:] if "rb.step" in c]
        biased = [c for c in sent if "L18" in c]
        assert len(biased) >= 3 and [c.count("L12s") for c in biased] == [1] * len(biased)
        for c in biased:
            assert {"L1", "L2", "L6", "L11", "L12", "L12b", "L12g", "L12s", "L15", "L16", "L18", "L22r", "L21", "L23",
                    "L24", "L26"} <= set(c)
        if relief:
            assert all("L4" in c and "L11a" in c for c in sent) and "L12a" not in x.hooks
            assert len(x.m.h.log.of("v9_f7_relieved")) == len(sent)
        else:
            assert not {"L4", "L11a"} & set(x.hooks)
            assert [c.count("L12a") for c in biased] == [1] * len(biased) and x.hooks.count("L12a") == len(biased)
    assert w.result[:2] == (True, "wait_elapsed")
    assert not [label for label in w.hooks if label.startswith("L12")] and w.arm.steps == 3


def test_f7_never_scales_f9_biased_step(monkeypatch):
    """(f), R2 with F5, F7, F8 and F9 on (F9T PullPlant, pull 10 mrad, load 20 N*m; the F7 stand-in): an enter_zone
    verdict on an unbiased step is scaled (control, MID start: the stand-in's 0.5 halves the sent hand step); on an
    F9-biased step, armed (step 2, the 30 mrad level) or in the hold after freeing, the same verdict stops the segment
    there instead: robot_self_collision, v9_f7_stopped f9_biased true, v9_f9_gate_refused refused_by f7 in that phase,
    no v9_f9_bias and no command for that step, no scale() call and no D32 search. With every verdict clear, F7 changes
    no sent command, posture or bias (F7 on vs off)."""
    flags = ("F5", "F7", "F8", "F9")
    pull = dict(pull=0.010, load=20.0)

    def run(verdicts, q0=None, fl=flags):
        with monkeypatch.context() as mp:
            x = _gate_rig(mp, fl, pull, q0=q0, verdicts=verdicts)
            x.p0 = x.arm.eef_pose()[1]
            x.result = F9T._push(x.arm, x.m, dx=0.06)
            config.reset()
        return x

    clear, scaled = run([], q0=F9T.MID), run(["enter_zone"], q0=F9T.MID)
    assert len(scaled.f7.scales) == 1 and scaled.f7.last["scaled"] == 0.5 and not scaled.f9
    np.testing.assert_allclose(scaled.targets[0] - scaled.p0, 0.5 * (clear.targets[0] - clear.p0), atol=1e-12)
    ref = run([])                                                     # pinned, every verdict clear
    hold = min(k for k, (_, phase) in ref.f9.items() if phase == "hold")
    assert ref.f9[2][1] == "armed" and ref.result[:2] == (True, "arrived")
    for k_stop, phase in ((2, "armed"), (hold, "hold")):
        x = run(["clear"] * (k_stop - 1) + ["enter_zone"])
        ok, why, detail = x.result
        assert (ok, why, x.arm.steps) == (False, "robot_self_collision", k_stop - 1)
        assert not x.f7.scales and not x.search and x.f9[k_stop][1] == phase
        (st,) = x.m.h.log.of("v9_f7_stopped")
        assert st["f9_biased"] is True and st["kind"] == "enter_zone"
        ref_by = x.m.h.log.of("v9_f9_gate_refused")[-1]
        assert (ref_by["refused_by"], ref_by["phase"]) == ("f7", phase)
        assert len(x.m.h.log.of("v9_f9_bias")) == len([k for k in ref.f9 if k < k_stop])
        assert detail.get("pin_refused_by") == ("f7" if phase == "armed" else None)
    off = run([], fl=("F5", "F8", "F9"))
    assert _canon([ref.targets, ref.arm.sent, ref.arm.postures, ref.arm.states]) == \
        _canon([off.targets, off.arm.sent, off.arm.postures, off.arm.states])


def test_q_bias_sum_and_coast(monkeypatch):
    """(g), R1, R4 and R8 as amended by DECISIONS D27.1, on F9T's PullPlant with no pull (F5's bias is on at the pinned
    steps; load 20 N*m) and F5, F7, F8, F9 on: an F9-biased step sends q_bias = F5's bias + F9's (J5 only), bitwise;
    L15's check_obstacle (F9's G0) gets q_zero_home, the coast of the same command with F5's bias and without F9's
    (_f7_compose, built once per biased step), not the step's own q_zero (with F9's bias); F7's preview judges q_pred
    with the total bias (R1) against the plain coast: no brake, no bias (D27.1, which supersedes PLAN's 'F7's verdicts
    use q_zero_home'); on an unbiased step check_obstacle gets the step's own q_zero object. With F7 and F9 off (F5;
    F5 + F8) and with F7 on alone, _f7_compose never runs (poisoned) and check_obstacle's coast is q_zero itself."""
    nopull = dict(load=20.0)
    with monkeypatch.context() as mp:
        x = _gate_rig(mp, ("F5", "F7", "F8", "F9"), nopull)
        x.result = F9T._push(x.arm, x.m, dx=0.06)
        config.reset()
    model, biased = x.arm.plant.model, sorted(x.f9)
    assert len(biased) >= 2 and x.compose == biased and any(x.f5[k] is not None for k in biased)
    for k in range(1, x.arm.steps + 1):
        q, f5, sent = x.arm.states[k - 1], x.f5[k], x.arm.sent[k - 1]
        q_pred, coast7 = x.f7.calls[k - 1]
        np.testing.assert_array_equal(coast7, model(q, None))                       # D27.1: the plain coast
        coast = x.l15[k][1]
        if k in x.f9:
            f9 = x.f9[k][0]
            total = f9 if f5 is None else f5 + f9
            assert np.array_equal(sent["q_bias"], total)                            # R4
            np.testing.assert_array_equal(q_pred, model(q, total))                  # R1
            np.testing.assert_array_equal(coast, model(q, f5))                      # R8: q_zero_home
            assert coast is not x.zeros[k] and np.array_equal(x.zeros[k], model(q, total))
            assert not np.allclose(coast, model(q, total))
        else:
            assert coast is x.zeros[k]
            assert ("q_bias" in sent) == (f5 is not None) and (f5 is None or np.array_equal(sent["q_bias"], f5))
    for flags in (("F5",), ("F5", "F8"), ("F5", "F7")):
        with monkeypatch.context() as mp:
            y = _gate_rig(mp, flags, nopull, poison_compose=True)
            y.result = F9T._push(y.arm, y.m, dx=0.06)
            config.reset()
        assert y.arm.steps >= 1 and not y.f9
        assert all(y.l15[k][1] is y.zeros[k] for k in range(1, y.arm.steps + 1))


# ------------------------------------------------------------------------------------- (k): all three switches on
def _exit_of(run):
    """eval_client.ReHAMInferenceClient._worker around a policy run (no harness, no robot) -> (exit_reason, error)."""
    from reham_robolab.eval_client import ReHAMInferenceClient

    w = SimpleNamespace(_cv=threading.Condition(), _policy_turn=True, _stopped=False, _run_policy=run, rb=None,
                        harness=None, _error=None, _done=False, exit_reason=None)
    w._wait_for_turn = lambda: ReHAMInferenceClient._wait_for_turn(w)
    ReHAMInferenceClient._worker(w)
    return w.exit_reason, w._error


def test_switch_logs_never_replace_episode_end_all_on(rm, cm, sg, block, monkeypatch):
    """(k), F7, F8 and F9 on together (full + F7 + F8 + F9): with the R7 record helper _chassis_segment_log and
    TraceMotion._log_f8 forced to raise, an EpisodeStopped raised by a robot step inside _contact (F7T's TakeMugs 638
    rig) or by run_timed inside a transit (ReHAMMotion._transit -> _ReHAMTransit.execute -> TraceMotion.execute with the
    F8 + F9 StepGuard, which buffered F9 / F8 reliefs and an F8 zone stop) propagates as the same object and the eval
    client's exit is environment_terminated; a drop-check StageFailure (grip_lost, shape 3) keeps its reason: _contact
    propagates the same object, _transit returns (False, "grip_lost", a copy of its info). Each run records the forced
    helper's error exactly once (h.switch_log_errors, v9_switch_log_error) and nothing else; F7's transit record is
    still written (raised:<reason>)."""
    forced = {"name": "_chassis_segment_log", "error": "RuntimeError: forced"}
    goals = [(0, np.eye(3), np.array([0.5, 0.0, 0.3]))]
    for exc in (EpisodeStopped("environment_terminated"), StageFailure("grip_lost", measured_gap_mm=3.1)):
        with monkeypatch.context() as mp:
            mp.setattr(ReHAMMotion, "_chassis_segment_log", _raiser("_chassis_segment_log"))
            mp.setattr(TraceMotion, "_log_f8", _raiser("_log_f8"))
            config.configure("v9", FULL + F789)
            try:
                r = F7T._rig(rm, cm, sg, "s1b_takemugs_638")
                step = r.rb.step

                def stopping(*args, _e=exc, **kwargs):
                    if r.rb.steps == 2:
                        raise _e
                    return step(*args, **kwargs)

                r.rb.step = stopping
                R0, p0 = r.rb.eef_pose()

                def contact():
                    r.motion._contact({"skill": "move_relative", "quaternion_wxyz": None}, R0, p0 + [0.0, 0.0, 0.02],
                                      "obj")

                if isinstance(exc, EpisodeStopped):
                    assert _exit_of(contact) == ("environment_terminated", None)
                else:
                    with pytest.raises(StageFailure) as got:
                        contact()
                    assert got.value is exc and got.value.reason == "grip_lost"
                assert r.rb.steps == 2 and r.motion.h.switch_log_errors == [forced]
                assert r.ev.of("v9_switch_log_error") == [forced]
                # transit
                timed = _combo_timed(block)
                xr = _exec_rig(timed, _combo_states(timed), exc=exc, cls=_ReHAMTransit)
                m = _f9_transit(mp, exc)
                mp.setattr(m.h.tm, "move", lambda *a, **k: xr.tm.execute(xr.req, xr.resp, block, 1.0, 0.04))
                if isinstance(exc, EpisodeStopped):
                    assert _exit_of(lambda: m._transit(goals, None)) == ("environment_terminated", None)
                else:
                    ok, why, info = m._transit(goals, None)
                    assert (ok, why) == (False, "grip_lost") and info == exc.info and info is not exc.info
            finally:
                config.reset()
        assert xr.hh.switch_log_errors == [{"name": "_log_f8", "error": "RuntimeError: forced"}]
        assert getattr(m.h, "switch_log_errors", None) is None
        recs = _records(xr.hh)
        names = [rec["event"] for rec in recs]
        assert names.count("v9_switch_log_error") == 1 and not [n for n in names if n.startswith("v9_f8")]
        assert names.count("v9_f9_start_relief") == 3                  # checks k = 0, 1, 2 (the F8 zone stop at 2)
        (tr,) = [rec for rec in recs if rec["event"] == "v9_f7_transit"]
        assert tr["status"] == "raised:" + ("EpisodeStopped" if isinstance(exc, EpisodeStopped) else "grip_lost")


def test_f2_leash_on_f9_armed_steps(rm, cm):
    """Step 5 c2 finding (replays/combined/c2_on_smoke.py): in full (F2 on) the contact-band freeze while F9's pin is
    armed (PLAN 1.5 L2) skips F2's sense(), so the real F2Contact had no trace row for that step and free_lead raised
    AttributeError ('NoneType' object has no attribute 'update') on every armed moving step: the load-pinned wrist F9
    exists for ended the episode with an error. F9's own tests run F2 through a stand-in. F2's leash calls now record
    into the row only when the step was sensed. (1) free_lead / contact_leash return the same leash and leave the same
    state with or without a row; (2) F9 test 8's escalation (PullPlant, load 20 N*m) under full + F9 with the real
    F2Contact arrives, F2's trace has one row per sensed step (none for the armed steps), and the q_bias of each armed
    step is F5's bias plus F9's, on J5 only."""
    from reham_robolab import contact_leash

    # (1) the leash with and without the step's row
    q = F7T.q9_of("s1b_takemugs_657")
    p0 = rm.site_pose(q[None])[1][0]
    outs = []
    for row in ({"touch": False}, None):
        f2 = contact_leash.F2Contact(cm, p0, 0.05)
        f2.sense(q, np.zeros(9), None, np.zeros(3))
        f2._row = row
        lead = f2.free_lead(p0, p0 + [0.05, 0.0, 0.0], np.array([0.05, 0.0, 0.0]), 0.05, np.array([1.0, 0.0, 0.0]))
        leash = f2.contact_leash(np.array([0.004, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
        outs.append((np.asarray(lead).tolist(), float(leash), f2.p_set.tolist(), f2.v_set.tolist(), f2._leash))
    assert outs[0] == outs[1]

    # (2) the armed steps of F9 test 8 with the real F2
    try:
        flags = tuple(FULL) + ("F9",)
        assert "F2" in flags and "F5" in flags
        arm, m = F9T.pin_rig(F9T.PullPlant(F9T._pinned(), load=20.0), flags)
        m.h.rm, m.h.cm = rm, cm                    # real models (F2 needs the controller model)
        ok, why, detail = F9T._push(arm, m)
        assert (ok, why) == (True, "arrived") and detail["pin_escape"] == "freed"
        biased = m.h.log.of("v9_f9_bias")
        armed = sum(1 for f in biased if f["phase"] == "armed")
        assert armed >= 1 and m.h.log.of("v9_f9_freed")
        assert len(m._f2_segment.trace) == arm.steps - armed       # no F2 row for a frozen (armed) step
        f5 = config.P_F5.inward_bias_rad
        sent = [s.get("q_bias") for s in arm.sent]
        assert all(np.flatnonzero(b).tolist() == [F9T.J5] for b in sent if b is not None)
        assert [round(-float(b[F9T.J5]) - f5, 6) for b in sent[1:1 + armed]] == \
            [f["bias_rad"] for f in biased[:armed]]                  # F5 fires on every pinned (armed) step
    finally:
        config.reset()
