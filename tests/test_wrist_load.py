"""Causal and mechanical invariants of the optional RoboLab wrist observer.

The synthetic examples use an exactly solvable affine plant. They check indexing and
failure modes without assuming the real arm follows that plant.
"""
from dataclasses import FrozenInstanceError, replace
import json

import numpy as np
import pytest

from reham_robolab.wrist_load import WristLoad, WristLoadParams

LIMITS = np.tile([-1., 1.], (7, 1))
EE = np.array([.81, .80, .77, .756, .75, .735, .72])
EV = np.linspace(.006, .001, 7)
P = WristLoadParams()


class Arm:
    """One tracked wrist, constant signed load d in its inward coordinate."""

    def __init__(self, mode="PR", j=4, side=1, d=.042, gap=.009, p=P):
        self.b = WristLoad(p, mode, LIMITS, EE, EV)
        self.j, self.side, self.d = j, side, d
        self.q, self.v = np.full(7, .24), np.zeros(7)
        self.q[j] = side * (gap - 1)
        self.step = 0
        self.b.begin_segment(0)

    def read(self):
        return self.b.estimate(self.step, self.q, self.j)

    def command(self, drive):
        u = self.q.copy()
        u[self.j] += self.side * drive
        return u

    def execute(self, drive=None, *, bias=0., d=None, free=True, clear=True, clipped=False,
                omit_base=False, extra=False, shift=0.):
        j = self.j
        d = self.d if d is None else d
        drive = self.d if drive is None else drive
        base = self.command(drive)
        applied = self.command(drive + bias)
        self.b.stage(self.step, self.q, self.v, j=j if bias else None, bias=bias,
                     attempted=bool(bias), no_bias=None if omit_base else base, extra=extra)
        self.q[j] += self.side * (1 - EE[j]) * (drive + bias - d) + EV[j] * self.v[j]
        self.q[0] += shift
        self.step += 1
        return self.b.commit(self.step, self.q, applied, clear=clear, free=free, clipped=clipped)

    def train(self, count=3):
        for _ in range(count):
            self.execute()

    def proposal(self, kind="start", **kw):
        args = dict(clear=True, raw=.01, scaled=.005, goal=.02)
        return self.b.propose(self.step, self.q, self.j, kind=kind, **(args | kw))

    def check(self, bias=.030, drive=.025, clipped=False):
        return self.b.candidate(self.step, self.q, self.v, self.j, bias,
                                self.command(drive + bias), clipped=clipped)


def test_params_frozen_and_bad_inputs_rejected():
    with pytest.raises(FrozenInstanceError):
        P.window = 10
    for values in ({"min_samples": 0}, {"window": 1}, {"errors_rad": (1.,)},
                   {"response_tol_rad": -1.}, {"max_pose_rad": 0.}):
        with pytest.raises(ValueError):
            replace(P, **values)
    for mode, lim, ee in (("invalid", LIMITS, EE), ("P", LIMITS[:5], EE), ("PR", LIMITS, None)):
        with pytest.raises(ValueError):
            WristLoad(P, mode, lim, ee, EV)


@pytest.mark.parametrize("j", [4, 5, 6])
@pytest.mark.parametrize("side", [-1, 1])
def test_signed_total_disturbance_and_interval_endpoints(j, side):
    a = Arm(j=j, side=side)
    # Hold position, but with nonzero encoder velocity and an applied target that
    # includes previously existing model compensation. No torque estimate is needed.
    a.v[j] = side * .04
    drive = a.d - .04 * EV[j] / (1 - EE[j])
    for _ in range(3):
        report = a.execute(drive)
        assert report["raw"][j - 4] == pytest.approx(side * a.d)
    est = a.read()
    assert est["median"] == pytest.approx(side * a.d)
    assert est["bin"] == 4 * (j - 4) and est["age"] == 0
    assert est["steps"] == [1, 2, 3]
    assert est["n"] == 3 and est["half"] == P.errors_rad[est["bin"]]
    trial = a.proposal()
    assert trial["levels"] == [.030] and trial["side"] == side
    result = a.check()
    assert result["ok"]
    for sign, key in ((-1, "gain_lo"), (1, "gain_hi")):
        gain = (1 - EE[j]) * (.025 + .030 - a.d + sign * est["half"]) + EV[j] * .04
        assert result[key] == pytest.approx(gain)
    json.dumps([result, report, trial], allow_nan=False)


def test_median_mad_window_and_age_bins():
    a = Arm()
    for d in (.030, .042, .054):
        a.execute(d, d=d)
    est = a.read()
    assert est["median"] == pytest.approx(.042)
    assert est["mad"] == pytest.approx(.012)
    assert est["half"] == pytest.approx(P.mad_scale * .012)
    a.train()
    assert a.read()["steps"] == [2, 3, 4, 5, 6]
    for i in range(1, P.max_age + 1):
        a.execute(free=False)
        assert a.read()["age"] == i and a.read()["bin"] == 2
    a.execute(free=False)
    assert a.read() is None and not a.proposal()["levels"]


def test_pose_change_and_return_do_not_restore_observations():
    a = Arm()
    a.train()
    a.execute(free=False, shift=.060)
    assert a.read()["bin"] == 3
    a.execute(free=False, shift=.100)
    assert a.read() is None
    a.execute(free=False, shift=-.160)
    assert a.read() is None


def test_disabled_calibration_bin_cannot_issue_proposal():
    a = Arm(p=replace(P, errors_rad=(-1.,) * 12))
    a.train()
    assert a.read() is None and not a.proposal()["levels"]


@pytest.mark.parametrize("mode", ["observe", "P", "R", "PR"])
def test_zero_step_resegmentation_duplicate_commit_and_splitting(mode):
    a = Arm(mode=mode)
    a.train()
    before = a.read()
    assert before
    for _ in range(4):
        a.b.begin_segment(a.step)
        again = a.b.commit(a.step, a.q, a.command(.090), clear=True, free=True)
        assert again["reason"] == "duplicate" and not any(again["accepted"])
    if mode == "R":
        assert a.read() is None
    else:
        assert a.read() == before
    assert bool(a.proposal()["levels"]) == (mode in ("P", "PR"))
    assert a.proposal() == a.proposal()


def test_skipped_physical_steps_invalidate_history_even_when_pose_is_unchanged():
    a = Arm()
    a.train()
    a.b.begin_segment(a.step + 1)
    a.step += 1
    assert a.b.reason == "unobserved_step"
    assert a.read() is None and a.b.last(a.j) is None
    a.train()
    a.b.stage(a.step, a.q, a.v)
    a.step += 2
    assert a.b.commit(a.step, a.q, a.q, clear=True, free=True)["reason"] == "unobserved_step"
    assert a.read() is None


def test_quarantine_grip_change_exception_and_nonfinite_observations():
    a = Arm()
    for kind in ("grasp", "exception", "NaN", "no_target", "unclear", "abandoned"):
        a.train()
        assert a.read()
        if kind == "grasp":
            a.b.invalidate("new", new_grasp=True)
            assert a.b.generation == 1
        elif kind == "exception":
            a.b.stage(a.step, a.q, a.v)
            a.b.invalidate("exception", step=a.step + 1)
            a.step += 1
        elif kind == "NaN":
            a.b.stage(a.step, a.q, np.full(7, np.nan))
        elif kind == "no_target":
            a.b.stage(a.step, a.q, a.v)
            a.step += 1
            a.b.commit(a.step, a.q, None, clear=True, free=True)
        elif kind == "unclear":
            a.execute(clear=False)
        else:
            a.b.stage(a.step, a.q, a.v)
            a.b.begin_segment(a.step)
        assert a.read() is None and a.b.last(a.j) is None


def test_sensor_copy_and_stale_state():
    a = Arm()
    q, v = a.q.copy(), a.v.copy()
    a.b.stage(0, q, v)
    q.fill(0.)
    v.fill(1.)
    a.b.commit(1, a.q, a.command(a.d), clear=True, free=True)
    a.step = 1
    a.train(2)
    assert a.read()["median"] == pytest.approx(a.d)
    a.q[0] += .003
    assert a.read() is None and not a.proposal()["levels"]
    a.execute()
    assert a.read() is None


@pytest.mark.parametrize("issue", ["clipped", "pinned", "predicted_clip", "weak_model", "motion", "switch_side"])
def test_non_identifiable_samples_cannot_create_confidence(issue):
    a = Arm()
    if issue == "clipped":
        report = a.execute(clipped=[False] * 4 + [True, False, False])
    elif issue == "pinned":
        a.q[a.j] = -.9997
        report = a.execute()
    elif issue == "predicted_clip":
        # q_free would enter the limit band, even though the measured arm does not.
        a.q[a.j] = -.9988
        a.v[a.j] = -1.
        report = a.execute(.0005, d=-.020)
    elif issue == "weak_model":
        a.b = WristLoad(P, "PR", LIMITS, EE + .24, EV)
        report = a.execute()
    elif issue == "motion":
        report = a.execute(.28)
    else:
        a.q[a.j] = -.001
        report = a.execute(.05)
    assert not report["accepted"][0] and report["raw"][0] is None


@pytest.mark.parametrize("kw", [
    dict(clear=False), dict(raw=-.0001), dict(scaled=-.006), dict(goal=-.01),
    dict(raw=0.), dict(goal=None), dict(scaled=float("nan")),
])
def test_each_intent_and_independent_clearance_is_required(kw):
    a = Arm()
    a.train()
    assert not a.proposal(**kw)["levels"]
    # No history or authorization has been mutated by the speculative query.
    assert a.proposal()["levels"] == [.030]


def test_no_evidence_no_positive_load_or_high_speed():
    a = Arm()
    a.execute()
    assert not a.proposal()["levels"]
    a = Arm(d=.003)
    a.train()
    assert a.proposal()["reason"] == "ambiguous_load"
    a = Arm(gap=.023, d=.070)
    a.train()
    a.execute(.010, free=False)
    assert a.proposal()["reason"] == "rapid_approach"


def test_candidate_minimum_gain_and_tier_are_independent_of_gate_previews():
    a = Arm()
    a.train()
    assert a.check()["ok"]
    assert a.check(.06)["reason"] == "wrong_tier"
    assert a.check(.03, drive=.014)["reason"] == "insufficient_gain"
    assert a.check(clipped=True)["reason"] == "clipped"
    a.b.refuse(a.j, "payload")
    assert not a.proposal()["levels"] and not a.check()["ok"]


@pytest.mark.parametrize("mode", ["observe", "P", "R", "PR"])
@pytest.mark.parametrize("side", [-1, 1])
def test_sag_response_uses_prior_counterfactual_and_adjacent_tier(mode, side):
    a = Arm(mode=mode, side=side)
    a.train()
    a.execute(.010, bias=.030, free=False)
    row = a.b.last(a.j)
    assert row["gain"] == pytest.approx(-.0005)
    assert row["response"] and row["improvement"] == pytest.approx(.25 * (.030 - .004))
    assert row["prior_steps"] == [1, 2, 3] and a.read()["steps"] == [1, 2, 3]
    levels = a.proposal("worsened")["levels"]
    assert levels == ([.060] if mode in ("PR", "R") else [])
    if mode in ("PR", "R"):
        assert a.check(.06, drive=.010)["ok"]
        assert not a.check(.030)["ok"] and not a.check(.090)["ok"]
    a.b.begin_segment(a.step)
    assert a.proposal("start")["levels"] == ([.060] if mode == "PR" else [])


@pytest.mark.parametrize("why", ["sudden", "unload", "missing", "prior", "contact", "clip"])
def test_unknown_or_inconsistent_response_never_justifies_extra_motion(why):
    a = Arm()
    a.train(2 if why == "prior" else 3)
    a.execute(.010, bias=.030, free=False, d={"sudden": .060, "unload": 0.}.get(why),
              clear=why != "contact", clipped=why == "clip", omit_base=why == "missing")
    row = a.b.last(a.j)
    assert not row or not row["response"]
    assert not a.proposal("worsened")["levels"]
    assert not a.proposal("start")["levels"]


def test_rejection_and_lost_evidence_do_not_restore_attempt_budget():
    a = Arm()
    a.train()
    a.execute(.010, bias=.030, free=False)
    a.b.refuse(a.j, "unknown")
    assert not a.proposal("worsened")["levels"]
    a.b.invalidate("stale")
    a.train()
    assert a.read() and not a.proposal()["levels"]
    a.b.invalidate("regrasp", new_grasp=True)
    a.train()
    assert a.proposal()["levels"] == [.030]


def test_budget_renews_after_stable_away_and_never_by_new_segment():
    a = Arm()
    a.train()
    a.b.refuse(a.j, "scene")
    a.b.begin_segment(a.step)
    assert a.proposal()["reason"] == "locked"
    a.execute(.066)
    a.train(P.stable_steps)
    a.execute(.016, free=False)
    assert a.proposal()["levels"] == [.030]


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("issue", ["none", "load_jump", "ambiguous", "clipped", "unknown", "pin"])
def test_start_outlier_requires_unbiased_prestop_estimate(side, issue):
    a = Arm(side=side)
    a.train(2 if issue == "unknown" else 3)
    d = {"load_jump": .061, "pin": .079}.get(issue, a.d)
    applied = a.command(.038)
    measured = a.q.copy()
    measured[a.j] += side * .25 * (.038 - d)
    a.b.stage(a.step, a.q, a.v)
    # An indistinguishable gravity/support pair must be refused by the independent check.
    complete = issue != "ambiguous"
    clear = complete and a.b.consistent(a.j, measured, applied, clipped=issue == "clipped")
    assert clear == (issue == "none")
    a.step += 1
    a.q = measured
    a.b.commit(a.step, a.q, applied, clear=clear, free=False)
    assert bool(a.proposal()["levels"]) == (issue == "none")
    assert not a.b.consistent(a.j, a.q, applied)


def test_spoofed_prior_steps_and_repeated_tiers_cannot_change_budget():
    a = Arm()
    a.train()
    a.execute(.010, bias=.030, free=False)
    trial = a.proposal("worsened")
    trial["evidence"]["prior_steps"].clear()
    trial["levels"].clear()
    assert a.b.last(a.j)["prior_steps"] == [1, 2, 3]
    assert a.proposal("worsened")["levels"] == [.060]
    # A repeated tier in the ordinary controller cannot grant another extension.
    a.execute(.010, bias=.030, free=False)
    assert a.proposal("worsened")["reason"] == "locked"


def test_top_level_exhaustion_and_split_retries():
    a = Arm(d=.098)
    a.train()
    for k, b in enumerate(P.levels_rad):
        # Nominal drive decreases as the commanded hand target changes.
        a.execute(.096 - b, bias=b, free=False)
        a.b.begin_segment(a.step)
        if k < 2:
            assert a.proposal()["levels"] == [P.levels_rad[k + 1]]
        else:
            assert a.proposal()["reason"] == "exhausted"
    assert not a.check(.030)["ok"]


@pytest.mark.parametrize("side", [1, -1])
def test_nominal_prediction_cannot_claim_progress_past_the_mechanical_stop(side):
    a = Arm(side=side, gap=.00151)
    a.train()
    a.execute(.010, bias=.030, free=False)
    row = a.b.last(a.j)
    assert row["base"][1] == pytest.approx(-.00151)
    assert row["improvement"] == pytest.approx(.00101)
    assert not row["response"] and row["response_reason"] == "no_improvement"
    assert not a.proposal("worsened")["levels"]


@pytest.mark.parametrize("family", ["P", "R"])
@pytest.mark.parametrize("issue", ["stall", "slip", "contact", "overtravel"])
def test_actual_extra_step_can_revoke_authority_before_any_further_bias(family, issue, monkeypatch):
    """Introduce the disturbance *after* the extra command has passed every preview."""
    from wrist_load_rig import Case, Rig

    rig = Rig(Case(family), "PR")
    rig.prepare()
    rb, j = rig.rb, rig.case.j
    ordinary_step = rb.step
    hit = []

    def disturb(*args, **kwargs):
        start = rb.pose[j]
        ordinary_step(*args, **kwargs)
        if hit or not rig.log.of("v9_wrist_send"):
            return
        hit.append(rb.steps)
        if issue == "stall":
            rb.pose[j], rb.speed[j] = start, 0.
        elif issue == "slip":
            rb.opening += .003
        elif issue == "contact":
            rig.block = "unknown"
        else:
            rb.pose[j], rb.speed[j] = start + rb.case.side * .032, 0.

    monkeypatch.setattr(rb, "step", disturb)
    result = rig.finish()
    assert hit and len(rig.log.of("v9_wrist_send")) == 1
    assert not result["ok"] and rb.steps == hit[0]
    assert not any(name == "v9_f9_bias" and step >= hit[0] for name, step, _ in rig.log)
