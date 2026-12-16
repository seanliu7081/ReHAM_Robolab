"""Causal wrist control through the contact loop. CPU fixtures, no model provider."""
from itertools import product

import numpy as np
import pytest

from reham_robolab.exceptions import StageFailure
from reham_robolab.wrist_load import WristLoad
from wrist_load_rig import Case, EXTRAS, Rig, conflicts, model


def exercise(case, group, **kwargs):
    r = Rig(case, group, **kwargs)
    r.prepare()
    return r, r.finish()


def check_arrival(r, result):
    assert result["ok"] and result["reason"] == "arrived"
    assert result["end_mm"] <= 2. and result["end_rad"] <= .04
    freed, = [step for e, step, _ in r.log if e == "v9_f9_freed"]
    assert r.rb.steps - freed >= 30
    assert not any(step > freed and e in ("v9_f9_pin", "v9_f9_stop") for e, step, _ in r.log)
    proposal, = r.log.of("v9_wrist_send")
    s = proposal["source_step"]
    assert (s, "clear") in r.previews
    np.testing.assert_allclose(proposal["applied_pred"], r.rb.actions[s], atol=2e-7, rtol=0)
    samples = r.log.of("v9_wrist_sample")
    assert [p["transition"]["control_step"] for p in samples] == list(range(r.rb.steps))
    assert samples[s]["transition"]["extra"]
    assert sum(bool(p["transition"]["extra"]) for p in samples) == 1


@pytest.mark.parametrize("family", ["P", "R"])
def test_isolated_contributions_and_observation_identity(family):
    """P first-preview refusal after genuine motion and R partial response within one motion."""
    case = Case(family)
    runs = {a: exercise(case, a) for a in EXTRAS}
    old, baseline = runs["C"]
    assert not baseline["ok"] and baseline["reason"] == "joint_limit"
    assert baseline["steps"] == (0 if family == "P" else 7)
    assert old.log.legacy() == runs["O"][0].log.legacy()
    for a in ("O", "R" if family == "P" else "P"):
        r, obs = runs[a]
        assert obs == baseline
        np.testing.assert_array_equal(r.rb.actions, old.rb.actions)
        assert not r.log.of("v9_wrist_send")
    for a in (family, "PR"):
        r, result = runs[a]
        check_arrival(r, result)
        np.testing.assert_array_equal(r.rb.actions[:old.rb.steps], old.rb.actions)
        proposal, = r.log.of("v9_wrist_proposal")
        assert proposal["source_step"] == old.rb.steps
        assert proposal["result"]["reason"] == "eligible"
        if family == "P":
            assert result["start"] == 5
            assert proposal["ordinary"]["blocked"][case.j]
            assert proposal["kind"] == "start"
            assert proposal["evidence"]["gain"] < -.0001
            assert min(proposal["result"][key] for key in ("raw", "scaled", "goal")) > .0011
            assert r.log.of("v9_wrist_send")[0]["bias_rad"] == .030
        else:
            stop, = old.log.of("v9_f9_stop")
            assert stop["reason"] == "worsened"
            assert proposal["kind"] == "worsened"
            assert r.log.of("v9_wrist_send")[0]["bias_rad"] == .060
            x = proposal["evidence"]
            assert max(x["prior_steps"]) < x["step"]
            assert x["base"][1] < x["gain"] < 0.
            assert x["biased"][0] <= x["gain"] <= x["biased"][1]
            assert [e["bias_rad"] for e in r.log.of("v9_f9_bias")[:2]] == [.030, .060]


@pytest.mark.parametrize("family,j,side", tuple(product(("P", "R"), (4, 5, 6), (-1, 1))))
def test_held_motion_across_wrist_and_side(family, j, side):
    r, res = exercise(Case(family, j, side, pose=int(side == 1)), "PR")
    check_arrival(r, res)
    send, = r.log.of("v9_wrist_send")
    assert send["joint"] == j + 1
    assert r.rb.biases[send["source_step"]][j] == side * send["bias_rad"]


@pytest.mark.parametrize("variant", ["cold", "missing", "expired", "empty", "slip", "other_joint", "force_jump",
                                     "unknown", "support", "infeasible"])
def test_no_extra_motion_when_ambiguous_or_invalid(variant):
    case = Case("P", variant=variant)
    c, _ = exercise(case, "C")
    pr, result = exercise(case, "PR")
    assert not result["ok"] and result["reason"] == "joint_limit"
    np.testing.assert_array_equal(c.rb.actions, pr.rb.actions)
    assert not pr.log.of("v9_wrist_send")
    if variant == "empty":
        assert pr.m._f2_segment is not None     # no activation on the entry step of F2


def test_unchanged_state_retries_cannot_retrain_or_rewrite_first_step():
    normal, res0 = exercise(Case("P"), "PR")
    retry, res1 = exercise(Case("P", variant="retries"), "PR")
    assert res1 == res0
    np.testing.assert_array_equal(retry.rb.actions, normal.rb.actions)
    check_arrival(retry, res1)
    tries = retry.log.of("v9_wrist_proposal")
    assert len(tries) == 4
    assert all(t["source_step"] == 5 and t["estimate"] == tries[0]["estimate"] for t in tries)
    assert [x["result"]["reason"] for x in tries] == ["intent"]*3 + ["eligible"]


def test_equivalent_wrist_prefix_one_move_or_many():
    """Vary the vertical drive to change segment boundaries while preserving wrist commands."""
    one = Rig(Case("P"), "PR")
    R, p = one.rb.eef_pose()
    goal_x = p[0] + .00195
    assert one.run(R, p + [.00195, 0., .0045])[0]
    n = one.rb.steps
    assert n >= 3
    many = Rig(Case("P"), "PR")
    for _ in range(n):
        R, p = many.rb.eef_pose()
        p[0] = goal_x
        assert many.run(R, p)[0]
    np.testing.assert_array_equal(np.asarray(one.rb.actions)[:, 4], np.asarray(many.rb.actions)[:, 4])
    for run in (one, many):
        R, p = run.rb.eef_pose()
        assert run.run(R, p + [.001375, 0., 0.])[0]
        R, p = run.goal()
        p[2] = run.rb.eef_pose()[1][2]
        assert run.run(R, p)[0]
        assert [s["source_step"] for s in run.log.of("v9_wrist_send")] == [n + 1]
    np.testing.assert_allclose(np.asarray(one.rb.actions)[:, 4], np.asarray(many.rb.actions)[:, 4],
                               rtol=0, atol=1e-6)


def test_stationary_free_wrist_and_rigid_stop_both_refused_even_if_scene_looks_clear():
    pair = []
    for variant in ("flat", "clamp"):
        rig, result = exercise(Case("P", variant=variant, gap=.007, stationary=True), "PR")
        assert not result["ok"] and result["steps"] == 0
        proposal, = rig.log.of("v9_wrist_proposal")
        assert proposal["result"]["reason"] == "stationary_or_supported"
        assert not rig.log.of("v9_wrist_send")
        pair.append(rig)
    free, blocked = pair
    np.testing.assert_array_equal(free.rb.actions, blocked.rb.actions)
    np.testing.assert_array_equal(free.rb.readings, blocked.rb.readings)
    assert free.log.of("v9_wrist_sample") == blocked.log.of("v9_wrist_sample")


def test_motion_earlier_in_window_is_insufficient_once_hand_has_settled():
    c, _ = exercise(Case("P", settled=True), "C")
    pr, res = exercise(Case("P", settled=True), "PR")
    proposed, = pr.log.of("v9_wrist_proposal")
    assert proposed["result"]["inward_excursion"] > .0011
    assert proposed["result"]["reason"] == "stationary_or_supported"
    assert res["steps"] == 0 and not pr.log.of("v9_wrist_send")
    np.testing.assert_array_equal(c.rb.actions, pr.rb.actions)


def test_observer_resegmentation_before_at_and_after_response(monkeypatch):
    baseline, status = exercise(Case("R"), "PR")
    commit = WristLoad.commit
    cuts = []

    def with_boundary(self, step, *args, **kw):
        report = commit(self, step, *args, **kw)
        if step in (5, 6, 7, 8):
            cuts.append(step)
            self.begin_segment(step)
        return report

    monkeypatch.setattr(WristLoad, "commit", with_boundary)
    split, after = exercise(Case("R"), "PR")
    assert cuts == [5, 6, 7, 8]
    assert after == status
    np.testing.assert_array_equal(split.rb.actions, baseline.rb.actions)
    check_arrival(split, after)


def test_legacy_hold_remains_unchanged_where_ordinary_f9_succeeds():
    case = Case("R", gap=.022, load=.035)
    old, status = exercise(case, "C")
    new, after = exercise(case, "PR")
    assert after == status and after["ok"]
    assert new.log.of("v9_f9_freed") and not new.log.of("v9_wrist_send")
    np.testing.assert_array_equal(old.rb.actions, new.rb.actions)


@pytest.mark.parametrize("block", ["support", "unknown"])
def test_new_support_invalidates_a_credible_prefix_before_the_send(block):
    r = Rig(Case("P"), "PR")
    r.prepare()
    assert all(row["free"] for row in r.log.of("v9_wrist_sample")[:4])
    # The last transition is the observed stop and cannot train the interval.
    assert not r.log.of("v9_wrist_sample")[-1]["free"]
    r.block = block
    assert r.finish()["steps"] == 0
    assert not r.log.of("v9_wrist_send")


def test_diagonal_finger_blocker_appears_after_valid_prefix():
    r = Rig(Case("P"), "PR")
    r.prepare()
    now = r.rb.q()[:7]
    r.block = "lateral"

    def blocker(checker, exclude, Q, finger, unknown):
        clear = r.clearance(checker, exclude, Q, finger, unknown)
        # A slanted lateral surface recedes for the nominal command and blocks the
        # biased sweep. The present hand remains 6 mm from the surface.
        dx = (Q[:, :7] - now) @ r.rb.J[0]
        clear["finger"] -= 0.5 * dx
        return clear

    r.m._pin_clearances = blocker
    result = r.finish()
    assert result["steps"] == 0
    assert r.log.of("v9_wrist_proposal")[-1]["result"]["reason"] == "eligible"
    assert r.log.of("v9_wrist_refuse")[-1]["reason"] == "finger"
    assert not r.log.of("v9_wrist_send")


@pytest.mark.parametrize("cut", [5, 6, 7, 8])
def test_cut_after_executed_action_does_not_commit_it_as_evidence(cut):
    """Hard cuts before, at, and during recovery. The environment did execute that step."""
    r = Rig(Case("R"), "PR")
    r.rb.interrupt = cut
    with pytest.raises(StageFailure, match="rig_cut"):
        r.finish()
    assert r.rb.steps == cut
    assert len(r.log.of("v9_wrist_sample")) == cut - 1
    assert r.m._wrist_load.obs.last(4) is None
    assert r.log.of("v9_f7_segment")[-1]["actions"] == cut
    assert r.log.of("v9_wrist_end")[-1]["reason"] == "raised"


@pytest.mark.parametrize("variant", ["perturb", "ramp", "feedforward", "unload"])
def test_independent_plant_disturbance_and_actuator_offset(variant):
    r, result = exercise(Case("R", variant=variant), "PR")
    check_arrival(r, result)
    if variant == "unload":
        assert any(d["reason"] == "decayed" for d in r.log.of("v9_f9_released"))
        np.testing.assert_array_equal(r.rb.biases[-1], np.zeros(7))


def test_actual_droid_kinematics_uses_both_f7_and_f9_and_rejects_sweep_conflicts():
    case = Case("DROID", gap=.0003, load=.045)
    free, _ = exercise(case, "PR")
    biased = [step for e, step, _ in free.log if e == "v9_f9_bias"]
    assert biased and (biased[0], "clear") in free.previews
    assert np.any(free.rb.biases[biased[0]])
    for refusal, args in conflicts().items():
        blocked, out = exercise(case, "PR", **args)
        assert out["reason"] == "joint_limit"
        assert out["steps"] == biased[0]
        assert not blocked.log.of("v9_f9_bias")
        assert blocked.log.of("v9_f9_gate_refused")[-1]["refused_by"] == refusal
        np.testing.assert_array_equal(blocked.rb.actions, free.rb.actions[:out["steps"]])


def test_new_unknown_obstacle_vetoes_60_mrad_after_partial_response():
    case = Case("DROID", gap=.0003, load=.045)
    free, _ = exercise(case, "PR")
    step, q, qp, _ = free.gate_inputs[1]
    assert free.log.of("v9_wrist_send")[0]["source_step"] == step
    R, p = model().site_pose(model().full_q(np.array([q[:7], qp]), q[7]))
    pts = R @ free.m.h.checker.attached.pts_site[0] + p
    # A fresh unknown point 4 mm beyond the carried point's predicted position.
    obstacle = pts[1] + .004 * (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
    blocked = Rig(case, "PR")
    advance = blocked.rb.step

    def reveal(*args, **kw):
        advance(*args, **kw)
        if blocked.rb.steps == step:
            blocked.m.h.scene.obstacle = obstacle
            blocked.m.h.scene.unknown = True

    blocked.rb.step = reveal
    result = blocked.finish()
    assert result["steps"] == step
    assert [b["bias_rad"] for b in blocked.log.of("v9_f9_bias")] == [.030]
    gate, = blocked.log.of("v9_f9_gate_refused")
    assert gate["level_rad"] == .060 and gate["refused_by"] == "unknown_payload"
    assert not blocked.log.of("v9_wrist_send")
    np.testing.assert_array_equal(blocked.rb.actions, free.rb.actions[:step])
