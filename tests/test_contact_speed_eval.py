"""M1 F2 paired per-move speed gate (scripts/contact_speed_eval.py, plan Rev 6.4 item 5, gate construction Rev 6.4.1): the
segment speed model, the step classes, per-move rows under both laws and the gate summary on synthetic inputs; the M0
diagnosis numbers (diagnostics/v9_m0_20261208/smoke_diag/f2_speed) on the archived runs, skipped when the run
folders are missing. No GPU, no Isaac."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("contact_speed_eval", ROOT / "scripts/contact_speed_eval.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)

TREAT = ROOT / "runs/v9_m0_postfreeze_20261209"
REV63 = ROOT / "runs/v9_m0_rev63_smoke_20261209"
V8 = ROOT / "runs/robolab120_baseline_seed0"
DIAG = ROOT / "diagnostics/v9_m0_20261208/smoke_diag/f2_speed"
TASKS3 = ("BagelsOnPlateTask", "TakeMugsOffOfShelfTask", "KeyboardOutOfBinTask")


# ============================================================================== segment speed model
@pytest.mark.parametrize("chord_mm, v8_cm_s, v8_steps, f2_cm_s, f2_steps, ratio", [
    # speed_model.py __main__ (notes.md section 4: pure translation, constant 5 mm vs 6 mm lead)
    (12, 1.794, 9, 2.007, 8, 1.119), (20, 1.891, 15, 2.175, 13, 1.150), (30, 1.971, 22, 2.283, 19, 1.158),
    (40, 2.012, 29, 2.339, 25, 1.162), (50, 2.038, 36, 2.431, 30, 1.193), (65, 2.076, 46, 2.451, 39, 1.180),
    (80, 2.076, 57, 2.463, 48, 1.186),
])
def test_speed_model_5mm_vs_6mm_table(chord_mm, v8_cm_s, v8_steps, f2_cm_s, f2_steps, ratio):
    s5, n5, _ = fp.speed(chord_mm / 1000, 0.0, fp.const(0.005))
    s6, n6, _ = fp.speed(chord_mm / 1000, 0.0, fp.const(0.006))
    assert (round(s5, 3), n5, round(s6, 3), n6, round(s6 / s5, 3)) == (v8_cm_s, v8_steps, f2_cm_s, f2_steps, ratio)


@pytest.mark.parametrize("er0", [0.2, 0.4, 0.6])
def test_rotation_inside_the_cap_budget_leaves_the_40mm_row_unchanged(er0):
    # speed_model.py __main__: at the 0.1 rad cap the rotation finishes well before the translation
    assert fp.speed(0.04, er0, fp.const(0.005))[:2] == fp.speed(0.04, 0.0, fp.const(0.005))[:2]
    assert fp.speed(0.04, er0, fp.const(0.006))[:2] == fp.speed(0.04, 0.0, fp.const(0.006))[:2]


def test_near_limit_rotation_cap_binds_both_laws_alike():
    # 0.025 rad per step (min joint margin < 0.04 rad): 0.6 rad sets the pace, the lead length never binds
    s5, n5, _ = fp.speed(0.04, 0.6, fp.const(0.005), rot_cap=0.025)
    s6, n6, _ = fp.speed(0.04, 0.6, fp.const(0.006), rot_cap=0.025)
    assert (n5, n6, round(s5, 4)) == (82, 82, 0.7112) and s6 == s5


def test_arrival_needs_two_consecutive_loop_tops():
    assert fp.simulate(0.0, 0.0, fp.const(0.005)) == (1, 0.0)       # at the target: one step, then stable twice
    n, path = fp.simulate(0.0015, 0.0, fp.const(0.005))               # inside 2 mm from the start: one step
    assert n == 1 and 0.0 < path < 0.0015
    assert fp.simulate(0.002, 0.0, fp.const(0.005))[0] == 1          # ep <= 2 mm is inside (inclusive)
    assert fp.simulate(0.0025, 0.0, fp.const(0.005))[0] == 2         # first top outside: one more step
    assert fp.simulate(0.001, 0.04, fp.const(0.005))[0] == 1         # er <= 0.04 rad is inside
    assert fp.simulate(0.001, 0.05, fp.const(0.005))[0] == 2         # rotation outside at the first top


def test_cruise_is_the_measured_lead_fraction():
    # notes.md section 8: measured cruise 2.133 cm/s at 5 mm, 2.567 at 6 mm (move/lead ~ 1 - exp(-1/3))
    assert fp.speed(0.5, 0.0, fp.const(0.005))[0] == pytest.approx(2.133, rel=0.01)
    assert fp.speed(0.5, 0.0, fp.const(0.006))[0] == pytest.approx(2.567, rel=0.01)


def test_profiles_from_steps_follow_the_remaining_distance():
    steps = [dict(ep=0.03, Lf=0.006, Lc=0.004, jmargin=0.5), dict(ep=0.01, Lf=0.005, Lc=0.002, jmargin=0.02),
             dict(ep=0.02, Lf=0.0055, Lc=0.003, jmargin=0.5)]
    lf, lc = fp.profile_from_steps(steps, "Lf"), fp.profile_from_steps(steps, "Lc")
    assert (lf(0.03), lf(0.015), lf(0.001), lf(0.2)) == pytest.approx((0.006, 0.00525, 0.005, 0.006))
    assert lc(0.025) == pytest.approx(0.0035)
    rc = fp.rotcap_from_steps(steps)  # first step at or beyond the remaining distance (sorted by ep)
    assert (rc(0.005), rc(0.01), rc(0.015), rc(0.5)) == (0.025, 0.025, 0.1, 0.1)


# ============================================================================== step classes (classify.py)
def _st(lead, ep, Lf=0.006, Lc=0.003, rot=0.0):
    return dict(lead=lead, ep=ep, Lf=Lf, Lc=Lc, lead_rot=rot)


@pytest.mark.parametrize("st, law, cls", [
    (_st(0.003, 0.003), "f2", "settle"), (_st(0.006, 0.03), "f2", "free"), (_st(0.003, 0.03), "f2", "contact"),
    (_st(0.002, 0.03, rot=0.025), "f2", "rotcap"), (_st(0.0045, 0.03, rot=0.05), "f2", "other"),
    (_st(0.004, 0.004), "v8", "settle"), (_st(0.005, 0.03), "v8", "free5"), (_st(0.009, 0.03), "v8", "grown"),
    (_st(0.002, 0.03, rot=0.1), "v8", "rotcap"), (_st(0.0045, 0.03, rot=0.05), "v8", "other"),
])
def test_classify_step(st, law, cls):
    assert fp.classify_step(st, law) == cls


# ============================================================================== per-move rows
def _steps(chord, Lf, Lc, lead, n=30, grown=()):
    return [dict(ep=float(e), Lf=Lf, Lc=Lc, lead=0.009 if i in grown else lead, lead_rot=0.0, K3=4000.0, jmargin=0.5)
            for i, e in enumerate(np.linspace(chord, 0.001, n))]


def test_f2_move_keeps_its_measured_speed_and_models_v8():
    r = fp.move_row("f2", 2.2, _steps(0.04, 0.006, 0.005, 0.006), 0.04, 0.0)
    m6, m5 = fp.speed(0.04, 0.0, fp.const(0.006))[0], fp.speed(0.04, 0.0, fp.const(0.005))[0]
    assert (r["model_f2"], r["model_v8"]) == (m6, m5)
    assert (r["v_f2"], r["v_v8"], r["kind"]) == (2.2, 2.2 * m5 / m6, "f2")
    assert r["ratio"] == pytest.approx(r["v_f2"] / r["v_v8"], rel=1e-12) and round(r["ratio"], 3) == 1.162
    # Rev 6.4.1: the time ratio keeps the measured steps (30 here) against v8's modelled steps on the same move
    assert (r["n_measured"], r["t_other_model"], r["ratio_time"]) == (30, r["n_v8"], r["n_v8"] / 30)
    slow = fp.move_row("f2", 2.2, _steps(0.04, 0.006, 0.005, 0.006), 0.04, 0.0, n_measured=2 * r["n_v8"])
    assert slow["ratio_time"] == 0.5 and slow["ratio"] == r["ratio"]  # the scaled ratio cannot see the slow run


def test_v8_move_keeps_its_measured_speed_and_models_f2():
    r = fp.move_row("v8", 2.0, _steps(0.04, 0.006, 0.005, 0.005), 0.04, 0.0)
    assert (r["v_v8"], r["kind"], r["grown_steps"]) == (2.0, "v8", 0)
    assert r["v_f2"] == 2.0 * r["model_f2"] / r["model_v8"] and round(r["ratio"], 3) == 1.162
    assert (r["t_other_model"], r["ratio_time"]) == (r["n_f2"], 30 / r["n_f2"])  # v8 measured over F2 modelled


def test_band_grown_v8_move_gets_the_modelled_f2_speed():
    # v8's 5 -> 9 mm growth is gone under F2: v_F2 = model_F2 (no touch, an upper bound), v_v8 stays measured
    r = fp.move_row("v8", 3.0, _steps(0.04, 0.006, 0.005, 0.005, grown=(3, 4, 5)), 0.04, 0.0)
    assert (r["kind"], r["grown_steps"], r["v_v8"], r["v_f2"]) == ("v8_grown", 3, 3.0, r["model_f2"])
    assert r["ratio"] == r["model_f2"] / 3.0 < 1.0 and r["basis"].startswith("obs v8 (grown 3)")


def test_short_chord_uses_the_contact_leash_for_f2():
    r = fp.move_row("f2", 0.7, _steps(0.008, 0.005, 0.0015, 0.0015, n=6), 0.008, 0.0)
    assert r["short"] and r["model_f2"] == fp.speed(0.008, 0.0, fp.const(0.0015))[0]
    assert r["ratio"] < 1.0  # stiff short chord: L_contact 1.5 mm vs v8's 5 mm


def test_floor_move_ratio_is_exactly_one_and_zero_chord_is_neutral():
    floor = fp.move_row("f2", 2.0, _steps(0.04, 0.005, 0.005, 0.005), 0.04, 0.0)
    assert (floor["ratio"], floor["v_f2"], floor["v_v8"]) == (1.0, 2.0, 2.0)
    still = [dict(ep=0.0, Lf=0.006, Lc=0.005, lead=0.0, lead_rot=0.0, K3=4000.0, jmargin=0.5)]
    for law in fp.LAWS:
        r = fp.move_row(law, 0.3, still, 0.0, 0.0)
        assert (r["zero_chord"], r["ratio"], r["v_f2"], r["v_v8"]) == (True, 1.0, 0.3, 0.3)
        assert (r["ratio_time"], r["t_other_model"]) == (1.0, r["n_measured"])


# ============================================================================== summary and gate
def _row(ratio, task="A", law="f2", kind=None, ep=0, rt=None, n=100):
    """A per-move row: scaled ratio `ratio`, time ratio `rt` (default = ratio) over n measured steps."""
    rt = ratio if rt is None else rt
    other = n * rt if law == "f2" else n / rt  # the other law's modelled steps
    return dict(run="r", task=task, episode=ep, law=law, kind=kind or law, ratio=ratio, v_f2=2.0 * ratio, v_v8=2.0,
                grown_steps=int(kind == "v8_grown"), short=False, zero_chord=False, f2_logged=law == "f2",
                ratio_time=rt, n_measured=n, t_other_model=other, model_capped=False)


def test_summary_gates_on_the_v9_arm_time_ratio_and_reports_the_scaled_ratio():
    t = [_row(1.2, rt=1.1), _row(1.0, rt=0.9, n=50), _row(1.1, task="B", rt=1.0)]
    c = [_row(0.8, law="v8", kind="v8_grown"), _row(1.0, law="v8")]
    s = fp.summarize(t, c)
    assert s["gate_value"] == pytest.approx(1.0) and s["gate_pass"] and (s["n_treatment"], s["n_control"]) == (3, 2)
    tt = s["time"]["treatment"]
    assert (tt["median"], tt["share_below_1"]) == (pytest.approx(1.0), pytest.approx(1 / 3))
    assert tt["pooled_time_ratio"] == pytest.approx((110 + 45 + 100) / 250)   # total T_v8 / total T_v9
    assert s["time"]["control"]["mean"] == pytest.approx(0.9)
    assert s["time"]["union"]["mean"] == pytest.approx(np.mean([1.1, 0.9, 1.0, 0.8, 1.0]))
    sc, allr = s["scaled"], [1.2, 1.0, 1.1, 0.8, 1.0]                          # Rev 6.4 first construction
    assert sc["mean_ratio"] == pytest.approx(np.mean(allr))
    assert (sc["median_ratio"], sc["share_below_1"], sc["n"]) == (1.0, 0.2, 5)
    assert (sc["p10"], sc["p90"]) == pytest.approx((np.percentile(allr, 10), np.percentile(allr, 90)))
    assert (sc["treatment_mean"], sc["treatment_median"]) == pytest.approx((1.1, 1.1))
    assert (sc["control_mean"], sc["control_median"]) == pytest.approx((0.9, 0.9))
    assert s["arms"]["control"]["kinds"] == {"v8_grown": 1, "v8": 1} and s["arms"]["control"]["grown"] == 1
    assert s["arms"]["treatment"]["tasks"] == 2


def test_gate_threshold_and_empty_arms():
    assert fp.summarize([_row(1.2, rt=1.0)], [])["gate_pass"]                  # not slower: passes at exactly 1.0
    assert not fp.summarize([_row(1.2, rt=0.999)], [])["gate_pass"]
    assert fp.summarize([_row(1.0)], [_row(0.5, law="v8")])["gate_pass"]       # the v8 arm's rows are reported only
    s = fp.summarize([], [])
    assert (s["gate_value"], s["gate_pass"], s["scaled"]["n"]) == (None, False, 0)
    s = fp.summarize([], [_row(1.1, law="v8")])                               # no v9 move: no verdict
    assert (s["gate_value"], s["gate_pass"]) == (None, False)
    assert (s["scaled"]["control_mean"], s["time"]["control"]["mean"]) == (pytest.approx(1.1), pytest.approx(1.1))


def test_speed_set_is_v9_metrics_arrived_empty():
    vm = fp.metrics_module()

    def end(step, n, reason, skill="move_relative", gripper=None, profile="contact", command="open"):
        return {"event": "v3_segment_end", "step": step, "gripper_command": command,
                "segment": {"candidates": [{"skill": skill, "gripper": gripper, "profile": profile}]},
                "result": {"reason": reason, "actions": n}}

    events = [end(20, 10, "arrived"),                                                   # empty hand: in
              end(30, 10, "segment_stall"),                                             # not arrived
              end(31, 1, "stable_gap", "set_gripper", "close", command="close"),       # close, fingers at 30 mm
              end(41, 10, "arrived", command="close"),                                  # holding: out
              end(42, 1, "stable_gap", "set_gripper", "open"),
              end(52, 10, "arrived", profile="transit"),                                # not a contact move
              end(62, 10, "arrived")]                                                   # in
    rows = vm.contact_metrics(events, np.full(100, 0.001), open_mm=lambda s: 30.0)["rows"]
    assert [(r["step"], r["reason"], r["hand"]) for r in fp.speed_set(rows)] == [(20, "arrived", "empty"),
                                                                                  (62, "arrived", "empty")]


def test_bad_law_is_rejected():
    with pytest.raises(ValueError):
        fp.arm_rows(TREAT, TASKS3, "v9")


# ============================================================================== M0 numbers on the archived runs
needs_runs = pytest.mark.skipif(not (TREAT / "merged").is_dir() or not (V8 / "merged").is_dir(),
                                reason="post-freeze smoke or archived v8 run folder missing")


@needs_runs
def test_postfreeze_smoke_reproduces_the_m0_counterfactual():
    """Validation 1: notes.md section 4 and counterfactual.json (treatment 31 F2 moves, control 34 v8 moves)."""
    t = fp.arm_rows(TREAT, TASKS3, "f2")
    c = fp.arm_rows(V8, TASKS3, "v8")
    assert (len(t), len(c)) == (31, 34) and all(r["aligned"] for r in t + c)
    s = fp.summarize(t, c)
    at, ac = s["arms"]["treatment"], s["arms"]["control"]
    assert (round(at["median_v_f2"], 3), round(at["median_v_v8"], 3), round(at["ratio_of_medians"], 3)) == \
        (2.077, 2.028, 1.024)
    assert at["median"] == 1.0 and at["share_below_1"] == pytest.approx(1 / 31)
    assert (round(ac["median_v_f2"], 3), round(ac["median_v_v8"], 3), round(ac["ratio_of_medians"], 3)) == \
        (2.033, 2.007, 1.013)
    assert round(ac["pooled_ratio"], 3) == 0.968 and ac["median"] == 1.0 and ac["grown"] == 11
    # the Rev 6.4 scaled statistic on the same moves (report-only since Rev 6.4.1)
    sc = s["scaled"]
    assert (round(sc["treatment_mean"], 4), round(sc["control_mean"], 4), round(sc["mean_ratio"], 4)) == \
        (1.0482, 0.986, 1.0157)
    assert sc["n"] == 65
    # Rev 6.4.1 gate: v9's measured steps against v8's modelled steps, v9 moves only
    assert all(r["n_measured"] == r["n_steps"] for r in t + c)
    assert round(s["gate_value"], 4) == 1.0348 and s["gate_pass"]
    assert (round(s["time"]["control"]["mean"], 4), round(s["time"]["union"]["mean"], 4)) == (1.0059, 1.0197)
    # the speed set is v9_metrics' own arrived empty-hand set (count and median of the measured speeds)
    vm = fp.metrics_module()
    for rows, run in ((t, TREAT), (c, V8)):
        tot = vm.run_metrics(run, workers=1, trace_archive=False, audit=False, tasks=TASKS3)["totals"]["contact"]
        assert tot["arrived_empty_segments"] == len(rows)
        assert tot["arrived_empty_median_cm_s"] == pytest.approx(np.median([r["measured"] for r in rows]), rel=1e-12)
    ref = DIAG / "counterfactual.json"
    if ref.exists():  # every row: same move, same speeds, same basis and step classes
        cf = json.loads(ref.read_text())
        for arm, rows in (("treatment", t), ("control", c)):
            want = {(r["task"], r["start"], r["end"]): r for r in cf[arm]["rows"]}
            got = {(r["task"][:8], r["start"], r["end"]): r for r in rows}
            assert set(got) == set(want)
            for k, r in got.items():
                assert (r["v_f2"], r["v_v8"]) == pytest.approx((want[k]["v_f2"], want[k]["v_v8"]), rel=1e-9)
                assert (r["basis"], r["cls"]) == (want[k]["basis"], want[k]["cls"])
                assert round(r["model_f2"], 3) == want[k]["model_f2"] and round(r["model_v8"], 3) == want[k]["model_v8"]


@pytest.mark.skipif(not (V8 / "merged").is_dir(), reason="archived v8 run folder missing")
def test_archived_v8_on_the_m1_tasks_reproduces_notes_section_7():
    """Validation 2: 72 arrived empty-hand moves in 19 tasks; per-move median 1.035 (p10 0.81, p90 1.19), 19% below
    1.0; notes.md's "pooled (mean) 1.037" is mean v_F2 / mean v_v8; the mean of the per-move ratios is 1.056."""
    vm = fp.metrics_module()
    c = fp.arm_rows(V8, vm.M1_TASKS, "v8", metrics=vm)
    s = fp.summarize([], c)
    a, sc = s["arms"]["control"], s["scaled"]
    assert (len(c), a["tasks"], a["grown"], a["short"]) == (72, 19, 23, 1)
    assert (round(sc["median_ratio"], 3), round(sc["p10"], 2), round(sc["p90"], 2), round(sc["share_below_1"], 2)) == \
        (1.035, 0.81, 1.19, 0.19)
    assert (round(a["pooled_ratio"], 3), round(a["ratio_of_medians"], 3)) == (1.037, 1.139)
    assert round(sc["mean_ratio"], 4) == 1.0564
    # Rev 6.4.1: the v8 arm alone gives no verdict; its time ratios (v8 measured / F2 modelled) are reported
    assert (s["gate_value"], s["gate_pass"]) == (None, False)
    assert round(s["time"]["control"]["mean"], 4) == 1.0762
    # the model times v8's own moves without growth: mean modelled / measured steps over the 49 such moves
    own = [r["n_v8"] / r["n_measured"] for r in c if r["grown_steps"] == 0]
    assert len(own) == 49 and round(float(np.mean(own)), 4) == 0.9997


@pytest.mark.skipif(not (REV63 / "merged").is_dir() or not (V8 / "merged").is_dir(),
                    reason="Rev 6.3 smoke or archived v8 run folder missing")
def test_rev63_smoke_v9_moves_that_ran_slow_lower_the_gate():
    """Why Rev 6.4.1: Keyboard 273-345 touched for 15 steps and took 72 steps where v8's law is modelled at 48; the
    scaled ratio scored it 1.195 (measured speed cancelled), the time ratio 48 / 72."""
    t = fp.arm_rows(REV63, TASKS3, "f2")
    s = fp.summarize(t, [])
    kb = next(r for r in t if (r["task"], r["start"], r["end"]) == ("KeyboardOutOfBinTask", 273, 345))
    assert (kb["n_measured"], kb["n_v8"], kb["cls"].get("contact")) == (72, 48, 15)
    assert round(kb["ratio"], 3) == 1.195 and kb["ratio_time"] == pytest.approx(48 / 72)
    assert len(t) == 18 and round(s["scaled"]["treatment_mean"], 4) == 1.0595
    assert round(s["gate_value"], 4) == 0.9709 and not s["gate_pass"]
