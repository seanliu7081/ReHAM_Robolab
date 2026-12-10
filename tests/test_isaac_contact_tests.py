"""Pure helpers of scripts/isaac_contact_tests.py (v9 M0 Isaac contact rig); no GPU, no Isaac."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/isaac_contact_tests.py"
spec = importlib.util.spec_from_file_location("v9_isaac_contact_tests", SCRIPT)
rig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rig)


def test_constants_match_v9_params():
    from reham_robolab import config
    from reham_robolab.protocol import DROID_GRIPPER_METADATA

    assert rig.DG_MOVE_M == config.P_F0.dg_move_m
    # Rev 6's touch thresholds: this round-1 rig replays the Rev 6 force-or-lag test on its records. F2's M0 round 2
    # law replaced that test by the progress test (notes2/f2isaac.md), so they are no longer F2Params fields.
    assert (rig.F_TOUCH_N, rig.EPS_TRACK_M) == (2.0, 0.0012)
    assert rig.TIP_AHEAD_OPEN_M == pytest.approx(DROID_GRIPPER_METADATA["open_tip_ahead_of_grip_site_m"])


def test_substep_stats_keeps_the_physics_step_maximum():
    F = [[0.0, 0.0, 1.0], [3.0, 0.0, 4.0], [0.0, 0.0, 2.0]]
    st = rig.substep_stats(F)
    assert st["max_N"] == pytest.approx(5.0)
    assert st["argmax"] == 1
    assert st["max_vec"] == [3.0, 0.0, 4.0]
    assert st["mean_N"] == pytest.approx((1.0 + 5.0 + 2.0) / 3)
    assert st["last_N"] == pytest.approx(2.0)
    empty = rig.substep_stats(np.zeros((0, 3)))
    assert empty["max_N"] == 0.0 and empty["argmax"] == -1


def test_segment_force_summary_peak_steady_onset():
    step_max = [0.0, 0.2, 40.0, 50.0, 35.0] + [33.0] * 12
    step_mean = [0.0, 0.1, 20.0, 45.0, 33.0] + [32.0] * 11 + [10.0]
    s = rig.segment_force_summary(step_max, step_mean)
    assert s["peak_N"] == 50.0 and s["peak_step"] == 3
    assert s["onset_step"] == 2                       # 0.2 N is below the 0.5 N onset threshold
    assert s["steady_N"] == pytest.approx(32.0)       # median of the last 10 means is robust to one outlier
    assert s["steps"] == 17
    assert rig.segment_force_summary([], [])["peak_step"] is None
    assert rig.segment_force_summary([0.0, 0.1], [0.0, 0.1])["onset_step"] is None


def test_percentiles_ignore_nan_and_handle_empty():
    p = rig.percentiles([1.0, np.nan, 3.0])
    assert p["n"] == 2 and p["p50"] == pytest.approx(2.0) and p["p100"] == 3.0
    e = rig.percentiles([])
    assert e["n"] == 0 and e["p50"] is None


def test_fit_velocity_bias_recovers_a_matrix_bias():
    rng = np.random.default_rng(0)
    B = np.array([[-30.0, 0.0, 3.0], [0.0, -13.0, 0.0], [4.0, 0.0, -15.0]])
    c = np.array([0.05, -0.02, 0.01])
    V = np.array([s * d for s in (0.01, 0.03, 0.05) for d in np.r_[np.eye(3), -np.eye(3)] for _ in range(5)])
    F = V @ B.T + c + rng.normal(0.0, 0.01, V.shape)
    fit = rig.fit_velocity_bias(V, F)
    assert np.allclose(fit["matrix"]["B"], B, atol=0.5)
    assert np.allclose(fit["matrix"]["c"], c, atol=0.01)
    assert fit["matrix"]["r2"] > 0.99
    assert fit["residual_matrix_N"]["p99"] < 0.05
    assert fit["n"] == len(V)


def test_fit_velocity_bias_isotropic_drag_slopes():
    V = np.array([s * d for s in (0.01, 0.02, 0.04) for d in np.r_[np.eye(3), -np.eye(3)]])
    F = -40.0 * V
    fit = rig.fit_velocity_bias(V, F)
    assert fit["magnitude"]["slope_origin"] == pytest.approx(40.0)
    assert fit["along"]["slope_origin"] == pytest.approx(-40.0)   # drag opposes the motion
    assert fit["residual_along_N"]["p100"] == pytest.approx(0.0, abs=1e-9)
    assert rig.fit_velocity_bias(V[:3], F[:3]) == {"n": 3}


def test_first_onset_uses_the_plan_threshold():
    entry = 0.0847
    assert rig.first_onset([0.0847, 0.0845, entry - 0.0015, 0.07], entry) == 2
    assert rig.first_onset([0.0847, 0.0840, 0.0835], entry) is None
    assert rig.first_onset([], entry) is None


def test_close_outcome_flags_premature_stable_gap():
    entry = 0.08469
    pinned = [entry, entry - 0.0001, entry - 0.0002]
    out = rig.close_outcome("stable_gap", entry, pinned, 0.003, finger_rad_after=[0.04, 0.4, 0.78])
    assert out["premature_stable_gap"] and out["unmoved_plan"] and out["unmoved_hdf5"]
    assert out["gap_drop_mm"] == pytest.approx(0.2)
    moved = rig.close_outcome("stable_gap", entry, [entry, 0.05, 0.03], 0.4)
    assert not moved["premature_stable_gap"] and not moved["unmoved_plan"] and moved["unmoved_hdf5"] is None
    stalled = rig.close_outcome("segment_stall", entry, pinned, 0.003, finger_rad_after=[0.003])
    assert not stalled["premature_stable_gap"] and stalled["unmoved_plan"] and stalled["unmoved_hdf5"] is False


def test_grip_site_height_for_fingertip_depth():
    assert rig.grip_site_z_for_tips(0.05, 0.03) == pytest.approx(0.05 + 0.019 - 0.03)
    assert rig.grip_site_z_for_tips(0.05, -0.04) == pytest.approx(0.05 + 0.019 + 0.04)


def test_force_stiffness_matches_the_plan_formula():
    J = np.zeros((6, 7))
    J[:, :6] = np.eye(6)
    k = rig.force_stiffness_KF(J, [0.0, 0.0, -2.0], kp=400.0, lam=0.025)
    assert k == pytest.approx(400.0 / (1.0 + 0.025 ** 2))
    J[0, 6] = 1.0                                  # a redundant joint along x makes x twice as compliant
    assert rig.force_stiffness_KF(J, [1.0, 0.0, 0.0]) < rig.force_stiffness_KF(J, [0.0, 1.0, 0.0])


def _rec(F_obs=(0.0, 0.0, 0.0), v=(0.0, 0.0, 0.0), lag=0.0, **kw):
    r = {"F_obs": np.asarray(F_obs, float), "v": np.asarray(v, float), "lag_m": lag}
    r.update(kw)
    return r


def test_touch_trigger_replay_with_and_without_bias():
    B = -40.0 * np.eye(3)
    v = (0.0, 0.0, -0.06)                          # 6 cm/s down: 2.4 N of pure velocity bias
    recs = [_rec(B @ np.array(v), v, 0.0001) for _ in range(5)]
    recs += [_rec(B @ np.array(v) + [0.0, 0.0, 3.0], v, 0.0005), _rec((0.0, 0.0, 9.0), (0, 0, 0), 0.002)]
    raw = rig.touch_trigger_steps(recs, np.zeros(3))
    comp = rig.touch_trigger_steps(recs, np.zeros(3), B)
    assert raw == {"f_corr": 0, "lag": 6}          # the uncompensated residual fires in free motion
    assert comp == {"f_corr": 5, "lag": 6}
    assert rig.touch_trigger_steps([_rec(lag=None)], np.zeros(3)) == {"f_corr": None, "lag": None}


def test_leads_measure_goal_ahead_of_the_previous_pose():
    recs = [{"p_goal": [0.0, 0.0, -0.005], "p": [0.0, 0.0, -0.001]},
            {"p_goal": [0.0, 0.0, -0.006], "p": [0.0, 0.0, -0.001]}]
    assert np.allclose(rig._leads(recs, [0.0, 0.0, 0.0]), [0.005, 0.005])


def _stall_records(n_free=6, n_stall=14, peak=48.0, steady=30.0):
    recs, z = [], 0.10
    for k in range(n_free + n_stall):
        touching = k >= n_free
        if not touching:
            z -= 0.0014
        F = 0.0 if not touching else (peak if k == n_free + 2 else steady)
        recs.append({"F_max_N": F, "F_mean_N": 0.95 * F, "Fmount_max_N": F, "Fmount_mean_N": 0.95 * F,
                     "Fn_max_N": 0.8 * F, "F_max_vec": [0.0, 0.0, F], "F_obs": np.array([0.0, 0.0, -0.75 * F]),
                     "F_jproj": np.array([0.0, 0.0, F]), "p": np.array([0.45, 0.0, z]),
                     "p_goal": np.array([0.45, 0.0, z - 0.005]), "v": np.array([0.0, 0.0, -0.021]),
                     "v_fd": np.array([0.0, 0.0, 0.0 if touching else -0.021]),
                     "lag_m": 0.00002 if not touching else 0.0009, "q": np.zeros(7)})
    return recs


def test_analyze_contact_segment_reports_gates_and_replay():
    recs = _stall_records()
    out = rig.analyze_contact_segment(recs, {"ok": False, "reason": "segment_stall", "actions": 20, "junk": 1},
                                      [0.45, 0.0, 0.10], np.zeros(3))
    assert out["result"] == {"ok": False, "reason": "segment_stall", "actions": 20}
    assert out["isaac_total"]["peak_N"] == 48.0 and out["isaac_total"]["onset_step"] == 6
    assert out["isaac_total"]["steady_N"] == pytest.approx(0.95 * 30.0)
    assert out["gate_peak_le_50N"] and not out["gate_steady_le_22N"]
    assert out["isaac_normal_only_peak_N"] == pytest.approx(0.8 * 48.0)
    assert out["lead_steady_m"] == pytest.approx(0.005)
    assert out["stall_speed_fd_m_s"] == pytest.approx(0.0) and out["stall_speed_reported_m_s"] == pytest.approx(0.021)
    assert out["lag_stall_mm"] == pytest.approx(0.9)
    replay = out["f2_touch_replay"]
    assert replay["first_step_f_corr"] == 6 and replay["first_step_lag"] is None
    assert not replay["f_corr_before_contact"]
    assert "K_F_down_N_per_m" not in out          # no robot model given


def test_analyze_close_premature_then_freed_by_lift():
    entry = 0.08469
    z_axis = np.array([0.0, 0.0, -1.0])
    entry_p = np.array([0.45, 0.0, 0.0693])
    close = [{"gap_mm": 1e3 * (entry - 0.0001 * k), "finger_rad": 0.0002 * k, "p": entry_p, "F_mean_N": 4.0}
             for k in range(12)]
    lift = [{"gap_mm": 1e3 * g, "finger_rad": f, "p": entry_p + [0.0, 0.0, 0.0015 * (k + 1)], "F_mean_N": 2.0}
            for k, (g, f) in enumerate([(0.0814, 0.037), (0.0779, 0.076), (0.0016, 0.785)])]
    out = rig.analyze_close(close, lift, {"ok": True, "reason": "stable_gap", "actions": 12}, entry, entry_p, z_axis)
    assert out["premature_stable_gap"] and out["unmoved_hdf5"]
    assert out["onset_step_from_close_start"] == 12 and not out["onset_in_close"]
    assert out["hand_backoff_at_onset_mm"] == pytest.approx(1.5)
    assert out["gap_at_return_mm"] == pytest.approx(1e3 * (entry - 0.0011))


def test_compact_keeps_listed_keys_and_rounds():
    out = rig.compact([{"step": 3, "p": np.array([0.1234567, 0.0, 1.0]), "secret": 1, "F_max_N": np.float64(2.0)}],
                      keys=("step", "p", "F_max_N"))
    assert out == [{"step": 3, "p": [0.12346, 0.0, 1.0], "F_max_N": 2.0}]
    assert rig._f({"a": float("nan"), "b": (np.bool_(True), np.int64(2))}) == {"a": None, "b": [True, 2]}


def test_summary_markdown_renders_all_phases():
    recs = _stall_records()
    seg = rig.analyze_contact_segment(recs, {"reason": "segment_stall"}, [0.45, 0.0, 0.10], np.zeros(3))
    close = rig.analyze_close([{"gap_mm": 84.69, "finger_rad": 0.0, "p": np.zeros(3), "F_mean_N": 4.0}] * 12, [],
                              {"reason": "stable_gap"}, 0.08469, np.zeros(3), np.array([0.0, 0.0, -1.0]))
    after = {"kind": "emulated_backoff", "backoff_mm": 3.0, "result": {"reason": "emulated_backoff"},
             "onset_step": None, "hand_rise_at_onset_mm": None, "gap_end_mm": 84.6, "min_gap_mm": 84.6,
             "contact_force_end_N": 2.5}
    V = np.array([s * d for s in (0.01, 0.03) for d in np.r_[np.eye(3), -np.eye(3)]])
    fit = rig.fit_velocity_bias(V, -20.0 * V)
    obs = {"fit_v": fit, "lag_all_mm": rig.percentiles([0.01, 0.2]), "lag_first_step_of_leg_mm": rig.percentiles([0.5]),
           "lag_ge_eps_track_steps": 0, "contact_max_N_in_free_space": 0.0}
    results = {
        "readout": {"summary": {"A": {"press_sensor_total_N": {"p50": 33.5}, "press_sensor_normal_only_N": {"p50": 27.5},
                                      "press_mount_N": {"p50": 33.5}, "press_jproj_N": {"p50": 33.5},
                                      "model_K_F_times_lead_N": 33.3, "press_observer_N": [7.6, 0.0, -24.0],
                                      "free_contact_max_N": 0.0}}},
        "observer": {"centers": {"near": obs}, "pooled": obs,
                     "real_contact_moves": {"down": {"result": "arrived", "speed_m_s": {"p50": 0.02},
                                                     "observer_change_N": {"p100": 0.5}, "f_corr_N": {"p100": 0.2},
                                                     "lag_mm": {"p100": 0.1}}}},
        "rigid": {"summary": {"A": seg}},
        "f0": {"summary": {"backoff_A_3mm": {"descend": seg, "close": close, "after": after},
                           "cube_cube": {"error": "RuntimeError: x"}}},
    }
    meta = {"harness": {"harness_version": "v8", "v9_flags": []}, "task": "T", "table": {"z": 0.05}, "started": "now"}
    md = rig._summary_md(meta, results)
    for text in ("## readout", "## observer", "## rigid face", "## F0", "backoff_A_3mm", "ERROR RuntimeError"):
        assert text in md
    assert "nan" not in md.split("## observer")[1].split("## rigid")[0].lower()


def test_merge_runs_combines_disjoint_phases(tmp_path):
    import json

    harness = {"harness_version": "v8", "v9_flags": []}
    meta = {"harness": harness, "task": "T", "table": {"z": 0.05}, "started": "now"}
    readout = {"summary": {"A": {"press_sensor_total_N": {"p50": 33.5}, "press_sensor_normal_only_N": {"p50": 27.5},
                                 "press_mount_N": {"p50": 33.5}, "press_jproj_N": {"p50": 33.5},
                                 "model_K_F_times_lead_N": 33.3, "press_observer_N": [7.6, 0.0, -24.0],
                                 "free_contact_max_N": 0.0}}}
    for name, results in (("a", {"readout": readout}), ("b", {"f0": {"summary": {"x": {"error": "E: y"}}}})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps({"meta": meta, "results": results}))
    merged = rig.merge_runs([tmp_path / "a", tmp_path / "b"], tmp_path / "out")
    assert set(merged["results"]) == {"readout", "f0"}
    assert "## readout" in (tmp_path / "out" / "summary.md").read_text()
    with pytest.raises(ValueError):
        rig.merge_runs([tmp_path / "a", tmp_path / "a"], tmp_path / "out2")
