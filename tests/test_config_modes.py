"""v9 switch plumbing: process setting, validation, launcher forwarding and the launch.json resume lock."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from reham_robolab import config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/launch_robolab_eval.py"
spec = importlib.util.spec_from_file_location("launch_robolab_eval_v9", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_default_is_v8_with_every_switch_off():
    assert config.version() == "v8" and config.flags() == ()
    assert not any(config.on(f) for f in config.FLAGS)


def test_configure_sets_only_the_named_switches():
    config.configure("v9", "f2, F0")
    assert config.version() == "v9" and config.flags() == ("F0", "F2")
    assert config.on("F0") and config.on("F2") and not config.on("F1")
    d = config.describe()
    assert d["v9_flags"] == ["F0", "F2"] and d["params"]["F2"]["F_impact_N"] == 40.0
    assert d["params_sha256"] == config.params_hash()


@pytest.mark.parametrize("version, flags, message", [
    ("v8", "F0", "needs --harness-version v9"),
    ("v9", "", "needs at least one switch"),
    ("v9", "F0,F99", "unknown feature switch"),
    ("v9", "F0,F0", "duplicate"),
    ("v10", "F0", "unknown harness mode/version"),
])
def test_invalid_settings_are_rejected(version, flags, message):
    with pytest.raises(ValueError, match=message):
        config.configure(version, flags)
    assert config.version() == "v8" and config.flags() == ()


def test_p1_is_implemented_since_rev66():
    config.configure("v9", "F0,F1,F2,F3,F4,F5,P1")
    assert config.on("P1") and config.flags() == ("F0", "F1", "F2", "F3", "F4", "F5", "P1")
    assert config.describe()["params"]["P1"]["anchors_max"] == 8


def test_unknown_switch_name_is_a_bug():
    with pytest.raises(KeyError):
        config.on("F99")


def test_params_hash_is_stable():
    assert config.params_hash() == config.params_hash()
    assert len(config.params_hash()) == 64


def _child(dispatched):
    def child(cmd, **kwargs):
        dispatched.append(cmd)
        task = cmd[cmd.index("--task") + 1]
        slot = Path(cmd[cmd.index("--output-folder-name") + 1])
        (slot / task).mkdir(exist_ok=True)
        (slot / launcher.RESULTS).write_text(json.dumps(
            {"env_name": task, "episode": 0, "success": False, "score": 0., "step": 10}) + "\n")
        return SimpleNamespace(returncode=0)
    return child


def _main(monkeypatch, tmp_path, *extra):
    monkeypatch.setattr(launcher.sys, "argv", ["launch", "--gpus", "0", "--task", "BananaInBowlTask", "--num-runs", "1",
                                             "--output-folder-name", str(tmp_path), *extra])
    monkeypatch.setattr(launcher, "select_tasks", lambda names, timing: list(names or ["BananaInBowlTask"]))
    monkeypatch.setattr(launcher, "gpu_ids", lambda requested: {"0": "uuid-0"})
    monkeypatch.setattr(launcher, "merge_results", lambda *a, **k: None)
    launcher.main()


def test_v8_launch_manifest_and_command_are_unchanged(tmp_path, monkeypatch):
    dispatched = []
    monkeypatch.setattr(launcher.subprocess, "run", _child(dispatched))
    _main(monkeypatch, tmp_path)
    manifest = json.loads((tmp_path / "launch.json").read_text())
    assert "harness_version" not in manifest and "v9_flags" not in manifest
    assert "--harness-version" not in dispatched[0] and "--v9-flags" not in dispatched[0]


def test_v9_flags_are_forwarded_and_locked_for_resume(tmp_path, monkeypatch):
    dispatched = []
    monkeypatch.setattr(launcher.subprocess, "run", _child(dispatched))
    _main(monkeypatch, tmp_path, "--harness-version", "v9", "--v9-flags", "F2,F0")
    manifest = json.loads((tmp_path / "launch.json").read_text())
    assert manifest["harness_version"] == "v9" and manifest["v9_flags"] == ["F0", "F2"]
    cmd = dispatched[0]
    assert cmd[cmd.index("--harness-version") + 1] == "v9" and cmd[cmd.index("--v9-flags") + 1] == "F0,F2"
    with pytest.raises(ValueError, match="Resume settings differ"):
        _main(monkeypatch, tmp_path, "--harness-version", "v9", "--v9-flags", "F0")
    with pytest.raises(ValueError, match="Resume settings differ"):
        _main(monkeypatch, tmp_path)


def test_launcher_rejects_flags_without_v9(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.sys, "argv", ["launch", "--gpus", "0", "--output-folder-name", str(tmp_path),
                                             "--v9-flags", "F0"])
    with pytest.raises(SystemExit):
        launcher.main()


def test_readable_feature_names_and_modes():
    assert config.resolve_cli(mode="baseline") == ("v8", frozenset())
    assert config.resolve_cli(mode="execution") == ("v9", frozenset({"F0", "F1", "F2", "F3", "F4", "F5"}))
    assert config.resolve_cli(mode="full") == ("v9", frozenset({"F0", "F1", "F2", "F3", "F4", "F5", "P1", "P2", "T1"}))
    # limit_escape_v2 (F6) and trace_margins (T2) stay outside every preset (shelved 2026-12-11); finish_review (P2) is
    # in full only
    assert not {"F6", "T2"} & {f for _, flags in config.MODES.values() for f in flags}
    assert [m for m, (_, flags) in config.MODES.items() if "P2" in flags] == ["full"]
    assert config.resolve_cli(features="contact_leash, close_gate") == ("v9", frozenset({"F0", "F2"}))

    config.configure(*config.resolve_cli(mode="execution"))
    assert config.on("close_gate") and config.on("limit_escape") and not config.on("protocol_feedback")
    assert config.mode_name() == "execution"
    assert config.feature_names() == (
        "close_gate", "self_clearance", "contact_leash", "standoff_relay", "thin_attach", "limit_escape",
    )
    d = config.describe()
    assert d["mode"] == "execution" and d["features"] == list(config.feature_names())
    assert d["params_sha256"][:8] == "32bbca9e"


@pytest.mark.parametrize("kwargs, message", [
    (dict(mode="full", features="close_gate"), "cannot combine --mode with --features"),
    (dict(mode="full", harness_version="v9"), "cannot combine --mode/--features with legacy"),
    (dict(features="close_gate", v9_flags="F0"), "cannot combine --mode/--features with legacy"),
    (dict(features="close_gate,F0"), "duplicate"),
    (dict(features="not_a_feature"), "unknown feature switch"),
    (dict(mode="bogus"), "unknown mode"),
])
def test_readable_cli_rejects_invalid_combinations(kwargs, message):
    with pytest.raises(ValueError, match=message):
        config.resolve_cli(**kwargs)


def test_launcher_supports_readable_modes_and_resumes_legacy_manifests(tmp_path, monkeypatch):
    dispatched = []
    monkeypatch.setattr(launcher.subprocess, "run", _child(dispatched))
    _main(monkeypatch, tmp_path, "--mode", "full")
    manifest = json.loads((tmp_path / "launch.json").read_text())
    assert manifest["harness_version"] == "v9" and manifest["v9_flags"] == sorted(config.MODES["full"][1])
    # Resuming the same folder with legacy flags succeeds (canonical launch.json matches).
    _main(monkeypatch, tmp_path, "--harness-version", "v9", "--v9-flags", "F0,F1,F2,F3,F4,F5,P1,P2,T1")
    # Switching mode on resume is still rejected.
    with pytest.raises(ValueError, match="Resume settings differ"):
        _main(monkeypatch, tmp_path, "--mode", "execution")


def test_launcher_supports_readable_features_and_baseline_mode(tmp_path, monkeypatch):
    dispatched = []
    monkeypatch.setattr(launcher.subprocess, "run", _child(dispatched))
    d_feat = tmp_path / "feat"
    _main(monkeypatch, d_feat, "--features", "contact_leash,close_gate")
    manifest = json.loads((d_feat / "launch.json").read_text())
    assert manifest["harness_version"] == "v9" and manifest["v9_flags"] == ["F0", "F2"]

    d_base = tmp_path / "base"
    _main(monkeypatch, d_base, "--mode", "baseline")
    base_manifest = json.loads((d_base / "launch.json").read_text())
    assert "harness_version" not in base_manifest and "v9_flags" not in base_manifest


def test_trace_search_is_in_full_only():
    """T1 (trace_search) joined `full` after its live check (2026-12-11); `execution` and `baseline` stay without it.
    Its parameters enter params() only when it is on, so the hash of every setting without it (pinned above for
    `execution`) does not change, and the pre-T1 `full` runs are the `--features` set without trace_search."""
    assert [m for m, (_, flags) in config.MODES.items() if "T1" in flags] == ["full"]
    config.configure(*config.resolve_cli(mode="full"))
    assert config.on("trace_search") and config.mode_name() == "full"
    assert config.params()["T1"] == {"budget_ms": 10000.0, "seeds": 2, "posture_retry": 2, "start_slack": 0.8}
    h_full = config.params_hash()
    old_full = ",".join(config.FEATURE_NAMES[f] for f in config.MODES["full"][1] if f not in ("T1", "P2"))
    config.configure(*config.resolve_cli(features=old_full))
    assert not config.on("trace_search") and config.mode_name() == "custom" and "T1" not in config.params()
    assert config.params_hash() != h_full


def test_finish_review_is_in_full_only_and_the_pre_p2_full_keeps_its_hash():
    """P2 (finish_review) joined `full` on 2026-12-11 (user approval after Stage 2 and the P2-2/P2-3/P2-4 fixes).
    Its parameters enter params() only when it is on: `baseline`/`execution` keep 32bbca9e, and the `full` runs before
    P2 (robolab120_full_t1_seed0, Stage 1-2 controls) are the --features set without finish_review, hash befbab08."""
    assert [m for m, (_, flags) in config.MODES.items() if "P2" in flags] == ["full"]
    config.configure(*config.resolve_cli(mode="full"))
    assert config.on("finish_review") and config.on("trace_search") and config.mode_name() == "full"
    assert config.params()["P2"] == {k: getattr(config.P_FINISH_REVIEW, k)
                                     for k in config.FinishReviewParams.__dataclass_fields__}
    h_full = config.params_hash()[:8]
    pre_p2 = ",".join(config.FEATURE_NAMES[f] for f in config.MODES["full"][1] if f != "P2")
    config.configure(*config.resolve_cli(features=pre_p2))
    assert config.mode_name() == "custom" and "P2" not in config.params() and config.params_hash()[:8] == "befbab08"
    assert h_full != "befbab08"
