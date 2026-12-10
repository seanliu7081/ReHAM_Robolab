"""Validate shard recovery and the upstream merger without launching Kit."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/launch_robolab_eval.py"
spec = importlib.util.spec_from_file_location("launch_robolab_eval", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def completed_row(task, episode=0):
    return json.dumps({"env_name": task, "episode": episode, "success": False, "score": 0., "step": 10}) + "\n"


def test_retry_quarantines_incomplete_run(tmp_path):
    args = SimpleNamespace(output_folder_name=tmp_path, num_runs=2, seed=0, instruction_type="default",
                           model="gpt-6.2-astra", effort="high", max_calls=150, max_wall=3600,
                           video_mode="all", restarts=3)
    task = "BananaInBowlTask"
    slot = tmp_path / "slots" / task
    scene = slot / task
    attempts = []

    def child(cmd, **kwargs):
        attempts.append(cmd)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "test-uuid"
        assert "--kit_args=--/renderer/activeGpu=6" in cmd
        if len(attempts) == 1:
            scene.mkdir()
            (slot / launcher.RESULTS).write_text(completed_row(task) + '{"env_name":')
            (scene / "run_0.hdf5").touch()
            (scene / "run_1.hdf5").touch()
            (scene / "reham_ep1").mkdir()
            return SimpleNamespace(returncode=1)
        assert (slot / launcher.RESULTS).read_text() == completed_row(task)
        assert (scene / "run_0.hdf5").exists()
        assert not (scene / "run_1.hdf5").exists()
        (slot / launcher.RESULTS).write_text(completed_row(task) + completed_row(task, 1))
        return SimpleNamespace(returncode=0)

    with patch.object(launcher.subprocess, "run", side_effect=child):
        launcher.task_run(args, task, "6", "test-uuid")
    assert len(attempts) == 2
    assert len(list((tmp_path / "partial").rglob("reham_ep1"))) == 1


@pytest.mark.skipif(not (launcher.ROBOLAB / "analysis/compile_results.py").is_file(),
                    reason="requires third_party/RoboLab checkout")
def test_official_merge_rejects_duplicates_and_preserves_sources(tmp_path):
    tasks = ["JugsOnShelfTask", "BananaInBowlTask"]
    for task in tasks:
        slot = tmp_path / "slots" / task
        scene = slot / task
        scene.mkdir(parents=True)
        (slot / launcher.RESULTS).write_text(completed_row(task))
        (scene / "reham_ep0").mkdir()
        (scene / "events.jsonl").touch()
        (scene / "run_0.hdf5").touch()
    table = tmp_path / "slots" / tasks[0] / launcher.RESULTS
    single = table.read_text()
    table.write_text(single + single)
    with pytest.raises(ValueError, match="duplicate"):
        launcher.merge_results(tmp_path, tasks, 1)
    table.write_text(single)
    launcher.merge_results(tmp_path, tasks, 1)
    for task in tasks:
        assert (tmp_path / "slots" / task / task / "run_0.hdf5").exists()
        assert {p.name for p in (tmp_path / "merged" / task).iterdir()} == {"run_0.hdf5"}
    assert len(launcher.select_tasks(None, None)) == 120


@pytest.mark.skipif(not (launcher.ROBOLAB / "analysis/compile_results.py").is_file(),
                    reason="requires third_party/RoboLab checkout")
def test_two_gpu_dispatch_and_resume(tmp_path, monkeypatch):
    import threading

    names = ["JugsOnShelfTask", "BananaInBowlTask", "BagelsOnPlateTask"]
    monkeypatch.setattr(launcher.sys, "argv", ["launch", "--gpus", "6,7", "--task", *names,
                                             "--num-runs", "1", "--output-folder-name", str(tmp_path)])
    monkeypatch.setattr(launcher, "gpu_ids", lambda requested: {"6": "uuid-6", "7": "uuid-7"})
    barrier = threading.Barrier(2, timeout=5)
    dispatched = []
    lock = threading.Lock()
    run = launcher.subprocess.run

    def child(cmd, **kwargs):
        if not cmd[1].endswith("eval_robolab.py"):
            return run(cmd, **kwargs)
        task = cmd[cmd.index("--task") + 1]
        gpu = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
        with lock:
            dispatched.append((task, gpu))
            wait_peer = len(dispatched) < 3
        if wait_peer:
            barrier.wait()
        slot = Path(cmd[cmd.index("--output-folder-name") + 1])
        (slot / task).mkdir()
        (slot / launcher.RESULTS).write_text(completed_row(task))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", child)
    launcher.main()
    first = tuple(dispatched)
    assert {g for _, g in first[:2]} == {"uuid-6", "uuid-7"}
    assert {t for t, _ in first} == set(names)
    assert len(first) == len(names)
    launcher.main()
    assert tuple(dispatched) == first
