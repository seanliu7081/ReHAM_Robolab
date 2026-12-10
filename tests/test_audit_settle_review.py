"""Offline audit of the finish settled review with v9 P1 additions (rev 6.6.2 audit fix).

P1 computes held_heights_above_table_m / last_release on the settled views and logs them as v9_p1_settle_review at the
review step; v3_finish_settle_review keeps the base feedback. The request must carry exactly base + extras."""
import importlib.util
import json
from pathlib import Path
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_robolab_eval.py"
spec = importlib.util.spec_from_file_location("audit_robolab_eval", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

BASE = {"kind": "execution_feedback", "reason": "finish_settle_review", "held_steps": 30, "held_s": 2.0, "note": "n"}
EXTRA = {"held_heights_above_table_m": {"grip_site": 0.131, "lowest_point_between_pads": 0.035}}


def _case(request_fb, extra_event=None):
    row = {"episode_step": 297, "policy_active_steps": 297, "v3_exit_reason": "finished", "success": True}
    events = [{"event": "v3_contract", "queue": 1, "step": 0, "answer": {"status": "execute"}},
              {"event": "v3_contract", "queue": 2, "step": 267, "answer": {"status": "finish"}},
              {"event": "v3_finish_settle_review", "queue": 2, "step": 297, "feedback": dict(BASE)}]
    if extra_event is not None:
        events.append({"t": 1.0, "step": 297, "event": "v9_p1_settle_review", **extra_event})
    events.append({"event": "v3_contract", "queue": 3, "step": 297, "answer": {"status": "finish"}})
    receipts = [{"call": 1, "step": 0, "feedback": {}}, {"call": 2, "step": 267, "feedback": {}},
                {"call": 3, "step": 297, "feedback": request_fb}]
    errors = []
    audit.finish_audit(row, events, receipts, 1000, errors)
    return errors


def test_v8_style_review_without_extras_passes():
    assert _case(dict(BASE)) == []


def test_review_with_logged_p1_extras_passes():
    assert _case({**BASE, **EXTRA}, EXTRA) == []


def test_request_extras_that_were_not_logged_fail():
    assert any("inconsistent settled review" in e for e in _case({**BASE, **EXTRA}))


def test_logged_extras_missing_from_the_request_fail():
    errors = _case(dict(BASE), EXTRA)
    assert any("inconsistent settled review" in e for e in errors)


def test_extras_event_with_an_undocumented_key_fails():
    bad = {**EXTRA, "object_pose": [0, 0, 0]}
    assert any("unexpected v9_p1_settle_review" in e for e in _case({**BASE, **bad}, bad))


def test_audit_request_uses_launch_model_and_effort(tmp_path):
    (tmp_path / "launch.json").write_text(json.dumps({"model": "gpt-5.4", "effort": "medium"}))
    model_dir = tmp_path / "slots" / "Task" / "Task" / "reham_ep0" / "model"
    model_dir.mkdir(parents=True)
    cameras = {}
    parts = []
    for name, src in audit.CAMERAS.items():
        cameras[name] = {"sensor_name": f"cam_{name}", "pose_source": src}
        img = model_dir / f"{name}.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        parts.extend([
            {"type": "input_text", "text": f"cam_{name} frame 0, observation step 0"},
            {"type": "input_image", "file": img.name},
        ])
    fields = {
        "frame_id": 0, "step": 0, "max_steps": 150, "steps_remaining": 150,
        "joint_position_rad": [0.0] * 7,
        "geometry": {"cameras": cameras},
        "context": {
            "frame_id": 0, "step": 0, "max_steps": 150, "steps_remaining": 150,
            "feedback": {},
            "timing": {
                "max_steps": 150, "steps_remaining": 150, "control_hz": 15,
                "executed_steps": 0, "executed_s": 0.0, "execution_budget_s": 10.0,
                "execution_remaining_s": 10.0, "model_s": 0.0, "tool_s": 0.0, "wall_s": 0.0,
            },
        },
    }
    req_path = model_dir / "01_reham.request.json"
    packet = {
        "model": "gpt-5.4",
        "reasoning": {"effort": "medium"},
        "input": [{"role": "user", "content": [{"type": "input_text", "text": json.dumps(fields)}, *parts]}],
    }
    req_path.write_text(json.dumps(packet))

    receipt = audit.audit_request(tmp_path, req_path, 150)
    assert receipt["private_key_matches"] == 0 and receipt["call"] == 1

    with pytest.raises(ValueError, match="model settings"):
        audit.audit_request(tmp_path, req_path, 150, expect_model="gpt-6.2-astra")

    packet["model"] = "wrong-model"
    req_path.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="model settings"):
        audit.audit_request(tmp_path, req_path, 150)
