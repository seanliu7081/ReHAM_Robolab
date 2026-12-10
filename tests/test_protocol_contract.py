"""v9 P1 protocol text and request compaction (plan Rev 6.6)."""
import json

import numpy as np

from reham_robolab import protocol as vp, config


def _fields():
    return {"robot_pose_wxyz": [0.359703123014444, 1.1029831001956847e-08, 0.3416943605096208, -9.951857252296561e-08,
                                4.4e-08, 0.9999999999999934, 3.69e-08, 0.0],
            "joint_position_rad": [0.12345678901234567, -1.0000000001, 0.0, 0.5, 0.25, 2.8, 0.1],
            "joint_velocity_rad_s": [np.float32(1e-9), -3.0000001, 0.0, 0.0, 0.0, 0.0, 0.0],
            "geometry": {"schema_version": "x", "cameras": {"wrist": {"fovy_deg": 56.738091124486346,
                                                                      "rotation_world_from_camera": [[0.017677336181604705, -0.9496601621973376]],
                                                                      "pose_source": "observed_robot_pose_fixed_mount"}}},
            "step": 3, "measured_gap_mm": 84.69}


def test_compaction_rounds_calibration_pose_and_velocity_but_not_joint_positions():
    f = _fields()
    out = vp.p1_compact_fields(f)
    assert out["joint_position_rad"] is f["joint_position_rad"]  # exact: the audit compares it with the HDF5 states
    assert out["robot_pose_wxyz"] == [0.359703, 0.0, 0.341694, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert "-0.0" not in json.dumps(out)
    assert out["joint_velocity_rad_s"][:2] == [0.0, -3.0]
    cam = out["geometry"]["cameras"]["wrist"]
    assert cam["fovy_deg"] == 56.738091 and cam["rotation_world_from_camera"] == [[0.017677, -0.94966]]
    assert cam["pose_source"] == "observed_robot_pose_fixed_mount" and out["step"] == 3
    assert len(json.dumps(out)) < len(json.dumps(f, default=float))


def test_instructions_carry_the_addendum_only_under_p1():
    assert vp.instructions() == vp.INSTRUCTIONS
    config.configure("v9", "F0,F1,F2,F3,F4,F5")
    assert vp.instructions() == vp.INSTRUCTIONS
    config.configure("v9", "F0,F1,F2,F3,F4,F5,P1")
    assert vp.instructions() == vp.INSTRUCTIONS + vp.P1_ADDENDUM
    for word in ("close_check", "thin_check", "hand_motion_toward_limit", "measured_anchors", "local_geometry"):
        assert word in vp.P1_ADDENDUM


def test_capabilities_change_only_under_p1():
    proto = vp.ReHAMProtocol.__new__(vp.ReHAMProtocol)
    base = proto._capabilities()
    config.configure("v9", "F0,F1,F2,F3,F4,F5")
    assert proto._capabilities() == base
    config.configure("v9", "F0,F1,F2,F3,F4,F5,P1")
    contact = proto._capabilities()["profiles"]["contact"]
    assert contact["empty_hand_setpoint_speed_m_s"] == config.P_F2.v_free
    assert contact["standoff_relay_m"] == {"axial_extra": config.P_F3.eps_relay_m, "lateral_max": 0.015}
    config.reset()
    assert proto._capabilities() == base and vp.PROFILES["contact"].get("empty_hand_lead_m") is None
