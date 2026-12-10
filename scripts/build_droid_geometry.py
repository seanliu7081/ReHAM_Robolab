#!/usr/bin/env python3
"""Build offline DROID (Franka Panda + Robotiq 2F-85) kinematic & collision asset from USD diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reham_robolab.geometry import axis_angle_batch, inv_T, make_T, mat_to_quat_wxyz, quat_wxyz_to_mat, rot_err


AXIS_MAP = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}


def make_cylinder_mesh(radius: float, z0: float, z1: float, n_circ: int = 32):
    ang = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    ring0 = np.stack([radius * c, radius * s, np.full_like(c, z0)], axis=1)
    ring1 = np.stack([radius * c, radius * s, np.full_like(c, z1)], axis=1)
    c0 = np.array([[0.0, 0.0, z0]])
    c1 = np.array([[0.0, 0.0, z1]])
    verts = np.concatenate([ring0, ring1, c0, c1], axis=0)
    i0 = 2 * n_circ
    i1 = 2 * n_circ + 1
    faces = []
    for k in range(n_circ):
        kn = (k + 1) % n_circ
        faces.append([k, kn, n_circ + kn])
        faces.append([k, n_circ + kn, n_circ + k])
        faces.append([i0, kn, k])
        faces.append([i1, n_circ + k, n_circ + kn])
    return verts.astype(np.float32), np.array(faces, dtype=np.int32)


def main():
    diag_dir = ROOT / "diagnostics"
    info = json.loads((diag_dir / "jugs_env_inspect.json").read_text())
    meshes_npz = np.load(diag_dir / "droid_usd_meshes.npz")
    curve = json.loads((diag_dir / "gripper_curve_full.json").read_text())

    usd_bodies = info["usd_rigid_bodies"]
    by_name = {v["name"]: (k, np.asarray(v["T_world"], dtype=float)) for k, v in usd_bodies.items()}

    body_names = [
        "panda_link0",
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_link8",
        "base_link",
        "left_outer_knuckle",
        "left_outer_finger",
        "left_inner_finger",
        "left_inner_knuckle",
        "right_outer_knuckle",
        "right_outer_finger",
        "right_inner_finger",
        "right_inner_knuckle",
        "left_pad_tip",
        "right_pad_tip",
    ]
    b_index = {n: i for i, n in enumerate(body_names)}
    parent_map = {
        "panda_link0": -1,
        "panda_link1": b_index["panda_link0"],
        "panda_link2": b_index["panda_link1"],
        "panda_link3": b_index["panda_link2"],
        "panda_link4": b_index["panda_link3"],
        "panda_link5": b_index["panda_link4"],
        "panda_link6": b_index["panda_link5"],
        "panda_link7": b_index["panda_link6"],
        "panda_link8": b_index["panda_link7"],
        "base_link": b_index["panda_link8"],
        "left_outer_knuckle": b_index["base_link"],
        "left_outer_finger": b_index["left_outer_knuckle"],
        "left_inner_finger": b_index["left_outer_finger"],
        "left_inner_knuckle": b_index["left_inner_finger"],
        "right_outer_knuckle": b_index["base_link"],
        "right_outer_finger": b_index["right_outer_knuckle"],
        "right_inner_finger": b_index["right_outer_finger"],
        "right_inner_knuckle": b_index["right_inner_finger"],
        "left_pad_tip": b_index["left_inner_finger"],
        "right_pad_tip": b_index["right_inner_finger"],
    }
    parent = np.array([parent_map[n] for n in body_names], dtype=np.int32)

    # Joint map: child body name -> USD joint dict
    usd_joints = {}
    for jd in info["usd_joints"]:
        child_name = jd["body1"].split("/")[-1]
        usd_joints[child_name] = jd

    # Joint ordering in internal vector:
    # 0..6: panda_joint1..7
    # 7: finger_joint (+theta)
    # 8: right_outer_knuckle_joint (+theta)
    # 9: left_inner_finger_joint (-theta)
    # 10: right_inner_finger_joint (+theta)
    # 11: left_inner_finger_knuckle_joint (-theta)
    # 12: right_inner_finger_knuckle_joint (-theta)
    joint_order = [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
        "finger_joint",
        "right_outer_knuckle_joint",
        "left_inner_finger_joint",
        "right_inner_finger_joint",
        "left_inner_finger_knuckle_joint",
        "right_inner_finger_knuckle_joint",
    ]
    j_index = {jn: k for k, jn in enumerate(joint_order)}
    mimic_mult = np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0], dtype=float)

    nb = len(body_names)
    local_R = np.zeros((nb, 3, 3), dtype=float)
    local_p = np.zeros((nb, 3), dtype=float)
    joint_idx = np.full(nb, -1, dtype=np.int32)
    joint_axis = np.zeros((nb, 3), dtype=float)
    joint_pos = np.zeros((nb, 3), dtype=float)

    for i, name in enumerate(body_names):
        pi = parent[i]
        if pi < 0:
            T0 = by_name[name][1]
            local_R[i] = np.eye(3)
            local_p[i] = np.zeros(3)
            continue
        pname = body_names[pi]
        if name in ("left_pad_tip", "right_pad_tip"):
            local_R[i] = np.eye(3)
            local_p[i] = np.zeros(3)
            continue
        if name in usd_joints:
            jd = usd_joints[name]
            assert jd["body0"].split("/")[-1] == pname, (name, pname, jd["body0"])
            R0 = quat_wxyz_to_mat(jd["rot0_wxyz"])
            p0 = np.asarray(jd["pos0"], dtype=float)
            R1 = quat_wxyz_to_mat(jd["rot1_wxyz"])
            p1 = np.asarray(jd["pos1"], dtype=float)
            T_b0_j0 = make_T(R0, p0)
            T_b1_j1 = make_T(R1, p1)
            T_zero = T_b0_j0 @ inv_T(T_b1_j1)
            # Orthonormalize T_zero rotation via SVD
            u, _, vt = np.linalg.svd(T_zero[:3, :3])
            R_zero = u @ vt
            if np.linalg.det(R_zero) < 0:
                u[:, -1] *= -1
                R_zero = u @ vt
            local_R[i] = R_zero
            local_p[i] = T_zero[:3, 3]
            joint_idx[i] = j_index[jd["name"]]
            ax = R1 @ AXIS_MAP[jd["axis"]]
            joint_axis[i] = ax / np.linalg.norm(ax)
            joint_pos[i] = p1
        else:
            # Fixed joint: compute exact constant relative transform from USD world poses
            Tp = by_name[pname][1]
            Tc = by_name[name][1]
            T_rel = inv_T(Tp) @ Tc
            u, _, vt = np.linalg.svd(T_rel[:3, :3])
            R_rel = u @ vt
            if np.linalg.det(R_rel) < 0:
                u[:, -1] *= -1
                R_rel = u @ vt
            local_R[i] = R_rel
            local_p[i] = T_rel[:3, 3]

    root_T = by_name["panda_link0"][1]
    u, _, vt = np.linalg.svd(root_T[:3, :3])
    root_R = u @ vt
    root_p = root_T[:3, 3].copy()

    def fk13(q13: np.ndarray):
        q13 = np.atleast_2d(q13)
        n = q13.shape[0]
        R = np.empty((n, nb, 3, 3), dtype=float)
        P = np.empty((n, nb, 3), dtype=float)
        for i in range(nb):
            pi = parent[i]
            if pi < 0:
                Ri = np.broadcast_to(root_R, (n, 3, 3)).copy()
                Pi = np.broadcast_to(root_p, (n, 3)).copy()
            else:
                Rp, Pp = R[:, pi], P[:, pi]
                Ri = Rp @ local_R[i]
                Pi = Pp + Rp @ local_p[i]
            ji = joint_idx[i]
            if ji >= 0:
                Rj = axis_angle_batch(joint_axis[i], q13[:, ji])
                jpos = joint_pos[i]
                Pi = Pi + Ri @ jpos - (Ri @ Rj) @ jpos
                Ri = Ri @ Rj
            R[:, i] = Ri
            P[:, i] = Pi
        return R, P

    # 1. Verify at init_joint_pos against usd_rigid_bodies
    q_init7 = np.asarray(info["robot"]["init_joint_pos"], dtype=float)
    # Note: in jugs_env_inspect.json, usd_rigid_bodies was captured BEFORE gripper sweep (after 10 open steps -> theta ~ 0)
    # Wait: let's check best theta in [0, 0.05] for usd_rigid_bodies (or theta=0)
    best_err = None
    for th in np.linspace(0.0, 0.05, 51):
        q13 = np.concatenate([q_init7, th * mimic_mult])
        R, P = fk13(q13)
        pos_errs, rot_errs = [], []
        for i, name in enumerate(body_names[:18]):
            Tw = by_name[name][1]
            pos_errs.append(np.linalg.norm(P[0, i] - Tw[:3, 3]))
            rot_errs.append(np.linalg.norm(rot_err(R[0, i], Tw[:3, :3])))
        mx = max(pos_errs)
        if best_err is None or mx < best_err[0]:
            best_err = (mx, max(rot_errs), th, pos_errs, rot_errs)
    print(f"[USD check] best theta={best_err[2]:.5f} rad: max_pos_err={best_err[0]*1000:.4f} mm, max_rot_err={best_err[1]:.5f} rad")

    # 2. Verify across all 40 gripper_curve_full.json steps!
    # In gripper_curve_full, panda_link7 is given in world, and all 9 gripper bodies are given in world!
    # Let's compute gripper FK relative to base_link ingripper_curve_full!
    curve_pos_errs = []
    curve_rot_errs = []
    for sample in curve:
        jmap = sample["joints"]
        # Use measured finger_joint * mimic_mult to test pure single-DOF mimic accuracy!
        th = float(jmap["finger_joint"])
        q13 = np.concatenate([q_init7, th * mimic_mult])
        R_fk, P_fk = fk13(q13)
        # Align base_link to sample's exact base_link pose so arm drift (~0.1 mm) is separated from gripper linkage error
        b_idx = b_index["base_link"]
        T_fk_base = make_T(R_fk[0, b_idx], P_fk[0, b_idx])
        bw = sample["bodies_w"]["base_link"]
        T_sim_base = make_T(quat_wxyz_to_mat(bw["quat_wxyz"]), bw["pos"])
        T_corr = T_sim_base @ inv_T(T_fk_base)
        for gname in [
            "base_link",
            "left_outer_knuckle",
            "right_outer_knuckle",
            "left_outer_finger",
            "right_outer_finger",
            "left_inner_finger",
            "right_inner_finger",
            "left_inner_knuckle",
            "right_inner_knuckle",
        ]:
            gi = b_index[gname]
            T_pred = T_corr @ make_T(R_fk[0, gi], P_fk[0, gi])
            sw = sample["bodies_w"][gname]
            R_sim = quat_wxyz_to_mat(sw["quat_wxyz"])
            p_sim = np.asarray(sw["pos"], dtype=float)
            curve_pos_errs.append(np.linalg.norm(T_pred[:3, 3] - p_sim))
            curve_rot_errs.append(np.linalg.norm(rot_err(T_pred[:3, :3], R_sim)))
    print(
        f"[40-step Robotiq curve check] max_pos_err={max(curve_pos_errs)*1000:.4f} mm, "
        f"mean_pos_err={np.mean(curve_pos_errs)*1000:.4f} mm, max_rot_err={max(curve_rot_errs):.5f} rad"
    )

    # 3. Extract meshes in each body's local frame (transformed by T_body_from_geom!)
    mesh_records = []
    mesh_arrays = {}
    mid = 0
    for m in info["usd_meshes"]:
        owner = m["owner_body"]
        path = m["path"]
        if owner == "left_inner_finger" and "fingertipsstep" in path:
            target_body = "left_pad_tip"
        elif owner == "right_inner_finger" and "fingertipsstep" in path:
            target_body = "right_pad_tip"
        else:
            target_body = owner
        T_bg = np.asarray(m["T_body_from_geom"], dtype=float)
        if m["geom_type"] == "Mesh":
            key = m["npz_key"]
            # _verts in droid_usd_meshes.npz are ALREADY transformed into owner_body's local frame!
            v_body = meshes_npz[f"{key}_verts"].astype(np.float32)
            f_raw = meshes_npz[f"{key}_tris"].astype(np.int32)
        elif m["geom_type"] == "Cylinder":
            # Unit cylinder in geom local frame: radius=0.5, z in [-0.5, +0.5], transformed by T_bg
            v_cyl, f_raw = make_cylinder_mesh(float(m["radius"]), -0.5 * float(m["height"]), 0.5 * float(m["height"]))
            v_body = (v_cyl.astype(float) @ T_bg[:3, :3].T + T_bg[:3, 3]).astype(np.float32)
        else:
            raise ValueError(f"Unsupported geom_type: {m['geom_type']}")
        # Fix triangle winding if det(T_bg[:3,:3]) < 0
        if np.linalg.det(T_bg[:3, :3]) < 0:
            f_raw = f_raw[:, [0, 2, 1]]
        mesh_arrays[f"m{mid}_verts"] = v_body
        mesh_arrays[f"m{mid}_faces"] = f_raw
        mesh_records.append(
            {
                "mesh_id": mid,
                "body_index": int(b_index[target_body]),
                "body_name": target_body,
                "source_path": path,
            }
        )
        mid += 1

    # 4. Measure fingertip pad curve across theta in [0, pi/4]:
    # In base_link frame: +X is forward (approach), +Y is left-to-right jaw axis, +Z is pad width!
    l_tip_verts = mesh_arrays[f"m{next(r['mesh_id'] for r in mesh_records if r['body_name'] == 'left_pad_tip')}_verts"]
    r_tip_verts = mesh_arrays[f"m{next(r['mesh_id'] for r in mesh_records if r['body_name'] == 'right_pad_tip')}_verts"]

    thetas = np.linspace(0.0, float(info["robot"]["soft_joint_pos_limits"][7][1]), 257)
    q13_sweep = np.zeros((len(thetas), 13), dtype=float)
    q13_sweep[:, :7] = q_init7[None, :]
    q13_sweep[:, 7:] = thetas[:, None] * mimic_mult[None, :]
    R_sw, P_sw = fk13(q13_sweep)
    b_bi = b_index["base_link"]
    lt_bi = b_index["left_pad_tip"]
    rt_bi = b_index["right_pad_tip"]

    pad_gaps = np.empty(len(thetas), dtype=float)
    pad_mid_x = np.empty(len(thetas), dtype=float)
    tip_max_x = np.empty(len(thetas), dtype=float)
    for k in range(len(thetas)):
        Rb, pb = R_sw[k, b_bi], P_sw[k, b_bi]
        Wl = l_tip_verts @ R_sw[k, lt_bi].T + P_sw[k, lt_bi]
        Wr = r_tip_verts @ R_sw[k, rt_bi].T + P_sw[k, rt_bi]
        Bl = (Wl - pb) @ Rb
        Br = (Wr - pb) @ Rb
        # Inner pad face: Bl has positive y when open, Br has negative y when open
        y_left_inner = float(Bl[:, 1].min())
        y_right_inner = float(Br[:, 1].max())
        pad_gaps[k] = max(0.0, y_left_inner - y_right_inner)
        pad_mid_x[k] = 0.5 * (0.5 * (Bl[:, 0].min() + Bl[:, 0].max()) + 0.5 * (Br[:, 0].min() + Br[:, 0].max()))
        tip_max_x[k] = max(float(Bl[:, 0].max()), float(Br[:, 0].max()))

    print(
        f"[Pad curve in base_link] open(theta=0): gap={pad_gaps[0]*1000:.2f} mm, mid_x={pad_mid_x[0]*1000:.2f} mm, "
        f"tip_x={tip_max_x[0]*1000:.2f} mm"
    )
    print(
        f"[Pad curve in base_link] peak forward: mid_x_max={pad_mid_x.max()*1000:.2f} mm, "
        f"tip_x_max={tip_max_x.max()*1000:.2f} mm at theta={thetas[tip_max_x.argmax()]:.3f} rad"
    )
    print(
        f"[Pad curve in base_link] closed(theta=pi/4): raw_gap={pad_gaps[-1]*1000:.2f} mm, "
        f"mid_x={pad_mid_x[-1]*1000:.2f} mm, tip_x={tip_max_x[-1]*1000:.2f} mm"
    )

    # Define grip_site on base_link:
    # site_p in base_link = [pad_mid_x[0], 0.0, 0.0] (~ [0.1301, 0, 0])
    # site_R in base_link: site +X = base +Y (jaw axis), site +Y = base +Z (pad width), site +Z = base +X (approach)
    site_p_in_base = np.array([float(pad_mid_x[0]), 0.0, 0.0], dtype=float)
    site_R_in_base = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    assert np.isclose(np.linalg.det(site_R_in_base), 1.0)

    # Extract exact wrist_cam fixed mount on base_link directly from the simultaneous USD snapshot!
    T_wb_raw = by_name["base_link"][1]
    u_wb, _, vt_wb = np.linalg.svd(T_wb_raw[:3, :3])
    T_world_base = make_T(u_wb @ vt_wb, T_wb_raw[:3, 3])
    wcam = info["cameras"]["wrist_cam"]
    T_world_wrist_ros = make_T(quat_wxyz_to_mat(wcam["quat_w_ros_wxyz"]), wcam["pos_w"])
    T_world_wrist_opengl = make_T(quat_wxyz_to_mat(wcam["quat_w_opengl_wxyz"]), wcam["pos_w"])
    T_base_wrist_ros = inv_T(T_world_base) @ T_world_wrist_ros
    T_base_wrist_opengl = inv_T(T_world_base) @ T_world_wrist_opengl
    print(f"[Wrist cam in base_link] pos={np.round(T_base_wrist_ros[:3, 3], 5).tolist()}")
    # Verify R_opengl == R_ros @ diag([1, -1, -1])
    diff_gl = np.max(np.abs(T_base_wrist_ros[:3, :3] @ np.diag([1.0, -1.0, -1.0]) - T_base_wrist_opengl[:3, :3]))
    print(f"[Wrist cam OpenCV->OpenGL check] max_diff={diff_gl:.2e}")

    soft_limits = np.asarray(info["robot"]["soft_joint_pos_limits"][:7], dtype=float)
    # 9-DOF limits matching RobotModel convention: [q1..q7, +f_eff (0..0.04), -f_eff (-0.04..0)]
    limits9 = np.vstack([soft_limits, [[0.0, 0.04], [-0.04, 0.0]]])

    meta = {
        "body_names": body_names,
        "joint_order": joint_order,
        "mesh_records": mesh_records,
        "site_body": int(b_bi),
        "cam_body": int(b_bi),
        "wrist_fovy_deg_native": float(np.degrees(2.0 * np.arctan(360.0 / float(wcam["K"][1][1])))),
        "theta_max": float(thetas[-1]),
        "open_gap_m": float(pad_gaps[0]),
        "closed_raw_gap_m": float(pad_gaps[-1]),
    }

    out_path = ROOT / "assets" / "droid_robot_geometry.npz"
    np.savez_compressed(
        out_path,
        meta_json=np.array(json.dumps(meta)),
        root_R=root_R,
        root_p=root_p,
        parent=parent,
        local_R=local_R,
        local_p=local_p,
        joint_idx=joint_idx,
        joint_axis=joint_axis,
        joint_pos=joint_pos,
        mimic_mult=mimic_mult,
        limits9=limits9,
        init_q7=q_init7,
        site_R=site_R_in_base,
        site_p=site_p_in_base,
        cam_R_ros=T_base_wrist_ros[:3, :3],
        cam_p_ros=T_base_wrist_ros[:3, 3],
        cam_R_opengl=T_base_wrist_opengl[:3, :3],
        cam_p_opengl=T_base_wrist_opengl[:3, 3],
        pad_thetas=thetas,
        pad_gaps=pad_gaps,
        pad_mid_x=pad_mid_x,
        tip_max_x=tip_max_x,
        **mesh_arrays,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
