"""Robot-only kinematic, collision, self-collision, and joint-PD controller models for DROID.

Extracted exclusively from the robot's own USD asset (Franka Panda 7-DOF + Robotiq 2F-85
parallel-jaw linkage + fixed wrist camera mount). Never reads scene state or object poses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.spatial import cKDTree

from .geometry import axis_angle_batch, rot_err

DEFAULT_ASSET = Path(__file__).resolve().parents[2] / "assets" / "droid_robot_geometry.npz"

ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["finger_eff_left", "finger_eff_right"]
WRIST_CAMERA = "wrist"

# RoboLab DroidCfg arm drives. Reserve torque authority for trajectory tracking.
JOINT_STIFFNESS = 400.0
LOAD_TORQUE_LIMIT = np.array([12.0, 12.0, 12.0, 12.0, 6.0, 6.0, 6.0])


class PointSet:
    def __init__(self, local: list, group: np.ndarray, radius: np.ndarray, body: np.ndarray):
        self.local = local      # per-body (n_i, 3) arrays in body frame
        self.group = group      # (M,) 0=arm, 1=palm, 2=finger
        self.radius = radius    # (M,) conservative surface sample radius
        self.body = body        # (M,) body index


def _sample_triangles(verts: np.ndarray, faces: np.ndarray, spacing: float, rng: np.random.Generator) -> np.ndarray:
    if len(faces) == 0:
        return verts.astype(float)
    tri = verts[faces].astype(float)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tot = float(area.sum())
    if tot <= 1e-12:
        return verts.astype(float)
    n = int(np.clip(tot / (spacing * spacing) * 6, 50, 20000))
    idx = rng.choice(len(tri), size=n, p=area / tot)
    u = rng.random((n, 2))
    flip = u.sum(1) > 1.0
    u[flip] = 1.0 - u[flip]
    t = tri[idx]
    pts = t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + u[:, 1:] * (t[:, 2] - t[:, 0])
    return np.concatenate([pts, verts.astype(float)], axis=0)


def _voxel_downsample(pts: np.ndarray, spacing: float) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=float)
    keys = np.floor(pts / spacing).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


class DroidRobotModel:
    """9-DOF interface [q1..q7, +f_eff, -f_eff] driving exact 13-DOF Franka + Robotiq 2F-85 FK."""

    def __init__(
        self,
        asset_path: str | Path = DEFAULT_ASSET,
        arm_spacing: float = 0.016,
        palm_spacing: float = 0.008,
        finger_spacing: float = 0.004,
    ):
        z = np.load(str(asset_path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        self.body_names: list[str] = list(meta["body_names"])
        self.bodies = list(range(len(self.body_names)))
        self.joint_names = ARM_JOINTS + FINGER_JOINTS

        self.root_R = z["root_R"].astype(float).copy()
        self.root_p = z["root_p"].astype(float).copy()
        self.parent = z["parent"].astype(np.int32).copy()
        self.local_R = z["local_R"].astype(float).copy()
        self.local_p = z["local_p"].astype(float).copy()
        self.joint_idx = z["joint_idx"].astype(np.int32).copy()
        self.joint_axis = z["joint_axis"].astype(float).copy()
        self.joint_pos = z["joint_pos"].astype(float).copy()
        self.mimic_mult = z["mimic_mult"].astype(float).copy()
        self.limits = z["limits9"].astype(float).copy()
        self.init_q7 = z["init_q7"].astype(float).copy()

        self.site_body = int(meta["site_body"])
        self.site_R = z["site_R"].astype(float).copy()
        self.site_p = z["site_p"].astype(float).copy()

        self.cam_body = int(meta["cam_body"])
        self.cam_R_ros = z["cam_R_ros"].astype(float).copy()
        self.cam_p_ros = z["cam_p_ros"].astype(float).copy()
        self.cam_R_opengl = z["cam_R_opengl"].astype(float).copy()
        self.cam_p_opengl = z["cam_p_opengl"].astype(float).copy()
        self.cam_fovy = float(meta["wrist_fovy_deg_native"])

        self.pad_thetas = z["pad_thetas"].astype(float).copy()
        self.pad_gaps = z["pad_gaps"].astype(float).copy()
        self.pad_mid_x = z["pad_mid_x"].astype(float).copy()
        self.tip_max_x = z["tip_max_x"].astype(float).copy()
        self.theta_max = float(meta["theta_max"])
        self.pad_inner_open = 0.5 * float(self.pad_gaps[0])
        self._pad_offset = self.pad_inner_open - 0.04

        self.arm_body_of_joint = [
            next(bi for bi in range(len(self.body_names)) if int(self.joint_idx[bi]) == qi)
            for qi in range(7)
        ]

        # Store per-body triangulated meshes for collision sampling and camera robot-mask rasterization
        self.body_meshes: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in self.body_names]
        for rec in meta["mesh_records"]:
            mid = rec["mesh_id"]
            bi = int(rec["body_index"])
            verts = z[f"m{mid}_verts"].astype(np.float32)
            faces = z[f"m{mid}_faces"].astype(np.int32)
            self.body_meshes[bi].append((verts, faces))

        self.points = self._collision_points(arm_spacing, palm_spacing, finger_spacing)
        self.body_group = np.array([self._group(n) for n in self.body_names])

        # Effective diagonal joint inertia (link + reflected rotor inertia) for Franka Panda
        self._eff_inertia = np.array([2.1, 2.1, 1.5, 1.3, 0.28, 0.22, 0.12], dtype=float)

    # -------------------------------------------------------- gripper mapping
    def opening_from_theta(self, theta: float | np.ndarray) -> np.ndarray | float:
        th = np.clip(theta, 0.0, self.theta_max)
        val = np.interp(th, self.pad_thetas, self.pad_gaps)
        return float(val) if np.ndim(theta) == 0 else val

    def f_eff_from_theta(self, theta: float | np.ndarray) -> np.ndarray | float:
        op = self.opening_from_theta(theta)
        val = 0.5 * op - self._pad_offset
        return float(val) if np.ndim(theta) == 0 else val

    def theta_from_finger(self, finger: float | np.ndarray) -> np.ndarray:
        f = np.asarray(finger, dtype=float)
        gap = np.clip(2.0 * (f + self._pad_offset), float(self.pad_gaps[-1]), float(self.pad_gaps[0]))
        return np.interp(gap, self.pad_gaps[::-1], self.pad_thetas[::-1])

    def mass_matrix(self, q) -> np.ndarray:
        """Approximate positive-definite (7,7) joint-space inertia matrix (robot-only)."""
        J = self.jacobian(np.atleast_2d(q)[:1])[0]
        # Payload-free arm effective inertia: rotor/reflected diagonal + translational link coupling
        return np.diag(self._eff_inertia) + 1.2 * (J[:3].T @ J[:3])

    # ------------------------------------------------------------------ build
    @staticmethod
    def _group(name: str) -> int:
        if name in (
            "left_outer_finger",
            "right_outer_finger",
            "left_inner_knuckle",
            "right_inner_knuckle",
            "left_inner_finger",
            "right_inner_finger",
            "left_pad_tip",
            "right_pad_tip",
        ):
            return 2
        if name in ("panda_link8", "base_link", "left_outer_knuckle", "right_outer_knuckle"):
            return 1
        return 0

    def _collision_points(self, arm_spacing=0.016, palm_spacing=0.008, finger_spacing=0.004) -> PointSet:
        rng = np.random.default_rng(0)
        local, group, radius, body = [], [], [], []
        for bi, name in enumerate(self.body_names):
            if name in ("panda_link0", "panda_link1"):
                local.append(np.zeros((0, 3), dtype=float))
                continue
            grp = self._group(name)
            spacing = (arm_spacing, palm_spacing, finger_spacing)[grp]
            pts_body = []
            for verts, faces in self.body_meshes[bi]:
                pts_body.append(_sample_triangles(verts, faces, spacing, rng))
            if pts_body:
                pts = _voxel_downsample(np.concatenate(pts_body, axis=0), spacing)
            else:
                pts = np.zeros((0, 3), dtype=float)
            local.append(pts)
            group.append(np.full(len(pts), grp, dtype=int))
            radius.append(np.full(len(pts), 0.6 * spacing, dtype=float))
            body.append(np.full(len(pts), bi, dtype=int))
        return PointSet(
            local=local,
            group=np.concatenate(group),
            radius=np.concatenate(radius),
            body=np.concatenate(body),
        )

    # -------------------------------------------------------------- kinematics
    def full_q(self, q_arm, finger=0.04) -> np.ndarray:
        q_arm = np.atleast_2d(np.asarray(q_arm, dtype=float))
        f = np.broadcast_to(np.asarray(finger, dtype=float), (q_arm.shape[0],))
        return np.concatenate([q_arm[:, :7], f[:, None], -f[:, None]], axis=1)

    def _expand_q13(self, q: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(np.asarray(q, dtype=float))
        if q.shape[1] == 13:
            return q
        if q.shape[1] == 7:
            q = self.full_q(q, 0.04)
        f_eff = 0.5 * (q[:, 7] - q[:, 8])
        theta = self.theta_from_finger(f_eff)
        return np.concatenate([q[:, :7], theta[:, None] * self.mimic_mult[None, :]], axis=1)

    def fk(self, q):
        """q (N,9) or (N,7) or (N,13) -> body rotations (N,B,3,3) and positions (N,B,3) in world."""
        q13 = self._expand_q13(q)
        n, nb = q13.shape[0], len(self.body_names)
        R = np.empty((n, nb, 3, 3), dtype=float)
        P = np.empty((n, nb, 3), dtype=float)
        for i in range(nb):
            pi = int(self.parent[i])
            if pi < 0:
                Ri = np.broadcast_to(self.root_R, (n, 3, 3)).copy()
                Pi = np.broadcast_to(self.root_p, (n, 3)).copy()
            else:
                Rp, Pp = R[:, pi], P[:, pi]
                Ri = Rp @ self.local_R[i]
                Pi = Pp + Rp @ self.local_p[i]
            ji = int(self.joint_idx[i])
            if ji >= 0:
                Rj = axis_angle_batch(self.joint_axis[i], q13[:, ji])
                jpos = self.joint_pos[i]
                Pi = Pi + Ri @ jpos - (Ri @ Rj) @ jpos
                Ri = Ri @ Rj
            R[:, i] = Ri
            P[:, i] = Pi
        return R, P

    def site_pose(self, q, R=None, P=None):
        if R is None:
            R, P = self.fk(q)
        Rb, Pb = R[:, self.site_body], P[:, self.site_body]
        return Rb @ self.site_R, Pb + Rb @ self.site_p

    def wrist_camera_pose(self, q, convention: str = "opengl"):
        """World pose of the wrist camera from FK.
        convention='opengl' (+X right, +Y up, -Z forward) matches ReHAMProtocol geometry metadata;
        convention='opencv' (+X right, +Y down, +Z forward) matches Frame.T_wc.
        """
        R, P = self.fk(q)
        Rb, Pb = R[:, self.cam_body], P[:, self.cam_body]
        if convention == "opencv":
            return Rb @ self.cam_R_ros, Pb + Rb @ self.cam_p_ros
        return Rb @ self.cam_R_opengl, Pb + Rb @ self.cam_p_opengl

    def jacobian(self, q, R=None, P=None):
        """Geometric Jacobian (N,6,7) of the grip site w.r.t. the 7 arm joints."""
        if R is None:
            R, P = self.fk(q)
        _, ps = self.site_pose(q, R, P)
        n = R.shape[0]
        J = np.empty((n, 6, 7), dtype=float)
        for qi in range(7):
            bi = self.arm_body_of_joint[qi]
            axis = self.joint_axis[bi]
            jpos = self.joint_pos[bi]
            a = R[:, bi] @ axis
            o = P[:, bi] + R[:, bi] @ jpos
            J[:, :3, qi] = np.cross(a, ps - o)
            J[:, 3:, qi] = a
        return J

    def points_world(self, q, groups=None):
        """Collision sample points for configs q -> (N,M,3)."""
        R, P = self.fk(q)
        out = []
        for bi, pts in enumerate(self.points.local):
            if len(pts) == 0:
                continue
            out.append(P[:, bi, None, :] + np.einsum("nij,kj->nki", R[:, bi], pts))
        W = np.concatenate(out, axis=1)
        if groups is not None:
            sel = np.isin(self.points.group, groups)
            return W[:, sel]
        return W

    def points_in_body(self, q, body_index, pts_world):
        R, P = self.fk(np.atleast_2d(q))
        return (pts_world - P[0, body_index]) @ R[0, body_index]

    def gripper_geometry(self, q_arm):
        """Gripper extents in the grip-site frame measured from the collision model."""
        out = {}
        f_closed = float(self.f_eff_from_theta(self.theta_max))
        for f in (0.04, f_closed):
            qf = self.full_q(np.asarray(q_arm)[None, :7], f)
            W = self.points_world(qf)[0]
            Rs, ps = self.site_pose(qf)
            L = (W - ps[0]) @ Rs[0]
            out[f] = L
        L = out[0.04]
        g = self.points.group
        tips = np.isin(self.points.body, [i for i, n in enumerate(self.body_names) if n.endswith("_tip")])
        palm = L[g == 1]
        fing = L[g == 2]
        pads = L[tips]
        low = palm[palm[:, 2] > palm[:, 2].max() - 0.015]
        return {
            "pad_z": (float(pads[:, 2].min()), float(pads[:, 2].max())),
            "pad_y": float(np.abs(pads[:, 1]).max()),
            "finger_y": float(np.abs(fing[:, 1]).max()),
            "finger_root_z": float(fing[:, 2].min()),
            "palm_z": float(palm[:, 2].max()),
            "palm_x": float(np.abs(low[:, 0]).max()) if len(low) else float(np.abs(palm[:, 0]).max()),
            "palm_y": float(np.abs(palm[:, 1]).max()),
            "pad_inner_open": float(self.pad_inner_open),
            "finger_x_open": float(np.abs(fing[:, 0]).max()),
            "finger_x_open_tip": float(np.abs(fing[fing[:, 2] >= pads[:, 2].min(), 0]).max()),
            "tip_z": float(fing[:, 2].max()),
        }

    # --------------------------------------------------------------------- IK
    def ik(
        self,
        R_target,
        p_target,
        seeds,
        q_rest=None,
        iters=120,
        tol_p=1e-3,
        tol_r=1e-2,
        limit_margin=0.04,
        null_gain=0.1,
        finger=0.04,
    ):
        """Batched DLS IK for the grip site. Returns (q (S,7), ok (S,), err_p, err_r)."""
        q = np.array(np.atleast_2d(seeds)[:, :7], dtype=float)
        lo = self.limits[:7, 0] + limit_margin
        hi = self.limits[:7, 1] - limit_margin
        q = np.clip(q, lo, hi)
        if q_rest is None:
            q_rest = 0.5 * (lo + hi)
        R_target = np.asarray(R_target, dtype=float)
        p_target = np.asarray(p_target, dtype=float)
        lam = 0.03
        eye6 = (lam ** 2) * np.eye(6)[None]
        eye7 = np.eye(7)[None]
        for it in range(iters):
            qf = self.full_q(q, finger)
            R, P = self.fk(qf)
            Rs, ps = self.site_pose(qf, R, P)
            ep = p_target - ps
            er = rot_err(np.broadcast_to(R_target, Rs.shape), Rs)
            npn = np.linalg.norm(ep, axis=1, keepdims=True)
            nrn = np.linalg.norm(er, axis=1, keepdims=True)
            if it > 5 and np.all((npn[:, 0] < tol_p) & (nrn[:, 0] < tol_r)):
                break
            ep = ep * np.minimum(1.0, 0.08 / np.maximum(npn, 1e-9))
            er = er * np.minimum(1.0, 0.4 / np.maximum(nrn, 1e-9))
            e = np.concatenate([ep, er], axis=1)
            J = self.jacobian(qf, R, P)
            JJt = J @ np.swapaxes(J, 1, 2) + eye6
            x = np.linalg.solve(JJt, e[..., None])
            dq = (np.swapaxes(J, 1, 2) @ x)[..., 0]
            Jpinv = np.swapaxes(J, 1, 2) @ np.linalg.inv(JJt)
            Nmat = eye7 - Jpinv @ J
            dq += (Nmat @ (null_gain * (q_rest - q))[..., None])[..., 0]
            q = np.clip(q + dq, lo, hi)
        qf = self.full_q(q, finger)
        Rs, ps = self.site_pose(qf)
        err_p = np.linalg.norm(p_target - ps, axis=1)
        err_r = np.linalg.norm(rot_err(np.broadcast_to(R_target, Rs.shape), Rs), axis=1)
        ok = (err_p < tol_p * 2) & (err_r < tol_r * 2)
        return q, ok, err_p, err_r

    def solve_ik(self, R_target, p_target, q_ref, n_random=24, rng=None, q_rest=None, finger=0.04):
        rng = rng or np.random.default_rng(0)
        lo = self.limits[:7, 0] + 0.05
        hi = self.limits[:7, 1] - 0.05
        q_ref = np.asarray(q_ref, dtype=float)[:7]
        seeds = [q_ref]
        noise = rng.normal(0.0, 0.35, (n_random // 2, 7))
        seeds += list(np.clip(q_ref + noise, lo, hi))
        seeds += list(rng.uniform(lo, hi, (n_random - n_random // 2, 7)))
        q, ok, _, _ = self.ik(
            R_target,
            p_target,
            np.array(seeds),
            q_rest=q_ref if q_rest is None else q_rest,
            finger=finger,
        )
        sols = q[ok]
        if len(sols) == 0:
            return np.zeros((0, 7))
        d = np.abs(sols - q_ref).max(axis=1)
        sols = sols[np.argsort(d)]
        keep = []
        for s in sols:
            if all(np.abs(s - k).max() > 0.05 for k in keep):
                keep.append(s)
        return np.array(keep)


class DroidSelfCollisionCheck:
    """Fast robot-only self-collision detector across non-adjacent link/gripper meshes."""

    def __init__(self, rm: DroidRobotModel, spacing: float = 0.012):
        self.rm = rm
        rng = np.random.default_rng(7)
        self.samples: dict[int, np.ndarray] = {}
        self.bound_center: dict[int, np.ndarray] = {}
        self.bound_radius: dict[int, float] = {}

        # Sample all bodies including panda_link0 and panda_link1 for self-collision
        for bi, meshes in enumerate(rm.body_meshes):
            if not meshes:
                continue
            pts = np.concatenate([_sample_triangles(v, f, spacing, rng) for v, f in meshes], axis=0)
            pts = _voxel_downsample(pts, spacing)
            c = 0.5 * (pts.min(0) + pts.max(0))
            r = float(np.linalg.norm(pts - c, axis=1).max()) + 0.5 * spacing
            self.samples[bi] = pts
            self.bound_center[bi] = c
            self.bound_radius[bi] = r

        # Build guarded non-adjacent pairs: arm links vs distant arm links & gripper bodies
        gripper_set = {
            i for i, n in enumerate(rm.body_names)
            if n not in ("panda_link0", "panda_link1", "panda_link2", "panda_link3",
                         "panda_link4", "panda_link5", "panda_link6", "panda_link7")
        }
        arm_chain = [rm.body_names.index(f"panda_link{k}") for k in range(8)]
        cand_pairs = []
        for idx_a, ba in enumerate(arm_chain):
            if ba not in self.samples:
                continue
            for idx_b in range(idx_a + 2, len(arm_chain)):
                bb = arm_chain[idx_b]
                if bb in self.samples:
                    cand_pairs.append((ba, bb))
            # Arm links 0..5 vs gripper bodies (link6/link7 are adjacent to panda_link8/base_link)
            if idx_a <= 5:
                for gb in sorted(gripper_set):
                    if gb in self.samples:
                        cand_pairs.append((ba, gb))

        # Verify at home config that every guarded pair has generous nominal clearance (> 15 mm)
        R0, P0 = rm.fk(rm.full_q(rm.init_q7[None, :], 0.04))
        self.pairs: list[tuple[int, int]] = []
        for ba, bb in cand_pairs:
            pa = P0[0, ba] + self.samples[ba] @ R0[0, ba].T
            pb = P0[0, bb] + self.samples[bb] @ R0[0, bb].T
            d_min = float(cKDTree(pa).query(pb, k=1)[0].min())
            if d_min > 0.015:
                self.pairs.append((ba, bb))

    def check(self, q) -> str | None:
        R, P = self.rm.fk(np.atleast_2d(q)[:1])
        R0, P0 = R[0], P[0]
        world_pts: dict[int, np.ndarray] = {}
        trees: dict[int, cKDTree] = {}
        for ba, bb in self.pairs:
            ca = P0[ba] + R0[ba] @ self.bound_center[ba]
            cb = P0[bb] + R0[bb] @ self.bound_center[bb]
            if np.linalg.norm(ca - cb) > self.bound_radius[ba] + self.bound_radius[bb] + 0.004:
                continue
            if ba not in world_pts:
                world_pts[ba] = P0[ba] + self.samples[ba] @ R0[ba].T
            if ba not in trees:
                trees[ba] = cKDTree(world_pts[ba])
            if bb not in world_pts:
                world_pts[bb] = P0[bb] + self.samples[bb] @ R0[bb].T
            d_min = float(trees[ba].query(world_pts[bb], k=1)[0].min())
            if d_min < 0.004:
                return "robot_self_collision"
        return None


ROLLOUT = {"lam": 0.015, "null_gain": 0.2, "stride": 6, "key_iters": 4, "iters": 6, "limit_margin": 0.02}


def dls_joint_target(
    rm: DroidRobotModel,
    q_cur7: np.ndarray,
    R_goal: np.ndarray,
    p_goal: np.ndarray,
    posture7: np.ndarray,
    lam: float = 0.025,
    null_gain: float = 0.25,
    iters: int = 2,
) -> np.ndarray:
    """Deterministic joint-position command mapping a local (R_goal, p_goal, posture) command to q_cmd (7,).

    Shared by DroidSimRobot.step() and DroidControllerModel.predict_joint_step() so contact preview and
    brake-posture projection match the real command sent to DroidJointPositionActionCfg.
    """
    lim = rm.limits[:7]
    q = np.asarray(q_cur7, dtype=float)[:7].copy()
    post = np.clip(np.asarray(posture7, dtype=float)[:7], lim[:, 0] + 0.002, lim[:, 1] - 0.002)
    eye6 = (lam ** 2) * np.eye(6)
    eye7 = np.eye(7)
    for k in range(iters):
        qf = rm.full_q(q[None, :], 0.04)
        Rb, Pb = rm.fk(qf)
        Rs, ps = rm.site_pose(qf, Rb, Pb)
        ep = np.asarray(p_goal, dtype=float) - ps[0]
        er = rot_err(np.asarray(R_goal, dtype=float), Rs[0])
        ep_n = float(np.linalg.norm(ep))
        er_n = float(np.linalg.norm(er))
        if ep_n > 0.08:
            ep = ep * (0.08 / ep_n)
        if er_n > 0.4:
            er = er * (0.4 / er_n)
        J = rm.jacobian(qf, Rb, Pb)[0]
        JJt = J @ J.T
        Jp = J.T @ np.linalg.inv(JJt + eye6)
        dq = Jp @ np.concatenate([ep, er])
        if k == 0:
            J_pinv = J.T @ np.linalg.inv(JJt + 1e-6 * np.eye(6))
            dq = dq + (eye7 - J_pinv @ J) @ (null_gain * (post - q))
        dq_max = float(np.abs(dq).max())
        if dq_max > 0.35:
            dq = dq * (0.35 / dq_max)
        q = np.clip(q + dq, lim[:, 0] + 0.001, lim[:, 1] - 0.001)
    return q


class DroidControllerModel:
    """15 Hz joint-PD controller model (kp_q=400, kd_q=80, dt=1/15 s) for DROID."""

    def __init__(
        self,
        rm: DroidRobotModel,
        kp_q: float = JOINT_STIFFNESS,
        kd_q: float = 80.0,
        dt: float = 1.0 / 15.0,
        cfg: dict = ROLLOUT,
        lam: float = 0.025,
        null_gain: float = 0.25,
    ):
        self.rm = rm
        self.kp_q = float(kp_q)
        self.kd_q = float(kd_q)
        self.dt = float(dt)
        self.tau_lead = self.kd_q / self.kp_q  # 0.20 s velocity lead for joint PD tracking
        self.cfg = cfg
        self.lam = float(lam)
        self.null_gain = float(null_gain)

        # Effective Cartesian equivalents used by ContactDetector
        self.kp = 150.0
        self.kd = 2.0 * np.sqrt(self.kp)
        self.kp_null = 10.0
        self.kd_null = 2.0 * np.sqrt(self.kp_null)

        lim = rm.limits[:7]
        self.lo = lim[:, 0] + cfg["limit_margin"]
        self.hi = lim[:, 1] - cfg["limit_margin"]

        # Precompute exact 1-step joint-PD state transition matrices expm([[0, 1], [-kp/m_j, -kd/m_j]] * dt)
        # For held command q_cmd: error e_j = q_j - q_cmd_j satisfies e_j'' + (kd/m_j) e_j' + (kp/m_j) e_j = 0
        self._phi_ee = np.empty(7, dtype=float)
        self._phi_ev = np.empty(7, dtype=float)
        self._phi_ve = np.empty(7, dtype=float)
        self._phi_vv = np.empty(7, dtype=float)
        for j in range(7):
            mj = float(rm._eff_inertia[j])
            Fj = np.array([[0.0, 1.0], [-self.kp_q / mj, -self.kd_q / mj]], dtype=float)
            Mexp = expm(Fj * self.dt)
            self._phi_ee[j] = Mexp[0, 0]
            self._phi_ev[j] = Mexp[0, 1]
            self._phi_ve[j] = Mexp[1, 0]
            self._phi_vv[j] = Mexp[1, 1]

    def predict_joint_step(self, q7: np.ndarray, qd7: np.ndarray, q_cmd7: np.ndarray,
                           tau_load: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Integrate around the static equilibrium of the applied PD target and opposing load torque."""
        equilibrium = q_cmd7 if tau_load is None else q_cmd7 - tau_load / self.kp_q
        e0 = q7 - equilibrium
        e1 = self._phi_ee * e0 + self._phi_ev * qd7
        qd1 = self._phi_ve * e0 + self._phi_vv * qd7
        lim = self.rm.limits[:7]
        q1 = np.clip(equilibrium + e1, lim[:, 0], lim[:, 1])
        return q1, qd1

    def coupling(self, q):
        """Task-space coupling matrix A (6,6) and grip-site Jacobian J (6,7) at configuration q."""
        J = self.rm.jacobian(np.asarray(q, float)[None])[0]
        JJt = J @ J.T
        A = JJt @ np.linalg.inv(JJt + (self.lam ** 2) * np.eye(6))
        return A, J

    def predict(self, A, e, v):
        """Task-space 1-step state (e, v) for ContactDetector."""
        F = np.block([[np.zeros((6, 6)), np.eye(6)], [-self.kp * A, -self.kd * A]])
        z = expm(F * self.dt) @ np.r_[e, v]
        return z[:6], z[6:]

    def joint_feedforward(self, q_mid: np.ndarray, qd_step: np.ndarray, qdd_step: np.ndarray) -> np.ndarray:
        """Joint-PD inverse command for tracking timed path (q_mid, qd_step, qdd_step) over one step."""
        lim = self.rm.limits[:7]
        q_ff = q_mid + (self.kd_q * qd_step + self.rm._eff_inertia * qdd_step) / self.kp_q
        return np.clip(q_ff, lim[:, 0] + 0.002, lim[:, 1] - 0.002)

    def _dls(self, Q, R, P, Qref, lo, hi):
        rm, c = self.rm, self.cfg
        qf = rm.full_q(Q)
        Rb, Pb = rm.fk(qf)
        Rs, ps = rm.site_pose(qf, Rb, Pb)
        ep, er = P - ps, rot_err(R, Rs)
        ep = ep * np.minimum(1.0, 0.08 / np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-9))
        er = er * np.minimum(1.0, 0.4 / np.maximum(np.linalg.norm(er, axis=1, keepdims=True), 1e-9))
        J = rm.jacobian(qf, Rb, Pb)
        JJt = J @ np.swapaxes(J, 1, 2)
        Jp = np.swapaxes(J, 1, 2) @ np.linalg.inv(JJt + c["lam"] ** 2 * np.eye(6))
        J_pinv = np.swapaxes(J, 1, 2) @ np.linalg.inv(JJt + 1e-6 * np.eye(6))
        dq = (Jp @ np.concatenate([ep, er], 1)[..., None])[..., 0]
        dq += ((np.eye(7) - J_pinv @ J) @ (c["null_gain"] * (Qref - Q))[..., None])[..., 0]
        return np.clip(Q + dq, lo, hi)

    def rollout(self, q0, R, p, q_ref):
        """Joint configurations along the pose path (N,7), plus (err_p, err_r)."""
        c, N = self.cfg, len(p)
        keys = np.unique(np.r_[np.arange(0, N, c["stride"]), N - 1])
        q0_7 = np.asarray(q0, float)[:7]
        lim = self.rm.limits[:7]
        lo = np.minimum(self.lo, np.maximum(lim[:, 0] + 0.001, q0_7 - 1e-4))
        hi = np.maximum(self.hi, np.minimum(lim[:, 1] - 0.001, q0_7 + 1e-4))
        q = np.clip(q0_7, lo, hi)[None]
        Qk = []
        for k in keys:
            for _ in range(c["key_iters"]):
                q = self._dls(q, R[k:k + 1], p[k:k + 1], q_ref[k:k + 1], lo, hi)
            Qk.append(q[0])
        Qk = np.array(Qk)
        Q = np.stack([np.interp(np.arange(N), keys, Qk[:, j]) for j in range(7)], 1)
        for _ in range(c["iters"]):
            Q = self._dls(Q, R, p, q_ref, lo, hi)
        Rs, ps = self.rm.site_pose(self.rm.full_q(Q))
        return Q, np.linalg.norm(p - ps, axis=1), np.linalg.norm(rot_err(R, Rs), axis=1)
