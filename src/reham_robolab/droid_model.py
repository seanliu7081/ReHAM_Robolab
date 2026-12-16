"""Robot-only kinematic, collision, self-collision, and joint-PD controller models for DROID.

Extracted exclusively from the robot's own USD asset (Franka Panda 7-DOF + Robotiq 2F-85
parallel-jaw linkage + fixed wrist camera mount). Never reads scene state or object poses.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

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

    def points_world(self, q, groups=None, fk=None):
        """Collision sample points for configs q -> (N,M,3). `fk` (v9 F7, DECISIONS D34): self.fk(q) when the caller
        already has it (TRACE's arm check with F7 on shares one FK between these points and its self term)."""
        R, P = self.fk(q) if fk is None else fk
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


class SelfDistance(NamedTuple):
    """Self clearance over DroidSelfCollisionCheck.pairs (v9 F7/F9 utilities; robot model + joint encoders only).

    d is capped: d == min(true minimum, cap). pair is (ia, ib) as stored in DroidSelfCollisionCheck.pairs (indices of
    rm.body_names), None iff d == cap. pa / pb are the witness samples (world frame) on bodies ia / ib (None with pair).
    Compare fields, not whole tuples (pa / pb are arrays)."""
    d: float
    pair: tuple[int, int] | None
    pa: np.ndarray | None
    pb: np.ndarray | None


class SelfClearance(NamedTuple):
    """One state's self clearance from one FK (DroidSelfCollisionCheck.clearance): d12 == distance(q, cap), fine ==
    fine_distance(q) and pairs == fine_pairs(q, window) (None when no window was asked)."""
    d12: SelfDistance
    fine: SelfDistance
    pairs: list | None


class _FineBody(NamedTuple):
    pts: np.ndarray          # (n, 3) body-frame fine samples
    tree: cKDTree
    label: np.ndarray        # (n,) grid cluster of each sample
    center: np.ndarray       # (m, 3) cluster centres (bounding-box centres), body frame
    radius: np.ndarray       # (m,) max distance of a cluster's samples from its centre (+1e-9)
    center_tree: cKDTree
    radius_max: float


def _grid_clusters(pts: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group points by a cubic grid cell (deterministic, no RNG): per point its cluster label, per cluster the
    bounding-box centre and the radius that encloses its points."""
    keys = np.floor(pts / cell).astype(np.int64)
    _, label = np.unique(keys, axis=0, return_inverse=True)
    label = np.asarray(label).reshape(-1)
    m = int(label.max()) + 1
    lo = np.full((m, 3), np.inf)
    hi = np.full((m, 3), -np.inf)
    np.minimum.at(lo, label, pts)
    np.maximum.at(hi, label, pts)
    center = 0.5 * (lo + hi)
    radius = np.zeros(m)
    np.maximum.at(radius, label, np.linalg.norm(pts - center[label], axis=1))
    return label, center, radius + 1e-9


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

    # ------------------------------------------------- v9 F7/F9 self-distance utilities (PLAN 1.1)
    # Pure additions: __init__ and check() above are unchanged. The caches below (pair arrays, body-frame KD trees of
    # the 12 mm samples, per-body fine samples and trees) are built on the first call of one of these methods and
    # depend only on the body index (and the fine spacing). No logging, no config reads, no draw from __init__'s rng.
    # Same pairs and samples as check(): for any cap > 0.004, distance(q, cap).d < 0.004 iff check(q) is not None.

    def _sd_cache_get(self) -> dict:
        c = getattr(self, "_sd_cache", None)
        if c is None:
            pa = np.array([a for a, _ in self.pairs], dtype=np.int64)
            pb = np.array([b for _, b in self.pairs], dtype=np.int64)
            c = self._sd_cache = {
                "pa": pa,
                "pb": pb,
                "ca": np.array([self.bound_center[int(a)] for a in pa], dtype=float).reshape(-1, 3),
                "cb": np.array([self.bound_center[int(b)] for b in pb], dtype=float).reshape(-1, 3),
                "rsum": np.array([self.bound_radius[a] + self.bound_radius[b] for a, b in self.pairs], dtype=float),
                "trees": {},
                "fine": {},
                "cull": {},
            }
        return c

    def _sd_tree(self, b: int) -> cKDTree:
        trees = self._sd_cache_get()["trees"]
        tree = trees.get(b)
        if tree is None:
            tree = trees[b] = cKDTree(self.samples[b])
        return tree

    _FINE_CELL = 0.024  # m: cluster cell of the fine samples (a speed-only cull; results do not depend on it)
    _CULL_CELL = 0.06  # m: cluster cell of the 12 mm samples in distance_many (speed-only cull, same results)

    def _cull_body(self, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Grid clusters of body b's 12 mm samples (body frame, no RNG), cached per body, as (order, starts, centre,
        radius): the samples of cluster j are self.samples[b][order[starts[j]:starts[j + 1]]] (ascending index)."""
        cull = self._sd_cache_get()["cull"]
        hit = cull.get(int(b))
        if hit is None:
            label, center, radius = _grid_clusters(self.samples[b], self._CULL_CELL)
            order = np.argsort(label, kind="stable")
            starts = np.r_[0, np.cumsum(np.bincount(label, minlength=len(center)))]
            hit = cull[int(b)] = (order, starts, center, radius)
        return hit

    def _fine_body(self, b: int, spacing: float) -> _FineBody:
        """Body b's fine surface samples (body frame) and their KD tree: the calibrated sampler of PLAN 1.1, built on
        first use from a fresh np.random.default_rng(7) for this body alone, so the samples never depend on which
        bodies were refined before. Also a grid clustering of the samples (no RNG) for the exact cluster cull."""
        fine = self._sd_cache_get()["fine"]
        key = (int(b), float(spacing))
        hit = fine.get(key)
        if hit is None:
            rng = np.random.default_rng(7)
            pts = _voxel_downsample(
                np.concatenate([_sample_triangles(v, f, spacing, rng) for v, f in self.rm.body_meshes[b]], axis=0),
                spacing,
            )
            label, center, radius = _grid_clusters(pts, self._FINE_CELL)
            hit = fine[key] = _FineBody(pts, cKDTree(pts), label, center, radius, cKDTree(center), float(radius.max()))
        return hit

    def _sphere_lower_bounds(self, R0: np.ndarray, P0: np.ndarray) -> np.ndarray:
        """Per pair: |c_a - c_b| - (r_a + r_b) of the 12 mm bounding spheres in the world frame (<= true distance)."""
        c = self._sd_cache_get()
        ca = P0[c["pa"]] + np.einsum("kij,kj->ki", R0[c["pa"]], c["ca"])
        cb = P0[c["pb"]] + np.einsum("kij,kj->ki", R0[c["pb"]], c["cb"])
        return np.linalg.norm(ca - cb, axis=1) - c["rsum"]

    def _distance_fk(self, R0: np.ndarray, P0: np.ndarray, cap: float, bound: float | None = None) -> SelfDistance:
        """distance() from the state's FK rows. `bound` (DECISIONS D34): a value known to exceed the true distance (the
        search starts there instead of at cap; pairs and samples that cannot beat it are skipped). The minimum, its
        pair and its witness samples are those of the search from cap: the first minimum in bound order and sample
        order is kept either way, and every per-sample value is computed as before. If nothing beats `bound` (it was
        not above the true value), the search from cap runs."""
        if bound is not None and bound < cap:
            st = self._distance_fk(R0, P0, bound)
            if st.pair is not None:
                return st
        lb = self._sphere_lower_bounds(R0, P0)
        best, arg = float(cap), None
        for k in np.argsort(lb, kind="stable"):
            if lb[k] >= best:
                break
            a, b = self.pairs[k]
            loc = (P0[b] - P0[a] + self.samples[b] @ R0[b].T) @ R0[a]  # b's samples in a's body frame
            near = np.flatnonzero(np.linalg.norm(loc - self.bound_center[a], axis=1) < self.bound_radius[a] + best)
            if not len(near):
                continue
            dd, ii = self._sd_tree(a).query(loc[near], k=1, distance_upper_bound=best)
            i = int(np.argmin(dd))
            if dd[i] < best:
                best, arg = float(dd[i]), (int(k), int(ii[i]), int(near[i]))
        if arg is None:
            return SelfDistance(float(cap), None, None, None)
        k, ia, ib = arg
        a, b = self.pairs[k]
        return SelfDistance(best, (a, b), P0[a] + R0[a] @ self.samples[a][ia], P0[b] + R0[b] @ self.samples[b][ib])

    def distance(self, q, cap: float = 0.06) -> SelfDistance:
        """Minimum sample-pair distance over self.pairs, capped: d == min(true, cap). q has check()'s layout
        ([q7, f_eff, -f_eff], i.e. rb.q()). Sphere lower bound per pair, pairs in bound order, body-frame KD trees,
        early exit once the bound reaches the best distance."""
        R, P = self.rm.fk(np.atleast_2d(np.asarray(q, dtype=float))[:1])
        return self._distance_fk(R[0], P[0], cap)

    def distance_many(self, Q, cap: float) -> tuple[np.ndarray, np.ndarray]:
        """Q (K, 9) -> (K,) distances capped at cap (element k == min(distance(Q[k]).d, cap)) and (K,) the index into
        self.pairs of the closest pair, -1 where nothing is closer than cap. Batched FK, then distance_many_fk."""
        Q = np.atleast_2d(np.asarray(Q, dtype=float))
        if len(Q) == 0 or not self.pairs:
            return np.full(len(Q), float(cap)), np.full(len(Q), -1, dtype=np.int64)
        R, P = self.rm.fk(Q)
        return self.distance_many_fk(R, P, cap)

    def distance_many_fk(self, R: np.ndarray, P: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray]:
        """distance_many from the rows' FK (R, P) = rm.fk(Q) (DECISIONS D34: the TRACE self term reuses one FK per
        rollout). Sphere bounds; pairs in ascending order of their smallest bound, each pair vectorised over the rows
        it can still improve. Per pair and row, a cluster of b's samples (grid cell _CULL_CELL) is culled before its
        samples are transformed when the nearest of a's samples to its centre is not closer than its radius plus the
        row's running distance (no sample of it can then be closer than that distance). Speed only: every kept sample
        is transformed and queried exactly as by the full scan (per-sample arithmetic, independent of the batch), and
        a culled sample could not lower its row's minimum, so the values and pair indices are those of the full
        scan."""
        n = len(R)
        d = np.full(n, float(cap))
        idx = np.full(n, -1, dtype=np.int64)
        if n == 0 or not self.pairs:
            return d, idx
        c = self._sd_cache_get()
        ca = P[:, c["pa"]] + np.einsum("nkij,kj->nki", R[:, c["pa"]], c["ca"])
        cb = P[:, c["pb"]] + np.einsum("nkij,kj->nki", R[:, c["pb"]], c["cb"])
        lb = np.linalg.norm(ca - cb, axis=2) - c["rsum"][None]
        cand = lb < float(cap)
        ks = np.flatnonzero(cand.any(axis=0))
        ks = ks[np.argsort(np.where(cand[:, ks], lb[:, ks], np.inf).min(axis=0), kind="stable")]
        for k in ks:
            rows = np.flatnonzero(cand[:, k] & (lb[:, k] < d))
            if not len(rows):
                continue
            a, b = self.pairs[k]
            order, starts, cen_b, rad_b = self._cull_body(b)
            Ra, Rb, off, bound = R[rows, a], R[rows, b], P[rows, b] - P[rows, a], d[rows]
            # b's cluster centres in a's body frame per row (cull arithmetic only). A cluster is kept while a's
            # bounding sphere and then the nearest of a's samples to its centre lie closer than its radius plus the
            # row's bound (+1e-9 for rounding): a culled cluster holds no sample closer to a's samples than that bound
            tree = self._sd_tree(a)
            cl = (np.tensordot(np.matmul(Ra.transpose(0, 2, 1), Rb), cen_b, axes=([2], [1])).transpose(0, 2, 1)
                  + np.matmul(off[:, None, :], Ra))                  # Ra^T (Rb c + off), (rows, clusters, 3)
            lim = rad_b[None] + bound[:, None] + 1e-9
            rr_c, jj = np.nonzero(np.linalg.norm(cl - self.bound_center[a], axis=2) - self.bound_radius[a] < lim)
            if not len(rr_c):
                continue
            dc, _ = tree.query(cl[rr_c, jj], k=1, distance_upper_bound=float(lim.max()))
            hit = dc < lim[rr_c, jj]
            rr_c, jj = rr_c[hit], jj[hit]
            if not len(rr_c):
                continue
            cnt = starts[jj + 1] - starts[jj]
            rr = np.repeat(rr_c, cnt)
            mm = order[np.repeat(starts[jj] - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(int(cnt.sum()))]
            world_b = np.einsum("nij,nj->ni", Rb[rr], self.samples[b][mm]) + off[rr]
            loc = np.einsum("ni,nij->nj", world_b, Ra[rr])  # b's kept samples in a's body frame, per (row, sample)
            dd, _ = tree.query(loc, k=1, distance_upper_bound=float(bound.max()))
            vmin = np.full(len(rows), np.inf)
            np.minimum.at(vmin, rr, dd)
            better = vmin < bound
            d[rows[better]] = vmin[better]
            idx[rows[better]] = k
        return d, idx

    def _fine_scan_fk(self, R0, P0, st: SelfDistance, slack: float, spacing: float, cap: float,
                      window: float) -> list[SelfDistance]:
        """The calibrated fine metric (PLAN 1.1). Refined pairs: every pair whose 12 mm bounding-sphere lower bound is
        below st.d + slack, where st = the d12 distance of this state (any cap above st.d: the value and pair are the
        same). Pairs are visited in pair order; a pair is appended with its exact fine minimum and witness when that
        minimum is below the running minimum + window (window 0: strict improvements only, as the calibration
        prototype did). The running minimum starts just above the distance of the fine samples nearest to st's witness
        samples (an actual fine sample pair of a refined pair, so never below the fine minimum), and the fine samples
        of b are culled by grid clusters before the per-point filter: both are speed-only, the values and witnesses
        are those of the full scan."""
        if st.pair is None or st.d >= cap:
            return []
        lb = self._sphere_lower_bounds(R0, P0)
        a0, b0 = st.pair
        fa, fb = self._fine_body(a0, spacing), self._fine_body(b0, spacing)
        _, ia = fa.tree.query(R0[a0].T @ (st.pa - P0[a0]))
        _, ib = fb.tree.query(R0[b0].T @ (st.pb - P0[b0]))
        upper = float(np.linalg.norm(P0[a0] + R0[a0] @ fa.pts[ia] - P0[b0] - R0[b0] @ fb.pts[ib]))
        best, found = min(float(cap), upper * (1.0 + 1e-9) + 1e-12), []
        for k in np.flatnonzero(lb < st.d + slack):
            bound = best + window
            if lb[k] >= bound:
                continue
            a, b = self.pairs[k]
            fa, fb = self._fine_body(a, spacing), self._fine_body(b, spacing)
            ca, ra = self.bound_center[a], self.bound_radius[a]
            centers = (P0[b] - P0[a] + fb.center @ R0[b].T) @ R0[a]  # b's cluster centres in a's body frame
            keep = np.linalg.norm(centers - ca, axis=1) - fb.radius < ra + bound + 1e-9
            if keep.any():
                reach = fb.radius + fa.radius_max + bound + 1e-9
                dc, _ = fa.center_tree.query(centers, k=1, distance_upper_bound=float(reach.max()) + 1e-6)
                keep &= dc < reach
            if not keep.any():
                continue
            idx = np.flatnonzero(keep[fb.label])
            loc = (P0[b] - P0[a] + fb.pts[idx] @ R0[b].T) @ R0[a]
            sel = np.linalg.norm(loc - ca, axis=1) < ra + bound
            near = idx[sel]
            if not len(near):
                continue
            dd, ii = fa.tree.query(loc[sel], k=1, distance_upper_bound=bound)
            j = int(np.argmin(dd))
            if dd[j] < bound:
                v = float(dd[j])
                found.append(SelfDistance(v, (a, b), P0[a] + R0[a] @ fa.pts[ii[j]], P0[b] + R0[b] @ fb.pts[near[j]]))
                best = min(best, v)
        return found

    @staticmethod
    def _fine_min(found: list[SelfDistance], cap: float) -> SelfDistance:
        out = None
        for sd in found:
            if sd.d < cap and (out is None or sd.d < out.d):
                out = sd
        return out if out is not None else SelfDistance(float(cap), None, None, None)

    @staticmethod
    def _fine_window(found: list[SelfDistance], cap: float, window: float) -> list[SelfDistance]:
        kept = [sd for sd in found if sd.d < cap]
        if not kept:
            return []
        fmin = min(sd.d for sd in kept)
        return sorted((sd for sd in kept if sd.d <= fmin + window), key=lambda sd: sd.d)

    def fine_distance(self, q, slack: float = 0.0045, spacing: float = 0.003, cap: float = 0.03) -> SelfDistance:
        """Fine (3 mm samples) self clearance with its witness pair and points, over the pairs whose 12 mm
        bounding-sphere lower bound is below distance(q, cap).d + slack (that bound never exceeds the true distance,
        so the true closest pair is always refined). (cap, None, None, None) when d12 >= cap or nothing is closer."""
        R, P = self.rm.fk(np.atleast_2d(np.asarray(q, dtype=float))[:1])
        st = self._distance_fk(R[0], P[0], cap)
        return self._fine_min(self._fine_scan_fk(R[0], P[0], st, slack, spacing, cap, 0.0), cap)

    def fine_distance_fk(self, R0: np.ndarray, P0: np.ndarray, slack: float = 0.0045, spacing: float = 0.003,
                         cap: float = 0.03, d12: float | None = None) -> SelfDistance:
        """fine_distance(q) from the state's FK row (R0, P0) = (R[0], P[0]) of rm.fk(q) (DECISIONS D34: the TRACE
        self term computes one FK per rollout and passes its rows; rm.fk's rows do not depend on the batch). `d12`:
        the caller's distance_many value of this state when it is below cap (any rounding of the same minimum): the
        d12 search then starts just above it (_distance_fk's `bound`). Same value, pair and witness as
        fine_distance(q)."""
        bound = None if d12 is None or not d12 < cap else float(d12) * (1.0 + 1e-9) + 1e-12
        st = self._distance_fk(R0, P0, cap, bound)
        return self._fine_min(self._fine_scan_fk(R0, P0, st, slack, spacing, cap, 0.0), cap)

    def fine_pairs(self, q, window: float = 0.001, slack: float = 0.0045, cap: float = 0.03,
                   spacing: float = 0.003) -> list[SelfDistance]:
        """Every refined pair whose own fine minimum is within `window` of the fine minimum (and below cap), each with
        its witness points, ascending; element 0 is fine_distance(q) (same pair rule, samples and value)."""
        R, P = self.rm.fk(np.atleast_2d(np.asarray(q, dtype=float))[:1])
        st = self._distance_fk(R[0], P[0], cap)
        return self._fine_window(self._fine_scan_fk(R[0], P[0], st, slack, spacing, cap, window), cap, window)

    def clearance(self, q, cap: float = 0.06, window: float | None = None, slack: float = 0.0045,
                  spacing: float = 0.003, fine_cap: float = 0.03, d12: SelfDistance | None = None) -> SelfClearance:
        """distance(q, cap), fine_distance(q, slack, spacing, fine_cap) and, when window is given,
        fine_pairs(q, window, slack, fine_cap, spacing), from one FK and one d12 evaluation (F7's in-zone steps judge
        three states per step). Same values as the three calls. `d12`: the caller's own distance(q, c) of this same q,
        with c >= max(cap, fine_cap), reused instead of recomputed."""
        R, P = self.rm.fk(np.atleast_2d(np.asarray(q, dtype=float))[:1])
        R0, P0 = R[0], P[0]
        if d12 is None or (d12.pair is None and d12.d < max(float(cap), float(fine_cap))):
            d12 = self._distance_fk(R0, P0, max(float(cap), float(fine_cap)))
        elif d12.d >= max(float(cap), float(fine_cap)):
            d12 = SelfDistance(max(float(cap), float(fine_cap)), None, None, None)
        st = d12 if d12.d < fine_cap else SelfDistance(float(fine_cap), None, None, None)
        found = self._fine_scan_fk(R0, P0, st, slack, spacing, fine_cap, 0.0 if window is None else float(window))
        if d12.d >= cap:
            d12 = SelfDistance(float(cap), None, None, None)
        return SelfClearance(d12, self._fine_min(found, fine_cap),
                             None if window is None else self._fine_window(found, fine_cap, float(window)))

    def pair_name(self, pair) -> str | None:
        """'panda_link1-panda_link5' for a pair (ia, ib) of body indices (or an index into self.pairs); None for None
        or -1."""
        if pair is None:
            return None
        if isinstance(pair, (int, np.integer)):
            if int(pair) < 0:
                return None
            pair = self.pairs[int(pair)]
        a, b = pair
        names = self.rm.body_names
        return f"{names[int(a)]}-{names[int(b)]}"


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
