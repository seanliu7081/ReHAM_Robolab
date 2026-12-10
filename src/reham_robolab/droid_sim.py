"""Policy-side RoboLab DROID interface: the ONLY object the harness uses to touch the simulator.

Allowed run-time inputs (strictly real-robot-equivalent):
  * Calibrated upright RGB-D images from over_shoulder_left_camera ("external_left"),
    over_shoulder_right_camera ("external_right"), and wrist_cam ("wrist");
  * Robot-only silhouette mask computed from DroidRobotModel's own USD meshes at the
    measured joint state + depth consistency (never scene segmentation);
  * Measured arm/gripper joint positions, velocities, and applied joint torques.

Task predicates, object ground-truth poses, contact sensors, and subtask scores are NEVER
read here; the benchmark evaluation runner owns those strictly for scoring and logging.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch

from .droid_model import JOINT_STIFFNESS, LOAD_TORQUE_LIMIT, DroidRobotModel, _sample_triangles, _voxel_downsample, dls_joint_target
from .geometry import quat_wxyz_to_mat
from . import config
LEFT_CAMERA = "external_left"
RIGHT_CAMERA = "external_right"
WRIST_CAMERA = "wrist"
HEAD_CAMERA = LEFT_CAMERA
ALL_CAMERAS = (LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA)
CONTROL_HZ = 15.0

ROBOLAB_CAMERA_MAP = {
    LEFT_CAMERA: "over_shoulder_left_camera",
    RIGHT_CAMERA: "over_shoulder_right_camera",
    WRIST_CAMERA: "wrist_cam",
}


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _quat_isaaclab_to_wxyz(q, uses_xyzw: bool) -> np.ndarray:
    arr = _to_numpy(q).astype(float)
    if uses_xyzw:
        return np.concatenate([arr[..., 3:4], arr[..., :3]], axis=-1)
    return arr


def _opencv_pose_from_mount(offset):
    """Convert a public RoboLab env-root mount (authored WXYZ) to optical axes."""
    transform = np.eye(4)
    transform[:3, 3] = np.asarray(offset.pos)
    transform[:3, :3] = quat_wxyz_to_mat(offset.rot)
    if offset.convention == "opengl":
        transform[:3, :3] = transform[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    elif offset.convention != "ros":
        raise ValueError(f"Unsupported static camera convention: {offset.convention}")
    return transform


def external_camera_poses():
    """Fixed environment-local calibration from the authored DROID shoulder mounts."""
    from robolab.variations.camera import OverShoulderLeftCameraCfg, OverShoulderRightCameraCfg

    return {
        LEFT_CAMERA: _opencv_pose_from_mount(OverShoulderLeftCameraCfg().over_shoulder_left_camera.offset),
        RIGHT_CAMERA: _opencv_pose_from_mount(OverShoulderRightCameraCfg().over_shoulder_right_camera.offset),
    }


@dataclass
class Frame:
    name: str
    rgb: np.ndarray          # (H,W,3) uint8, row 0 = top of image
    depth: np.ndarray        # (H,W) float32 metric z-depth along optical axis
    K: np.ndarray            # (3,3) pinhole intrinsics (pixel centers at i+0.5)
    T_wc: np.ndarray         # (4,4) camera->world, OpenCV axes (x right, y down, z forward)
    robot_mask: np.ndarray   # (H,W) bool
    step: int
    q: np.ndarray            # (9,) robot joint state at capture
    meta: dict = field(default_factory=dict)

    def project(self, pts):
        """World points (N,3) -> pixel edge coords (N,2) float, camera z (N,)."""
        R, t = self.T_wc[:3, :3], self.T_wc[:3, 3]
        pc = (np.asarray(pts, float) - t) @ R
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * pc[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]
        return np.stack([u, v], axis=1), z

    def backproject(self, mask=None, stride=1):
        """Pixels (optionally masked) -> world points (N,3) and their (row, col)."""
        H, W = self.depth.shape
        rows, cols = np.mgrid[0:H:stride, 0:W:stride]
        sel = np.ones(rows.shape, bool) if mask is None else mask[::stride, ::stride]
        edge = self.meta.get("edge_mask")
        if edge is not None:
            sel = sel & (~edge[::stride, ::stride])
        d = self.depth[::stride, ::stride]
        sel = sel & np.isfinite(d) & (d > 0.02) & (d < 5.0)
        r, c, z = rows[sel], cols[sel], d[sel]
        x = (c + 0.5 - self.K[0, 2]) / self.K[0, 0] * z
        y = (r + 0.5 - self.K[1, 2]) / self.K[1, 1] * z
        pc = np.stack([x, y, z], axis=1)
        pw = pc @ self.T_wc[:3, :3].T + self.T_wc[:3, 3]
        return pw, np.stack([r, c], axis=1)

    def pixel_ray_point(self, u, v):
        """Median-filter a measured pixel. An unmeasured ray has no world point."""
        H, W = self.depth.shape
        c, r = int(np.clip(round(u), 0, W - 1)), int(np.clip(round(v), 0, H - 1))
        edge = self.meta.get("edge_mask")
        if not 0.02 < self.depth[r, c] < 5.0 or (edge is not None and edge[r, c]):
            return np.full(3, np.nan)
        window = np.s_[max(0, r - 2):r + 3, max(0, c - 2):c + 3]
        patch = self.depth[window]
        measured = np.isfinite(patch) & (patch > 0.02) & (patch < 5.0)
        if edge is not None:
            measured &= ~edge[window]
        z = float(np.median(patch[measured]))
        x = (c + 0.5 - self.K[0, 2]) / self.K[0, 0] * z
        y = (r + 0.5 - self.K[1, 2]) / self.K[1, 1] * z
        return self.T_wc[:3, :3] @ np.array([x, y, z]) + self.T_wc[:3, 3]


def _depth_classes(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return masks for a finite return and a ray known to reach the far range."""
    finite = np.isfinite(depth)
    near = finite & (depth > 0.02) & (depth < 10.0)
    far = np.isposinf(depth) | (finite & (depth >= 10.0))
    return near, far


def _downsample_rgbd_2x(
    rgb: np.ndarray, depth: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2x box downsample (1280x720 -> 640x360):
    - Continuous near blocks use exact mean depth; all-far blocks preserve +inf.
    - No near return and at least one invalid sample leaves the ray unknown (NaN).
    - Jump-discontinuity 2x2 blocks store conservative d_min in depth (so ray-carving clears all free space
      in front of the foreground object without leaving UNKNOWN curtains) and set edge_mask=True so
      backproject() never emits flying boundary points.
    """
    H, W = depth.shape
    H2, W2 = H // 2, W // 2
    rgb_out = cv2.resize(rgb, (W2, H2), interpolation=cv2.INTER_AREA)
    d_blocks = depth[: 2 * H2, : 2 * W2].reshape(H2, 2, W2, 2).astype(np.float32)
    near, far = _depth_classes(d_blocks)
    block_axes = (1, 3)
    has_near = near.any(axis=block_axes)
    d_min = np.where(near, d_blocks, np.inf).min(axis=block_axes)
    d_max = np.where(near, d_blocks, -np.inf).max(axis=block_axes)
    smooth = near.all(axis=block_axes) & ((d_max - d_min) <= 0.025)
    near_sum = np.where(near, d_blocks, 0.0).sum(axis=block_axes)
    d_out = np.full((H2, W2), np.nan, dtype=np.float32)
    d_out[far.all(axis=block_axes)] = np.inf
    d_out[has_near] = d_min[has_near]
    d_out[smooth] = near_sum[smooth] / 4.0
    edge_mask = has_near & ~smooth
    K_out = K.copy().astype(float)
    K_out[0, :] *= 0.5
    K_out[1, :] *= 0.5
    return np.ascontiguousarray(rgb_out), d_out, K_out, edge_mask


class DroidSimRobot:
    """Wraps a RoboLab DROID environment (num_envs=1) and exposes strictly policy-legal I/O."""

    def __init__(self, env, downsample_2x: bool = True, on_step=None, *, fixed_base_from_config=False):
        from robolab.core.utils.isaaclab_compat import ISAACLAB_USES_XYZW

        self.env = env
        raw_max = getattr(env, "max_episode_length", None)
        self.max_steps = int(raw_max) if raw_max is not None else None
        self.control_hz = CONTROL_HZ
        self._uses_xyzw = bool(ISAACLAB_USES_XYZW)
        self.robot = env.scene["robot"]
        self.device = env.device
        self.downsample_2x = bool(downsample_2x)
        self.on_step = on_step
        self.steps = 0
        self.grip_cmd = -1.0
        # Real DROID hardware has no dedicated 6-axis wrist F/T sensor; TRACE's Executor uses kinematic joint-PD
        # residual contact detection when sensorless=True, avoiding false mid-air stops from shoulder motor inertia.
        self.sensorless = True

        self.model = DroidRobotModel()
        self._external_poses = external_camera_poses()
        if fixed_base_from_config:
            # The runtime config contains the env-local mount in Isaac Lab's quaternion convention.
            mount = self.robot.cfg.init_state
            root_p = np.asarray(mount.pos, dtype=float)
            root_q = _quat_isaaclab_to_wxyz(mount.rot, self._uses_xyzw)
        else:
            env_origin = _to_numpy(env.scene.env_origins)[0].astype(float)
            root_p = _to_numpy(self.robot.data.root_pos_w)[0].astype(float) - env_origin
            root_q = _quat_isaaclab_to_wxyz(self.robot.data.root_quat_w, self._uses_xyzw)[0]
        self.model.root_p = root_p
        self.model.root_R = quat_wxyz_to_mat(root_q)
        soft_lim = _to_numpy(self.robot.data.soft_joint_pos_limits)[0, :7].astype(float)
        self.model.limits[:7] = soft_lim

        jnames = list(self.robot.joint_names)
        self._arm_jidx = [jnames.index(f"panda_joint{i}") for i in range(1, 8)]
        self._finger_jidx = jnames.index("finger_joint")

        # Precompute dense robot-only surface samples for fast depth-guided silhouette masking & cloud self-filtering
        rng = np.random.default_rng(11)
        self._mask_local: list[np.ndarray] = []
        for bi, name in enumerate(self.model.body_names):
            meshes = self.model.body_meshes[bi]
            if not meshes:
                self._mask_local.append(np.zeros((0, 3), dtype=float))
                continue
            sp = 0.0016 if self.model._group(name) >= 1 else 0.0025
            pts = np.concatenate([_sample_triangles(v, f, sp, rng) for v, f in meshes], axis=0)
            self._mask_local.append(_voxel_downsample(pts, sp))

        self._init_controller()

    def _init_controller(self):
        self.posture = self.q()[:7].copy()
        self.last_q_cmd = self.posture.copy()
        self.last_q_applied = self.posture.copy()
        self._hold_q7: np.ndarray | None = None
        self.last_tau_load = np.zeros(7)
        self.last_goal = self.eef_pose()
        self._tau_ext_ema = np.zeros(7, dtype=float)
        self._tau_load_ema = np.zeros(7, dtype=float)
        self._load_sample = None
        self._grip_gaps = deque(maxlen=5)
        self._wrench_cached = np.zeros(6, dtype=float)
        self._payload_attached = False  # v9 F4: set by the harness for a certified thin-wall attach

    # ----------------------------------------------------------- proprioception
    def finger_joint_rad(self) -> float:
        jp = _to_numpy(self.robot.data.joint_pos)[0]
        return float(np.clip(jp[self._finger_jidx], 0.0, self.model.theta_max))

    def q(self) -> np.ndarray:
        jp = _to_numpy(self.robot.data.joint_pos)[0]
        q7 = jp[self._arm_jidx].astype(float)
        th = float(np.clip(jp[self._finger_jidx], 0.0, self.model.theta_max))
        f_eff = float(self.model.f_eff_from_theta(th))
        return np.concatenate([q7, [f_eff, -f_eff]])

    def joint_vel(self) -> np.ndarray:
        jv = _to_numpy(self.robot.data.joint_vel)[0]
        qd7 = jv[self._arm_jidx].astype(float)
        thd = float(jv[self._finger_jidx])
        # Approximate rate of f_eff (~ -0.053 m/rad * thd)
        fd = -0.053 * thd
        return np.concatenate([qd7, [fd, -fd]])

    def eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        R, p = self.model.site_pose(self.q()[None])
        return R[0], p[0]

    def finger_opening(self) -> float:
        """Measured inner fingertip pad gap (m) from Robotiq 2F-85 encoder (~0.0847 open, ~0.00155 empty-closed)."""
        return float(self.model.opening_from_theta(self.finger_joint_rad()))

    def _update_torque_observers(self, qd0_7: np.ndarray):
        """Update inertial-compensated external torque EMA and bounded static payload droop observer once per step."""
        tau_all = _to_numpy(self.robot.data.applied_torque)[0]
        tau_app = tau_all[self._arm_jidx].astype(float)
        qd1_7 = self.joint_vel()[:7]
        qdd_est = np.clip((qd1_7 - qd0_7) * 15.0, -20.0, 20.0)
        tau_ext_raw = tau_app - self.model._eff_inertia * qdd_est
        self._tau_ext_ema = 0.25 * tau_ext_raw + 0.75 * self._tau_ext_ema

        self._load_sample = None
        gap = self.finger_opening()
        # v9 F4: a certified thin-wall attach is sampled at gaps <= 4 mm too; an empty hand is still zeroed.
        thin = config.on("thin_attach") and getattr(self, "_payload_attached", False)
        if self.grip_cmd > 0 and (0.004 < gap or thin) and gap < self.model.pad_gaps[0] - 0.002:
            self._grip_gaps.append(gap)
            if (len(self._grip_gaps) == self._grip_gaps.maxlen and np.ptp(self._grip_gaps) <= 0.0008
                    and max(abs(qd0_7).max(), abs(qd1_7).max()) < 0.25 and abs(qdd_est).max() < 1.5):
                # Committed only after this step passes the transit guards. Contact/stop commands
                # discard this sample, even if the arm has stalled against a support.
                self._load_sample = np.clip(tau_ext_raw, -LOAD_TORQUE_LIMIT, LOAD_TORQUE_LIMIT)
        else:
            self._grip_gaps.clear()
            self._tau_load_ema.fill(0.0)

        q_cur = self.q()
        J = self.model.jacobian(q_cur[None])[0]
        lam = 0.20
        self._wrench_cached = np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), J @ self._tau_ext_ema)

    def wrench(self) -> tuple[np.ndarray, np.ndarray]:
        """Return filtered world-frame external wrench (arm-on-hand force, torque) from joint torque observer."""
        return self._wrench_cached[:3].copy(), self._wrench_cached[3:].copy()

    def set_payload_attached(self, attached: bool):
        """v9 F4 (plan §2.4 item 2): the harness certified a thin-wall attach, so static load may be sampled at
        gaps <= 4 mm on clear transits. Read only when the F4 switch is on."""
        self._payload_attached = bool(attached)

    def accept_free_motion_step(self):
        """Update the estimate once, after a certified, unobstructed transit step."""
        if self._load_sample is not None:
            self._tau_load_ema += 0.12 * (self._load_sample - self._tau_load_ema)
            self._load_sample = None

    @property
    def payload_torque(self) -> np.ndarray:
        return self._tau_load_ema.copy()

    def actuator_target(self, q_nom: np.ndarray, tau_load: np.ndarray) -> np.ndarray:
        lo, hi = self.model.limits[:7].T
        return np.clip(np.clip(q_nom, lo, hi) + tau_load / JOINT_STIFFNESS, lo, hi)

    def hold_action(self) -> np.ndarray:
        """Latch the last actuator target, preserving its static load compensation."""
        if self._hold_q7 is None:
            measured = self.q()[:7]
            # Limit the initial correction if motion was interrupted well before its target.
            offset = np.clip(self.last_q_applied[:7] - measured, -0.035, 0.035)
            lo, hi = self.model.limits[:7].T
            self._hold_q7 = np.clip(measured + offset, lo, hi)
        return np.r_[self._hold_q7, float(self.grip_cmd > 0)].astype(np.float32)

    def step_hold(self, steps: int = 1) -> int:
        """Advance the latched drive during physical settling, within the episode budget."""
        start = self.steps
        for _ in range(steps):
            if self.max_steps is not None and self.steps >= self.max_steps:
                break
            self._step_action(self.hold_action())
        return self.steps - start

    # ------------------------------------------------------------------ command
    def _send_joint_action(self, q_cmd7: np.ndarray):
        lim = self.model.limits[:7]
        q_nom = np.clip(np.asarray(q_cmd7, dtype=float)[:7], lim[:, 0], lim[:, 1])
        self.last_q_cmd = q_nom.copy()
        if self.grip_cmd <= 0:
            self._tau_load_ema.fill(0.0)
            self._load_sample = None
            self._grip_gaps.clear()
        # Lock the estimate applied to this interval. The post-step observer may change the next one.
        self.last_tau_load = self.payload_torque
        q_act = self.actuator_target(q_nom, self.last_tau_load)
        grip_bin = 1.0 if self.grip_cmd > 0 else 0.0
        act_np = np.concatenate([q_act, [grip_bin]]).astype(np.float32)
        self._hold_q7 = None
        return self._step_action(act_np)

    def _step_action(self, act_np: np.ndarray):
        qd0_7 = self.joint_vel()[:7]
        self.last_q_applied = act_np[:7].astype(float)
        act_t = torch.from_numpy(act_np[None, :]).to(device=self.device, dtype=torch.float32)
        obs, reward, terminated, truncated, info = self.env.step(act_t)
        self.steps += 1
        self._update_torque_observers(qd0_7)
        if self.on_step is not None:
            self.on_step(self, obs, reward, terminated, truncated, info)
        return obs

    def step_joints(self, q_cmd7: np.ndarray, grip: float | None = None, posture: np.ndarray | None = None):
        if grip is not None:
            self.grip_cmd = float(np.clip(grip, -1.0, 1.0))
        if posture is not None:
            self.posture = np.asarray(posture, dtype=float)[:7].copy()
        else:
            self.posture = np.asarray(q_cmd7, dtype=float)[:7].copy()
        Rc, pc = self.model.site_pose(self.model.full_q(np.asarray(q_cmd7, dtype=float)[None, :7], 0.04))
        self.last_goal = (Rc[0], pc[0])
        return self._send_joint_action(q_cmd7)

    def step(self, R_goal, p_goal, grip: float | None = None, posture: np.ndarray | None = None,
             q_bias: np.ndarray | None = None):
        if grip is not None:
            self.grip_cmd = float(np.clip(grip, -1.0, 1.0))
        if posture is not None:
            self.posture = np.asarray(posture, dtype=float)[:7].copy()
        R_goal = np.asarray(R_goal, dtype=float)
        p_goal = np.asarray(p_goal, dtype=float)
        q_cur7 = self.q()[:7]
        q_cmd7 = dls_joint_target(self.model, q_cur7, R_goal, p_goal, self.posture)
        if q_bias is not None:
            # v9 F5 escape bias (only passed under the switch): added before _send_joint_action clips to the limits
            q_cmd7 = q_cmd7 + np.asarray(q_bias, dtype=float)[:7]
        self.last_goal = (R_goal, p_goal)
        return self._send_joint_action(q_cmd7)

    def hold(self, n: int = 1, grip: float | None = None):
        q_hold = self.q()[:7].copy()
        for _ in range(n):
            self.step_joints(q_hold, grip=grip)

    # ------------------------------------------------------------------ cameras
    def robot_surface_world(self, q: np.ndarray | None = None) -> np.ndarray:
        """Dense world-frame surface points of all robot bodies (including base links) at joint state q."""
        q_use = self.q() if q is None else np.asarray(q, dtype=float)
        R_b, P_b = self.model.fk(q_use[None])
        pts_list = [P_b[0, bi] + loc @ R_b[0, bi].T for bi, loc in enumerate(self._mask_local) if len(loc)]
        return np.concatenate(pts_list, axis=0)

    def _render_robot_mask(
        self, q: np.ndarray, depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, edge_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Depth-consistent robot-only silhouette mask from DroidRobotModel meshes + camera depth."""
        H, W = depth.shape
        pts_w = self.robot_surface_world(q)

        R_c, t_c = T_wc[:3, :3], T_wc[:3, 3]
        pc = (pts_w - t_c) @ R_c
        z = pc[:, 2]
        valid_z = z > 0.025
        if not valid_z.any():
            return np.zeros((H, W), dtype=bool)
        pc = pc[valid_z]
        z = z[valid_z]
        u = np.floor(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
        v = np.floor(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inb.any():
            return np.zeros((H, W), dtype=bool)
        u, v, z = u[inb], v[inb], z[inb]

        d_obs = depth[v, u]
        # Keep only robot points that are not occluded behind a closer foreground object
        front = np.isnan(d_obs) | (np.isfinite(d_obs) & (z <= d_obs + 0.025))
        u, v, z = u[front], v[front], z[front]
        if len(z) == 0:
            return np.zeros((H, W), dtype=bool)

        zbuf = np.full((H, W), np.inf, dtype=np.float32)
        np.minimum.at(zbuf, (v, u), z.astype(np.float32))

        # Depth-guided silhouette fill (size=11 covers grazing links cleanly while respecting depth edges)
        z_far = ndimage.minimum_filter(zbuf, size=11)
        with np.errstate(invalid="ignore"):
            mask = np.isfinite(z_far) & np.isfinite(depth) & (np.abs(depth - z_far) <= 0.026)
            if (z < 0.25).any():
                z_near = ndimage.minimum_filter(np.where(zbuf < 0.28, zbuf, np.inf), size=15)
                mask |= np.isfinite(z_near) & np.isfinite(depth) & (np.abs(depth - z_near) <= 0.022)
        mask[v, u] = True
        # Only ambiguous boundary pixels can inherit the robot silhouette.
        border = np.isnan(depth)
        if edge_mask is not None:
            border |= edge_mask & np.isfinite(depth)
        mask |= border & ndimage.binary_dilation(mask, iterations=2)

        # At grazing incidence, the nearest 2D z-buffer sample can belong to
        # another face. Check only nearby measured pixels against this pose's mesh.
        candidates = ndimage.binary_dilation(mask, iterations=6) & ~mask
        candidates &= np.isfinite(depth) & (depth > 0.02) & (depth < 2.5)
        if edge_mask is not None:
            candidates &= ~edge_mask
        rows, cols = np.nonzero(candidates)
        if len(rows):
            z_cam = depth[rows, cols]
            x_cam = (cols + 0.5 - K[0, 2]) * z_cam / K[0, 0]
            y_cam = (rows + 0.5 - K[1, 2]) * z_cam / K[1, 1]
            world = np.column_stack((x_cam, y_cam, z_cam)) @ R_c.T + t_c
            # cKDTree uses a strict upper bound; include 12 mm itself.
            distances, _ = cKDTree(pts_w).query(world, k=1, distance_upper_bound=np.nextafter(.012, np.inf))
            on_mesh = np.isfinite(distances)
            mask[rows[on_mesh], cols[on_mesh]] = True
        return mask

    def capture(self, camera: str = LEFT_CAMERA) -> Frame:
        sensor_name = ROBOLAB_CAMERA_MAP[camera]
        cam = self.env.scene[sensor_name]
        rgb = _to_numpy(cam.data.output["rgb"])[0]
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth = _to_numpy(cam.data.output["distance_to_image_plane"])[0].squeeze().astype(np.float32)
        K = _to_numpy(cam.data.intrinsic_matrices)[0].astype(float)

        edge_mask = None
        native = None
        native_shape = rgb.shape[:2]
        if depth.shape != native_shape:
            raise ValueError(f"{camera} RGB {native_shape} and depth {depth.shape} disagree")
        if self.downsample_2x:
            if native_shape != (720, 1280):
                raise ValueError(f"{camera} requires native 1280x720 RGB-D, got {native_shape[::-1]}")
            if config.on("protocol_feedback"):
                # v9 P1 (spec A1): keep the native depth and K for point ranging. _downsample_rgbd_2x does not
                # modify its inputs, so the native depth array is kept as captured.
                native = (depth, K.copy())
            rgb, depth, K, edge_mask = _downsample_rgbd_2x(rgb, depth, K)
        else:
            near, far = _depth_classes(depth)
            depth[far] = np.inf
            depth[~(near | far)] = np.nan
            d_hi = ndimage.maximum_filter(np.where(near, depth, -np.inf), size=3)
            d_lo = ndimage.minimum_filter(np.where(near, depth, np.inf), size=3)
            edge_mask = near & ((d_hi - d_lo) > 0.035)

        q_now = self.q()
        T_wc = np.eye(4, dtype=float)
        if camera == WRIST_CAMERA:
            # Real-robot equivalent: fixed hand-eye calibration evaluated at measured robot encoders
            R_wc, p_wc = self.model.wrist_camera_pose(q_now[None], convention="opencv")
            T_wc[:3, :3] = R_wc[0]
            T_wc[:3, 3] = p_wc[0]
        else:
            T_wc = self._external_poses[camera].copy()

        robot_mask = self._render_robot_mask(q_now, depth, K, T_wc, edge_mask=edge_mask)
        meta = {"edge_mask": edge_mask, "native_shape": native_shape, "downsample_2x": self.downsample_2x}
        if native is not None:
            # Native robot mask: the frame's own mask on the 2x2 native blocks of each processed pixel (exact box
            # downsample, no crop), the mask every other consumer of this frame uses. Same T_wc as the frame.
            meta["native"] = {"depth": native[0], "K": native[1],
                              "robot_mask": np.repeat(np.repeat(robot_mask, 2, axis=0), 2, axis=1)}
        return Frame(camera, rgb, depth, K, T_wc, robot_mask, self.steps, q_now, meta=meta)

    def capture_all(self) -> tuple[Frame, Frame, Frame]:
        return (
            self.capture(LEFT_CAMERA),
            self.capture(RIGHT_CAMERA),
            self.capture(WRIST_CAMERA),
        )
