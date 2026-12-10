"""Official DROID joint-position environments with depth on the three policy cameras."""
from __future__ import annotations

from pathlib import Path


def _with_policy_sensors(official_cfg):
    """Adapt a fresh Gym config, retaining the official DROID registration and recorder."""
    def build():
        cfg = official_cfg()
        # Keep RGB in the official observation/recording groups. Policy depth is
        # read directly at the same timestamp, without the live pose observation
        # terms that RoboLab would otherwise add for its "depth" camera preset.
        # Sensor timestamps accumulate in float32. A midpoint threshold fires
        # at exactly substep 8, even late in long episodes.
        update_period = (cfg.decimation - 0.5) * cfg.sim.dt
        for name in ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"):
            camera = getattr(cfg.scene, name)
            camera.data_types = ["rgb", "distance_to_image_plane"]
            camera.update_period = update_period
        cfg.scene.egocentric_mirrored_camera.update_period = update_period
        return cfg
    return build


def register_robolab_droid_envs(task_dirs=None, task=None):
    """Use the official scene IDs, physics, images, proprioception and viewport."""
    import gymnasium as gym
    from robolab.constants import DEFAULT_TASK_SUBFOLDERS
    from robolab.core.environments.factory import get_envs
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT

    auto_register_droid_envs(
        task_dirs=DEFAULT_TASK_SUBFOLDERS if task_dirs is None else task_dirs,
        task=task,
        cameras=WRIST_LEFT_RIGHT,
        lazy_sensor_update=False,
        object_state_obs=False,
    )
    for scene in get_envs(task=task):
        kwargs = gym.spec(scene).kwargs
        kwargs["env_cfg_entry_point"] = _with_policy_sensors(kwargs["env_cfg_entry_point"])


def audit_external_calibration(env):
    """Evaluator-only first-frame diagnostic. These residuals never enter the policy."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from robolab.core.utils.isaaclab_compat import ISAACLAB_USES_XYZW
    from .droid_sim import ROBOLAB_CAMERA_MAP, _quat_isaaclab_to_wxyz, _to_numpy, external_camera_poses
    from .geometry import quat_wxyz_to_mat

    origin = _to_numpy(env.scene.env_origins)[0]
    report = {}
    for label, transform in external_camera_poses().items():
        data = env.scene[ROBOLAB_CAMERA_MAP[label]].data
        p = _to_numpy(data.pos_w)[0] - origin
        R = quat_wxyz_to_mat(_quat_isaaclab_to_wxyz(data.quat_w_ros, ISAACLAB_USES_XYZW)[0])
        report[label] = {
            "position_error_mm": float(1000 * np.linalg.norm(transform[:3, 3] - p)),
            "rotation_error_deg": float(np.degrees(Rotation.from_matrix(transform[:3, :3].T @ R).magnitude())),
        }
    return report


def create_robolab_droid_env(
    task_name: str,
    run_dir: str | Path,
    device: str = "cuda:0",
    seed: int = 0,
    instruction_type: str = "default",
):
    """Create the standalone diagnostic environment. The caller owns episode resets."""
    from robolab.constants import set_output_dir
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.core.task.instruction import primary_instruction

    output = Path(run_dir) / "robolab_internal"
    output.mkdir(parents=True, exist_ok=True)
    set_output_dir(str(output))
    register_robolab_droid_envs(task=task_name)
    scenes = get_envs(task=task_name)
    if len(scenes) != 1:
        raise ValueError(f"Expected a single DROID environment for {task_name}, got {scenes}")
    env, cfg = create_env(scenes[0], device=device, seed=seed, num_envs=1, instruction_type=instruction_type)
    return env, cfg, primary_instruction(cfg.instruction)[1]
