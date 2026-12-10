import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from reham_robolab.env_builder import _with_policy_sensors
from reham_robolab.droid_sim import (
    DroidSimRobot, LEFT_CAMERA, RIGHT_CAMERA, ROBOLAB_CAMERA_MAP, external_camera_poses,
)


class RGBDCalibrationTest(TestCase):
    def test_registration_preserves_native_images_and_viewport(self):
        def official_cfg():
            cameras = {name: SimpleNamespace(height=720, width=1280, data_types=["rgb"])
                       for name in ROBOLAB_CAMERA_MAP.values()}
            cameras["egocentric_mirrored_camera"] = SimpleNamespace(height=480, width=864, data_types=["rgb"])
            return SimpleNamespace(scene=SimpleNamespace(**cameras), decimation=8,
                                   sim=SimpleNamespace(dt=1/120))

        cfg = _with_policy_sensors(official_cfg)()
        for camera in ROBOLAB_CAMERA_MAP.values():
            sensor = getattr(cfg.scene, camera)
            self.assertEqual((sensor.width, sensor.height), (1280, 720))
            self.assertEqual(sensor.data_types, ["rgb", "distance_to_image_plane"])
            self.assertGreater(sensor.update_period, 7 * cfg.sim.dt)
            self.assertLessEqual(sensor.update_period, 8 * cfg.sim.dt)
        viewport = cfg.scene.egocentric_mirrored_camera
        self.assertEqual((viewport.width, viewport.height, viewport.data_types), (864, 480, ["rgb"]))

    def test_native_capture_uses_fixed_mount_and_suppresses_depth_edges(self):
        # This camera exposes images and K only. Any live pose read fails the test.
        depth = np.ones((1, 720, 1280, 1), dtype=np.float32)
        depth[0, 0, 0, 0] = 0.5
        depth[0, 0:2, 2:4, 0] = [[0.99, 1.00], [1.01, 1.00]]
        native_k = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]], dtype=float)
        rgb = np.zeros((1, 720, 1280, 3), np.uint8)
        rgb[0, 0, 0, 0] = 200
        data = SimpleNamespace(
            output={"rgb": rgb, "distance_to_image_plane": depth}, intrinsic_matrices=native_k[None]
        )
        rb = DroidSimRobot.__new__(DroidSimRobot)
        rb.env = SimpleNamespace(scene={ROBOLAB_CAMERA_MAP[label]: SimpleNamespace(data=data)
                                        for label in (LEFT_CAMERA, RIGHT_CAMERA)})
        rb.downsample_2x = True
        rb.steps = 0
        rb.q = lambda: np.zeros(9)
        rb._render_robot_mask = lambda q, depth, K, T_wc, edge_mask: np.zeros_like(depth, bool)
        def mount(y):
            return SimpleNamespace(offset=SimpleNamespace(pos=(0.05, y, 0.66),
                                                          rot=(1, 0, 0, 0), convention="opengl"))

        cameras = SimpleNamespace(
            OverShoulderLeftCameraCfg=lambda: SimpleNamespace(over_shoulder_left_camera=mount(0.57)),
            OverShoulderRightCameraCfg=lambda: SimpleNamespace(over_shoulder_right_camera=mount(-0.57)),
        )
        with patch.dict(sys.modules, {"robolab.variations.camera": cameras}):
            rb._external_poses = external_camera_poses()
        for label, y in ((LEFT_CAMERA, 0.57), (RIGHT_CAMERA, -0.57)):
            position = (0.05, y, 0.66)
            frame = rb.capture(label)
            np.testing.assert_array_equal(frame.T_wc[:3, 3], position)
            np.testing.assert_array_equal(frame.T_wc[:3, :3], np.diag([1, -1, -1]))
            self.assertEqual(frame.rgb.shape, (360, 640, 3))
            self.assertEqual(frame.rgb[0, 0, 0], 50)
            self.assertEqual(frame.depth[0, 0], 0.5)
            self.assertTrue(frame.meta["edge_mask"][0, 0])
            self.assertFalse(frame.meta["edge_mask"][0, 1])
            self.assertAlmostEqual(frame.depth[0, 1], 1.0, places=6)
            np.testing.assert_array_equal(frame.K[:2], native_k[:2] / 2)
            mask = np.zeros_like(frame.depth, dtype=bool)
            mask[0, :2] = True
            points, rc = frame.backproject(mask)
            np.testing.assert_array_equal(rc, [[0, 1]])
            np.testing.assert_allclose(points[:, 2], [position[2] - 1.0])
