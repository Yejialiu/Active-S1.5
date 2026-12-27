import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.train_pose_jepa import (
    clip_robot_delta_steps,
    pad_pose_targets,
    pose_to_robot_delta,
)


class DeltaPoseTargetTest(unittest.TestCase):
    def test_pose_to_robot_delta_uses_context_frame(self):
        context = np.array([1.0, 2.0, math.pi / 2.0], dtype=np.float32)
        target = np.array([[1.0, 3.0, math.pi]], dtype=np.float32)
        delta = pose_to_robot_delta(target, context)
        np.testing.assert_allclose(delta[0, :2], [1.0, 0.0], atol=1e-5)
        self.assertAlmostEqual(float(delta[0, 2]), math.pi / 2.0, places=5)

    def test_clip_robot_delta_steps_limits_one_step_target(self):
        deltas = np.array([[3.0, 4.0, math.radians(90.0)]], dtype=np.float32)
        clipped = clip_robot_delta_steps(
            deltas,
            max_xy_step=0.30,
            max_theta_step=math.radians(20.0),
        )
        self.assertAlmostEqual(float(np.linalg.norm(clipped[0, :2])), 0.30, places=5)
        self.assertAlmostEqual(float(clipped[0, 2]), math.radians(20.0), places=5)

    def test_pad_pose_targets_keeps_single_success_label_batchable(self):
        poses = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
        weights = np.array([1.0], dtype=np.float32)
        padded_poses, padded_weights = pad_pose_targets(poses, weights, top_k=4)
        self.assertEqual(padded_poses.shape, (4, 3))
        np.testing.assert_allclose(padded_poses, np.repeat(poses, 4, axis=0))
        np.testing.assert_allclose(padded_weights, [1.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
