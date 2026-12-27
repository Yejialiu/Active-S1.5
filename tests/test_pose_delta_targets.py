import math
import unittest

import numpy as np

from scripts.train_pose_jepa import clip_robot_delta_steps, pose_to_robot_delta


class PoseDeltaTargetTest(unittest.TestCase):
    def test_pose_to_robot_delta_uses_context_heading(self):
        target = np.asarray([[1.0, 1.0, math.pi]], dtype=np.float32)
        context = np.asarray([1.0, 0.0, math.pi / 2], dtype=np.float32)
        delta = pose_to_robot_delta(target, context)
        np.testing.assert_allclose(delta[0, :2], [1.0, 0.0], atol=1e-5)
        self.assertAlmostEqual(float(delta[0, 2]), math.pi / 2, places=5)

    def test_clip_robot_delta_steps_limits_large_targets(self):
        delta = np.asarray([[0.6, 0.8, 1.0], [0.03, 0.04, 0.1]], dtype=np.float32)
        clipped = clip_robot_delta_steps(
            delta,
            max_xy_step=0.5,
            max_theta_step=0.25,
        )
        self.assertAlmostEqual(float(np.linalg.norm(clipped[0, :2])), 0.5, places=5)
        self.assertAlmostEqual(float(clipped[0, 2]), 0.25, places=5)
        np.testing.assert_allclose(clipped[1], delta[1], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
