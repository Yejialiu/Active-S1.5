import json
import os
import tempfile
import unittest

import numpy as np

from nwmm.candidate_labels import (
    SCORE_REASON_COLLISION,
    SCORE_REASON_FOV,
    SCORE_REASON_NONFINITE,
    candidate_score_reasons,
    load_rollout_candidate_labels,
    score_softmax_weights,
    valid_score_order,
)


class CandidateLabelTest(unittest.TestCase):
    def test_invalid_scores_are_excluded_from_order_and_softmax(self):
        scores = np.asarray([-3.0, 0.2, -2.0, 0.4, np.nan, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(valid_score_order(scores), [3, 1])
        weights = score_softmax_weights(scores, temperature=0.1)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
        self.assertEqual(float(weights[0]), 0.0)
        self.assertGreater(float(weights[3]), float(weights[1]))

    def test_reason_codes(self):
        reasons = candidate_score_reasons([-3.0, -2.0, -0.5])
        self.assertEqual(int(reasons[0]), SCORE_REASON_FOV)
        self.assertEqual(int(reasons[1]), SCORE_REASON_COLLISION)
        self.assertEqual(int(reasons[2]), SCORE_REASON_NONFINITE)

    def test_load_existing_rollout_summary_shape(self):
        with tempfile.TemporaryDirectory() as root:
            image_path = os.path.join(root, "context.png")
            open(image_path, "wb").close()
            label_path = os.path.join(root, "labels.json")
            with open(label_path, "w") as f:
                json.dump(
                    {
                        "context_image": image_path,
                        "context_pose": [1.0, 2.0, 0.5],
                        "summary": [
                            {
                                "pose": [2.0, 3.0, 1.0],
                                "source_score": -2.0,
                                "success_rate": 0.5,
                                "num_trials": 4,
                                "nav_success_trials": 3,
                            }
                        ],
                    },
                    f,
                )
            label = load_rollout_candidate_labels(label_path)[0]
            self.assertEqual(label.num_success, 2)
            self.assertEqual(label.num_nav_success, 3)
            self.assertEqual(label.source_reason, SCORE_REASON_COLLISION)


if __name__ == "__main__":
    unittest.main()
