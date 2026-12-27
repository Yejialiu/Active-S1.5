import unittest

import torch

from nwmm.success_critic import CandidateSuccessCritic


class SuccessCriticTest(unittest.TestCase):
    def test_candidate_batch_shapes(self):
        model = CandidateSuccessCritic(latent_dim=32, hidden_dim=32, image_encoder="scratch")
        images = torch.rand(2, 3, 64, 64)
        candidates = torch.rand(2, 5, 3)
        output = model(images, candidates)
        self.assertEqual(tuple(output["success_logit"].shape), (2, 5))
        scores = model.score(images, candidates)
        self.assertTrue(torch.all((scores >= 0.0) & (scores <= 1.0)))


if __name__ == "__main__":
    unittest.main()
