"""Finite-difference verification of the hand-derived InfoNCE gradients."""

import unittest

import numpy as np

from multimodal_embedding_lab.model import DualEncoder, loss_and_grads
from multimodal_embedding_lab.train import finite_difference_gradcheck


class TestGradients(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.x_img = rng.normal(0.0, 0.5, (12, 10))
        self.x_txt = rng.normal(0.0, 0.5, (12, 8))
        self.model = DualEncoder.init(
            image_dim=10, text_dim=8, embed_dim=5, temperature=0.1, seed=3
        )

    def test_gradcheck_plain_infonce(self):
        report = finite_difference_gradcheck(self.model, self.x_img, self.x_txt)
        self.assertLess(report["W_img"]["max_rel_error"], 1e-5)
        self.assertLess(report["W_txt"]["max_rel_error"], 1e-5)
        self.assertLess(report["log_inv_tau"]["max_rel_error"], 1e-5)

    def test_gradcheck_with_hard_negative_mining(self):
        report = finite_difference_gradcheck(
            self.model, self.x_img, self.x_txt, hard_alpha=4.0, hard_top_k=3
        )
        self.assertLess(report["overall_max_rel_error"], 1e-5)

    def test_hard_negative_loss_is_at_least_plain_loss(self):
        # Denominator weights are >= 1, so the mined objective can only
        # be larger than plain InfoNCE at the same parameters.
        plain, _ = loss_and_grads(self.model, self.x_img, self.x_txt)
        mined, _ = loss_and_grads(
            self.model, self.x_img, self.x_txt, hard_alpha=4.0, hard_top_k=3
        )
        self.assertGreaterEqual(mined, plain)

    def test_loss_is_finite_and_positive(self):
        loss, grads = loss_and_grads(self.model, self.x_img, self.x_txt)
        self.assertTrue(np.isfinite(loss))
        self.assertGreater(loss, 0.0)
        for grad in grads.values():
            self.assertTrue(np.all(np.isfinite(grad)))


if __name__ == "__main__":
    unittest.main()
