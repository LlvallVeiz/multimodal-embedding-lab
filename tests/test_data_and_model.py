"""Data generator, embedding shapes/normalisation, training determinism."""

import unittest

import numpy as np

from multimodal_embedding_lab.data import PairedDataGenerator
from multimodal_embedding_lab.model import DualEncoder
from multimodal_embedding_lab.train import TrainConfig, train_one


class TestDataGenerator(unittest.TestCase):
    def setUp(self):
        self.gen = PairedDataGenerator(seed=7)

    def test_shapes(self):
        data = self.gen.sample(50, seed=1)
        self.assertEqual(data["x_img"].shape, (50, 40))
        self.assertEqual(data["x_txt"].shape, (50, 32))
        self.assertEqual(data["concept"].shape, (50, 12))

    def test_same_seed_is_deterministic(self):
        a = self.gen.sample(30, seed=99)
        b = self.gen.sample(30, seed=99)
        np.testing.assert_array_equal(a["x_img"], b["x_img"])
        np.testing.assert_array_equal(a["x_txt"], b["x_txt"])

    def test_different_seed_differs(self):
        a = self.gen.sample(30, seed=1)
        b = self.gen.sample(30, seed=2)
        self.assertFalse(np.allclose(a["x_img"], b["x_img"]))

    def test_true_pairs_carry_shared_signal(self):
        # Oracle check on the generator itself: projecting each modality
        # back with the transpose of its true map should make true pairs
        # much more cosine-similar than shuffled (wrong) pairs. If this
        # failed, the synthetic task would contain no learnable signal.
        data = self.gen.sample(400, seed=5)
        oracle = DualEncoder(
            W_img=self.gen.A_img.T.copy(),
            W_txt=self.gen.A_txt.T.copy(),
            log_inv_tau=0.0,
        )
        u, v = oracle.encode(data["x_img"], data["x_txt"])
        paired = np.mean(np.sum(u * v, axis=1))
        rng = np.random.default_rng(0)
        shuffled = np.mean(np.sum(u * v[rng.permutation(len(v))], axis=1))
        self.assertGreater(paired, shuffled + 0.1)


class TestModel(unittest.TestCase):
    def setUp(self):
        gen = PairedDataGenerator(seed=7)
        self.data = gen.sample(64, seed=11)
        self.model = DualEncoder.init(40, 32, embed_dim=16, seed=0)

    def test_embedding_shapes_and_unit_norms(self):
        u, v = self.model.encode(self.data["x_img"], self.data["x_txt"])
        self.assertEqual(u.shape, (64, 16))
        self.assertEqual(v.shape, (64, 16))
        np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-10)

    def test_similarity_matrix_bounds(self):
        sim = self.model.similarity(self.data["x_img"], self.data["x_txt"])
        self.assertEqual(sim.shape, (64, 64))
        self.assertGreaterEqual(sim.min(), -1.0 - 1e-9)
        self.assertLessEqual(sim.max(), 1.0 + 1e-9)


class TestTraining(unittest.TestCase):
    def setUp(self):
        gen = PairedDataGenerator(seed=7)
        self.data = gen.sample(256, seed=21)
        self.init = DualEncoder.init(40, 32, embed_dim=16, seed=0)
        self.config = TrainConfig(batch_size=64, epochs=12)

    def test_training_reduces_loss(self):
        _, history = train_one(
            self.init, self.data, self.config,
            learnable_temperature=True, hard_alpha=4.0,
        )
        self.assertLess(history[-1], history[0])

    def test_training_is_deterministic(self):
        model_a, hist_a = train_one(
            self.init, self.data, self.config,
            learnable_temperature=True, hard_alpha=4.0,
        )
        model_b, hist_b = train_one(
            self.init, self.data, self.config,
            learnable_temperature=True, hard_alpha=4.0,
        )
        self.assertEqual(hist_a, hist_b)
        np.testing.assert_array_equal(model_a.W_img, model_b.W_img)
        np.testing.assert_array_equal(model_a.W_txt, model_b.W_txt)
        self.assertEqual(model_a.log_inv_tau, model_b.log_inv_tau)

    def test_fixed_temperature_stays_fixed_learnable_moves(self):
        fixed, _ = train_one(
            self.init, self.data, self.config,
            learnable_temperature=False, hard_alpha=0.0,
        )
        learnable, _ = train_one(
            self.init, self.data, self.config,
            learnable_temperature=True, hard_alpha=0.0,
        )
        self.assertAlmostEqual(fixed.temperature, self.init.temperature)
        self.assertNotAlmostEqual(learnable.temperature, self.init.temperature)


if __name__ == "__main__":
    unittest.main()
