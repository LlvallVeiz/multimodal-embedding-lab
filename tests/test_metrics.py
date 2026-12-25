"""Retrieval / geometry metrics checked against hand-computed values."""

import unittest

import numpy as np

from multimodal_embedding_lab.metrics import (
    alignment,
    ranks_of_true,
    retrieval_metrics,
    uniformity,
)

# Hand-computed example.
# Rows (image->text): diag 0.9 rank1; 0.8 rank1; 0.6 beaten by 0.7 rank2;
# 0.3 beaten by 0.9 rank2  -> ranks [1, 1, 2, 2].
# Cols (text->image): diag 0.9 rank1; 0.8 beaten by 0.9 rank2; 0.6 rank1;
# 0.3 beaten by 0.5 rank2  -> ranks [1, 2, 1, 2].
SIM = np.array(
    [
        [0.9, 0.1, 0.2, 0.0],
        [0.3, 0.8, 0.4, 0.1],
        [0.7, 0.2, 0.6, 0.5],
        [0.1, 0.9, 0.2, 0.3],
    ]
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_ranks_image_to_text(self):
        np.testing.assert_array_equal(
            ranks_of_true(SIM, "image_to_text"), np.array([1, 1, 2, 2])
        )

    def test_ranks_text_to_image(self):
        np.testing.assert_array_equal(
            ranks_of_true(SIM, "text_to_image"), np.array([1, 2, 1, 2])
        )

    def test_recall_and_median_rank(self):
        metrics = retrieval_metrics(SIM, ks=(1, 2, 10))
        for direction in ("image_to_text", "text_to_image"):
            self.assertAlmostEqual(metrics[direction]["recall@1"], 0.5)
            self.assertAlmostEqual(metrics[direction]["recall@2"], 1.0)
            self.assertAlmostEqual(metrics[direction]["recall@10"], 1.0)
            self.assertAlmostEqual(metrics[direction]["median_rank"], 1.5)
            self.assertAlmostEqual(metrics[direction]["mean_rank"], 1.5)

    def test_perfect_similarity(self):
        metrics = retrieval_metrics(np.eye(6))
        for direction in ("image_to_text", "text_to_image"):
            self.assertEqual(metrics[direction]["recall@1"], 1.0)
            self.assertEqual(metrics[direction]["median_rank"], 1.0)

    def test_unknown_direction_raises(self):
        with self.assertRaises(ValueError):
            ranks_of_true(SIM, "sideways")


class TestGeometryMetrics(unittest.TestCase):
    def test_alignment_zero_when_identical(self):
        u = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(alignment(u, u.copy()), 0.0)

    def test_alignment_four_when_antipodal(self):
        u = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertAlmostEqual(alignment(u, -u), 4.0)

    def test_uniformity_zero_when_collapsed(self):
        # All embeddings identical: every pairwise distance is 0,
        # so uniformity = log(exp(0)) = 0 (complete collapse).
        u = np.array([[1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(uniformity(u, u.copy()), 0.0)

    def test_uniformity_antipodal_pair(self):
        # One pair at squared distance 4: log(exp(-2*4)) = -8.
        u = np.array([[1.0, 0.0], [-1.0, 0.0]])
        self.assertAlmostEqual(uniformity(u, u.copy()), -8.0)


if __name__ == "__main__":
    unittest.main()
