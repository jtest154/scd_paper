"""Benchmark statistics and the paper-claim check behave as specified."""
import unittest

import numpy as np

from scd_paper.analyze import evaluate_consistency
from scd_paper.compare import claim_check


class TestConsistency(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.emb = rng.randn(600, 3).astype(np.float32)
        self.train, self.ood = np.arange(400), np.arange(400, 600)

    def test_identical_embeddings_are_perfect(self):
        r = evaluate_consistency(self.emb, self.emb.copy(), self.train, self.ood)
        self.assertAlmostEqual(r["spearman_r"], 1.0, places=5)
        self.assertAlmostEqual(r["knn_overlap_k50"], 1.0, places=5)

    def test_rigid_motion_and_scale_invariant(self):
        Q, _ = np.linalg.qr(np.random.RandomState(1).randn(3, 3))
        moved = (2.5 * self.emb @ Q + 7.0).astype(np.float32)
        r = evaluate_consistency(self.emb, moved, self.train, self.ood)
        self.assertGreater(r["spearman_r"], 0.999)
        self.assertGreater(r["knn_overlap_k50"], 0.99)

    def test_unrelated_embedding_is_poor(self):
        other = np.random.RandomState(2).randn(600, 3).astype(np.float32)
        r = evaluate_consistency(self.emb, other, self.train, self.ood)
        self.assertLess(abs(r["spearman_r"]), 0.2)
        self.assertLess(r["knn_overlap_k50"], 0.3)


class TestClaim(unittest.TestCase):
    def test_claim_check(self):
        rep = lambda s, k: {"success": True, "spearman_r": s, "knn_overlap_k50": k}
        res = {"SCD": {"x": [rep(0.9, 0.5)] * 3},
               "VAE": {"x": [rep(0.8, 0.6)] * 3},
               "PCA": {"x": [rep(0.95, 0.1)] * 3}}
        c = claim_check(res, "x", keep=lambda m: m != "PCA")
        self.assertTrue(c["spearman_r"]["ok"])
        self.assertFalse(c["knn_overlap_k50"]["ok"])
        self.assertFalse(claim_check(res, "x")["spearman_r"]["ok"])


if __name__ == "__main__":
    unittest.main()
