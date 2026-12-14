"""scd_paper.prep numerics on synthetic data (no downloads).

The full builds are checked against the shipped files with
``python -m scd_paper.prep.{tcga_gtex,pancreas} WORK_DIR --check``."""
import unittest

import numpy as np

from scd_paper.prep.tcga_gtex import clipped_sums, pca_matlab, pooled_moments, scale100, vst_select

try:
    from scd_paper.prep.tcga_gtex import loess_sd
    import skmisc.loess  # noqa: F401
    HAVE_SKMISC = True
except ImportError:
    HAVE_SKMISC = False


def _expression(genes=300, samples=240, seed=0):
    rng = np.random.RandomState(seed)
    scale = rng.lognormal(0, 1.5, (genes, 1))
    return rng.gamma(0.5, 1.0, (genes, samples)) * scale * (rng.rand(genes, samples) < 0.6)


class TestPrep(unittest.TestCase):
    def test_scale100(self):
        Y, mv = scale100(np.random.RandomState(0).randn(50, 4))
        self.assertAlmostEqual(np.mean(np.sum(Y ** 2, 1)), 100.0)

    def test_pca_matlab(self):
        X = np.random.RandomState(1).randn(200, 6) @ np.diag([5, 4, 3, 2, 1, 0.5])
        A, S, explained, mu = pca_matlab(X, 3)
        np.testing.assert_allclose(A.T @ A, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(S, (X - mu) @ A, atol=1e-12)
        self.assertTrue(np.all(A[np.argmax(np.abs(A), 0), np.arange(3)] > 0))
        self.assertAlmostEqual(explained.sum(), 100.0)
        U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)           # same subspace as SVD
        np.testing.assert_allclose(np.abs(A), np.abs(Vt[:3].T), atol=1e-10)

    def test_pooled_moments(self):
        X = _expression()
        parts = [(p.shape[1], p.mean(1), ((p - p.mean(1)[:, None]) ** 2).sum(1)) for p in np.array_split(X, 3, axis=1)]
        mu, var = pooled_moments(parts, X.shape[1])
        np.testing.assert_allclose(mu, X.mean(1), rtol=1e-12)
        np.testing.assert_allclose(var, X.var(1, ddof=1), rtol=1e-10)

    @unittest.skipUnless(HAVE_SKMISC, "scikit-misc not installed")
    def test_vst_equals_dense(self):
        """Per-project sums give Seurat's standardised variance, computed densely."""
        X = _expression()
        n = X.shape[1]
        mu, var = X.mean(1), X.var(1, ddof=1)
        sd = loess_sd(mu, var)
        sums = [clipped_sums(p, mu, sd, np.sqrt(n), chunk=64) for p in np.array_split(X, 3, axis=1)]
        sel, vs = vst_select(mu, sd, sum(s[0] for s in sums), sum(s[1] for s in sums), n, n_genes=40)
        nc = sd > 0
        z = np.minimum(np.sqrt(n), (X[nc] - mu[nc, None]) / sd[nc, None])
        ref = np.zeros_like(mu)
        ref[nc] = (z ** 2).sum(1) / (n - 1)
        np.testing.assert_allclose(vs, ref, rtol=1e-10)
        np.testing.assert_array_equal(sel, np.sort(np.argsort(-ref)[:40]))


if __name__ == "__main__":
    unittest.main()
