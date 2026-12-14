"""SCD in the benchmark: scdae.SCDAE with the paper's settings."""
import os
import tempfile
import unittest

import numpy as np
import scdae
from scdae.loss import LossSettings

from scd_paper import benchmark_ae


def _data(n=300, d=10, seed=0):
    rng = np.random.RandomState(seed)
    t = rng.uniform(-1, 1, (n, 2))
    X = np.c_[t, t[:, :1] ** 2, rng.randn(n, d - 3) * 0.05] @ np.linalg.qr(rng.randn(d, d))[0]
    return (10 * X).astype(np.float32)


class TestSCD(unittest.TestCase):
    def test_paper_settings(self):
        """The benchmark's SCD entry has the paper's loss weights and off-manifold
        radius, and scdae's sampling constants (not SCDAE arguments) are the paper's."""
        scd = {name: kw for name, _, kw in benchmark_ae.METHODS}["SCD"]
        self.assertEqual(scd["loss_weights"], [20, 200, 2, 5, 5, 0, 5, 5, 1, 1, 10])
        self.assertEqual(scd["off_manifold_radius"], 20.0)
        s = LossSettings()
        self.assertEqual((s.n_batch_points, s.grid_size, s.grid_cov_scale, s.grid_iso_scale,
                          s.data_offset_radius), (500, 10, 4, 4, 10))

    def test_train_scd(self):
        """train_scd trains on the given rows, embeds all rows, and saves a model scdae can load."""
        X = _data()
        settings = dict(n_components=2, loss_weights=[20, 200, 2, 5, 5, 0, 5, 5, 1, 1, 10],
                        encoder_widths=(16, 16), decoder_widths=(16, 16), off_manifold_radius=20.0,
                        n_replicates=2, max_epochs=10, patience=50, validation_fraction=0.1,
                        learning_rate=1e-4, steps_per_call=5, fast=False, verbose=False)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "models", "scd.npz")
            result = benchmark_ae.train_scd(X, np.arange(200), seed=43, settings=settings, save_path=path)
            reloaded = scdae.SCDAE.load(path)
        self.assertEqual(result["embs"].shape, (2, len(X), 2))
        self.assertTrue(np.isfinite(result["embs"]).all())
        self.assertEqual(result["best_epoch"].shape, (2,))
        self.assertEqual(result["best_val"].shape, (2,))
        self.assertFalse(reloaded.scale)
        np.testing.assert_allclose(reloaded.transform(X, replicate="all"), result["embs"], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
