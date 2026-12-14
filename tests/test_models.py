"""The baseline autoencoders of the benchmark (VAE, MICAE, MECAE) train and
return finite embeddings of all points."""
import unittest

import numpy as np

from scd_paper.models import JaxCurvatureAE, JaxVAE


def _data(n=300, d=10, seed=0):
    rng = np.random.RandomState(seed)
    t = rng.uniform(-1, 1, (n, 2))
    X = np.c_[t, t[:, :1] ** 2, rng.randn(n, d - 3) * 0.05] @ np.linalg.qr(rng.randn(d, d))[0]
    return X.astype(np.float32)


class TestModels(unittest.TestCase):
    def _check(self, cls, **kw):
        X = _data()
        idx = np.arange(len(X))
        m = cls(encoder_widths=(16, 16), decoder_widths=(16, 16), input_dim=X.shape[1], latent_dim=2,
                rng_seed=0, n_reps=2, K_steps=5, PATIENCE=50, save_models=False, **kw)
        emb = np.asarray(m.train(X, ind_train=idx[:200], ind_val=idx[200:], val_frac=0.1, num_epochs=10))
        self.assertEqual(emb.shape, (2, len(X), 2))
        self.assertTrue(np.isfinite(emb).all())

    def test_vae(self):
        self._check(JaxVAE, hparams=[1.0])

    def test_micae(self):
        self._check(JaxCurvatureAE, hparams=[0.1], curvature_type="intrinsic")

    def test_mecae(self):
        self._check(JaxCurvatureAE, hparams=[0.1], curvature_type="extrinsic")


if __name__ == "__main__":
    unittest.main()
