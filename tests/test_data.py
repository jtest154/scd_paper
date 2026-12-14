"""Processed datasets load with the paper's subsample and OOD splits (skipped if data/ is absent)."""
import os
import unittest

from scd_paper.data import default_data_dir, load_dataset

# (train, ood) sizes of the 10,000-point subsample used throughout the paper
EXPECTED = {"heme": ("train_day2", 2111, 7889),
            "pancreas": ("train_type_9_10", 1387, 8613),
            "tcga_gtex": ("BRCA", 9592, 408)}


class TestData(unittest.TestCase):
    def test_paper_datasets(self):
        for name, (split, n_tr, n_ood) in EXPECTED.items():
            path = os.path.join(default_data_dir(), {"heme": "data_train_heme.mat"}.get(name, f"data_{name}.mat"))
            if not os.path.exists(path):
                self.skipTest(f"{path} not present")
            with self.subTest(name=name):
                ds = load_dataset(name)
                self.assertEqual(ds.X.shape, (10000, 30))
                tr, od = ds.splits[split]
                self.assertEqual((len(tr), len(od)), (n_tr, n_ood))
                self.assertEqual(len(set(tr) & set(od)), 0)


if __name__ == "__main__":
    unittest.main()
