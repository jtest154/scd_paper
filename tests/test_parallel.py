"""GPU grouping and worker processes for concurrent training (no GPU needed)."""
import os
import tempfile
import unittest

from scd_paper.parallel import run_concurrent, split_gpus, visible_gpus


class TestParallel(unittest.TestCase):
    def test_run_concurrent(self):
        """Each job runs in its own worker process; results come back in job order."""
        jobs = [{"function": "builtins:dict", "kwargs": {"job": i}} for i in range(2)]
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_concurrent(jobs, [[], []], workdir=d), [{"job": 0}, {"job": 1}])

    def test_split(self):
        self.assertEqual(split_gpus(["0", "1", "2", "3"], 2), [["0", "1"], ["2", "3"]])
        self.assertEqual(split_gpus(["0", "1", "2"], 2), [["0", "1"], ["2"]])
        self.assertIsNone(split_gpus(["0"], 2))

    def test_visible_respects_env(self):
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
        try:
            self.assertEqual(visible_gpus(), ["2", "3"])
        finally:
            if old is None:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old


if __name__ == "__main__":
    unittest.main()
