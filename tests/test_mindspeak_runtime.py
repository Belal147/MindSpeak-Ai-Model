import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))   # test helpers live next to this file

import mindspeak_runtime as R  # noqa: E402
from test_bci2020 import write_dataset  # noqa: E402


class FixedCalibration(R.Calibration):
    """Calibration whose attempts always return the same probabilities (no EEG model)."""

    def __init__(self, probs, threshold, max_attempts=5):
        super().__init__(["A", "B"], None, threshold, max_attempts, 0.7, 0.0, 0)
        self.probs = np.asarray(probs, dtype=float)

    def attempt_proba(self, x, channel_names=None):
        return self.probs[None]


class RuntimeTests(unittest.TestCase):
    def test_resample_and_input_contract(self):
        x = np.random.default_rng(0).normal(size=(8, 250))
        self.assertEqual(R.resample_to_256(x, 250).shape, (8, 256))
        epoch = np.random.default_rng(1).normal(size=(8, 795))
        names = R.CHANNELS[::-1]
        np.testing.assert_array_equal(R.check_attempts(epoch[::-1], names)[0], epoch)
        with self.assertRaises(ValueError):
            R.check_attempts(epoch[:, :700])
        with self.assertRaises(ValueError):
            R.check_attempts(epoch[:7], R.CHANNELS[:7])

    def test_decision_acts_early_or_asks_to_repeat(self):
        epoch = np.zeros((8, 795))
        s = R.DecisionSession(FixedCalibration([0.7, 0.3], threshold=0.8))
        self.assertFalse(s.add_attempt(epoch)["done"])                 # 0.70 < 0.80
        out = s.add_attempt(epoch)                                      # 0.49/0.58 = 0.845
        self.assertTrue(out["done"])
        self.assertEqual((out["result"]["action"], out["result"]["word"], out["result"]["attempts"]), ("act", "A", 2))
        with self.assertRaises(RuntimeError):
            s.add_attempt(epoch)
        unsure = R.DecisionSession(FixedCalibration([0.5, 0.5], threshold=0.8, max_attempts=3))
        for _ in range(3):
            out = unsure.add_attempt(epoch)
        self.assertEqual((out["result"]["action"], out["result"]["attempts"]), ("repeat", 3))
        unsuitable = R.DecisionSession(FixedCalibration([0.99, 0.01], threshold=None, max_attempts=2))
        unsuitable.add_attempt(epoch)
        self.assertEqual(unsuitable.add_attempt(epoch)["result"]["action"], "repeat")

    def test_threshold_matches_the_early_stop_rule(self):
        # 2 sequences x 2 attempts x 2 words: posterior after attempt 1 and 2
        cum = np.array([[[0.60, 0.40], [0.80, 0.20]],     # true 0: confident (0.8) at attempt 2 -> correct
                        [[0.65, 0.35], [0.70, 0.30]]])    # true 1: wrong word reaches 0.65 at attempt 1
        truth = np.array([0, 1])
        out = R.sequential_outcome(cum, truth, 0.62)
        self.assertEqual(out["acted_fraction"], 1.0)
        self.assertEqual(out["accuracy_when_acting"], 0.5)
        self.assertEqual(out["mean_attempts"], 1.5)          # stops at attempt 2 and attempt 1
        out = R.sequential_outcome(cum, truth, 0.75)
        self.assertEqual((out["acted_fraction"], out["accuracy_when_acting"]), (0.5, 1.0))
        t, _ = R.choose_threshold(np.repeat(cum, 20, axis=0), np.repeat(truth, 20), 0.9)
        self.assertEqual(t, 0.71)                             # lowest threshold above 0.70, the wrong word's best
        uniform = np.full((60, 3, 3), 1 / 3)
        self.assertIsNone(R.choose_threshold(uniform, np.repeat([0, 1, 2], 20), 0.7)[0])
        rng = np.random.default_rng(0)
        proba = np.full((30, 3), 1 / 3)
        cum, truth = R.sequential_posteriors(proba, np.repeat([0, 1, 2], 10), 5, rng, 7)
        self.assertEqual(cum.shape, (21, 5, 3))

    def test_replay_demo_calibrates_saves_loads_and_decides(self):
        from demo_mindspeak import main
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            write_dataset(root, subjects=(1, 2))
            with redirect_stdout(io.StringIO()):
                result = main(["--data-dir", str(root), "--subjects", "1", "2", "--n-jobs", "1", "--show", "1",
                               "--output", str(root / "demo")])
            self.assertEqual(len(result["per_subject"]), 2)
            self.assertGreater(result["overall"]["decisions"], 0)
            if result["overall"]["acted"]:
                self.assertGreaterEqual(result["overall"]["accuracy_when_acting_percent"], 70)
            cal = R.Calibration.load(root / "demo" / "S01")
            self.assertEqual(cal.words, ["Help me", "Stop", "Thank you"])
            meta = json.loads((root / "demo" / "S01" / "calibration.json").read_text())
            meta["sample_rate"] = 250
            (root / "demo" / "S01" / "calibration.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                R.Calibration.load(root / "demo" / "S01")


if __name__ == "__main__":
    unittest.main()
