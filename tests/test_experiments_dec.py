"""Tests for the December experiment scripts (synthetic data only; the pipeline files are not modified)."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import exp_stats as S  # noqa: E402


def synthetic_trials(n, n_classes, rng, rows=(0, 2, 4, 6, 1), amp=4.0, n_ch=8, n_samples=795, freq=10.0):
    """Trials in the 795-sample layout (onset at 128, 256 Hz) with a class-specific 10 Hz burst."""
    y = np.arange(n) % n_classes
    rng.shuffle(y)
    t = np.arange(n_samples) / 256
    x = rng.normal(size=(n, n_ch, n_samples))
    burst = np.sin(2 * np.pi * freq * t) * ((t > 0.5) & (t < 2.5))
    for i, c in enumerate(y):
        x[i, rows[c]] += amp * burst
    return x, y


class StatsTests(unittest.TestCase):
    def test_binomial_mcnemar_holm(self):
        self.assertLess(S.binom_p(20, 50, 0.2), 0.05)
        self.assertGreater(S.binom_p(10, 50, 0.2), 0.4)
        self.assertEqual(S.p05_threshold(50, 0.2), 32.0)
        p, a, b = S.mcnemar_p([1, 1, 1, 0], [0, 0, 1, 0])
        self.assertEqual((a, b), (2, 0))
        self.assertAlmostEqual(p, 0.5)
        self.assertEqual(S.mcnemar_p([1, 0], [1, 0])[0], 1.0)
        self.assertEqual(S.holm([0.001, 0.03, 0.04]).tolist(), [True, False, False])
        self.assertEqual(S.wilcoxon_p([1, 2, 3], [1, 2, 3]), 1.0)


class TolMixedTests(unittest.TestCase):
    def fake_loader(self, root, subject, condition):
        rng = np.random.default_rng(subject * 7 + (1 if condition == "inner" else 2))
        xs, ys, ss = [], [], []
        for ses in (1, 2, 3):
            x, y = synthetic_trials(20 if condition == "inner" else 12, 4, rng, rows=(0, 2, 4, 6), amp=3.0)
            xs.append(x), ys.append(y), ss.append(np.full(len(y), ses))
        return {"x": np.concatenate(xs), "y": np.concatenate(ys), "session": np.concatenate(ss)}

    def test_end_to_end(self):
        import exp_tol_mixed as E
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(E.T, "load_subject", self.fake_loader):
            buf = io.StringIO()
            with redirect_stdout(buf):
                summary = E.main(["--subjects", "1", "2", "--folds", "3", "--n-jobs", "1",
                                  "--output", str(Path(directory) / "out")])
        text = buf.getvalue()
        self.assertIn("EXPERIMENT 1", text)
        self.assertIn("EXPERIMENT 4", text)
        row = summary["per_subject"][0]
        for p in E.PROTOCOLS:
            for b in E.BANKS:
                self.assertEqual(row[f"{p}|{b}|inner_only"]["n"], 60)       # every inner trial tested once
                self.assertEqual(row[f"{p}|{b}|mixed"]["n"], 60)
                self.assertEqual(row[f"{p}|{b}|control_pron"]["n"], 36)
        # the class signal is strong: inner-only must be far above chance
        self.assertGreater(summary["group"]["loso"]["full"]["inner_only"]["mean_percent"], 60)

    def test_band_drop_uses_first_four_bands(self):
        import exp_tol_mixed as E
        self.assertEqual(E.BANKS, {"full": 5, "no30-40": 4})
        from repro_bci2020 import FILTER_BANK
        self.assertEqual(FILTER_BANK[4], (30.0, 40.0))


class ElwasifyTests(unittest.TestCase):
    def test_filter_windows_model(self):
        import exp_elwasify_check as E
        t = np.arange(256) / 128
        x = np.stack([np.sin(2 * np.pi * f * t) for f in (2.0, 10.0, 25.0)])[None]
        y = E.band_reject_fft(x)
        power = lambda a: float(np.sqrt(np.mean(a ** 2)))
        self.assertGreater(power(y[0, 0]), 0.6)          # 2 Hz kept
        self.assertLess(power(y[0, 1]), 0.05)            # 10 Hz removed
        self.assertGreater(power(y[0, 2]), 0.6)          # 25 Hz kept
        raw = np.zeros((3, 8, 795))
        w = E.windows(E.preprocess(raw))
        self.assertEqual(w.shape, (3, 29, 32, 8))
        n = sum(p.numel() for p in E.build_model(8, 5).parameters())
        self.assertTrue(2.3e6 < n < 2.6e6, n)

    def fake_loader(self, root, subject, channels=None, verify=True):
        rng = np.random.default_rng(subject)
        xd, yd = synthetic_trials(60, 5, rng, freq=20.0)
        xt, yt = synthetic_trials(20, 5, rng, freq=20.0)
        return {"x_dev": xd, "y_dev": yd, "x_test": xt, "y_test": yt}

    def test_end_to_end(self):
        import exp_elwasify_check as E
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(E.D, "load_subject", self.fake_loader):
            buf = io.StringIO()
            with redirect_stdout(buf):
                summary = E.main(["--subjects", "1", "2", "--epochs", "2", "--patience", "2", "--device", "cpu",
                                  "--output", str(Path(directory) / "out")])
        b = summary["b_trial_level_official_test"]
        self.assertEqual(sum(r["n"] for r in b["per_subject"]), 40)    # official test trials only, once each
        self.assertIn("GAP (a) - (b)", buf.getvalue())
        a = summary["a_random_window_split"]
        self.assertEqual(a["test_windows"], round(2 * 80 * 29 * 0.1))


class EEGNetTests(unittest.TestCase):
    def fake_loader(self, root, subject, channels=None, verify=True):
        rng = np.random.default_rng(subject + 100)
        xd, yd = synthetic_trials(80, 5, rng, amp=6.0)
        xt, yt = synthetic_trials(25, 5, rng, amp=6.0)
        return {"x_dev": xd, "y_dev": yd, "x_test": xt, "y_test": yt}

    def test_end_to_end(self):
        import exp_eegnet_bci2020 as E
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(E.D, "load_subject", self.fake_loader):
            buf = io.StringIO()
            with redirect_stdout(buf):
                summary = E.main(["--subjects", "1", "2", "--seeds", "1", "--epochs", "3", "--patience", "3",
                                  "--n-jobs", "1", "--device", "cpu", "--output", str(Path(directory) / "out")])
        self.assertEqual(len(summary["per_subject"]), 2)
        self.assertEqual(summary["per_subject"][0]["fbts"]["n"], 25)
        self.assertGreater(summary["fbts"]["mean_percent"], 60)           # strong synthetic signal
        self.assertIn("Decision", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
