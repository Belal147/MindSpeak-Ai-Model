import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import ensemble_8ch as E
from nemar_data import CHANNELS, SOURCE_KEY
from repro_check_60ch import covariances, evaluate_subject, make_epochs

ROOT = Path(__file__).resolve().parent.parent


def synthetic_cells(reps, seed):
    rng = np.random.default_rng(seed)
    cells = np.empty((3, reps), dtype=object)
    for label in range(3):
        for r in range(reps):
            trial = rng.normal(size=(64, 1280)) * (1 + seed)        # subject-specific scale
            trial[[2, 1, 38][label]] *= 3.0                        # F3 / Fz / FC3 rows by class
            cells[label, r] = trial
    return cells


def write_dataset(root, reps=10):
    from scipy.io import savemat
    (root / "sourcedata").mkdir(parents=True)
    files = []
    for n in range(1, 7):
        path = root / "sourcedata" / f"sub-{n:02d}.mat"
        savemat(path, {SOURCE_KEY: synthetic_cells(reps, n)})
        files.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "sourcedata" / "sourcedata_provenance.json").write_text(json.dumps({"files": files}))


class AlignmentAndCropTests(unittest.TestCase):
    def test_alignment_whitens_training_reference_and_ignores_other_trials(self):
        rng = np.random.default_rng(0)
        mixing = rng.normal(size=(8, 8))
        x = np.einsum("cd,tds->tcs", mixing, rng.normal(size=(40, 8, 512)))
        matrix = E.ea_matrix(x[:30])
        aligned = E.apply_ea(x[:30], matrix)
        centered = aligned - aligned.mean(-1, keepdims=True)
        mean_cov = np.einsum("tcs,tds->cd", centered, centered) / (30 * 512)
        np.testing.assert_allclose(mean_cov, np.eye(8), atol=1e-8)
        changed = x.copy()
        changed[30:] *= 100                                          # held-out trials must not matter
        np.testing.assert_array_equal(E.ea_matrix(changed[:30]), matrix)

    def test_five_two_second_crops_half_second_stride(self):
        self.assertEqual(E.CROP_STARTS, (0, 64, 128, 192, 256))
        x = np.arange(2 * 8 * 512, dtype=float).reshape(2, 8, 512)
        crops = E.make_crops(x)
        self.assertEqual(crops.shape, (2, 5, 8, 256))
        np.testing.assert_array_equal(crops[1, 3], x[1, :, 192:448])
        raw = np.random.default_rng(1).normal(size=(3, 8, 1024))
        self.assertEqual(E.eegnet_inputs(raw, np.eye(8)).shape, (3, 5, 8, 256))
        with self.assertRaises(ValueError):
            E.to_model_rate(raw[:, :, :1000])

    def test_outer_folds_identical_to_baseline(self):
        from train_ensemble_8ch import outer_folds
        y = np.repeat([0, 1, 2], 20)
        x = np.random.default_rng(2).normal(size=(60, 8, 1024))
        _, baseline_fold, _ = evaluate_subject(covariances(make_epochs(x)), y, 5, 3, 42)
        np.testing.assert_array_equal(outer_folds(y, 5, 42), baseline_fold)


class EndToEndTests(unittest.TestCase):
    def test_train_resume_export_and_demo(self):
        from train_ensemble_8ch import main
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            write_dataset(root / "data")
            out = root / "run"
            argv = ["--data-dir", str(root / "data"), "--subjects", "sub-03", "sub-05", "--seeds", "2",
                    "--pretrain-epochs", "2", "--finetune-epochs", "2", "--threads", "1", "--n-jobs", "1",
                    "--device", "cpu", "--baseline", str(root / "none.json"), "--output", str(out)]
            with redirect_stdout(io.StringIO()):
                summary = main(argv)
            self.assertEqual(len(summary["ensemble_seed_means_percent"]), 2)
            self.assertEqual([p["subject"] for p in summary["per_subject"]], ["sub-03", "sub-05"])
            self.assertIsNone(summary["extra_filtering"])
            export = out / "export"
            self.assertEqual(json.loads((export / "manifest.json").read_text())["subjects"], ["sub-03", "sub-05"])
            with np.load(export / "heldout_demo.npz") as f:
                self.assertEqual(f["data"].shape, (12, 8, 1024))       # 2 subjects x fold-0 test trials
                self.assertEqual(f["channel_names"].tolist(), CHANNELS)
            # Existing run is protected; --resume reuses saved units and reproduces the numbers.
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), \
                    unittest.mock.patch("sys.stderr", io.StringIO()):
                main(argv)
            with redirect_stdout(io.StringIO()):
                again = main(argv + ["--resume"])
            self.assertEqual(again["ensemble_seed_means_percent"], summary["ensemble_seed_means_percent"])
            argv3 = list(argv)
            argv3[argv3.index("--seeds") + 1] = "3"
            with redirect_stdout(io.StringIO()):
                extended = main(argv3 + ["--resume"])
            self.assertEqual(extended["ensemble_seed_means_percent"][:2], summary["ensemble_seed_means_percent"])
            self.assertEqual(len(extended["ensemble_seed_means_percent"]), 3)
            argv4 = argv + ["--resume", "--finetune-lr", "0.01"]
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), \
                    unittest.mock.patch("sys.stderr", io.StringIO()):
                main(argv4)
            demo = subprocess.run([sys.executable, "-B", str(ROOT / "demo_nemar.py"), "--run-dir", str(export),
                                   "--check", "2", "--verify", "--threads", "1"],
                                  capture_output=True, text=True, cwd=ROOT, timeout=300)
            self.assertEqual(demo.returncode, 0, demo.stderr[-2000:])
            self.assertIn("VERIFIED", demo.stdout)
            self.assertIn("RECOMPUTED fold-0 held-out test", demo.stdout)


if __name__ == "__main__":
    unittest.main()
