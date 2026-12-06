import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from nemar_data import CHANNELS, SOURCE_CHANNELS, SOURCE_KEY
from repro_check_60ch import (EEG60_ROWS, EOG_ROWS_ZERO_BASED, covariances, evaluate_subject,
                              extract_raw_trials, make_epochs, montage_rows, run)


def synthetic_cells(reps=20, seed=0, rows=64):
    """Class-dependent channel power so a working pipeline must beat chance."""
    rng = np.random.default_rng(seed)
    cells = np.empty((3, reps), dtype=object)
    for label in range(3):
        for r in range(reps):
            trial = rng.normal(size=(rows, 1280))
            trial[label * 10:(label * 10) + 10] *= 3.0
            cells[label, r] = trial
    return cells


class ReproCheckTests(unittest.TestCase):
    def test_montages_exclude_eog_and_keep_cp3_fix(self):
        rows60, names60 = montage_rows("60ch")
        self.assertEqual(len(rows60), 60)
        self.assertFalse(set(rows60) & set(EOG_ROWS_ZERO_BASED))
        rows8, names8 = montage_rows("8ch")
        self.assertEqual(names8, CHANNELS)
        self.assertEqual(rows8, [2, 1, 38, 7, 23, 43, 13, 8])
        self.assertEqual(SOURCE_CHANNELS[43], "CP3")

    def test_raw_amplitudes_and_overlapping_epochs(self):
        cells = synthetic_cells(reps=2)
        x, y, rep = extract_raw_trials(cells, list(EEG60_ROWS))
        self.assertEqual(x.shape, (6, 60, 1024))
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 2, 2])
        # No filtering or normalization: values are the source samples.
        np.testing.assert_array_equal(x[3], cells[1, 1][list(EEG60_ROWS), :1024])
        e = make_epochs(x)
        self.assertEqual(e.shape, (18, 60, 512))
        np.testing.assert_array_equal(e[4], x[1, :, 256:768])   # trial 1, epoch 1-3 s
        np.testing.assert_array_equal(e[5], x[1, :, 512:1024])  # trial 1, epoch 2-4 s

    def test_nested_cv_learns_and_covers_each_trial_once(self):
        x, y, _ = extract_raw_trials(synthetic_cells(reps=20), list(EEG60_ROWS))
        proba, fold, chosen = evaluate_subject(covariances(make_epochs(x)), y, folds=5, inner_folds=3)
        self.assertEqual(proba.shape, (60, 3))
        np.testing.assert_allclose(proba.sum(1), 1, atol=1e-6)
        self.assertEqual(sorted(np.bincount(fold)), [12] * 5)
        self.assertEqual(len(chosen), 5)
        self.assertGreater(np.mean(proba.argmax(1) == y), .9)

    def test_end_to_end_run_with_checksum_and_80_row_trials(self):
        from scipy.io import savemat
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            (root / "sourcedata").mkdir()
            mat = root / "sourcedata" / "sub-03.mat"
            savemat(mat, {SOURCE_KEY: synthetic_cells(reps=15, rows=80)})
            digest = hashlib.sha256(mat.read_bytes()).hexdigest()
            (root / "sourcedata" / "sourcedata_provenance.json").write_text(
                json.dumps({"files": [{"file": "sub-03.mat", "sha256": digest}]}))
            out = root / "run"
            args = Namespace(data_dir=str(root), montage="8ch", subjects=["sub-03"], folds=5,
                             inner_folds=3, seed=42, output=str(out), n_jobs=1)
            with redirect_stdout(io.StringIO()):
                run(args)
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertEqual(metrics["per_subject"][0]["trials"], 45)
            self.assertGreater(metrics["mean_accuracy_percent"], 90)
            self.assertIsNone(metrics["extra_filtering"])
            lines = (out / "trial_predictions.csv").read_text().strip().splitlines()
            self.assertEqual(len(lines), 46)
            with self.assertRaises(FileExistsError):
                run(args)


if __name__ == "__main__":
    unittest.main()
