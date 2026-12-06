import unittest

import numpy as np

from eeg_pipeline import Preprocessing, prepare_eeg
from nemar_data import CHANNELS, extract_trials
from train_pressel import subject_split


def source_fixture():
    cells = np.empty((3, 2), dtype=object)
    for label in range(3):
        for repetition in range(2):
            cells[label, repetition] = (label * 10000 + repetition * 1000
                + np.arange(64)[:, None] * 10 + np.arange(1280)[None, :] / 1000.)
    return cells


class NemarSourceTests(unittest.TestCase):
    def test_original_trial_identity_channel_order_and_crop(self):
        cells = source_fixture()
        x, y, repetition = extract_trials(cells)
        self.assertEqual(CHANNELS, ["F3", "Fz", "FC3", "C3", "Cz", "CP3", "P3", "T7"])
        self.assertEqual(x.shape, (6, 8, 1024))
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(repetition, [0, 1, 0, 1, 0, 1])
        # Independent expected indices in the source 64-electrode acquisition order.
        expected_rows = [2, 1, 38, 7, 23, 43, 13, 8]
        np.testing.assert_allclose(x[3], cells[1, 1][expected_rows, :1024], atol=.001)
        # Exactly one example per original trial; none of the overlapping EDF epochs are used.
        self.assertEqual(len(x), cells.size)

    def test_wrong_source_shape_and_nonfinite_values_fail(self):
        with self.assertRaises(ValueError):
            extract_trials(source_fixture()[:2])
        cells = source_fixture()
        cells[0, 0] = np.zeros((64, 512))
        with self.assertRaises(ValueError):
            extract_trials(cells)
        cells = source_fixture()
        cells[0, 0][2, 0] = np.nan
        with self.assertRaises(ValueError):
            extract_trials(cells)

    def test_eight_channel_shared_preparation_and_heldout_subjects(self):
        raw, _, _ = extract_trials(source_fixture())
        config = Preprocessing(low_hz=8.)
        prepared = prepare_eeg(raw, 256., config)
        self.assertEqual(prepared.shape, (6, 8, 512))
        np.testing.assert_allclose(prepared[0], prepare_eeg(raw[0], 256., config), atol=1e-6)
        groups = np.repeat(np.arange(6), 6)
        labels = np.tile([0, 0, 1, 1, 2, 2], 6)
        parts = subject_split(labels, groups)
        for i, indices in enumerate(parts):
            self.assertEqual(set(labels[indices]), {0, 1, 2})
            for other in parts[:i]:
                self.assertFalse(set(groups[indices]) & set(groups[other]))


if __name__ == "__main__":
    unittest.main()
