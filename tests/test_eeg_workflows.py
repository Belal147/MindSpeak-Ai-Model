import unittest
import numpy as np
from eeg_pipeline import CHANNELS, Preprocessing, prepare_eeg
from live_eeg import WindowBuffer
from train_pressel import subject_split


class PreprocessingTests(unittest.TestCase):
    def test_training_batch_matches_single_inference(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3,6,4096))
        config = Preprocessing()
        batch = prepare_eeg(x, 1024., config)
        self.assertEqual(batch.shape, (3,6,512))
        for i in range(3):
            np.testing.assert_allclose(batch[i], prepare_eeg(x[i],1024.,config), atol=1e-6)
        np.testing.assert_allclose(batch.mean(-1), 0, atol=1e-6)
        self.assertTrue(np.isfinite(prepare_eeg(np.ones((6,4096)),1024.,config)).all())

    def test_invalid_duration_and_values_rejected(self):
        with self.assertRaises(ValueError):
            prepare_eeg(np.zeros((6,1000)), 1024., Preprocessing())
        with self.assertRaises(ValueError):
            prepare_eeg(np.full((6,4096), np.nan), 1024., Preprocessing())

    def test_resampling_preserves_low_band(self):
        t=np.arange(4096)/1024.
        low=prepare_eeg(np.tile(np.sin(2*np.pi*10*t),(6,1)),1024.,Preprocessing())[0]
        freq=np.fft.rfftfreq(512,1/128.)
        self.assertAlmostEqual(freq[np.abs(np.fft.rfft(low)).argmax()],10.,delta=.5)


class SplitTests(unittest.TestCase):
    def test_subjects_disjoint_and_trials_partitioned(self):
        groups=np.repeat(np.arange(15),22)
        y=np.tile(np.repeat(np.arange(11),2),15)
        parts=subject_split(y,groups)
        self.assertEqual(len(set(np.concatenate(parts))),len(y))
        group_sets=[set(groups[idx]) for idx in parts]
        for i in range(3):
            for j in range(i):
                self.assertFalse(group_sets[i] & group_sets[j])


class LiveTests(unittest.TestCase):
    def test_buffer_waits_for_window_and_hop_and_bounds_memory(self):
        b=WindowBuffer(6,128,4,.5)
        self.assertIsNone(b.push(np.zeros((6,511))))
        self.assertEqual(b.push(np.zeros((6,1))).shape,(6,512))
        self.assertIsNone(b.push(np.zeros((6,63))))
        self.assertIsNotNone(b.push(np.zeros((6,1))))
        b.push(np.zeros((6,10000)))
        self.assertEqual(b.data.shape,(6,512))
        b.reset()
        self.assertIsNone(b.push(np.zeros((6,100))))


if __name__=='__main__':
    unittest.main()
