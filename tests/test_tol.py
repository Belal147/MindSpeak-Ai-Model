import io
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tol_data as T  # noqa: E402


def write_session(root, subject, session, n_inner=16, rng=None):
    """Synthetic derivative files in the real layout (128 BioSemi channels, -0.5..4.0 s, volts)."""
    import mne
    rng = rng or np.random.default_rng(subject * 10 + session)
    names = mne.channels.make_standard_montage("biosemi128").ch_names
    mapping = T.nearest_biosemi()[0]
    signal_rows = [names.index(mapping[c]) for c in ("F3", "FC3", "C3", "Cz")]
    conds = [1] * n_inner + [0] * 4 + [2] * 4
    classes = [i % 4 for i in range(n_inner)] + [0, 1, 2, 3] * 2
    n, times = len(conds), -0.5 + np.arange(1153) / 256
    x = rng.normal(size=(n, 128, 1153)) * 1e-6
    sine = np.sin(2 * np.pi * 10 * times) * ((times > 0.5) & (times < 3.0))
    for i, c in enumerate(classes):
        x[i, signal_rows[c]] += 3e-6 * sine
    samples = 40000 + np.arange(n) * 6500
    event_id = {name: 31 + i for i, name in enumerate(T.SPANISH)}
    events = np.column_stack([samples, np.zeros(n, int), [31 + c for c in classes]])
    info = mne.create_info(names, 256.0, "eeg")
    epochs = mne.EpochsArray(x, info, events=events, tmin=-0.5, event_id=event_id, verbose="ERROR")
    fif, dat = T.session_files(root, subject, session)
    fif.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(fif, overwrite=True, verbose="ERROR")
    np.column_stack([samples, classes, conds, np.full(n, session)]).astype(np.int64).dump(dat)
    return classes, conds


class Payload:
    def __reduce__(self):
        return (print, ("this must never run",))


class TolLoaderTests(unittest.TestCase):
    def test_restricted_unpickler_and_montage(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            bad = Path(directory) / "bad.dat"
            bad.write_bytes(pickle.dumps(Payload()))
            with self.assertRaises(pickle.UnpicklingError):
                T.read_events(bad)
        mapping, dist = T.nearest_biosemi()
        self.assertEqual(list(mapping), T.DEVICE_CHANNELS)
        self.assertEqual(mapping["Cz"], "A1")
        self.assertTrue(all(v < 25 for v in dist.values()))

    def test_session_alignment_condition_and_window(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            for ses in (1, 2, 3):
                write_session(root, 1, ses)
            d = T.load_subject(root, 1)
            self.assertEqual(d["x"].shape, (48, 8, 795))
            self.assertEqual(sorted(np.unique(d["session"])), [1, 2, 3])
            np.testing.assert_array_equal(np.bincount(d["y"]), [12, 12, 12, 12])
            x, y, times, _ = T.load_session(root, 1, 1, "inner", ["A1"])
            np.testing.assert_allclose(T.to_pipeline_epochs(x, times)[0, 0], x[0, 0, 128:923])
            _, dat = T.session_files(root, 1, 2)
            ev = T.read_events(dat)
            ev[0, 1] = (ev[0, 1] + 1) % 4
            ev.dump(dat)
            with self.assertRaises(ValueError):
                T.load_session(root, 1, 2)

    def test_repro_tol_end_to_end(self):
        from repro_tol import main
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            for subject in (1, 2):
                for ses in (1, 2, 3):
                    write_session(root, subject, ses)
            with redirect_stdout(io.StringIO()):
                summary = main(["--data-dir", str(root), "--subjects", "1", "2", "--n-jobs", "1",
                                "--output", str(root / "run")])
            row = summary["per_subject"][0]
            self.assertEqual(row["trials_per_session"], {1: 16, 2: 16, 3: 16})
            self.assertEqual(set(row["fbts_three"]["cross_session_per_held_out"]), {1, 2, 3})
            self.assertGreater(summary["fbts_three"]["cross_session"][0], 60)


if __name__ == "__main__":
    unittest.main()
