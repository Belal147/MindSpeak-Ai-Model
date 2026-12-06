import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import bci2020_data as D
from repro_bci2020 import SCHEMES, bandpass, configs, dev_cv, features, main, make_epochs

CLAB = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8",
        "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10",
        "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6", "FT9", "FT7", "FC3", "FC4", "FT8", "FT10", "C5", "C1",
        "C2", "C6", "TP7", "CP3", "CPz", "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8"]
T = -500.0 + np.arange(D.N_SAMPLES) * 1000.0 / D.SAMPLE_RATE


def trials(y, seed):
    """Raw-looking trials: DC offset + noise; class sets 10 Hz power on F3, C3 or Cz rows."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(y), 64, D.N_SAMPLES)) + 25.0
    sine = np.sin(2 * np.pi * 10 * np.arange(D.N_SAMPLES) / D.SAMPLE_RATE)
    rows = [CLAB.index(c) for c in ("F3", "C3", "Cz", "P3", "T7")]
    for i, label in enumerate(y):
        x[i, rows[label]] += 3.0 * sine * rng.uniform(0.8, 1.2)
    return x


def write_v5(path, key, x, y):
    from scipy.io import savemat
    onehot = np.eye(5)[:, y]
    savemat(path, {key: {"x": x.transpose(2, 1, 0), "y": onehot, "fs": 256.0, "t": T,
                         "clab": np.array(CLAB, dtype=object), "className": np.array(D.MAT_CLASS_NAMES, dtype=object),
                         "file": "sub", "title": "syn"}})


def write_v73(path, x):
    import h5py
    with h5py.File(path, "w") as h5:
        refs = h5.create_group("#refs#")
        epo = h5.create_group("epo_test")
        epo.create_dataset("x", data=x)
        epo.create_dataset("fs", data=np.array([[256.0]]))
        epo.create_dataset("t", data=T.reshape(-1, 1))
        ref_list = []
        for i, name in enumerate(CLAB):
            ds = refs.create_dataset(f"c{i}", data=np.array([[ord(ch)] for ch in name], dtype=np.uint16))
            ref_list.append(ds.ref)
        epo.create_dataset("clab", data=np.array(ref_list, dtype=h5py.ref_dtype).reshape(-1, 1))


def write_dataset(root, subjects=(1, 2), n_train=40, n_val=10):
    import openpyxl
    for folder in ("Training set", "Validation set", "Test set"):
        (root / folder).mkdir(parents=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Track3"
    truth = {}
    for s in subjects:
        y_tr, y_va = np.arange(n_train) % 5, np.arange(n_val) % 5
        y_te = np.random.default_rng(100 + s).permutation(np.arange(50) % 5)
        write_v5(root / D.relative_path("train", s), "epo_train", trials(y_tr, s), y_tr)
        write_v5(root / D.relative_path("validation", s), "epo_validation", trials(y_va, 10 + s), y_va)
        x_te = trials(y_te, 20 + s)
        write_v73(root / D.relative_path("test", s), x_te)
        col = 2 * s
        ws.cell(row=2, column=col, value=f"Data_Sample{s:02d}")
        ws.cell(row=3, column=col, value="Trial #")
        ws.cell(row=3, column=col + 1, value="True Label")
        for i, label in enumerate(y_te):
            ws.cell(row=4 + i, column=col, value=i + 1)
            ws.cell(row=4 + i, column=col + 1, value=int(label) + 1)
        truth[s] = (x_te, y_te)
    wb.save(root / D.ANSWER_SHEET)
    lines = ["sha256\tpath\tsource_url"]
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}\t{rel}\thttps://example")
    (root / "MANIFEST.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return truth


class LoaderTests(unittest.TestCase):
    def test_layouts_labels_channels_and_checksums(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            truth = write_dataset(root, subjects=(3,))
            d = D.load_subject(root, 3, D.DEVICE_CHANNELS)
            self.assertEqual(d["x_dev"].shape, (50, 8, 795))
            self.assertEqual(d["x_test"].shape, (50, 8, 795))
            self.assertEqual(d["channels"], D.DEVICE_CHANNELS)
            np.testing.assert_array_equal(d["y_test"], truth[3][1])
            np.testing.assert_array_equal(d["x_test"][:, 5], truth[3][0][:, CLAB.index("CP3")])
            np.testing.assert_array_equal(d["y_dev"][:5], [0, 1, 2, 3, 4])
            full = D.load_subject(root, 3, None)
            self.assertEqual(full["channels"], CLAB)
            np.testing.assert_array_equal(full["x_dev"][:, CLAB.index("T7")], d["x_dev"][:, 7])
            path = root / D.relative_path("validation", 3)
            path.write_bytes(path.read_bytes() + b"\0")
            with self.assertRaises(ValueError):
                D.load_subject(root, 3, D.DEVICE_CHANNELS)
            with self.assertRaises(ValueError):
                D.load_split(root, 3, "train", ["F3", "XX"])


class PipelineTests(unittest.TestCase):
    def test_epoch_windows_start_at_onset(self):
        x = np.arange(2 * 3 * 795, dtype=float).reshape(2, 3, 795)
        single = make_epochs(x, "single")
        self.assertEqual(single.shape, (2, 3, 512))
        np.testing.assert_array_equal(single[1], x[1, :, 128:640])
        three = make_epochs(x, "three")
        self.assertEqual(three.shape, (6, 3, 256))
        np.testing.assert_array_equal(three[4], x[1, :, 256:512])
        np.testing.assert_array_equal(three[5], x[1, :, 384:640])
        self.assertEqual(len(configs()), 8)

    def test_filter_is_per_trial_and_removes_dc(self):
        x = np.random.default_rng(0).normal(size=(4, 2, 795)) + 50.0
        f = bandpass(x, 1.0, 40.0)
        self.assertLess(abs(f[:, :, 128:640].mean()), 0.5)
        changed = x.copy()
        changed[1:] *= 10
        np.testing.assert_array_equal(bandpass(changed, 1.0, 40.0)[0], f[0])

    def test_dev_cv_learns_both_families(self):
        y = np.arange(60) % 5
        x = trials(y, 7)[:, [CLAB.index(c) for c in D.DEVICE_CHANNELS]]
        for config in (configs()[0], configs()[-1]):
            proba, chosen = dev_cv(features(x, config), y, config, 5, 3, 42, 1)
            self.assertEqual(proba.shape, (60, 5))
            self.assertEqual(len(chosen), 5)
            self.assertGreater(np.mean(proba.argmax(1) == y), 0.8, config["name"])
            self.assertEqual(len(SCHEMES[config["scheme"]]), features(x[:2], config).shape[0] // 2)


class EndToEndTests(unittest.TestCase):
    def test_search_select_test_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            write_dataset(root, subjects=(1, 2))
            argv = ["--data-dir", str(root), "--subjects", "1", "2", "--n-jobs", "1", "--output", str(root / "run")]
            with redirect_stdout(io.StringIO()):
                summary = main(argv)
            self.assertEqual(len(summary["config_search_dev_cv"]), 8)
            self.assertEqual(set(summary["results"]), {"8ch_ts", "8ch_fbts", "64ch_ts"})
            self.assertEqual(summary["results"]["64ch_ts"]["config"]["name"], summary["selected"]["single_band"])
            self.assertGreater(summary["results"]["8ch_ts"]["test_mean"], 60)
            self.assertEqual(len(summary["results"]["8ch_ts"]["per_subject"][0]["test_predictions"]), 50)
            with self.assertRaises(FileExistsError), redirect_stdout(io.StringIO()):
                main(argv)


if __name__ == "__main__":
    unittest.main()


class SubsetAndFixedConfigTests(unittest.TestCase):
    def test_restricted_decision_and_remap(self):
        from subset_bci2020 import remap, restricted_accuracy
        proba = np.array([[.1, .5, .4, 0, 0], [.6, .1, .3, 0, 0], [.2, .3, .5, 0, 0], [0, .9, .1, 0, 0]])
        y = np.array([2, 0, 2, 3])
        # subset {0, 2}: trial0 -> 2 (correct), trial1 -> 0 (correct), trial2 -> 2 (correct); trial3 excluded
        self.assertEqual(restricted_accuracy(proba, y, (0, 2)), 100.0)
        self.assertEqual(restricted_accuracy(proba, y, (1, 2)), 50.0)   # trial0 -> 1 (wrong), trial2 -> 2 (right)
        np.testing.assert_array_equal(remap(np.array([4, 1, 4]), (1, 4)), [1, 0, 1])

    def test_subset_run_and_fixed_config_run(self):
        from subset_bci2020 import main as subset_main
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            write_dataset(root, subjects=(1, 2))
            with redirect_stdout(io.StringIO()):
                summary = subset_main(["--data-dir", str(root), "--subjects", "1", "2", "--n-jobs", "1",
                                       "--output", str(root / "subsets")])
            self.assertEqual(set(summary["results"]), {"2", "3", "4"})
            self.assertEqual(len(summary["dev_ranking"]["3"]), 10)
            r2 = summary["results"]["2"]
            self.assertEqual(r2["common_per_subject"][0]["n_test"], 20)
            self.assertEqual(r2["chance_percent"], 50.0)
            self.assertGreater(r2["common_test_mean"], 70)
            with redirect_stdout(io.StringIO()):
                fixed = main(["--data-dir", str(root), "--subjects", "1", "--n-jobs", "1", "--fixed-config",
                              "fbts_three", "--montage", "8ch", "--output", str(root / "fixed")])
            self.assertEqual(fixed["result"]["config"]["name"], "fbts_three")
            self.assertEqual(len(fixed["result"]["per_subject"]), 1)


class MultiAttemptTests(unittest.TestCase):
    def test_product_rule_exact_groups_itr_threshold(self):
        from multiattempt_bci2020 import combined_posterior, groups, itr_bits, pick_threshold
        p = combined_posterior(np.log(np.array([[0.6, 0.4], [0.6, 0.4]])))
        np.testing.assert_allclose(p, [0.36 / 0.52, 0.16 / 0.52])
        y = np.repeat([0, 1, 2], 10)
        proba = np.full((30, 3), 1 / 3)
        post, truth = groups(proba, y, 3)
        self.assertEqual(len(post), 3 * 120)                     # all C(10, 3) groups per word
        np.testing.assert_array_equal(np.bincount(truth), [120, 120, 120])
        self.assertEqual(itr_bits(4, 0.25), 0.0)
        self.assertAlmostEqual(itr_bits(4, 0.3583), 0.0417, places=3)
        self.assertIsNone(pick_threshold(post, truth, 0.9))       # uniform posteriors never reach 90%

    def test_end_to_end_accuracy_rises_with_attempts(self):
        from multiattempt_bci2020 import main as multi_main
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            write_dataset(root, subjects=(1, 2))
            with redirect_stdout(io.StringIO()):
                summary = multi_main(["--data-dir", str(root), "--subjects", "1", "2", "--n-jobs", "1",
                                      "--dev-groups", "50", "--subsets-metrics", str(root / "none.json"),
                                      "--output", str(root / "multi")])
            self.assertEqual(set(summary["results"]), {"2", "3", "4", "5"})
            rows = summary["results"]["5"]["attempts"]
            self.assertEqual([r["attempts"] for r in rows], [1, 2, 3, 4, 5])
            self.assertGreaterEqual(rows[2]["test_accuracy_percent"], rows[0]["test_accuracy_percent"])
            self.assertEqual(summary["results"]["3"]["words"], ["Help me", "Stop", "Thank you"])
