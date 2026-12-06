"""Loader for BCI Competition 2020 Track 3 (imagined speech; Jeong et al., 2022).

Folder layout (Hugging Face mirror of OSF pq7vb, byte-identical source files):
  Data/jeong2022/
    MANIFEST.tsv                       sha256 + path of every source file
    Training set/Data_SampleNN.mat     MATLAB v5, epo_train.x = time x channels x trials (uV)
    Validation set/Data_SampleNN.mat   MATLAB v5, epo_validation
    Test set/Data_SampleNN.mat         MATLAB v7.3 / HDF5, epo_test.x = trials x channels x time
    Test set/Track3_Answer Sheet_Test.xlsx   sheet Track3: test labels (event codes 1-5)

Every array returned here is raw (unfiltered) source data in microvolts, shaped
(trials, channels, 795 samples), 256 Hz, time -500 ms ... 2601.5625 ms.
Labels are 0..4 in CLASSES order (event codes 1..5).
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

CLASSES = ["Hello", "Help me", "Stop", "Thank you", "Yes"]
MAT_CLASS_NAMES = ["Hello", "Helpme", "Stop", "Thankyou", "Yes"]
SAMPLE_RATE = 256
N_SAMPLES = 795
T_START_MS = -500.0
ONSET_INDEX = 128                      # sample at 0 ms (imagery onset)
DEVICE_CHANNELS = ["F3", "Fz", "FC3", "C3", "Cz", "CP3", "P3", "T7"]
SPLITS = {"train": ("Training set", "epo_train"),
          "validation": ("Validation set", "epo_validation"),
          "test": ("Test set", "epo_test")}
ANSWER_SHEET = "Test set/Track3_Answer Sheet_Test.xlsx"
SUBJECTS = tuple(range(1, 16))


def manifest_hashes(root):
    with (Path(root) / "MANIFEST.tsv").open(encoding="utf-8", newline="") as handle:
        return {row["path"]: row["sha256"] for row in csv.DictReader(handle, delimiter="\t")}


def verify_file(root, relative, hashes):
    expected = hashes.get(relative)
    if expected is None:
        raise ValueError(f"{relative} is not listed in MANIFEST.tsv")
    with (Path(root) / relative).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {relative}")


def relative_path(split, subject):
    return f"{SPLITS[split][0]}/Data_Sample{subject:02d}.mat"


def _check_time(t):
    t = np.asarray(t, dtype=float).ravel()
    if len(t) != N_SAMPLES or not np.isclose(t[0], T_START_MS) or not np.isclose(t[ONSET_INDEX], 0.0):
        raise ValueError("Unexpected epoch time axis.")


def _load_v5(path, key):
    from scipy.io import loadmat
    epo = loadmat(path, squeeze_me=True, struct_as_record=False)[key]
    if int(epo.fs) != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {epo.fs}")
    _check_time(epo.t)
    if [str(c) for c in np.atleast_1d(epo.className)] != MAT_CLASS_NAMES:
        raise ValueError(f"{path}: unexpected class names")
    x = np.asarray(epo.x, dtype=np.float64)                       # time x channels x trials
    if x.ndim != 3 or x.shape[0] != N_SAMPLES:
        raise ValueError(f"{path}: unexpected x shape {x.shape}")
    x = np.ascontiguousarray(x.transpose(2, 1, 0))               # trials x channels x time
    onehot = np.asarray(epo.y)
    if onehot.shape != (len(CLASSES), x.shape[0]) or not np.array_equal(onehot.sum(0), np.ones(x.shape[0])):
        raise ValueError(f"{path}: labels are not one-hot 5 x trials")
    return x, onehot.argmax(0).astype(np.int64), [str(c) for c in np.atleast_1d(epo.clab)]


def _h5_strings(h5, refs):
    return ["".join(map(chr, np.asarray(h5[ref][()]).ravel())) for ref in np.asarray(refs).ravel()]


def _load_v73(path, key):
    import h5py
    with h5py.File(path, "r") as h5:
        epo = h5[key]
        if int(np.asarray(epo["fs"]).ravel()[0]) != SAMPLE_RATE:
            raise ValueError(f"{path}: unexpected sampling rate")
        _check_time(epo["t"][()])
        x = np.asarray(epo["x"][()], dtype=np.float64)           # trials x channels x time (HDF5 order)
        clab = _h5_strings(h5, epo["clab"][()])
    if x.ndim != 3 or x.shape[1:] != (len(clab), N_SAMPLES):
        raise ValueError(f"{path}: unexpected x shape {x.shape}")
    return x, clab


def test_labels(root, subject):
    """Event codes from the released answer sheet -> 0..4, in original trial order."""
    import openpyxl
    workbook = openpyxl.load_workbook(Path(root) / ANSWER_SHEET, read_only=True, data_only=True)
    try:   # read-only workbooks keep the file open until closed (locks the file on Windows)
        rows = list(workbook["Track3"].iter_rows(min_row=2, max_row=53, values_only=True))
    finally:
        workbook.close()
    name = f"Data_Sample{subject:02d}"
    if name not in rows[0]:
        raise ValueError(f"{name} not found in the answer sheet")
    col = list(rows[0]).index(name)
    if rows[1][col] != "Trial #" or rows[1][col + 1] != "True Label":
        raise ValueError("Unexpected answer-sheet header layout.")
    trials = [r[col] for r in rows[2:52]]
    codes = [r[col + 1] for r in rows[2:52]]
    if trials != list(range(1, 51)) or not set(codes) <= {1, 2, 3, 4, 5}:
        raise ValueError(f"{name}: unexpected answer-sheet content")
    return np.asarray(codes, dtype=np.int64) - 1


def load_split(root, subject, split, channels=None, hashes=None):
    """Return x (trials, channels, 795) raw uV, y (0..4), channel names."""
    root = Path(root)
    relative = relative_path(split, subject)
    if hashes is not None:
        verify_file(root, relative, hashes)
    folder, key = SPLITS[split]
    if split == "test":
        x, clab = _load_v73(root / relative, key)
        y = test_labels(root, subject)
        if hashes is not None:
            verify_file(root, ANSWER_SHEET, hashes)
    else:
        x, y, clab = _load_v5(root / relative, key)
    if len(y) != len(x):
        raise ValueError(f"{relative}: {len(x)} trials but {len(y)} labels")
    if not np.isfinite(x).all():
        raise ValueError(f"{relative}: nonfinite EEG values")
    if channels is not None:
        missing = [c for c in channels if c not in clab]
        if missing:
            raise ValueError(f"{relative}: missing channels {missing}")
        x = x[:, [clab.index(c) for c in channels], :]
        clab = list(channels)
    return x, y, clab


def load_subject(root, subject, channels=None, verify=True):
    """Development set (training + validation, 350 trials) and official test set (50 trials)."""
    hashes = manifest_hashes(root) if verify else None
    xt, yt, ct = load_split(root, subject, "train", channels, hashes)
    xv, yv, cv = load_split(root, subject, "validation", channels, hashes)
    xs, ys, cs = load_split(root, subject, "test", channels, hashes)
    if not (ct == cv == cs):
        raise ValueError(f"Subject {subject}: channel order differs between splits")
    return {"x_dev": np.concatenate([xt, xv]), "y_dev": np.concatenate([yt, yv]),
            "x_test": xs, "y_test": ys, "channels": ct,
            "dev_source": np.array(["train"] * len(yt) + ["validation"] * len(yv))}
