"""Loader for "Thinking Out Loud" (Nieto et al., 2022; OpenNeuro ds003626), derivatives only.

Files per subject and session (BIDS derivatives):
  derivatives/sub-XX/ses-0Y/sub-XX_ses-0Y_eeg-epo.fif    MNE epochs, 128 EEG channels (BioSemi A1..D32),
                                                           256 Hz, -0.5 .. 4.0 s around the cue, volts
  derivatives/sub-XX/ses-0Y/sub-XX_ses-0Y_events.dat     numpy ndarray pickle: [sample, class, condition, session]
The authors' preprocessing: ear-lobe reference, 0.5-100 Hz zero-phase FIR, 50 Hz notch, ICA for eye/mouth.

Classes: 0 up (arriba), 1 down (abajo), 2 right (derecha), 3 left (izquierda).
Conditions: 0 pronounced, 1 inner speech, 2 visualized.
Trial timing (relative to the cue at 0 s): action ("say it in your head") from 0.5 to 3.0 s.

`to_pipeline_epochs` cuts each trial to the 795-sample layout used by repro_bci2020.py, with
the action start at sample 128, so the frozen BCI 2020 pipeline applies unchanged.

The events files are pickles; they are read with a restricted unpickler that only accepts
numpy arrays (no arbitrary code can run).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

CLASSES = ["up", "down", "right", "left"]
SPANISH = ["Arriba", "Abajo", "Derecha", "Izquierda"]
CONDITIONS = {"pronounced": 0, "inner": 1, "visualized": 2}
SUBJECTS = tuple(range(1, 11))
SESSIONS = (1, 2, 3)
SAMPLE_RATE = 256
ACTION_START_S = 0.5           # relative to the cue
PIPELINE_SAMPLES = 795         # same layout as BCI 2020: 0.5 s before action start .. +2.6 s
PIPELINE_ONSET = 128
DEVICE_CHANNELS = ["F3", "Fz", "FC3", "C3", "Cz", "CP3", "P3", "T7"]

_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"Refusing to load {module}.{name} from an events file")
        return super().find_class(module, name)


def read_events(path):
    with open(path, "rb") as handle:
        events = _NumpyOnlyUnpickler(handle).load()
    if not isinstance(events, np.ndarray) or events.ndim != 2 or events.shape[1] != 4:
        raise ValueError(f"{path}: expected an (n, 4) events array")
    return events.astype(np.int64)


def session_files(root, subject, session):
    folder = Path(root) / "derivatives" / f"sub-{subject:02d}" / f"ses-{session:02d}"
    stem = f"sub-{subject:02d}_ses-{session:02d}"
    return folder / f"{stem}_eeg-epo.fif", folder / f"{stem}_events.dat"


def nearest_biosemi(names=DEVICE_CHANNELS):
    """Nearest BioSemi-128 electrode to each 10-05 position (standard MNE head geometry)."""
    import mne
    biosemi = mne.channels.make_standard_montage("biosemi128").get_positions()["ch_pos"]
    standard = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    mapping, distances = {}, {}
    for name in names:
        dist = {k: float(np.linalg.norm(v - standard[name])) for k, v in biosemi.items()}
        best = min(dist, key=dist.get)
        mapping[name], distances[name] = best, dist[best] * 1000
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Two target sites mapped to the same BioSemi electrode.")
    return mapping, distances


def load_session(root, subject, session, condition="inner", channels=None):
    """Return x (trials, channels, times) in microvolts, y (0..3), times (s), channel names."""
    import mne
    fif, dat = session_files(root, subject, session)
    events = read_events(dat)
    epochs = mne.read_epochs(fif, preload=True, verbose="ERROR")
    if int(round(epochs.info["sfreq"])) != SAMPLE_RATE:
        raise ValueError(f"{fif.name}: expected {SAMPLE_RATE} Hz, got {epochs.info['sfreq']}")
    if len(epochs) != len(events) or not np.array_equal(epochs.events[:, 0], events[:, 0]):
        raise ValueError(f"{fif.name}: epochs and events file do not line up")
    codes = {v: k for k, v in epochs.event_id.items()}
    names = [codes.get(c) for c in epochs.events[:, 2]]
    if names != [SPANISH[c] for c in events[:, 1]]:
        raise ValueError(f"{fif.name}: class labels differ between the .fif and the events file")
    if not np.all(events[:, 3] == session):
        raise ValueError(f"{dat.name}: session column does not match")
    keep = events[:, 2] == CONDITIONS[condition]
    picks = channels if channels is not None else [c for c in epochs.ch_names if c[0] in "ABCD"]
    missing = [c for c in picks if c not in epochs.ch_names]
    if missing:
        raise ValueError(f"{fif.name}: missing channels {missing}")
    x = epochs.get_data(picks=picks)[keep] * 1e6
    if not np.isfinite(x).all():
        raise ValueError(f"{fif.name}: nonfinite values")
    return x, events[keep, 1], epochs.times.copy(), list(picks)


def to_pipeline_epochs(x, times):
    """Cut trials to 795 samples with the action start at sample 128 (BCI 2020 layout)."""
    start = int(np.argmin(np.abs(times - (ACTION_START_S - PIPELINE_ONSET / SAMPLE_RATE))))
    if not np.isclose(times[start], ACTION_START_S - PIPELINE_ONSET / SAMPLE_RATE, atol=1e-6):
        raise ValueError("Epoch time axis does not contain the expected start sample.")
    if start + PIPELINE_SAMPLES > x.shape[-1]:
        raise ValueError("Epochs are too short for the pipeline window.")
    return np.ascontiguousarray(x[..., start:start + PIPELINE_SAMPLES])


def load_subject(root, subject, condition="inner", device_montage=True):
    """All available sessions of one subject, cut to the pipeline layout."""
    mapping = nearest_biosemi()[0] if device_montage else None
    channels = [mapping[c] for c in DEVICE_CHANNELS] if device_montage else None
    xs, ys, ss = [], [], []
    names = None
    for session in SESSIONS:
        fif, dat = session_files(root, subject, session)
        if not (fif.is_file() and dat.is_file()):
            continue
        x, y, times, names = load_session(root, subject, session, condition, channels)
        xs.append(to_pipeline_epochs(x, times)), ys.append(y), ss.append(np.full(len(y), session))
    if not xs:
        raise FileNotFoundError(f"No sessions found for sub-{subject:02d}")
    return {"x": np.concatenate(xs), "y": np.concatenate(ys), "session": np.concatenate(ss),
            "channels": DEVICE_CHANNELS if device_montage else names, "source_channels": names}
