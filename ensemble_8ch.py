"""8-channel MindSpeak ensemble: EEGNet (Euclidean-aligned crops) + Riemannian tangent space.

Shared by train_ensemble_8ch.py (training/evaluation) and demo_nemar.py (inference)
so both apply byte-identical preprocessing.

Signal contract (input to every function here): raw 8-channel source EEG at 256 Hz,
4 s windows (1024 samples), channel order nemar_data.CHANNELS, source units.
No extra causal filter and no per-window z-scoring anywhere.

EEGNet branch: 256 -> 128 Hz polyphase decimation of the whole 4 s window
(anti-alias FIR at 64 Hz; source data are already 8-70 Hz) -> per-subject Euclidean
Alignment -> five 2 s crops, 0.5 s stride -> mean of crop softmax.
Riemannian branch: identical to repro_check_60ch.py (three 2 s epochs at 256 Hz,
OAS covariance, tangent space, logistic regression) -> mean of epoch probabilities.
Ensemble: unweighted mean of the two branch probabilities (fixed a priori, not tuned).
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from nemar_data import CHANNELS, CLASSES, SAMPLE_RATE

MODEL_RATE = 128
DECIMATION = SAMPLE_RATE // MODEL_RATE
WINDOW_SECONDS = 4.0
CROP_SECONDS = 2.0
CROP_STRIDE_SECONDS = 0.5
N_WINDOW = int(round(WINDOW_SECONDS * SAMPLE_RATE))
N_CROP = int(round(CROP_SECONDS * MODEL_RATE))
CROP_STRIDE = int(round(CROP_STRIDE_SECONDS * MODEL_RATE))
CROP_STARTS = tuple(range(0, int(WINDOW_SECONDS * MODEL_RATE) - N_CROP + 1, CROP_STRIDE))
N_CROPS = len(CROP_STARTS)
EEGNET_KWARGS = {"kernel_length": MODEL_RATE // 2, "drop_prob": 0.25}
CONTRACT_VERSION = "nemar_8ch_ensemble_v3"

assert SAMPLE_RATE % MODEL_RATE == 0 and N_CROPS == 5


def check_window(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != len(CHANNELS) or x.shape[2] != N_WINDOW:
        raise ValueError(f"Expected (trials, {len(CHANNELS)}, {N_WINDOW}) raw 4 s windows at "
                         f"{SAMPLE_RATE} Hz, got {x.shape}.")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG values.")
    return x


def to_model_rate(x):
    from scipy.signal import resample_poly
    return resample_poly(check_window(x), 1, DECIMATION, axis=-1)


def ea_matrix(x_model_rate):
    """Euclidean Alignment whitening matrix R^-1/2 from the given trials only.

    R is the mean of per-trial spatial covariances. Pass training trials only;
    the result is then applied unchanged to that subject's held-out trials.
    """
    x = np.asarray(x_model_rate, dtype=np.float64)
    if x.ndim != 3 or len(x) < 2:
        raise ValueError("Euclidean Alignment needs at least two trials.")
    centered = x - x.mean(axis=-1, keepdims=True)
    reference = np.einsum("tcs,tds->cd", centered, centered) / (len(x) * x.shape[-1])
    values, vectors = np.linalg.eigh((reference + reference.T) / 2)
    if values.min() <= values.max() * 1e-12:
        raise ValueError("Reference covariance is singular; Euclidean Alignment undefined.")
    return (vectors * values ** -0.5) @ vectors.T


def apply_ea(x_model_rate, matrix):
    return np.einsum("cd,tds->tcs", matrix, x_model_rate)


def make_crops(x_model_rate):
    """(trials, ch, 512) -> (trials, 5, ch, 256)."""
    return np.stack([x_model_rate[:, :, s:s + N_CROP] for s in CROP_STARTS], axis=1)


def eegnet_inputs(raw, matrix):
    """Raw 4 s windows -> float32 crops (trials, 5, ch, 256) aligned with `matrix`."""
    return make_crops(apply_ea(to_model_rate(raw), matrix)).astype(np.float32)


def build_eegnet():
    from eeg_pipeline import build_model
    return build_model(len(CHANNELS), len(CLASSES), N_CROP, EEGNET_KWARGS)


def eegnet_proba(model, crops, device="cpu", batch=256):
    """Mean softmax over the 5 crops of each trial."""
    import torch
    n_trials = crops.shape[0]
    flat = torch.from_numpy(np.ascontiguousarray(crops.reshape(-1, *crops.shape[2:])))
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(flat), batch):
            out.append(torch.softmax(model(flat[i:i + batch].to(device)), dim=1).cpu().numpy())
    return np.concatenate(out).reshape(n_trials, N_CROPS, -1).mean(axis=1)


def ts_proba(pipeline, raw):
    from repro_check_60ch import N_EPOCHS, covariances, make_epochs
    raw = check_window(raw)
    p = pipeline.predict_proba(covariances(make_epochs(raw)))
    return p.reshape(len(raw), N_EPOCHS, -1).mean(axis=1)


class EnsemblePredictor:
    """Loads an exported folder: manifest.json + per-subject eegnet.pt, ea.npy, ts.joblib."""

    def __init__(self, folder, device="cpu"):
        import joblib
        import torch
        started = perf_counter()
        self.folder = Path(folder)
        manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("contract_version") != CONTRACT_VERSION:
            raise ValueError("Export does not use the nemar_8ch_ensemble_v3 contract.")
        if manifest["channel_names"] != CHANNELS or manifest["class_names"] != CLASSES:
            raise ValueError("Export channel/class order differs from this code.")
        if manifest["sample_rate"] != SAMPLE_RATE or manifest["n_window"] != N_WINDOW:
            raise ValueError("Export window contract differs from this code.")
        self.channel_names, self.class_names = list(CHANNELS), list(CLASSES)
        self.device = torch.device(device)
        self.subjects = {}
        for subject in manifest["subjects"]:
            path = self.folder / subject
            payload = torch.load(path / "eegnet.pt", map_location="cpu", weights_only=True)
            if payload.get("model_kwargs") != EEGNET_KWARGS:
                raise ValueError(f"{subject}: EEGNet hyperparameters differ from this code.")
            model = build_eegnet()
            model.load_state_dict(payload["model_state_dict"])
            model.to(self.device).eval()
            matrix = np.load(path / "ea.npy", allow_pickle=False)
            if matrix.shape != (len(CHANNELS), len(CHANNELS)) or not np.isfinite(matrix).all():
                raise ValueError(f"{subject}: invalid alignment matrix.")
            self.subjects[subject] = {"eegnet": model, "ea": matrix, "ts": joblib.load(path / "ts.joblib")}
        self.load_seconds = perf_counter() - started

    def predict_proba(self, raw, sample_rate, channel_names, subject):
        names = list(channel_names)
        x = np.asarray(raw, dtype=np.float64)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3 or x.shape[1] != len(names) or len(set(names)) != len(names):
            raise ValueError("Channel names must be unique and match the signal's channel axis.")
        missing = set(self.channel_names) - set(names)
        if missing:
            raise ValueError(f"Missing training channels: {sorted(missing)}")
        if not np.isclose(float(sample_rate), SAMPLE_RATE):
            raise ValueError(f"Expected {SAMPLE_RATE} Hz input, got {sample_rate} Hz.")
        if subject not in self.subjects:
            raise ValueError(f"No calibrated model for {subject}; available: {sorted(self.subjects)}")
        x = x[:, [names.index(name) for name in self.channel_names], :]
        parts = self.subjects[subject]
        p_eeg = eegnet_proba(parts["eegnet"], eegnet_inputs(x, parts["ea"]), self.device)
        p_ts = ts_proba(parts["ts"], x)
        return (p_eeg + p_ts) / 2, p_eeg, p_ts

    def predict(self, raw, sample_rate, channel_names, subject):
        started = perf_counter()
        proba, p_eeg, p_ts = self.predict_proba(raw, sample_rate, channel_names, subject)
        total_ms = (perf_counter() - started) * 1000
        results = []
        for row, row_eeg, row_ts in zip(proba, p_eeg, p_ts):
            index = int(row.argmax())
            results.append({"predicted_class": index, "label": self.class_names[index],
                            "confidence_percent": float(row[index] * 100),
                            "probabilities": dict(zip(self.class_names, map(float, row))),
                            "eegnet": dict(zip(self.class_names, map(float, row_eeg))),
                            "tangent_space": dict(zip(self.class_names, map(float, row_ts)))})
        return {"predictions": results, "total_ms": total_ms}
