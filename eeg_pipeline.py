"""Shared, offline-only preprocessing and inference for new MindSpeak models."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import signal

CHANNELS = ["F3", "F4", "C3", "C4", "P3", "P4"]
LABELS = ["vowel_a", "vowel_e", "vowel_i", "vowel_o", "vowel_u", "arriba",
          "abajo", "adelante", "atras", "derecha", "izquierda"]


@dataclass(frozen=True)
class Preprocessing:
    version: str = "causal_window_polyphase_v1"
    target_rate: int = 128
    duration_seconds: float = 4.0
    low_hz: float = 0.5
    high_hz: float = 40.0
    notch_hz: float | None = None

    @property
    def n_times(self):
        return int(round(self.target_rate * self.duration_seconds))

    def to_dict(self):
        return asdict(self)


def prepare_eeg(raw, sample_rate: float, config: Preprocessing):
    """Process complete acquired windows identically in training and inference.

    Filtering is causal within each window, with initial state based on its first
    sample. Each overlapping live window is processed afresh, just like training
    trials. Polyphase resampling uses the complete, already acquired window.
    """
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim not in (2, 3) or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("EEG must be finite (channels, samples) or (trials, channels, samples).")
    if config.version != "causal_window_polyphase_v1":
        raise ValueError(f"Unsupported preprocessing version: {config.version}")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    expected = int(round(sample_rate * config.duration_seconds))
    if abs(x.shape[-1] - expected) > 1:
        raise ValueError(f"Expected {config.duration_seconds:g}s ({expected} samples at {sample_rate:g} Hz), got {x.shape[-1]} samples.")
    if not 0 < config.low_hz < config.high_hz < min(sample_rate, config.target_rate) / 2:
        raise ValueError("Band edges must be below both source and target Nyquist frequencies.")
    sos = signal.butter(4, [config.low_hz, config.high_hz], btype="bandpass", fs=sample_rate, output="sos")
    if config.notch_hz is not None:
        if not 0 < config.notch_hz < sample_rate / 2:
            raise ValueError("Notch frequency must be below source Nyquist frequency.")
        b, a = signal.iirnotch(config.notch_hz, Q=30, fs=sample_rate)
        sos = np.vstack([sos, signal.tf2sos(b, a)])
    # Flatten trial/channel axes so SciPy receives the same state shape for both.
    flat = x.reshape(-1, x.shape[-1])
    zi = signal.sosfilt_zi(sos)[:, None, :] * flat[None, :, :1]
    filtered, _ = signal.sosfilt(sos, flat, axis=-1, zi=zi)
    ratio = Fraction(config.target_rate / float(sample_rate)).limit_denominator(10000)
    resampled = signal.resample_poly(filtered, ratio.numerator, ratio.denominator, axis=-1)
    if abs(resampled.shape[-1] - config.n_times) > 1:
        raise ValueError("Resampled window length is inconsistent with the checkpoint.")
    if resampled.shape[-1] < config.n_times:
        resampled = np.pad(resampled, ((0, 0), (0, config.n_times-resampled.shape[-1])), mode="edge")
    resampled = resampled[:, :config.n_times]
    mean = resampled.mean(axis=-1, keepdims=True)
    std = resampled.std(axis=-1, keepdims=True, ddof=1)
    normalized = (resampled - mean) / np.maximum(std, 1e-8)
    return normalized.reshape(*x.shape[:-1], config.n_times).astype(np.float32)


def build_model(n_chans, n_outputs, n_times, model_kwargs=None):
    from braindecode.models import EEGNet
    return EEGNet(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times,
                  final_conv_length="auto", **(model_kwargs or {}))


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        import torch
        started = perf_counter()
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "preprocessing" not in payload:
            raise ValueError("Use a shared-contract checkpoint from train_pressel.py or train_nemar.py. Legacy models have no shared preprocessing contract.")
        self.config = Preprocessing(**payload["preprocessing"])
        # Preserve historical weights, but surface confirmed source-label errors
        # to every inference entry point, not only the presentation CLI.
        review_path = Path(checkpoint).resolve().parent / "source_review.json"
        if not review_path.is_file():
            review_path = review_path.parent.parent / "source_review.json"
        if review_path.is_file():
            import json
            import warnings
            review = json.loads(review_path.read_text(encoding="utf-8"))
            if review.get("requires_retraining_for_intended_hardware_montage"):
                warnings.warn("Historical NEMAR channel label error: CP3 slot used TP7. "
                              "This checkpoint requires retraining for the intended eight-electrode montage.", RuntimeWarning)
        self.channel_names = list(payload["channel_names"])
        self.class_names = list(payload["class_names"])
        if len(set(self.channel_names)) != len(self.channel_names) or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("Checkpoint contains duplicate channels or classes.")
        if (len(self.channel_names) != payload["n_chans"] or len(self.class_names) != payload["n_outputs"]
                or self.config.n_times != payload["n_times"]):
            raise ValueError("Checkpoint dimensions disagree with its metadata.")
        self.model = build_model(payload["n_chans"], payload["n_outputs"], payload["n_times"], payload.get("model_kwargs"))
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.to(self.device).eval()
        self.load_seconds = perf_counter() - started

    def predict(self, raw, sample_rate, channel_names):
        import torch
        started = perf_counter()
        names = list(channel_names)
        x = np.asarray(raw)
        if x.ndim not in (2, 3) or x.shape[-2] != len(names) or len(set(names)) != len(names):
            raise ValueError("Channel names must be unique and match the signal's channel axis.")
        missing = set(self.channel_names) - set(names)
        if missing:
            raise ValueError(f"Missing training channels: {sorted(missing)}")
        x = x[..., [names.index(name) for name in self.channel_names], :]
        prepared = prepare_eeg(x, sample_rate, self.config)
        if prepared.ndim == 2:
            prepared = prepared[None]
        prepared_at = perf_counter()
        tensor = torch.from_numpy(prepared).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1).cpu().numpy()
        finished = perf_counter()
        results = []
        for row in probabilities:
            index = int(row.argmax())
            results.append({"predicted_class": index, "label": self.class_names[index],
                            "confidence_percent": float(row[index] * 100),
                            "probabilities": dict(zip(self.class_names, map(float, row)))})
        return {"predictions": results, "preprocessing_ms": (prepared_at-started)*1000,
                "inference_ms": (finished-prepared_at)*1000, "total_ms": (finished-started)*1000}


def read_pressel(path: str | Path, words=None):
    from scipy.io import loadmat
    matrix = np.asarray(loadmat(path)["EEG"])
    if matrix.ndim != 2 or matrix.shape[1] != 24579:
        raise ValueError(f"Unexpected Pressel shape in {path}: {matrix.shape}")
    words = list(words or LABELS)
    if len(set(words)) != len(words) or not set(words).issubset(LABELS) or len(words) < 2:
        raise ValueError("Select at least two unique recognized words.")
    codes = np.array([LABELS.index(word)+1 for word in words])
    mask = (matrix[:, -3] == 1) & (matrix[:, -1] == 1) & np.isin(matrix[:, -2], codes)
    raw = matrix[mask, :-3].reshape(-1, 6, 4096).astype(np.float32)
    y = np.array([words.index(LABELS[int(code)-1]) for code in matrix[mask, -2]], dtype=np.int64)
    return raw, y
