"""MindSpeak runtime: calibration, attempt-by-attempt decisions, confirmation.

Input per attempt: one epoch of raw microvolts, 8 channels (F3, Fz, FC3, C3, Cz, CP3, P3, T7),
256 Hz, -0.5 .. +2.6 s around cue onset (795 samples). Use `resample_to_256` first for
250 Hz hardware streams. Processing is the frozen BCI 2020 winner: filter-bank tangent space
with three 1 s windows (repro_bci2020.py), no per-window z-scoring.

Calibration (one user):
  * trains the classifier on the user's labelled calibration attempts;
  * runs 5-fold CV on the same attempts to get out-of-fold probabilities, then simulates the
    exact runtime rule (stop at the first confident attempt, up to N) and chooses the lowest
    threshold above chance that reaches --target accuracy when acting. If the target cannot be
    reached, the user is flagged as not suitable (the system will not act).

Decision loop: attempts are combined with the product rule; the system acts as soon as the
top word's probability reaches the threshold, otherwise asks for another attempt, up to N.
After N attempts without confidence it answers "please repeat" (no command).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import bci2020_data as D
from repro_bci2020 import SCHEMES, configs, dev_cv, features, fit_search, trial_proba

CONFIG = {c["name"]: c for c in configs()}["fbts_three"]
N_EPOCH_WINDOWS = len(SCHEMES[CONFIG["scheme"]])
CHANNELS = list(D.DEVICE_CHANNELS)
SAMPLE_RATE = D.SAMPLE_RATE
N_SAMPLES = D.N_SAMPLES
FORMAT_VERSION = 1


def resample_to_256(x, rate):
    """Polyphase resampling of a continuous (channels, samples) stream to 256 Hz."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    if rate == SAMPLE_RATE:
        return np.asarray(x, dtype=np.float64)
    ratio = Fraction(SAMPLE_RATE, int(round(rate))).limit_denominator(1000)
    return resample_poly(np.asarray(x, dtype=np.float64), ratio.numerator, ratio.denominator, axis=-1)


def check_attempts(x, channel_names=None):
    """Validate (attempts, 8, 795) or (8, 795) raw microvolt epochs; reorder channels by name."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    if channel_names is not None:
        names = list(channel_names)
        missing = [c for c in CHANNELS if c not in names]
        if missing or len(set(names)) != len(names) or len(names) != x.shape[1]:
            raise ValueError(f"Channel names must be unique, match the data and include {CHANNELS}")
        x = x[:, [names.index(c) for c in CHANNELS], :]
    if x.ndim != 3 or x.shape[1:] != (len(CHANNELS), N_SAMPLES):
        raise ValueError(f"Expected (attempts, {len(CHANNELS)}, {N_SAMPLES}) epochs at {SAMPLE_RATE} Hz, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG values.")
    return x


@dataclass
class Calibration:
    words: list
    model: object
    threshold: float | None
    max_attempts: int
    target: float
    calibration_cv_percent: float
    calibration_trials: int
    extra: dict = field(default_factory=dict)

    @property
    def suitable(self):
        return self.threshold is not None

    def attempt_proba(self, x, channel_names=None):
        x = check_attempts(x, channel_names)
        return trial_proba(self.model, features(x, CONFIG), N_EPOCH_WINDOWS)

    def save(self, folder):
        import joblib
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, folder / "model.joblib")
        meta = {"format_version": FORMAT_VERSION, "config": CONFIG["name"], "channels": CHANNELS,
                "sample_rate": SAMPLE_RATE, "n_samples": N_SAMPLES, "words": self.words, "threshold": self.threshold,
                "max_attempts": self.max_attempts, "target": self.target,
                "calibration_cv_percent": self.calibration_cv_percent,
                "calibration_trials": self.calibration_trials, "extra": self.extra}
        (folder / "calibration.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        import joblib
        folder = Path(folder)
        meta = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        if (meta["format_version"] != FORMAT_VERSION or meta["config"] != CONFIG["name"] or meta["channels"] != CHANNELS
                or meta["sample_rate"] != SAMPLE_RATE or meta["n_samples"] != N_SAMPLES):
            raise ValueError("Calibration was saved with a different signal contract or model.")
        return cls(meta["words"], joblib.load(folder / "model.joblib"), meta["threshold"], meta["max_attempts"],
                   meta["target"], meta["calibration_cv_percent"], meta["calibration_trials"], meta.get("extra", {}))


def sequential_posteriors(proba, y, max_attempts, rng, n_sequences=500):
    """Simulated decisions: random sequences of up to max_attempts different trials of one word.

    Returns cumulative posteriors (sequences, max_attempts, k) after each attempt, and true labels.
    """
    log_p = np.log(np.clip(proba, 1e-9, 1.0))
    cum, truth = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = min(max_attempts, len(idx))
        for _ in range(n_sequences):
            s = np.cumsum(log_p[rng.permutation(idx)[:n]], axis=0)
            if n < max_attempts:
                s = np.vstack([s, np.repeat(s[-1:], max_attempts - n, axis=0)])
            s = s - s.max(axis=1, keepdims=True)
            p = np.exp(s)
            cum.append(p / p.sum(axis=1, keepdims=True))
            truth.append(c)
    return np.asarray(cum), np.asarray(truth)


def sequential_outcome(cum, truth, threshold):
    """Apply the runtime rule (act at the first attempt whose top probability >= threshold)."""
    top = cum.max(axis=2)
    hit = top >= threshold
    acted = hit.any(axis=1)
    first = np.where(acted, hit.argmax(axis=1), cum.shape[1] - 1)
    pred = cum[np.arange(len(cum)), first].argmax(axis=1)
    correct = acted & (pred == truth)
    return {"acted_fraction": float(acted.mean()),
            "accuracy_when_acting": float(correct.sum() / acted.sum()) if acted.any() else None,
            "mean_attempts": float(np.mean(first + 1))}


def choose_threshold(cum, truth, target, min_acted=20):
    """Smallest threshold above chance at which the simulated runtime reaches the target accuracy."""
    k = cum.shape[2]
    for t in np.round(np.arange(1 / k + 0.02, 0.995, 0.01), 2):
        out = sequential_outcome(cum, truth, t)
        if out["accuracy_when_acting"] is not None and out["acted_fraction"] * len(truth) >= min_acted \
                and out["accuracy_when_acting"] >= target:
            return float(t), out
    return None, None


def calibrate(x, y, words, max_attempts=5, target=0.70, folds=5, inner_folds=3, seed=42, n_jobs=-1,
              n_sequences=500, channel_names=None):
    """Train the user's model and choose the confidence threshold from calibration data only.

    The threshold is chosen by simulating the exact runtime rule (early stop at the first
    confident attempt, up to max_attempts) on out-of-fold calibration probabilities.
    """
    x = check_attempts(x, channel_names)
    y = np.asarray(y, dtype=np.int64)
    if len(y) != len(x) or not np.array_equal(np.unique(y), np.arange(len(words))):
        raise ValueError("Labels must be 0..len(words)-1 and match the attempts.")
    feat = features(x, CONFIG)
    p_oof, _ = dev_cv(feat, y, CONFIG, folds, inner_folds, seed, n_jobs)
    cum, truth = sequential_posteriors(p_oof, y, max_attempts, np.random.default_rng(seed), n_sequences)
    threshold, expected = choose_threshold(cum, truth, target)
    model = fit_search(feat, y, N_EPOCH_WINDOWS, CONFIG["family"], inner_folds, seed, n_jobs)
    return Calibration(list(words), model, threshold, max_attempts, target,
                       float(np.mean(p_oof.argmax(1) == y) * 100), int(len(y)),
                       {"expected_on_calibration": expected, "threshold_rule": "sequential early-stop simulation"})


class DecisionSession:
    """One decision: feed attempts one at a time until the system acts or gives up."""

    def __init__(self, calibration: Calibration):
        self.cal = calibration
        self.log_p = np.zeros(len(calibration.words))
        self.attempts = 0
        self.done = False
        self.result = None

    def posterior(self):
        s = self.log_p - self.log_p.max()
        p = np.exp(s)
        return p / p.sum()

    def add_attempt(self, epoch, channel_names=None):
        if self.done:
            raise RuntimeError("Decision already finished; start a new DecisionSession.")
        p = self.cal.attempt_proba(epoch, channel_names)[0]
        self.log_p += np.log(np.clip(p, 1e-9, 1.0))
        self.attempts += 1
        post = self.posterior()
        top = int(post.argmax())
        if self.cal.suitable and post[top] >= self.cal.threshold:
            self.done, self.result = True, {"action": "act", "word": self.cal.words[top]}
        elif self.attempts >= self.cal.max_attempts or not self.cal.suitable:
            if self.attempts >= self.cal.max_attempts:
                self.done, self.result = True, {"action": "repeat", "word": None}
        if self.result is not None:
            self.result.update({"attempts": self.attempts, "confidence": float(post[top]),
                                "posterior": dict(zip(self.cal.words, map(float, post)))})
        return {"attempts": self.attempts, "done": self.done, "posterior": dict(zip(self.cal.words, map(float, post))),
                "result": self.result}
