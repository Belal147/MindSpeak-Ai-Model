"""Reproduction check for Nguyen 2017 short words (out / in / up).

Question answered: does a leak-free Riemannian pipeline on the local source data
reach the published ~45-50% when it uses all 60 EEG channels?

Pipeline (per subject, within-subject):
  * Source: original MAT trials, last_beep field, 256 Hz, already 8-70 Hz filtered
    upstream. NO extra filtering and NO per-window z-scoring here.
  * First 4 s of each trial -> three overlapping 2 s epochs: 0-2, 1-3, 2-4 s.
  * Covariance (OAS shrinkage, stateless per epoch) -> Riemannian tangent space
    (reference fitted on training epochs only) -> StandardScaler -> LogisticRegression.
  * C tuned by inner CV on the training fold only; inner folds also keep all
    epochs of one trial together.
  * Outer: 5-fold stratified CV over the 300 original trials per subject. All 3
    epochs of a trial are in the same fold. Test trial probability = mean of its
    3 epoch probabilities.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B repro_check_60ch.py
  .\\venv\\Scripts\\python.exe -B repro_check_60ch.py --montage 8ch   # same protocol, 8 device channels

Writes metrics.json and trial_predictions.csv to a new output folder; never
overwrites an existing run. No downloads, no changes to existing models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from nemar_data import (CHANNEL_MAPPING_VERSION, CHANNELS, CLASSES, SAMPLE_RATE,
                        SOURCE_CHANNELS, SOURCE_KEY, select_source_paths)

# EOG positions from the authors' Read_me.txt (one-based 1, 10, 33, 64).
EOG_ROWS_ZERO_BASED = (0, 9, 32, 63)
EEG60_ROWS = tuple(i for i in range(64) if i not in EOG_ROWS_ZERO_BASED)
DEVICE8_ROWS = tuple(SOURCE_CHANNELS.index(name) for name in CHANNELS)

WINDOW_SECONDS = 4.0
EPOCH_SECONDS = 2.0
EPOCH_STARTS_SECONDS = (0.0, 1.0, 2.0)
N_EPOCHS = len(EPOCH_STARTS_SECONDS)
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
ALL_SUBJECTS = ("sub-01", "sub-02", "sub-03", "sub-04", "sub-05", "sub-06")
DEVELOPMENT = ("sub-03", "sub-04", "sub-05", "sub-06")


def montage_rows(montage: str):
    if montage == "60ch":
        assert len(EEG60_ROWS) == 60
        return list(EEG60_ROWS), [SOURCE_CHANNELS[i] for i in EEG60_ROWS]
    if montage == "8ch":
        assert not set(DEVICE8_ROWS) & set(EOG_ROWS_ZERO_BASED)
        return list(DEVICE8_ROWS), list(CHANNELS)
    raise ValueError("montage must be '60ch' or '8ch'")


def extract_raw_trials(cells, rows):
    """(3, reps) cell array -> raw (trials, channels, 4 s) in source units, labels, repetition ids.

    No filtering, no normalization: amplitudes are kept as distributed.
    """
    cells = np.asarray(cells, dtype=object)
    if cells.ndim != 2 or cells.shape[0] != len(CLASSES):
        raise ValueError(f"Expected (3, repetitions) cell array, got {cells.shape}.")
    n_window = int(round(WINDOW_SECONDS * SAMPLE_RATE))
    x, y, rep = [], [], []
    for label in range(cells.shape[0]):
        for r in range(cells.shape[1]):
            trial = np.asarray(cells[label, r])
            if trial.ndim != 2 or trial.shape[0] not in (64, 80) or trial.shape[1] < n_window:
                raise ValueError(f"Unexpected source trial shape {trial.shape}.")
            # 80-row trials: the first 64 rows are the EEG/EOG acquisition rows.
            segment = np.asarray(trial[:64][rows, :n_window], dtype=np.float64)
            if not np.isfinite(segment).all():
                raise ValueError("Nonfinite source EEG values.")
            x.append(segment)
            y.append(label)
            rep.append(r)
    return np.stack(x), np.asarray(y, dtype=np.int64), np.asarray(rep, dtype=np.int64)


def make_epochs(x):
    """(trials, ch, 4 s) -> (trials * 3, ch, 2 s), ordered trial-major."""
    n = int(round(EPOCH_SECONDS * SAMPLE_RATE))
    starts = [int(round(s * SAMPLE_RATE)) for s in EPOCH_STARTS_SECONDS]
    if starts[-1] + n > x.shape[-1]:
        raise ValueError("Epochs exceed the 4 s window.")
    epochs = np.stack([x[:, :, s:s + n] for s in starts], axis=1)  # (trials, 3, ch, n)
    return epochs.reshape(-1, x.shape[1], n)


def covariances(epochs):
    from pyriemann.estimation import Covariances
    # Stateless per-epoch estimate: computing it before splitting cannot leak.
    return Covariances(estimator="oas").fit_transform(epochs)


def build_search(seed, n_jobs=1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from pyriemann.tangentspace import TangentSpace
    pipe = make_pipeline(TangentSpace(metric="riemann", tsupdate=False), StandardScaler(),
                         LogisticRegression(max_iter=5000, random_state=seed))
    return GridSearchCV(pipe, {"logisticregression__C": list(C_GRID)},
                        scoring="neg_log_loss", refit=True, n_jobs=n_jobs, cv=None)


def evaluate_subject(cov, y_trial, folds=5, inner_folds=3, seed=42, n_jobs=1, return_models=False):
    """Leak-free nested CV. cov is (trials*3, ch, ch) trial-major; returns per-trial probabilities.

    n_jobs parallelizes the inner C grid search (results are identical for any value).
    return_models=True also returns the refitted pipeline of each outer fold.
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    n_trials = len(y_trial)
    if cov.shape[0] != n_trials * N_EPOCHS:
        raise ValueError("Covariance count must equal trials x 3.")
    epoch_trial = np.repeat(np.arange(n_trials), N_EPOCHS)
    y_epoch = np.repeat(y_trial, N_EPOCHS)
    proba = np.full((n_trials, len(CLASSES)), np.nan)
    fold_of_trial = np.full(n_trials, -1)
    chosen, models = [], []
    outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for k, (train_t, test_t) in enumerate(outer.split(np.zeros(n_trials), y_trial)):
        train_e = np.flatnonzero(np.isin(epoch_trial, train_t))
        test_e = np.flatnonzero(np.isin(epoch_trial, test_t))
        # Leak guards: no trial on both sides, all 3 epochs of each test trial present.
        assert not set(epoch_trial[train_e]) & set(epoch_trial[test_e])
        assert len(test_e) == len(test_t) * N_EPOCHS
        inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1 + k)
        inner_splits = list(inner.split(np.zeros(len(train_e)), y_epoch[train_e], epoch_trial[train_e]))
        for a, b in inner_splits:
            assert not set(epoch_trial[train_e][a]) & set(epoch_trial[train_e][b])
        search = build_search(seed, n_jobs)
        search.cv = inner_splits
        search.fit(cov[train_e], y_epoch[train_e])
        chosen.append(float(search.best_params_["logisticregression__C"]))
        models.append(search.best_estimator_)
        p = search.predict_proba(cov[test_e])  # columns ordered 0, 1, 2
        # test_e is trial-major and sorted, so each block of 3 rows is one trial.
        trial_ids = epoch_trial[test_e].reshape(-1, N_EPOCHS)
        assert (trial_ids == trial_ids[:, :1]).all()
        proba[trial_ids[:, 0]] = p.reshape(-1, N_EPOCHS, p.shape[1]).mean(axis=1)
        fold_of_trial[trial_ids[:, 0]] = k
    assert np.isfinite(proba).all() and (fold_of_trial >= 0).all()
    if return_models:
        return proba, fold_of_trial, chosen, models
    return proba, fold_of_trial, chosen


def significance_threshold(n, p=1/3, alpha=.05):
    """Smallest accuracy whose one-sided binomial p-value vs chance is below alpha."""
    from scipy.stats import binom
    for k in range(n + 1):
        if binom.sf(k - 1, n, p) < alpha:
            return k / n * 100
    return 100.0


def load_subject(path, rows, expected_sha):
    from scipy.io import loadmat
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Checksum mismatch for {path.name}")
    payload = loadmat(path, variable_names=[SOURCE_KEY])
    x, y, rep = extract_raw_trials(payload[SOURCE_KEY], rows)
    del payload
    return x, y, rep, digest


def run(args):
    from sklearn.metrics import confusion_matrix
    started = perf_counter()
    rows, names = montage_rows(args.montage)
    out = Path(args.output or f"models/repro_check_{args.montage}_v1")
    out.mkdir(parents=True, exist_ok=False)
    root = Path(args.data_dir)
    provenance = json.loads((root / "sourcedata/sourcedata_provenance.json").read_text(encoding="utf-8"))
    hashes = {row["file"]: row["sha256"] for row in provenance["files"]}
    paths = select_source_paths(root, set(args.subjects))
    print(f"Montage {args.montage}: {len(names)} channels | subjects {', '.join(args.subjects)} | "
          f"{args.folds}-fold outer, {args.inner_folds}-fold inner | C grid {list(C_GRID)}", flush=True)
    per_subject, csv_rows, all_true, all_pred = [], [], [], []
    for path in paths:
        subject = f"sub-{int(path.stem.split('-')[-1]):02d}"
        t0 = perf_counter()
        x, y, rep, digest = load_subject(path, rows, hashes.get(path.name))
        cov = covariances(make_epochs(x))
        proba, fold, chosen = evaluate_subject(cov, y, args.folds, args.inner_folds, args.seed, args.n_jobs)
        pred = proba.argmax(1)
        acc = float(np.mean(pred == y) * 100)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        per_subject.append({"subject": subject, "trials": int(len(y)), "accuracy_percent": acc,
                            "chosen_C_per_fold": chosen, "confusion_matrix": cm.tolist(),
                            "sha256": digest, "seconds": perf_counter() - t0})
        all_true.append(y)
        all_pred.append(pred)
        csv_rows += [f"{subject},{subject}:{CLASSES[c]}:{r:03d},{f},{c},{q},"
                     + ",".join(f"{v:.6f}" for v in pr)
                     for c, r, f, q, pr in zip(y, rep, fold, pred, proba)]
        print(f"{subject}: {acc:5.2f}%  ({int((pred == y).sum())}/{len(y)})  C={chosen}  "
              f"[{perf_counter() - t0:.0f}s]", flush=True)
    accs = np.array([s["accuracy_percent"] for s in per_subject])
    dev = np.array([s["accuracy_percent"] for s in per_subject if s["subject"] in DEVELOPMENT])
    y_all, p_all = np.concatenate(all_true), np.concatenate(all_pred)
    cm_all = confusion_matrix(y_all, p_all, labels=[0, 1, 2])
    threshold = significance_threshold(per_subject[0]["trials"])
    summary = {
        "purpose": "Reproduction check vs Nguyen 2017 short words (paper: 50.1 +/- 3.5%)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "montage": args.montage, "channels": names, "channel_mapping_version": CHANNEL_MAPPING_VERSION,
        "source_key": SOURCE_KEY, "sample_rate": SAMPLE_RATE, "extra_filtering": None,
        "normalization": None, "window_seconds": WINDOW_SECONDS, "epoch_seconds": EPOCH_SECONDS,
        "epoch_starts_seconds": list(EPOCH_STARTS_SECONDS), "covariance_estimator": "oas",
        "classifier": "TangentSpace(riemann, train-only reference) + StandardScaler + LogisticRegression",
        "c_grid": list(C_GRID), "outer_folds": args.folds, "inner_folds": args.inner_folds, "seed": args.seed,
        "per_subject": per_subject,
        "mean_accuracy_percent": float(accs.mean()), "std_accuracy_percent": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "development_subjects_mean_percent": float(dev.mean()) if len(dev) else None,
        "pooled_accuracy_percent": float(np.mean(y_all == p_all) * 100),
        "pooled_confusion_matrix_rows_true_cols_pred": cm_all.tolist(), "class_order": CLASSES,
        "chance_percent": 100 / 3, "per_subject_p05_threshold_percent": threshold,
        "runtime_seconds": perf_counter() - started,
        "notes": ["Within-subject CV on one recording session; not a new-session or cross-subject test.",
                  "sub-01/sub-02 were previously used as a test set in nemar_8ch_v1."],
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    header = "subject,trial_id,fold,actual,predicted," + ",".join(f"p_{c}" for c in CLASSES)
    (out / "trial_predictions.csv").write_text("\n".join([header] + csv_rows) + "\n", encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"Montage {args.montage}  |  chance 33.33%  |  per-subject p<0.05 above {threshold:.1f}%")
    for s in per_subject:
        print(f"  {s['subject']}: {s['accuracy_percent']:6.2f}%")
    print(f"  Mean +/- SD (subjects): {summary['mean_accuracy_percent']:.2f} +/- {summary['std_accuracy_percent']:.2f}%")
    if summary["development_subjects_mean_percent"] is not None:
        print(f"  Development subjects (sub-03..06) mean: {summary['development_subjects_mean_percent']:.2f}%")
    print(f"  Pooled: {summary['pooled_accuracy_percent']:.2f}%   Paper (60 ch): 50.1 +/- 3.5%")
    print("  Pooled confusion matrix (rows = true, cols = predicted; out, in, up):")
    for name, row in zip(CLASSES, cm_all):
        print(f"    {name:>4}: " + "  ".join(f"{v:4d}" for v in row))
    print(f"Saved: {out / 'metrics.json'}  |  runtime {summary['runtime_seconds']:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/nemar data")
    parser.add_argument("--montage", choices=["60ch", "8ch"], default="60ch")
    parser.add_argument("--subjects", nargs="+", default=list(ALL_SUBJECTS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers for the inner C grid search (-1 = all cores)")
    run(parser.parse_args())
