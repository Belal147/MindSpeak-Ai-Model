"""BCI Competition 2020 Track 3: leak-free Riemannian baseline, 8 channels vs 64 channels.

Protocol (subject-dependent, as in the official competition):
  * Development set = training (300) + validation (50) trials per subject.
  * Official test set (50 trials per subject) is used ONCE, after every choice is frozen.

Pipeline (raw uV source data are unfiltered, so filtering happens here):
  1. Zero-phase Butterworth band-pass (order 4, sosfiltfilt) on the whole -0.5..2.6 s
     epoch of each trial (stateless per trial -> leak-free), then crop 0..2 s.
  2. Epoch scheme: 'single' = one 2 s window; 'three' = 1 s epochs at 0, 0.5, 1.0 s
     (probabilities averaged per trial).
  3. Family 'ts': OAS covariance -> tangent space -> scaler -> logistic regression.
     Family 'fbts': same per band of a fixed filter bank (1-4, 4-8, 8-13, 13-30, 30-40 Hz),
     tangent vectors concatenated.
  4. C tuned by inner 3-fold CV on training data only (epochs of one trial kept together).

Selection (8 channels = MindSpeak montage):
  * All configs scored by 5-fold trial-level CV on each subject's 350 development trials.
  * Best config per family = highest mean development CV over subjects.
  * Filter bank is kept only if its development CV beats the single-band winner.
  * 64 channels: the selected single-band config, as an upper-bound reference.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B repro_bci2020.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import bci2020_data as D

BANDS = {"1-40": (1.0, 40.0), "4-40": (4.0, 40.0), "8-40": (8.0, 40.0)}
FILTER_BANK = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 40.0))
SCHEMES = {"single": ((0.0, 2.0),), "three": ((0.0, 1.0), (0.5, 1.5), (1.0, 2.0))}
C_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def configs():
    out = [{"name": f"ts_{b}_{s}", "family": "ts", "band": b, "scheme": s} for b in BANDS for s in SCHEMES]
    out += [{"name": f"fbts_{s}", "family": "fbts", "band": "bank", "scheme": s} for s in SCHEMES]
    return out


def bandpass(x, low, high, order=4):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, [low, high], btype="bandpass", fs=D.SAMPLE_RATE, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def make_epochs(x_filtered, scheme):
    """(trials, ch, 795) filtered -> (trials * n_epochs, ch, n), trial-major."""
    parts = []
    for start, stop in SCHEMES[scheme]:
        a = D.ONSET_INDEX + int(round(start * D.SAMPLE_RATE))
        b = D.ONSET_INDEX + int(round(stop * D.SAMPLE_RATE))
        parts.append(x_filtered[:, :, a:b])
    return np.stack(parts, axis=1).reshape(-1, x_filtered.shape[1], parts[0].shape[-1])


def covariances(epochs):
    from pyriemann.estimation import Covariances
    return Covariances(estimator="oas").fit_transform(epochs)


def features(x, config):
    """Stateless per-trial features. ts: (N, c, c); fbts: (N, bands, c, c)."""
    if config["family"] == "ts":
        return covariances(make_epochs(bandpass(x, *BANDS[config["band"]]), config["scheme"]))
    return np.stack([covariances(make_epochs(bandpass(x, lo, hi), config["scheme"])) for lo, hi in FILTER_BANK], axis=1)


from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class FilterBankTangentSpace(TransformerMixin, BaseEstimator):
    """Tangent space per band (reference fitted on training data only), concatenated."""

    def __init__(self, metric="riemann"):
        self.metric = metric

    def fit(self, X, y=None):
        from pyriemann.tangentspace import TangentSpace
        self.spaces_ = [TangentSpace(metric=self.metric).fit(X[:, b]) for b in range(X.shape[1])]
        return self

    def transform(self, X):
        return np.concatenate([ts.transform(X[:, b]) for b, ts in enumerate(self.spaces_)], axis=1)


def build_search(family, seed, n_jobs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from pyriemann.tangentspace import TangentSpace
    space = TangentSpace(metric="riemann") if family == "ts" else FilterBankTangentSpace()
    pipe = make_pipeline(space, StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed))
    return GridSearchCV(pipe, {"logisticregression__C": list(C_GRID)}, scoring="neg_log_loss",
                        refit=True, n_jobs=n_jobs, cv=None)


def fit_search(feat, y_trial, n_epochs, family, inner_folds, seed, n_jobs):
    """Fit on these trials only; inner folds keep the epochs of a trial together."""
    from sklearn.model_selection import StratifiedGroupKFold
    epoch_trial = np.repeat(np.arange(len(y_trial)), n_epochs)
    y_epoch = np.repeat(y_trial, n_epochs)
    inner = list(StratifiedGroupKFold(inner_folds, shuffle=True, random_state=seed)
                 .split(np.zeros(len(y_epoch)), y_epoch, epoch_trial))
    for a, b in inner:
        assert not set(epoch_trial[a]) & set(epoch_trial[b])
    search = build_search(family, seed, n_jobs)
    search.cv = inner
    search.fit(feat, y_epoch)
    return search


def trial_proba(search, feat, n_epochs):
    p = search.predict_proba(feat)
    return p.reshape(-1, n_epochs, p.shape[1]).mean(axis=1)


def dev_cv(feat, y, config, folds, inner_folds, seed, n_jobs):
    """5-fold stratified CV over development trials; all epochs of a trial in one fold."""
    from sklearn.model_selection import StratifiedKFold
    n_ep = len(SCHEMES[config["scheme"]])
    n_classes = len(np.unique(y))
    if not np.array_equal(np.unique(y), np.arange(n_classes)):
        raise ValueError("Labels must be 0..k-1.")
    proba = np.full((len(y), n_classes), np.nan)
    chosen = []
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        assert not set(tr) & set(te)
        idx_tr = (tr[:, None] * n_ep + np.arange(n_ep)).ravel()
        idx_te = (te[:, None] * n_ep + np.arange(n_ep)).ravel()
        search = fit_search(feat[idx_tr], y[tr], n_ep, config["family"], inner_folds, seed + 1 + k, n_jobs)
        proba[te] = trial_proba(search, feat[idx_te], n_ep)
        chosen.append(float(search.best_params_["logisticregression__C"]))
    assert np.isfinite(proba).all()
    return proba, chosen


def accuracy(p, y):
    return float(np.mean(np.asarray(p).argmax(1) == y) * 100)


def significance_threshold(n, p=0.2, alpha=0.05):
    from scipy.stats import binom
    return next(k for k in range(n + 1) if binom.sf(k - 1, n, p) < alpha) / n * 100


def evaluate_montage(data, subjects, config, args, label):
    """Development CV + final fit on all 350 dev trials + one pass over the official test set."""
    from sklearn.metrics import confusion_matrix
    n_ep = len(SCHEMES[config["scheme"]])
    rows, cms, t_all, p_all = [], [], [], []
    for s in subjects:
        t0 = perf_counter()
        d = data(s)
        f_dev, f_test = features(d["x_dev"], config), features(d["x_test"], config)
        p_cv, chosen_cv = dev_cv(f_dev, d["y_dev"], config, args.folds, args.inner_folds, args.seed, args.n_jobs)
        search = fit_search(f_dev, d["y_dev"], n_ep, config["family"], args.inner_folds, args.seed, args.n_jobs)
        p_test = trial_proba(search, f_test, n_ep)
        rows.append({"subject": s, "dev_cv_percent": accuracy(p_cv, d["y_dev"]),
                     "test_percent": accuracy(p_test, d["y_test"]), "chosen_C_dev_folds": chosen_cv,
                     "chosen_C_final": float(search.best_params_["logisticregression__C"]),
                     "test_predictions": p_test.argmax(1).tolist(), "test_labels": d["y_test"].tolist()})
        t_all.append(d["y_test"]), p_all.append(p_test.argmax(1))
        print(f"  [{label}] S{s:02d}: dev CV {rows[-1]['dev_cv_percent']:5.2f}% | test {rows[-1]['test_percent']:5.2f}%  "
              f"[{perf_counter() - t0:.0f}s]", flush=True)
    cm = confusion_matrix(np.concatenate(t_all), np.concatenate(p_all), labels=range(len(D.CLASSES)))
    dev = [r["dev_cv_percent"] for r in rows]
    test = [r["test_percent"] for r in rows]
    return {"config": config, "per_subject": rows,
            "dev_cv_mean": float(np.mean(dev)), "dev_cv_sd": float(np.std(dev, ddof=1)) if len(dev) > 1 else 0.0,
            "test_mean": float(np.mean(test)), "test_sd": float(np.std(test, ddof=1)) if len(test) > 1 else 0.0,
            "test_pooled": float(np.mean(np.concatenate(t_all) == np.concatenate(p_all)) * 100),
            "test_confusion_rows_true": cm.tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/jeong2022")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(D.SUBJECTS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers for the inner C search")
    parser.add_argument("--skip-64ch", action="store_true", help="Only run the 8-channel montage")
    parser.add_argument("--no-verify", action="store_true", help="Skip MANIFEST checksum verification")
    parser.add_argument("--output", default="models/bci2020_v1")
    parser.add_argument("--fixed-config", default=None,
                        help="Skip the search: evaluate one named config (e.g. fbts_three) on --montage")
    parser.add_argument("--montage", choices=["8ch", "64ch"], default="8ch", help="Montage for --fixed-config")
    args = parser.parse_args(argv)
    started = perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(args.data_dir)
    print(f"BCI 2020 Track 3 | subjects {args.subjects} | {args.folds}-fold dev CV, {args.inner_folds}-fold inner | "
          f"n_jobs {args.n_jobs}", flush=True)

    if args.fixed_config:
        names = {c["name"]: c for c in configs()}
        if args.fixed_config not in names:
            parser.error(f"Unknown config {args.fixed_config}; choose from {sorted(names)}")
        channels = D.DEVICE_CHANNELS if args.montage == "8ch" else None
        result = evaluate_montage(lambda s: D.load_subject(root, s, channels, verify=not args.no_verify),
                                  args.subjects, names[args.fixed_config], args, f"{args.montage} {args.fixed_config}")
        summary = {"dataset": "BCI Competition 2020 Track 3", "mode": "fixed config (no search)",
                   "montage": args.montage, "created_utc": datetime.now(timezone.utc).isoformat(),
                   "classes": D.CLASSES, "result": result, "c_grid": list(C_GRID), "folds": args.folds,
                   "inner_folds": args.inner_folds, "seed": args.seed, "subjects": args.subjects,
                   "runtime_seconds": perf_counter() - started}
        (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n{args.montage} {args.fixed_config}: dev CV {result['dev_cv_mean']:.2f} +/- {result['dev_cv_sd']:.2f}% | "
              f"TEST {result['test_mean']:.2f} +/- {result['test_sd']:.2f}% (pooled {result['test_pooled']:.2f}%)")
        for r in result["per_subject"]:
            print(f"  S{r['subject']:02d}: test {r['test_percent']:.2f}%")
        print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
        return summary

    # ---- 8 channels: load once, keep in memory (small) ----
    cache8 = {}
    for s in args.subjects:
        cache8[s] = D.load_subject(root, s, D.DEVICE_CHANNELS, verify=not args.no_verify)
        if len(cache8[s]["y_dev"]) != 350 or len(cache8[s]["y_test"]) != 50:
            print(f"WARNING S{s:02d}: {len(cache8[s]['y_dev'])} dev / {len(cache8[s]['y_test'])} test trials")
    print(f"Loaded 8-channel data [{perf_counter() - started:.0f}s]", flush=True)

    # ---- Step 1: config search on development CV only (test untouched) ----
    search_rows = []
    for config in configs():
        t0 = perf_counter()
        accs = []
        for s in args.subjects:
            d = cache8[s]
            proba, _ = dev_cv(features(d["x_dev"], config), d["y_dev"], config, args.folds, args.inner_folds,
                              args.seed, args.n_jobs)
            accs.append(accuracy(proba, d["y_dev"]))
        search_rows.append({"config": config["name"], "family": config["family"], "per_subject": accs,
                            "mean": float(np.mean(accs)), "sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0})
        print(f"dev CV {config['name']:16} {np.mean(accs):6.2f}%  [{perf_counter() - t0:.0f}s]", flush=True)
    best = {}
    for family in ("ts", "fbts"):
        rows = [r for r in search_rows if r["family"] == family]
        name = max(rows, key=lambda r: r["mean"])["config"]
        best[family] = next(c for c in configs() if c["name"] == name)
    mean_of = {r["config"]: r["mean"] for r in search_rows}
    final_family = "fbts" if mean_of[best["fbts"]["name"]] > mean_of[best["ts"]["name"]] else "ts"
    print(f"\nSelected on development CV: single band = {best['ts']['name']}, filter bank = {best['fbts']['name']}, "
          f"final = {best[final_family]['name']}\n", flush=True)

    # ---- Step 2: frozen configs -> official test (8 channels) ----
    results = {"8ch_ts": evaluate_montage(lambda s: cache8[s], args.subjects, best["ts"], args, "8ch " + best["ts"]["name"]),
               "8ch_fbts": evaluate_montage(lambda s: cache8[s], args.subjects, best["fbts"], args, "8ch " + best["fbts"]["name"])}
    del cache8

    # ---- Step 3: 64-channel reference with the selected single-band config ----
    if not args.skip_64ch:
        results["64ch_ts"] = evaluate_montage(lambda s: D.load_subject(root, s, None, verify=False), args.subjects,
                                              best["ts"], args, "64ch " + best["ts"]["name"])

    n_test = sum(len(r["test_labels"]) for r in results["8ch_ts"]["per_subject"])
    summary = {
        "dataset": "BCI Competition 2020 Track 3 (Jeong et al., 2022), subject-dependent",
        "created_utc": datetime.now(timezone.utc).isoformat(), "classes": D.CLASSES,
        "device_channels": D.DEVICE_CHANNELS, "sample_rate": D.SAMPLE_RATE, "window": "0-2 s after onset",
        "filter": "zero-phase Butterworth order 4 on the whole epoch, per trial", "filter_bank": FILTER_BANK,
        "c_grid": list(C_GRID), "folds": args.folds, "inner_folds": args.inner_folds, "seed": args.seed,
        "subjects": args.subjects, "config_search_dev_cv": search_rows,
        "selected": {"single_band": best["ts"]["name"], "filter_bank": best["fbts"]["name"],
                     "final": best[final_family]["name"],
                     "rule": "highest mean development CV; filter bank kept only if it beats single band"},
        "results": results, "chance_percent": 20.0,
        "p05_threshold_percent": {"one_subject_test_50": significance_threshold(50),
                                  "one_subject_dev_350": significance_threshold(350),
                                  "pooled_test": significance_threshold(n_test)},
        "runtime_seconds": perf_counter() - started,
        "notes": ["Single recording session per subject; official split.",
                  "Each cue was imagined 4 times in a row and the official split is shuffled, so repetitions of "
                  "one cue block can fall in both training and test: within-session numbers are optimistic."],
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    th = summary["p05_threshold_percent"]
    print("\n" + "=" * 78)
    print(f"Chance 20% | p<0.05: one subject test > {th['one_subject_test_50']:.0f}%, "
          f"dev CV > {th['one_subject_dev_350']:.1f}%, pooled test > {th['pooled_test']:.1f}%")
    print("Development CV, all configs (8 ch):")
    for r in search_rows:
        print(f"  {r['config']:16} {r['mean']:6.2f} +/- {r['sd']:.2f}%")
    keys = [k for k in ("8ch_ts", "8ch_fbts", "64ch_ts") if k in results]
    print(f"\n{'subject':8}" + "".join(f"{k + ' test':>16}" for k in keys))
    for i, s in enumerate(args.subjects):
        print(f"S{s:02d}     " + "".join(f"{results[k]['per_subject'][i]['test_percent']:16.2f}" for k in keys))
    for k in keys:
        r = results[k]
        print(f"{k:9} {r['config']['name']:16} dev CV {r['dev_cv_mean']:5.2f} +/- {r['dev_cv_sd']:.2f}% | "
              f"TEST {r['test_mean']:5.2f} +/- {r['test_sd']:.2f}% (pooled {r['test_pooled']:.2f}%)")
    final = results[f"8ch_{final_family}"]
    print(f"\nFINAL 8-channel model ({best[final_family]['name']}): official test {final['test_mean']:.2f}%")
    print("Test confusion (rows = true; Hello, Help me, Stop, Thank you, Yes):")
    for name, row in zip(D.CLASSES, final["test_confusion_rows_true"]):
        print(f"  {name:>9}: " + "  ".join(f"{v:4d}" for v in row))
    print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
