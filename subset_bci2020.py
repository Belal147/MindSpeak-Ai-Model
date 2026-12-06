"""BCI 2020 Track 3: which 2, 3 or 4 commands should MindSpeak use? (8 channels)

Fixed model: the 8-channel winner of repro_bci2020.py (filter-bank tangent space,
three 1 s epochs). No new tuning of the model itself.

Selection uses development data only (training + validation, 350 trials/subject):
  1. 5-fold CV of the 5-class model gives out-of-fold probabilities for every dev trial.
  2. For a word subset S, a trial of a word in S is scored by the highest probability
     among the words in S (restricted decision). This ranks all subsets at no extra cost.
  3. 'common' = one subset for everyone (best mean dev score across subjects).
     'personal' = each subject's own best subset (their calibration data only).
Then, for each chosen subset, a dedicated k-class model is trained on the subject's dev
trials of those words and scored ONCE on the official test trials of those words.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B subset_bci2020.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

import bci2020_data as D
from repro_bci2020 import SCHEMES, configs, dev_cv, features, fit_search, trial_proba

SIZES = (2, 3, 4)


def restricted_accuracy(proba, y, subset):
    """Accuracy on trials of `subset` words, deciding only among those words."""
    subset = list(subset)
    mask = np.isin(y, subset)
    pred = np.asarray(subset)[proba[mask][:, subset].argmax(1)]
    return float(np.mean(pred == y[mask]) * 100)


def remap(y, subset):
    lookup = {c: i for i, c in enumerate(subset)}
    return np.asarray([lookup[v] for v in y], dtype=np.int64)


def p05_threshold(n, k, alpha=0.05):
    from scipy.stats import binom
    return next(i for i in range(n + 1) if binom.sf(i - 1, n, 1 / k) < alpha) / n * 100


def dedicated(d, f_dev, f_test, subset, config, args, with_cv):
    """k-class model on the dev trials of `subset`; test trials of `subset` scored once."""
    n_ep = len(SCHEMES[config["scheme"]])
    m_dev, m_test = np.isin(d["y_dev"], subset), np.isin(d["y_test"], subset)
    idx_dev = (np.flatnonzero(m_dev)[:, None] * n_ep + np.arange(n_ep)).ravel()
    idx_test = (np.flatnonzero(m_test)[:, None] * n_ep + np.arange(n_ep)).ravel()
    y_dev, y_test = remap(d["y_dev"][m_dev], subset), remap(d["y_test"][m_test], subset)
    out = {}
    if with_cv:
        p_cv, _ = dev_cv(f_dev[idx_dev], y_dev, config, args.folds, args.inner_folds, args.seed, args.n_jobs)
        out["dev_cv_percent"] = float(np.mean(p_cv.argmax(1) == y_dev) * 100)
    search = fit_search(f_dev[idx_dev], y_dev, n_ep, config["family"], args.inner_folds, args.seed, args.n_jobs)
    pred = trial_proba(search, f_test[idx_test], n_ep).argmax(1)
    out.update({"test_percent": float(np.mean(pred == y_test) * 100), "n_test": int(len(y_test)),
                "test_correct": int((pred == y_test).sum())})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/jeong2022")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(D.SUBJECTS))
    parser.add_argument("--config", default="fbts_three")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", default="models/bci2020_subsets_v1")
    args = parser.parse_args(argv)
    started = perf_counter()
    config = {c["name"]: c for c in configs()}[args.config]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(args.data_dir)
    print(f"Subset analysis | 8 channels | config {config['name']} | subjects {args.subjects}", flush=True)

    # ---- 1. features + 5-class out-of-fold dev probabilities (dev only) ----
    subj = {}
    for s in args.subjects:
        t0 = perf_counter()
        d = D.load_subject(root, s, D.DEVICE_CHANNELS, verify=not args.no_verify)
        f_dev, f_test = features(d["x_dev"], config), features(d["x_test"], config)
        p_cv, _ = dev_cv(f_dev, d["y_dev"], config, args.folds, args.inner_folds, args.seed, args.n_jobs)
        subj[s] = {"d": d, "f_dev": f_dev, "f_test": f_test, "p_cv": p_cv}
        print(f"  S{s:02d}: 5-class dev CV {np.mean(p_cv.argmax(1) == d['y_dev']) * 100:5.2f}%  "
              f"[{perf_counter() - t0:.0f}s]", flush=True)

    # ---- 2. rank every subset on dev CV (restricted decision) ----
    ranking = {}
    for k in SIZES:
        rows = []
        for subset in combinations(range(len(D.CLASSES)), k):
            per = {s: restricted_accuracy(subj[s]["p_cv"], subj[s]["d"]["y_dev"], subset) for s in args.subjects}
            rows.append({"subset": list(subset), "words": [D.CLASSES[c] for c in subset],
                         "mean": float(np.mean(list(per.values()))), "per_subject": per})
        ranking[k] = sorted(rows, key=lambda r: -r["mean"])

    # ---- 3. dedicated models, scored once on the official test set ----
    results = {}
    for k in SIZES:
        common = ranking[k][0]["subset"]
        rows_common, rows_personal = [], []
        for s in args.subjects:
            v = subj[s]
            rc = dedicated(v["d"], v["f_dev"], v["f_test"], common, config, args, with_cv=True)
            personal = max(ranking[k], key=lambda r: r["per_subject"][s])["subset"]
            rp = dedicated(v["d"], v["f_dev"], v["f_test"], personal, config, args, with_cv=False)
            rows_common.append({"subject": s, **rc})
            rows_personal.append({"subject": s, "words": [D.CLASSES[c] for c in personal], **rp})
        tc = [r["test_percent"] for r in rows_common]
        tp = [r["test_percent"] for r in rows_personal]
        n_pool = sum(r["n_test"] for r in rows_common)
        results[k] = {
            "chance_percent": 100 / k,
            "p05_one_subject_percent": p05_threshold(rows_common[0]["n_test"], k),
            "p05_pooled_percent": p05_threshold(n_pool, k),
            "common_words": [D.CLASSES[c] for c in common], "common_dev_rank_score": ranking[k][0]["mean"],
            "common_dev_cv_mean": float(np.mean([r["dev_cv_percent"] for r in rows_common])),
            "common_test_mean": float(np.mean(tc)), "common_test_sd": float(np.std(tc, ddof=1)),
            "common_test_pooled": sum(r["test_correct"] for r in rows_common) / n_pool * 100,
            "personal_test_mean": float(np.mean(tp)), "personal_test_sd": float(np.std(tp, ddof=1)),
            "personal_test_pooled": sum(r["test_correct"] for r in rows_personal) /
                                    sum(r["n_test"] for r in rows_personal) * 100,
            "common_per_subject": rows_common, "personal_per_subject": rows_personal,
            "significant_subjects_common": sum(t >= p05_threshold(rows_common[0]["n_test"], k) for t in tc),
            "significant_subjects_personal": sum(t >= p05_threshold(rows_common[0]["n_test"], k) for t in tp),
        }
        print(f"k={k}: common {results[k]['common_words']} test {np.mean(tc):5.2f}% | personal test {np.mean(tp):5.2f}%",
              flush=True)

    summary = {"dataset": "BCI Competition 2020 Track 3", "montage": D.DEVICE_CHANNELS, "config": config,
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "selection": "subsets ranked on 5-class out-of-fold dev probabilities (restricted decision); "
                            "dedicated k-class models trained on dev trials, official test used once",
               "dev_ranking": {str(k): ranking[k] for k in SIZES},
               "results": {str(k): results[k] for k in SIZES},
               "reference_5_class_test_percent": 28.80, "runtime_seconds": perf_counter() - started}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print("Top 3 subsets per size on DEV CV (restricted decision, mean over subjects):")
    for k in SIZES:
        for r in ranking[k][:3]:
            print(f"  k={k}  {', '.join(r['words']):38} {r['mean']:6.2f}%")
    print(f"\n{'k':>2} {'chance':>7} {'common words':40} {'dev CV':>7} {'TEST':>14} {'pooled':>7} "
          f"{'sig':>4} | {'personal TEST':>14} {'sig':>4}")
    for k in SIZES:
        r = results[k]
        print(f"{k:>2} {r['chance_percent']:6.1f}% {', '.join(r['common_words']):40} {r['common_dev_cv_mean']:6.2f}% "
              f"{r['common_test_mean']:6.2f} +/- {r['common_test_sd']:4.1f} {r['common_test_pooled']:6.2f}% "
              f"{r['significant_subjects_common']:>2}/{len(args.subjects)} | "
              f"{r['personal_test_mean']:6.2f} +/- {r['personal_test_sd']:4.1f} "
              f"{r['significant_subjects_personal']:>2}/{len(args.subjects)}")
    print("p<0.05 thresholds: " + " | ".join(
        f"k={k}: one subject >= {results[k]['p05_one_subject_percent']:.0f}%, pooled >= {results[k]['p05_pooled_percent']:.1f}%"
        for k in SIZES))
    print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
