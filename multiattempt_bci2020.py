"""BCI 2020 Track 3: how accurate is MindSpeak if the user imagines the same word N times?

Fixed model: 8-channel filter-bank tangent space (three 1 s epochs), the frozen winner.
Command sets: the common best sets from subset_bci2020.py (2, 3, 4 words) and all 5 words.

Per subject and command set:
  * Dedicated k-class model trained on the subject's development trials (train + validation).
  * Test probabilities: the official test trials of those words (10 per word), scored once.
  * Out-of-fold development probabilities (5-fold CV) are used only to choose the
    confirmation threshold, never the test set.

N attempts = N different trials of the same word from the same person, combined with the
product rule (sum of log-probabilities = independent evidence). Test accuracy is exact over
ALL C(10, N) groups per word. Caveat: real back-to-back repetitions may be more correlated
than separate trials, so these are estimates, not guarantees.

Confirmation: act only when the combined probability of the top word >= a threshold chosen
on development data to reach --target accuracy; report test accuracy when acting and how
often it acts (coverage).

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B multiattempt_bci2020.py
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

import bci2020_data as D
from repro_bci2020 import SCHEMES, configs, dev_cv, features, fit_search, trial_proba

DEFAULT_SETS = {2: (2, 3), 3: (1, 2, 3), 4: (1, 2, 3, 4), 5: (0, 1, 2, 3, 4)}
ATTEMPTS = (1, 2, 3, 4, 5)
THRESHOLDS = tuple(np.round(np.arange(0.30, 0.995, 0.01), 2))
CYCLE_SECONDS = 4.0          # one imagined word: cue + 2 s imagery + rest


def combined_posterior(log_p):
    """(n_attempts, k) log-probabilities -> normalized combined posterior (product rule)."""
    s = log_p.sum(axis=0)
    s = s - s.max()
    p = np.exp(s)
    return p / p.sum()


def groups(proba, y, n, rng=None, max_groups=None):
    """Combined posteriors and true labels for groups of n distinct trials of the same word.

    Exact enumeration of all C(m, n) groups, or a random sample of max_groups per word.
    """
    log_p = np.log(np.clip(proba, 1e-9, 1.0))
    post, truth = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) < n:
            continue
        if max_groups is None or math.comb(len(idx), n) <= max_groups:
            combos = combinations(idx, n)
        else:
            combos = (rng.choice(idx, n, replace=False) for _ in range(max_groups))
        for combo in combos:
            post.append(combined_posterior(log_p[list(combo)]))
            truth.append(c)
    return np.asarray(post), np.asarray(truth)


def itr_bits(n_classes, p):
    """Wolpaw information transfer rate per decision (0 if at or below chance)."""
    if p <= 1 / n_classes:
        return 0.0
    if p >= 1:
        return math.log2(n_classes)
    return math.log2(n_classes) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (n_classes - 1))


def pick_threshold(post, truth, target):
    """Smallest threshold whose accuracy among accepted dev groups reaches target."""
    conf, correct = post.max(1), post.argmax(1) == truth
    for t in THRESHOLDS:
        keep = conf >= t
        if keep.sum() >= 20 and correct[keep].mean() >= target:
            return float(t)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/jeong2022")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(D.SUBJECTS))
    parser.add_argument("--config", default="fbts_three")
    parser.add_argument("--subsets-metrics", default="models/bci2020_subsets_v1/metrics.json",
                        help="Take the common 2/3/4-word sets from this file if it exists")
    parser.add_argument("--target", type=float, default=0.70, help="Accuracy target for the confirmation threshold")
    parser.add_argument("--dev-groups", type=int, default=2000, help="Random dev groups per word (threshold choice)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", default="models/bci2020_multiattempt_v1")
    args = parser.parse_args(argv)
    started = perf_counter()
    config = {c["name"]: c for c in configs()}[args.config]
    n_ep = len(SCHEMES[config["scheme"]])
    sets = dict(DEFAULT_SETS)
    if Path(args.subsets_metrics).is_file():
        saved = json.loads(Path(args.subsets_metrics).read_text(encoding="utf-8"))["results"]
        for k in (2, 3, 4):
            sets[k] = tuple(D.CLASSES.index(w) for w in saved[str(k)]["common_words"])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(args.data_dir)
    rng = np.random.default_rng(args.seed)
    print(f"Multi-attempt simulation | 8 ch | {config['name']} | target {args.target:.0%} | sets "
          + "; ".join(f"{k}: {', '.join(D.CLASSES[c] for c in s)}" for k, s in sets.items()), flush=True)

    # ---- probabilities: dedicated k-class model per subject and set ----
    probs = {k: [] for k in sets}
    for s in args.subjects:
        t0 = perf_counter()
        d = D.load_subject(root, s, D.DEVICE_CHANNELS, verify=not args.no_verify)
        f_dev, f_test = features(d["x_dev"], config), features(d["x_test"], config)
        for k, subset in sets.items():
            lookup = {c: i for i, c in enumerate(subset)}
            m_dev, m_test = np.isin(d["y_dev"], subset), np.isin(d["y_test"], subset)
            idx_dev = (np.flatnonzero(m_dev)[:, None] * n_ep + np.arange(n_ep)).ravel()
            idx_test = (np.flatnonzero(m_test)[:, None] * n_ep + np.arange(n_ep)).ravel()
            y_dev = np.asarray([lookup[v] for v in d["y_dev"][m_dev]])
            y_test = np.asarray([lookup[v] for v in d["y_test"][m_test]])
            p_oof, _ = dev_cv(f_dev[idx_dev], y_dev, config, args.folds, args.inner_folds, args.seed, args.n_jobs)
            search = fit_search(f_dev[idx_dev], y_dev, n_ep, config["family"], args.inner_folds, args.seed, args.n_jobs)
            p_test = trial_proba(search, f_test[idx_test], n_ep)
            probs[k].append({"subject": s, "p_oof": p_oof, "y_dev": y_dev, "p_test": p_test, "y_test": y_test})
        print(f"  S{s:02d} done [{perf_counter() - t0:.0f}s]", flush=True)

    # ---- simulate N attempts ----
    results = {}
    for k, subset in sets.items():
        rows = []
        for n in ATTEMPTS:
            per_subject, dev_post, dev_truth, test_post, test_truth = [], [], [], [], []
            for r in probs[k]:
                tp, tt = groups(r["p_test"], r["y_test"], n)                         # exact
                dp, dt = groups(r["p_oof"], r["y_dev"], n, rng, args.dev_groups)     # dev only
                per_subject.append(float(np.mean(tp.argmax(1) == tt) * 100))
                dev_post.append(dp), dev_truth.append(dt), test_post.append(tp), test_truth.append(tt)
            dev_post, dev_truth = np.concatenate(dev_post), np.concatenate(dev_truth)
            test_post, test_truth = np.concatenate(test_post), np.concatenate(test_truth)
            acc = float(np.mean(per_subject))
            threshold = pick_threshold(dev_post, dev_truth, args.target)
            confirm = None
            if threshold is not None:
                keep = test_post.max(1) >= threshold
                confirm = {"threshold": threshold, "test_coverage_percent": float(keep.mean() * 100),
                           "test_accuracy_when_acting_percent":
                               float(np.mean(test_post[keep].argmax(1) == test_truth[keep]) * 100) if keep.any() else None}
            bits = itr_bits(k, acc / 100)
            rows.append({"attempts": n, "test_accuracy_percent": acc, "test_sd": float(np.std(per_subject, ddof=1))
                         if len(per_subject) > 1 else 0.0, "per_subject": per_subject,
                         "dev_accuracy_percent": float(np.mean(dev_post.argmax(1) == dev_truth) * 100),
                         "subjects_at_or_above_70_percent": int(sum(a >= 70 for a in per_subject)),
                         "bits_per_decision": bits, "bits_per_minute": bits * 60 / (n * CYCLE_SECONDS),
                         "confirmation": confirm})
        results[str(k)] = {"words": [D.CLASSES[c] for c in subset], "chance_percent": 100 / k, "attempts": rows}

    summary = {"dataset": "BCI Competition 2020 Track 3", "montage": D.DEVICE_CHANNELS, "config": config,
               "created_utc": datetime.now(timezone.utc).isoformat(), "combination": "product rule (sum of log-probabilities)",
               "cycle_seconds_assumed": CYCLE_SECONDS, "target_accuracy": args.target, "results": results,
               "caveat": "N attempts are simulated with separate test trials of the same word; real back-to-back "
                         "repetitions may be more correlated, so true gains can be smaller.",
               "runtime_seconds": perf_counter() - started}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("Accuracy on the official test set when the same word is imagined N times (8 channels):")
    print(f"{'command set':50} {'chance':>7}" + "".join(f"{'N=' + str(n):>9}" for n in ATTEMPTS))
    for k in sets:
        r = results[str(k)]
        label = f"{k} words: {', '.join(r['words'])}"
        print(f"{label:50} {r['chance_percent']:6.1f}%" +
              "".join(f"{row['test_accuracy_percent']:8.1f}%" for row in r["attempts"]))
    print("\nSubjects (of %d) at >= 70%% accuracy:" % len(args.subjects))
    for k in sets:
        r = results[str(k)]
        print(f"  {k} words: " + "  ".join(f"N={row['attempts']}: {row['subjects_at_or_above_70_percent']:2d}"
                                           for row in r["attempts"]))
    print("\nInformation rate (bits/min, %.0f s per attempt):" % CYCLE_SECONDS)
    for k in sets:
        r = results[str(k)]
        print(f"  {k} words: " + "  ".join(f"N={row['attempts']}: {row['bits_per_minute']:.2f}" for row in r["attempts"]))
    print(f"\nWith confirmation (threshold set on dev data for {args.target:.0%}): test accuracy when acting / how often it acts")
    for k in sets:
        r = results[str(k)]
        cells = []
        for row in r["attempts"]:
            c = row["confirmation"]
            cells.append(f"N={row['attempts']}: " + ("not reachable" if c is None or c["test_accuracy_when_acting_percent"] is None
                         else f"{c['test_accuracy_when_acting_percent']:.0f}% / {c['test_coverage_percent']:.0f}%"))
        print(f"  {k} words: " + "  ".join(cells))
    print(f"\nSaved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
