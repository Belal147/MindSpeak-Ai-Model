"""Thinking Out Loud (inner speech, 4 words): does the MindSpeak model survive a new session?

Model: frozen BCI 2020 pipelines, no new tuning (only C, inside training data):
  * fbts_three: filter-bank tangent space, three 1 s windows (the MindSpeak model)
  * ts_1-40_three: single band 1-40 Hz (reference)
Montage: the BioSemi electrode nearest to each MindSpeak site (F3, Fz, FC3, C3, Cz, CP3, P3, T7).
Window: action start (0.5 s after the cue) + 0..2 s, same layout as BCI 2020.

Protocols per subject (inner-speech trials only):
  * mixed: 5-fold CV over all sessions pooled (trials of every session in train and test)
  * cross-session: leave one session out; train on the other sessions, test on the held-out one.
    This is the closest public estimate of "calibrate earlier, use later".
The difference between the two is the cost of a session change.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B repro_tol.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import tol_data as T
from repro_bci2020 import SCHEMES, configs, dev_cv, features, fit_search, trial_proba

CONFIG_NAMES = ("fbts_three", "ts_1-40_three")


def p05_threshold(n, k, alpha=0.05):
    from scipy.stats import binom
    return next(i for i in range(n + 1) if binom.sf(i - 1, n, 1 / k) < alpha) / n * 100


def cross_session(feat, y, session, config, args):
    """Leave-one-session-out; returns per-held-out-session accuracy and pooled predictions."""
    n_ep = len(SCHEMES[config["scheme"]])
    pred = np.full(len(y), -1)
    per = {}
    for held in np.unique(session):
        tr, te = np.flatnonzero(session != held), np.flatnonzero(session == held)
        if len(np.unique(y[tr])) < len(T.CLASSES) or not len(te):
            continue
        idx = lambda t: (t[:, None] * n_ep + np.arange(n_ep)).ravel()
        search = fit_search(feat[idx(tr)], y[tr], n_ep, config["family"], args.inner_folds, args.seed, args.n_jobs)
        pred[te] = trial_proba(search, feat[idx(te)], n_ep).argmax(1)
        per[int(held)] = float(np.mean(pred[te] == y[te]) * 100)
    done = pred >= 0
    return per, float(np.mean(pred[done] == y[done]) * 100), pred


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/thinking_out_loud")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(T.SUBJECTS))
    parser.add_argument("--condition", choices=list(T.CONDITIONS), default="inner")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output", default="models/tol_v1")
    args = parser.parse_args(argv)
    started = perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    mapping, distances = T.nearest_biosemi()
    cfgs = [c for c in configs() if c["name"] in CONFIG_NAMES]
    print(f"Thinking Out Loud | condition {args.condition} | 4 words (chance 25%) | subjects {args.subjects}")
    print("Montage (MindSpeak site -> nearest BioSemi electrode, distance): " +
          ", ".join(f"{k}->{v} ({distances[k]:.0f} mm)" for k, v in mapping.items()), flush=True)

    rows = []
    for s in args.subjects:
        t0 = perf_counter()
        d = T.load_subject(args.data_dir, s, args.condition)
        row = {"subject": s, "trials": int(len(d["y"])),
               "trials_per_session": {int(k): int(v) for k, v in zip(*np.unique(d["session"], return_counts=True))}}
        for config in cfgs:
            feat = features(d["x"], config)
            p_mix, _ = dev_cv(feat, d["y"], config, args.folds, args.inner_folds, args.seed, args.n_jobs)
            per, xs_acc, _ = cross_session(feat, d["y"], d["session"], config, args)
            row[config["name"]] = {"mixed_cv_percent": float(np.mean(p_mix.argmax(1) == d["y"]) * 100),
                                   "cross_session_percent": xs_acc, "cross_session_per_held_out": per}
        rows.append(row)
        fb = row["fbts_three"]
        print(f"  S{s:02d}: {row['trials']} trials {row['trials_per_session']} | filter bank: mixed "
              f"{fb['mixed_cv_percent']:5.1f}% -> new session {fb['cross_session_percent']:5.1f}%  "
              f"[{perf_counter() - t0:.0f}s]", flush=True)

    def stats(key, field):
        v = [r[key][field] for r in rows]
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    summary = {"dataset": "Thinking Out Loud (Nieto et al., 2022), OpenNeuro ds003626, derivatives",
               "condition": args.condition, "classes": T.CLASSES, "chance_percent": 25.0,
               "montage": {"mapping": mapping, "distance_mm": distances},
               "window": "action start (cue + 0.5 s) + 0-2 s, three 1 s windows", "configs": list(CONFIG_NAMES),
               "created_utc": datetime.now(timezone.utc).isoformat(), "per_subject": rows,
               "p05_threshold_percent_one_subject": p05_threshold(int(np.median([r['trials'] for r in rows])), 4),
               "runtime_seconds": perf_counter() - started}
    for c in CONFIG_NAMES:
        summary[c] = {"mixed_cv": stats(c, "mixed_cv_percent"), "cross_session": stats(c, "cross_session_percent")}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"Inner speech, 4 words (chance 25%), 8 MindSpeak sites | p<0.05 for one subject at about "
          f">= {summary['p05_threshold_percent_one_subject']:.0f}%")
    print(f"{'subject':8}" + "".join(f"{c + ' mixed':>22}{c + ' new sess.':>24}" for c in CONFIG_NAMES))
    for r in rows:
        print(f"S{r['subject']:02d}     " + "".join(f"{r[c]['mixed_cv_percent']:22.1f}{r[c]['cross_session_percent']:24.1f}"
                                            for c in CONFIG_NAMES))
    for c in CONFIG_NAMES:
        m, x = summary[c]["mixed_cv"], summary[c]["cross_session"]
        print(f"{c:14} mixed sessions {m[0]:5.2f} +/- {m[1]:.2f}%  |  new session {x[0]:5.2f} +/- {x[1]:.2f}%  |  "
              f"change {x[0] - m[0]:+.2f} points")
    print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
