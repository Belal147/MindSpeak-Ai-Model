"""Experiments 1 and 4 on Thinking Out Loud: mixed pronounced + inner training, and the 30-40 Hz (EMG) ablation.

Question 1 (Alonso-Vazquez et al., 2025): does adding pronounced trials to training improve decoding of
inner-speech trials? Test trials are ALWAYS inner speech, never pronounced.
Question 4: does removing the 30-40 Hz band (where jaw/lip muscle activity sits) change accuracy?

Model: the MindSpeak model, unchanged: filter-bank tangent space (1-4, 4-8, 8-13, 13-30, 30-40 Hz), three 1 s
windows, OAS covariance, logistic regression, C tuned by inner 3-fold CV on training trials only.
Montage: the BioSemi electrode nearest to each MindSpeak site (same as repro_tol.py). 4 words, chance 25%.

Training sets (test = inner trials only, except the control):
  inner_only       inner trials (baseline)
  mixed            inner trials + pronounced trials
  pronounced_only  pronounced trials only (does pronounced -> inner transfer at all?)
  control_pron     train pronounced, test pronounced (positive control for the EMG ablation)

Protocols (the folds over inner test trials are identical for every training set and both filter banks,
so every comparison is paired trial by trial):
  within_session   per session: 5-fold CV over that session's inner trials; mixed adds ALL pronounced
                   trials of the same session (pronounced trials are never tested, so no leakage).
  loso             leave one session out: train on the other two sessions, test on the held-out session.

Filter banks: full (5 bands) and no30-40 (first 4 bands; same covariances, band dropped).

Statistics: per subject, exact one-sided binomial test vs 25%; paired exact McNemar per subject;
Wilcoxon signed-rank across the 10 subjects; Holm correction for the per-subject chance tests.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B exp_tol_mixed.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import exp_stats as S
import tol_data as T
from repro_bci2020 import SCHEMES, configs, features, fit_search, trial_proba

CHANCE = 0.25
TRAIN_SETS = ("inner_only", "mixed", "pronounced_only", "control_pron")
BANKS = {"full": 5, "no30-40": 4}
PROTOCOLS = ("within_session", "loso")
CONFIG = next(c for c in configs() if c["name"] == "fbts_three")
N_EP = len(SCHEMES[CONFIG["scheme"]])


def idx(trials):
    trials = np.asarray(trials, int)
    return (trials[:, None] * N_EP + np.arange(N_EP)).ravel()


def fit_predict(parts, f_test, args, seed):
    """parts: list of (features, trial indices, labels) to train on; returns predicted labels for f_test."""
    feat = np.concatenate([f[idx(t)] for f, t, _ in parts])
    y = np.concatenate([lab[t] for _, t, lab in parts])
    search = fit_search(feat, y, N_EP, "fbts", args.inner_folds, seed, args.n_jobs)
    return trial_proba(search, f_test, N_EP).argmax(1)


def folds_for(y, n_folds, seed):
    from sklearn.model_selection import StratifiedKFold
    k = int(min(n_folds, np.bincount(y, minlength=4).min()))
    if k < 2:
        raise ValueError("Fewer than 2 trials in some class; cannot cross-validate.")
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def run_subject(inner, pron, args, subject):
    """Returns {protocol: {bank: {train_set: predictions array}}} plus the matching truth arrays."""
    f_in_full, f_pr_full = features(inner["x"], CONFIG), features(pron["x"], CONFIG)
    y_in, y_pr, s_in, s_pr = inner["y"], pron["y"], inner["session"], pron["session"]
    out = {p: {b: {t: np.full(len(y_pr) if t == "control_pron" else len(y_in), -1) for t in TRAIN_SETS}
               for b in BANKS} for p in PROTOCOLS}
    sessions = sorted(set(np.unique(s_in)) & set(np.unique(s_pr)))
    for bank, nb in BANKS.items():
        f_in, f_pr = f_in_full[:, :nb], f_pr_full[:, :nb]
        seed0 = args.seed + 100 * subject
        # ---- within session ----
        for ses in sessions:
            ii, pp = np.flatnonzero(s_in == ses), np.flatnonzero(s_pr == ses)
            for k, (a, b) in enumerate(folds_for(y_in[ii], args.folds, seed0 + ses)):
                tr, te = ii[a], ii[b]
                assert not set(tr) & set(te)
                seed = seed0 + 10 * ses + k
                out["within_session"][bank]["inner_only"][te] = fit_predict([(f_in, tr, y_in)], f_in[idx(te)], args, seed)
                out["within_session"][bank]["mixed"][te] = fit_predict([(f_in, tr, y_in), (f_pr, pp, y_pr)],
                                                                      f_in[idx(te)], args, seed)
            out["within_session"][bank]["pronounced_only"][ii] = fit_predict([(f_pr, pp, y_pr)], f_in[idx(ii)], args,
                                                                             seed0 + ses)
            for k, (a, b) in enumerate(folds_for(y_pr[pp], args.folds, seed0 + 50 + ses)):
                tr, te = pp[a], pp[b]
                out["within_session"][bank]["control_pron"][te] = fit_predict([(f_pr, tr, y_pr)], f_pr[idx(te)], args,
                                                                              seed0 + 500 + 10 * ses + k)
        # ---- leave one session out ----
        for ses in sessions:
            te_in, tr_in = np.flatnonzero(s_in == ses), np.flatnonzero((s_in != ses) & np.isin(s_in, sessions))
            te_pr, tr_pr = np.flatnonzero(s_pr == ses), np.flatnonzero((s_pr != ses) & np.isin(s_pr, sessions))
            seed = seed0 + 1000 + ses
            L = out["loso"][bank]
            L["inner_only"][te_in] = fit_predict([(f_in, tr_in, y_in)], f_in[idx(te_in)], args, seed)
            L["mixed"][te_in] = fit_predict([(f_in, tr_in, y_in), (f_pr, tr_pr, y_pr)], f_in[idx(te_in)], args, seed)
            L["pronounced_only"][te_in] = fit_predict([(f_pr, tr_pr, y_pr)], f_in[idx(te_in)], args, seed)
            L["control_pron"][te_pr] = fit_predict([(f_pr, tr_pr, y_pr)], f_pr[idx(te_pr)], args, seed + 7)
    keep_in, keep_pr = np.isin(s_in, sessions), np.isin(s_pr, sessions)
    truth = {"inner": y_in[keep_in], "pron": y_pr[keep_pr]}
    preds = {p: {b: {t: v[keep_pr if t == "control_pron" else keep_in] for t, v in d.items()} for b, d in bb.items()}
             for p, bb in out.items()}
    for p in preds.values():
        for d in p.values():
            for v in d.values():
                assert (v >= 0).all(), "a test trial was never predicted"
    return preds, truth


def summarize(rows):
    """Group tables + paired tests from per-subject correctness vectors."""
    res = {}
    for p in PROTOCOLS:
        res[p] = {}
        for b in BANKS:
            res[p][b] = {t: S.group_summary(rows, f"{p}|{b}|{t}", CHANCE) for t in TRAIN_SETS}
        acc = lambda key: [r[key]["accuracy_percent"] for r in rows]
        res[p]["mixed_vs_inner_full"] = {
            "mean_change_points": float(np.mean(acc(f"{p}|full|mixed")) - np.mean(acc(f"{p}|full|inner_only"))),
            "wilcoxon_p": S.wilcoxon_p(acc(f"{p}|full|mixed"), acc(f"{p}|full|inner_only")),
            "subjects_up": int(sum(m > i for m, i in zip(acc(f"{p}|full|mixed"), acc(f"{p}|full|inner_only")))),
            "subjects_down": int(sum(m < i for m, i in zip(acc(f"{p}|full|mixed"), acc(f"{p}|full|inner_only")))),
            "mcnemar_p05_subjects_better": int(sum(r[f"{p}|mcnemar_mixed_vs_inner"]["p"] < 0.05 and
                                                   r[f"{p}|mcnemar_mixed_vs_inner"]["mixed_only"] >
                                                   r[f"{p}|mcnemar_mixed_vs_inner"]["inner_only"] for r in rows)),
            "mcnemar_p05_subjects_worse": int(sum(r[f"{p}|mcnemar_mixed_vs_inner"]["p"] < 0.05 and
                                                  r[f"{p}|mcnemar_mixed_vs_inner"]["mixed_only"] <
                                                  r[f"{p}|mcnemar_mixed_vs_inner"]["inner_only"] for r in rows))}
        res[p]["ablation"] = {t: {"full_mean": float(np.mean(acc(f"{p}|full|{t}"))),
                                  "no30_40_mean": float(np.mean(acc(f"{p}|no30-40|{t}"))),
                                  "change_points": float(np.mean(acc(f"{p}|no30-40|{t}")) - np.mean(acc(f"{p}|full|{t}"))),
                                  "wilcoxon_p": S.wilcoxon_p(acc(f"{p}|no30-40|{t}"), acc(f"{p}|full|{t}")),
                                  "subjects_down": int(sum(a < b for a, b in zip(acc(f"{p}|no30-40|{t}"), acc(f"{p}|full|{t}"))))}
                              for t in TRAIN_SETS}
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/thinking_out_loud")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(T.SUBJECTS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output", default="models/exp1_tol_mixed")
    args = parser.parse_args(argv)
    started = perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    print(f"EXPERIMENTS 1 + 4 | Thinking Out Loud | 4 words, chance 25% | subjects {args.subjects} | "
          f"model fbts_three (unchanged) | 8 MindSpeak sites", flush=True)

    rows = []
    for s in args.subjects:
        t0 = perf_counter()
        inner = T.load_subject(args.data_dir, s, "inner")
        pron = T.load_subject(args.data_dir, s, "pronounced")
        preds, truth = run_subject(inner, pron, args, s)
        row = {"subject": s,
               "trials_inner_per_session": {int(k): int(v) for k, v in zip(*np.unique(inner["session"], return_counts=True))},
               "trials_pronounced_per_session": {int(k): int(v) for k, v in zip(*np.unique(pron["session"], return_counts=True))}}
        for p in PROTOCOLS:
            for b in BANKS:
                for t in TRAIN_SETS:
                    y = truth["pron"] if t == "control_pron" else truth["inner"]
                    correct = preds[p][b][t] == y
                    row[f"{p}|{b}|{t}"] = S.subject_summary(correct, CHANCE)
                    row[f"{p}|{b}|{t}"]["correct"] = correct.astype(int).tolist()
            pm, a_only, b_only = S.mcnemar_p(preds[p]["full"]["mixed"] == truth["inner"],
                                             preds[p]["full"]["inner_only"] == truth["inner"])
            row[f"{p}|mcnemar_mixed_vs_inner"] = {"p": pm, "mixed_only": a_only, "inner_only": b_only}
        rows.append(row)
        g = lambda k: row[k]["accuracy_percent"]
        print(f"  S{s:02d} inner {row['trials_inner_per_session']} pron {row['trials_pronounced_per_session']} | "
              f"within: inner {g('within_session|full|inner_only'):5.1f} mixed {g('within_session|full|mixed'):5.1f} | "
              f"LOSO: inner {g('loso|full|inner_only'):5.1f} mixed {g('loso|full|mixed'):5.1f}  "
              f"[{perf_counter() - t0:.0f}s]", flush=True)

    res = summarize(rows)
    n_typ = int(np.median([r["within_session|full|inner_only"]["n"] for r in rows]))
    summary = {"experiment": "1 (mixed training) + 4 (30-40 Hz ablation)", "dataset": "Thinking Out Loud, ds003626",
               "model": CONFIG, "chance_percent": 25.0, "folds": args.folds, "inner_folds": args.inner_folds,
               "seed": args.seed, "p05_threshold_percent_typical_subject": S.p05_threshold(n_typ, CHANCE),
               "typical_inner_test_trials": n_typ, "per_subject": rows, "group": res,
               "created_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": perf_counter() - started}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(summary)
    print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    return summary


def report(summary):
    rows, res = summary["per_subject"], summary["group"]
    star = lambda d: "*" if d["p_vs_chance"] < 0.05 else " "
    print("\n" + "=" * 100)
    print(f"EXPERIMENT 1: mixed training | test = inner speech | chance 25% | p<0.05 for one subject at about "
          f">= {summary['p05_threshold_percent_typical_subject']:.1f}% ({summary['typical_inner_test_trials']} trials) | "
          f"* = above chance p<0.05")
    for p in PROTOCOLS:
        print(f"\n[{p}] full filter bank")
        print(f"{'subject':8}{'inner_only':>13}{'mixed':>10}{'pron_only':>12}{'McNemar p':>12}  (mixed-only / inner-only correct)")
        for r in rows:
            m = r[f"{p}|mcnemar_mixed_vs_inner"]
            cells = [r[f"{p}|full|{t}"] for t in ("inner_only", "mixed", "pronounced_only")]
            print(f"S{r['subject']:02d}     " + "".join(f"{c['accuracy_percent']:11.1f}{star(c)} " for c in cells) +
                  f"{m['p']:10.3f}    ({m['mixed_only']} / {m['inner_only']})")
        for t in ("inner_only", "mixed", "pronounced_only"):
            g = res[p]["full"][t]
            print(f"  {t:16} {g['mean_percent']:5.2f} +/- {g['sd_percent']:.2f}%  (chance 25%) | above chance: "
                  f"{g['significant_p05']}/{g['subjects']} (Holm {g['significant_holm']}/{g['subjects']})")
        c = res[p]["mixed_vs_inner_full"]
        print(f"  mixed - inner_only: {c['mean_change_points']:+.2f} points | Wilcoxon p = {c['wilcoxon_p']:.3f} | "
              f"up {c['subjects_up']}, down {c['subjects_down']} | McNemar p<0.05: better {c['mcnemar_p05_subjects_better']}, "
              f"worse {c['mcnemar_p05_subjects_worse']}")
    print("\n" + "=" * 100)
    print("EXPERIMENT 4: remove the 30-40 Hz band (EMG check) | chance 25% (control: pronounced -> pronounced)")
    for p in PROTOCOLS:
        print(f"\n[{p}]  {'training set':16}{'full':>9}{'no 30-40':>11}{'change':>9}{'Wilcoxon p':>12}{'subjects down':>15}")
        for t in TRAIN_SETS:
            a = res[p]["ablation"][t]
            sig = (f"{res[p]['full'][t]['significant_p05']}/{res[p]['full'][t]['subjects']} -> "
                   f"{res[p]['no30-40'][t]['significant_p05']}/{res[p]['no30-40'][t]['subjects']} above chance")
            print(f"     {t:16}{a['full_mean']:9.2f}{a['no30_40_mean']:11.2f}{a['change_points']:+9.2f}"
                  f"{a['wilcoxon_p']:12.3f}{a['subjects_down']:>9}/{len(rows)}   {sig}")


if __name__ == "__main__":
    main()
