"""MindSpeak end-to-end replay demo on BCI 2020 Track 3 (no hardware needed).

For each subject:
  1. Calibration: the subject's 350 development trials of the chosen words are the
     "calibration session" -> model + confidence threshold (mindspeak_runtime.calibrate).
  2. Use: the subject's official test trials play the role of live attempts. For each word,
     its test trials are fed one by one, in a fixed random order, into DecisionSession until the
     system acts or reaches N attempts ("please repeat"). Every test trial is used once.

Reports: accuracy when the system acts, how often it acts, attempts per decision and
seconds per decision (4 s per attempt), per subject and overall. One subject's decisions are
printed in full (--show, default S07; that subject is shown for illustration, all subjects are
counted in the summary).

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B demo_mindspeak.py
  .\\venv\\Scripts\\python.exe -B demo_mindspeak.py --words "Stop" "Thank you"
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import bci2020_data as D
from mindspeak_runtime import Calibration, DecisionSession, calibrate

CYCLE_SECONDS = 4.0


def run_user(cal, x_test, y_test, rng):
    """Feed test trials word by word; returns a list of decisions."""
    decisions = []
    for w in range(len(cal.words)):
        queue = list(rng.permutation(np.flatnonzero(y_test == w)))
        while queue:
            session = DecisionSession(cal)
            used = []
            while queue and not session.done:
                i = queue.pop(0)
                used.append(int(i))
                session.add_attempt(x_test[i])
            if not session.done:            # ran out of trials mid-decision: incomplete, not counted
                break
            r = session.result
            decisions.append({"target": cal.words[w], "action": r["action"], "word": r["word"],
                              "attempts": r["attempts"], "confidence": r["confidence"],
                              "correct": r["action"] == "act" and r["word"] == cal.words[w], "trials": used})
    return decisions


def summarize(decisions):
    acted = [d for d in decisions if d["action"] == "act"]
    n = len(decisions)
    return {"decisions": n, "acted": len(acted),
            "acted_percent": len(acted) / n * 100 if n else 0.0,
            "accuracy_when_acting_percent": float(np.mean([d["correct"] for d in acted]) * 100) if acted else None,
            "mean_attempts": float(np.mean([d["attempts"] for d in decisions])) if n else None,
            "mean_seconds_per_decision": float(np.mean([d["attempts"] for d in decisions]) * CYCLE_SECONDS) if n else None,
            "correct_commands": int(sum(d["correct"] for d in decisions)),
            "wrong_commands": int(sum(d["action"] == "act" and not d["correct"] for d in decisions))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/jeong2022")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(D.SUBJECTS))
    parser.add_argument("--words", nargs="+", default=["Help me", "Stop", "Thank you"])
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--target", type=float, default=0.70)
    parser.add_argument("--show", type=int, default=7, help="Subject whose decisions are printed in full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", default="models/mindspeak_demo_v1")
    args = parser.parse_args(argv)
    for w in args.words:
        if w not in D.CLASSES:
            parser.error(f"Unknown word {w!r}; choose from {D.CLASSES}")
    started = perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    codes = [D.CLASSES.index(w) for w in args.words]
    print(f"MindSpeak replay demo | words {args.words} | up to {args.max_attempts} attempts | "
          f"target {args.target:.0%} when acting | subjects {args.subjects}", flush=True)

    per_subject, all_decisions = [], []
    for s in args.subjects:
        t0 = perf_counter()
        d = D.load_subject(Path(args.data_dir), s, D.DEVICE_CHANNELS, verify=not args.no_verify)
        lookup = {c: i for i, c in enumerate(codes)}
        m_dev, m_test = np.isin(d["y_dev"], codes), np.isin(d["y_test"], codes)
        y_dev = np.asarray([lookup[v] for v in d["y_dev"][m_dev]])
        y_test = np.asarray([lookup[v] for v in d["y_test"][m_test]])
        cal = calibrate(d["x_dev"][m_dev], y_dev, args.words, args.max_attempts, args.target,
                        seed=args.seed, n_jobs=args.n_jobs, channel_names=d["channels"])
        cal.save(out / f"S{s:02d}")
        cal = Calibration.load(out / f"S{s:02d}")                  # prove the saved model is what runs
        decisions = run_user(cal, d["x_test"][m_test], y_test, np.random.default_rng(args.seed + s))
        summary = summarize(decisions)
        row = {"subject": s, "suitable": cal.suitable, "threshold": cal.threshold,
               "expected_on_calibration": cal.extra.get("expected_on_calibration"),
               "calibration_cv_percent": cal.calibration_cv_percent, **summary, "decision_log": decisions}
        per_subject.append(row)
        all_decisions += decisions
        acc = "-" if summary["accuracy_when_acting_percent"] is None else f"{summary['accuracy_when_acting_percent']:.0f}%"
        print(f"  S{s:02d}: calibration CV {cal.calibration_cv_percent:5.1f}% | "
              f"{'threshold ' + format(cal.threshold, '.2f') if cal.suitable else 'NOT SUITABLE (target unreachable)':32} | "
              f"acted {summary['acted']}/{summary['decisions']} | correct when acting {acc} | "
              f"{(summary['mean_attempts'] or 0):.1f} attempts/decision  [{perf_counter() - t0:.0f}s]", flush=True)
        if s == args.show:
            print(f"\n  Decision log, S{s:02d}:")
            for i, dcs in enumerate(decisions, 1):
                outcome = (f"ACT -> {dcs['word']:9} ({'correct' if dcs['correct'] else 'WRONG'})"
                           if dcs["action"] == "act" else "please repeat")
                print(f"    #{i:02d} user imagines {dcs['target']:9} | {dcs['attempts']} attempt(s) | "
                      f"confidence {dcs['confidence']:.2f} | {outcome}")
            print(flush=True)

    total = summarize(all_decisions)
    suitable = [r for r in per_subject if r["suitable"]]
    total_suitable = summarize([dcs for r in suitable for dcs in r["decision_log"]])
    result = {"dataset": "BCI Competition 2020 Track 3 (replay; official test trials as live attempts)",
              "created_utc": datetime.now(timezone.utc).isoformat(), "words": args.words,
              "max_attempts": args.max_attempts, "target": args.target, "seconds_per_attempt": CYCLE_SECONDS,
              "overall": total, "suitable_users": len(suitable), "overall_suitable_users_only": total_suitable,
              "per_subject": per_subject, "runtime_seconds": perf_counter() - started,
              "notes": ["Calibration = development trials; use = official test trials, each used once.",
                        "Test trials of one word are not true back-to-back repetitions; real gains may be smaller."]}
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    def line(name, t):
        if not t["decisions"]:
            return f"{name:28} no completed decisions"
        acc = "-" if t["accuracy_when_acting_percent"] is None else f"{t['accuracy_when_acting_percent']:.1f}%"
        return (f"{name:28} decisions {t['decisions']:4d} | acted {t['acted_percent']:5.1f}% | correct when acting {acc:>6} | "
                f"wrong commands {t['wrong_commands']:3d} | {t['mean_attempts']:.1f} attempts = {t['mean_seconds_per_decision']:.0f} s/decision")

    print("=" * 110)
    print(f"Words: {', '.join(args.words)} (chance {100 / len(args.words):.1f}%) | up to {args.max_attempts} attempts | "
          f"confidence threshold per user for {args.target:.0%}")
    print(line("All 15 users" if len(args.subjects) == 15 else f"All {len(args.subjects)} users", total))
    print(line(f"Suitable users ({len(suitable)}/{len(per_subject)})", total_suitable))
    print(f"Saved calibrations and {out / 'metrics.json'} | {result['runtime_seconds'] / 60:.1f} min")
    return result


if __name__ == "__main__":
    main()
