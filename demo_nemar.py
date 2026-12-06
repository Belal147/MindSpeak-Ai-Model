"""Fast, persistent-process recorded imagined-speech demonstration. No downloads.

Uses the corrected 8-channel ensemble exported by train_ensemble_8ch.py
(F3, Fz, FC3, C3, Cz, CP3, P3, T7; CP3 fixed). The historical nemar_8ch_v1 model
(TP7 in the CP3 slot) is no longer loaded.

Each subject has its own calibrated model (seed 0, outer fold 0). The demo shows only
that fold's untouched test trials, each predicted by its own subject's model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

DEFAULT_RUN = Path(__file__).parent / "models/nemar_8ch_ensemble_v3/export"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--check", type=int, help="Show this many sequential trials and exit")
    parser.add_argument("--verify", action="store_true", help="Check batch/channel-order/input contract on actual saved test signals")
    parser.add_argument("--benchmark", type=int, default=0, help="Number of warm single-window timing calls")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.benchmark < 0 or (args.check is not None and args.check < 1):
        parser.error("threads/check must be positive; benchmark must be nonnegative")
    run_dir = args.run_dir.resolve()
    for filename in ["run_status.json", "metrics.json", "manifest.json", "heldout_demo.npz"]:
        if not (run_dir / filename).is_file():
            parser.error(f"Missing {filename} in {run_dir}; first finish train_ensemble_8ch.py.")
    if json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))["status"] != "complete":
        parser.error("This training run is not complete.")
    started = perf_counter()
    print("Loading LOCAL recorded-data demo once. No device connected; no installs/downloads/training.", flush=True)
    import torch
    from ensemble_8ch import EnsemblePredictor
    torch.set_num_threads(args.threads)
    predictor = EnsemblePredictor(run_dir, device="cpu")
    with np.load(run_dir / "heldout_demo.npz", allow_pickle=False) as archive:
        data, truth = archive["data"], archive["labels"]
        names, rate = archive["channel_names"].tolist(), float(archive["sample_rate"].item())
        subjects, trial_ids = archive["subjects"], archive["trial_ids"]
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if data.ndim != 3 or not len(data) or len(data) != len(truth) or len(data) != len(trial_ids) or len(data) != len(subjects):
        raise ValueError("Saved demo signals and labels do not align.")
    if set(subjects.tolist()) != set(metrics["subjects"]) or set(metrics["subjects"]) != set(predictor.subjects):
        raise ValueError("Demo subject IDs differ from the exported calibrated models.")
    for _ in range(3):
        predictor.predict(data[0], rate, names, str(subjects[0]))
    print(f"READY after {perf_counter()-started:.2f}s. CPU threads={torch.get_num_threads()}", flush=True)
    print(f"Classes={predictor.class_names}; channels={predictor.channel_names}")
    print(f"Source={rate:g}Hz; window=4s; EEGNet: 5 x 2 s crops at 128 Hz + Euclidean Alignment; "
          f"tangent space: 3 x 2 s epochs; ensemble = mean of both")
    print(f"Subjects={metrics['subjects']}; untouched fold-0 test trials={len(truth)}")
    print("SAVED RESULTS (recorded public data, not hardware accuracy):")
    print(json.dumps({key: metrics[key] for key in ["demo_accuracy_percent", "demo_trials", "cv_ensemble_mean_percent",
                                                    "cv_ensemble_sd_across_seeds", "baseline_percent"]}, indent=2))
    print("Upstream source data already include 8-70 Hz filtering/EOG removal. This demo does not validate raw hardware signals.")
    # Round-robin ordering is fixed using subject/label metadata, never correctness.
    buckets = [np.flatnonzero((subjects == subject) & (truth == label)).tolist()
               for subject in sorted(set(subjects.tolist())) for label in range(len(predictor.class_names))]
    display_order = [bucket[position] for position in range(max(map(len, buckets)))
                     for bucket in buckets if position < len(bucket)]
    print("Display cycles all words and subjects; examples are NOT selected by prediction correctness.")
    if args.verify:
        s0 = str(subjects[0])
        same = np.flatnonzero(subjects == subjects[0])[:3]
        single = predictor.predict(data[same[0]], rate, names, s0)
        reverse = predictor.predict(data[same[0], ::-1], rate, names[::-1], s0)
        batch = predictor.predict(data[same], rate, names, s0)

        def probs(result, row=0):
            return list(result["predictions"][row]["probabilities"].values())
        np.testing.assert_allclose(probs(single), probs(reverse), atol=1e-6)
        np.testing.assert_allclose(probs(single), probs(batch), atol=1e-5)
        if len(batch["predictions"]) != len(same):
            raise AssertionError("Batch predictions lost a row.")
        for invalid_data, invalid_names, invalid_rate in [(data[0, :, :-50], names, rate),
                                                          (data[0, :-1], names[:-1], rate),
                                                          (data[0], names, 250.0)]:
            try:
                predictor.predict(invalid_data, invalid_rate, invalid_names, s0)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid duration/channel/sample-rate contract was accepted.")
        print("VERIFIED: channel reorder, batch/single agreement, batch count, duration, missing-channel "
              "and sample-rate rejection.", flush=True)
    if args.benchmark:
        timings = [predictor.predict(data[i % len(data)], rate, names, str(subjects[i % len(data)]))["total_ms"]
                   for i in range(args.benchmark)]
        print("WARM SINGLE-WINDOW TIMINGS", json.dumps({"calls": len(timings), "median_ms": float(np.median(timings)),
              "p95_ms": float(np.percentile(timings, 95)), "min_ms": min(timings), "max_ms": max(timings)}), flush=True)

    def show(index):
        subject = str(subjects[index])
        result = predictor.predict(data[index], rate, names, subject)
        item = result["predictions"][0]
        actual = predictor.class_names[int(truth[index])]
        print(f"\n{trial_ids[index]} | predicted={item['label']} | actual={actual} | correct={item['label']==actual}")
        print(f"Ensemble={item['confidence_percent']:.1f}% (not accuracy) | total={result['total_ms']:.2f}ms")
        print("ensemble " + json.dumps({k: round(v, 3) for k, v in item["probabilities"].items()}))
        print("eegnet   " + json.dumps({k: round(v, 3) for k, v in item["eegnet"].items()}))
        print("tangent  " + json.dumps({k: round(v, 3) for k, v in item["tangent_space"].items()}), flush=True)

    def evaluate_all():
        predictions = np.full(len(data), -1)
        for subject in sorted(set(subjects.tolist())):
            rows = np.flatnonzero(subjects == subject)
            batch = predictor.predict(data[rows], rate, names, subject)
            predictions[rows] = [row["predicted_class"] for row in batch["predictions"]]
        accuracy = float(np.mean(predictions == truth) * 100)
        if not np.isclose(accuracy, metrics["demo_accuracy_percent"], atol=1e-6):
            raise AssertionError("Reloaded model disagrees with saved held-out accuracy.")
        print(f"RECOMPUTED fold-0 held-out test: {accuracy:.2f}% on {len(truth)} original trials.", flush=True)

    if args.check is not None:
        for position in range(min(args.check, len(data))):
            show(display_order[position])
        if args.verify:
            evaluate_all()
        return
    print("\nEnter=next balanced-order trial | r=repeat previous | e=full held-out evaluation | q=quit")
    index, previous = 0, None
    while True:
        try:
            command = input("> ").strip().lower()
        except EOFError:
            return
        if command == "q":
            return
        if command == "e":
            evaluate_all()
        elif command == "r":
            print("Press Enter first.") if previous is None else show(previous)
        elif command == "":
            if index == len(data):
                print("End of held-out trials; e=evaluate all, r=repeat previous, q=quit.")
            else:
                show(display_order[index])
                previous, index = display_order[index], index + 1
        else:
            print("Use Enter, r, e, or q.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
