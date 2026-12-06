"""Phase 2: 8-channel EEGNet + Riemannian ensemble, evaluated on the baseline's exact CV.

Baseline to beat: repro_check_60ch.py --montage 8ch = 40.22% (tangent space alone).

Protocol, per target subject:
  * Outer CV: the SAME 5 stratified folds over the target's 300 original trials as
    the baseline (StratifiedKFold, shuffle, random_state=42). Asserted below.
  * Riemannian branch: the baseline pipeline itself (deterministic), so the ensemble
    is compared against exactly 40.22% on identical test trials.
  * EEGNet branch, for each of 5 seeds:
      1. Pretrain on the other 5 subjects only (all their trials; each aligned with
         its own Euclidean Alignment). Early stopping on 15% of THOSE subjects'
         trials. The target subject is never seen.
      2. For each outer fold: target EA matrix from the fold's 240 training trials
         only; fine-tune the pretrained net on 80% of them, early-stop on the other
         20%; predict the 60 test trials (mean over 5 crops).
  * Ensemble = mean(EEGNet, tangent space). Metrics: mean +/- SD across 5 seeds.
  * Every split is by original trial; crops of one trial never cross a split.

Exports seed-0 / fold-0 calibrated models for every subject plus their fold-0 test
trials to <output>/export for demo_nemar.py.

Resumable: finished (subject, seed) units are saved and skipped with --resume; a resume
may raise --seeds (e.g. a 1-seed first pass, then --seeds 5 --resume).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import ensemble_8ch as E
from nemar_data import CHANNEL_MAPPING_VERSION, CHANNELS, CLASSES, SAMPLE_RATE, select_source_paths
from repro_check_60ch import (ALL_SUBJECTS, covariances, evaluate_subject, load_subject, make_epochs,
                              montage_rows, significance_threshold)

BASELINE_PERCENT = 40.22


def outer_folds(y, folds, fold_seed):
    from sklearn.model_selection import StratifiedKFold
    fold_of_trial = np.full(len(y), -1)
    for k, (_, test) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=fold_seed)
                                  .split(np.zeros(len(y)), y)):
        fold_of_trial[test] = k
    return fold_of_trial


def stratified_holdout(y, fraction, seed):
    from sklearn.model_selection import StratifiedShuffleSplit
    train, val = next(StratifiedShuffleSplit(1, test_size=fraction, random_state=seed)
                      .split(np.zeros(len(y)), y))
    return np.sort(train), np.sort(val)


def flatten(crops, y):
    """(trials, 5, ch, n) + (trials,) -> (trials*5, ch, n) + repeated labels."""
    return crops.reshape(-1, *crops.shape[2:]), np.repeat(y, crops.shape[1])


def train_net(model, x_tr, y_tr, x_va, y_va, *, epochs, patience, lr, batch, seed, device):
    """Early stopping on validation loss; returns best epoch (weights restored)."""
    import torch
    import torch.nn.functional as F
    gen = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    xv, yv = torch.from_numpy(x_va).to(device), torch.from_numpy(y_va).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best, best_state, best_epoch, waited, history = np.inf, deepcopy(model.state_dict()), 0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = F.cross_entropy(model(xt[idx].to(device)), yt[idx].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            val = sum(F.cross_entropy(model(xv[i:i + 512]), yv[i:i + 512], reduction="sum").item()
                      for i in range(0, len(xv), 512)) / len(xv)
        history.append({"epoch": epoch, "train_loss": total / len(xt), "val_loss": val})
        if val < best - 1e-4:
            best, best_state, best_epoch, waited = val, deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return best_epoch, history


def set_seed(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_unit(subject, seed_index, data, fold_of_trial, args, device, export_dir):
    """Pretrain on other subjects, fine-tune per fold. Returns EEGNet test probabilities (300, 3)."""
    torch_seed = 1000 + seed_index
    set_seed(torch_seed)
    sources = [s for s in data if s != subject]
    xs_tr, ys_tr, xs_va, ys_va = [], [], [], []
    for k, s in enumerate(sources):
        x_model = E.to_model_rate(data[s]["x"])
        crops = E.make_crops(E.apply_ea(x_model, E.ea_matrix(x_model))).astype(np.float32)
        tr, va = stratified_holdout(data[s]["y"], 0.15, torch_seed * 10 + k)
        a, b = flatten(crops[tr], data[s]["y"][tr])
        xs_tr.append(a), ys_tr.append(b)
        a, b = flatten(crops[va], data[s]["y"][va])
        xs_va.append(a), ys_va.append(b)
    pretrained = E.build_eegnet().to(device)
    pre_epoch, pre_hist = train_net(pretrained, np.concatenate(xs_tr), np.concatenate(ys_tr),
                                    np.concatenate(xs_va), np.concatenate(ys_va), epochs=args.pretrain_epochs,
                                    patience=args.pretrain_patience, lr=args.lr, batch=args.batch_size,
                                    seed=torch_seed, device=device)
    x, y = data[subject]["x"], data[subject]["y"]
    x_model = E.to_model_rate(x)
    proba = np.full((len(y), len(CLASSES)), np.nan)
    folds_info = []
    for k in range(args.folds):
        train_t, test_t = np.flatnonzero(fold_of_trial != k), np.flatnonzero(fold_of_trial == k)
        assert not set(train_t) & set(test_t)
        matrix = E.ea_matrix(x_model[train_t])                      # training trials only
        crops = E.make_crops(E.apply_ea(x_model, matrix)).astype(np.float32)
        ft_tr, ft_va = stratified_holdout(y[train_t], 0.2, torch_seed * 100 + k)
        ft_tr, ft_va = train_t[ft_tr], train_t[ft_va]
        assert not (set(ft_tr) | set(ft_va)) & set(test_t)
        model = deepcopy(pretrained)
        set_seed(torch_seed * 100 + k)
        ft_epoch, ft_hist = train_net(model, *flatten(crops[ft_tr], y[ft_tr]), *flatten(crops[ft_va], y[ft_va]),
                                      epochs=args.finetune_epochs, patience=args.finetune_patience,
                                      lr=args.finetune_lr, batch=args.batch_size, seed=torch_seed * 100 + k,
                                      device=device)
        proba[test_t] = E.eegnet_proba(model, crops[test_t], device)
        folds_info.append({"fold": k, "finetune_best_epoch": ft_epoch, "finetune_history": ft_hist,
                           "test_accuracy_percent": float(np.mean(proba[test_t].argmax(1) == y[test_t]) * 100)})
        if export_dir is not None and seed_index == 0 and k == 0:
            out = export_dir / subject
            out.mkdir(parents=True, exist_ok=True)
            import torch
            torch.save({"contract_version": E.CONTRACT_VERSION, "model_kwargs": E.EEGNET_KWARGS,
                        "model_state_dict": {n: t.cpu() for n, t in model.state_dict().items()}}, out / "eegnet.pt")
            np.save(out / "ea.npy", matrix)
    assert np.isfinite(proba).all()
    return proba, {"pretrain_best_epoch": pre_epoch, "pretrain_history": pre_hist, "folds": folds_info}


def accuracy(p, y):
    return float(np.mean(p.argmax(1) == y) * 100)


def config_of(args):
    keys = ["subjects", "seeds", "folds", "fold_seed", "inner_folds", "pretrain_epochs", "pretrain_patience",
            "finetune_epochs", "finetune_patience", "lr", "finetune_lr", "batch_size"]
    cfg = {k: getattr(args, k) for k in keys}
    cfg.update({"eegnet_kwargs": E.EEGNET_KWARGS, "model_rate": E.MODEL_RATE, "crop_starts": list(E.CROP_STARTS),
                "contract_version": E.CONTRACT_VERSION})
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/nemar data")
    parser.add_argument("--subjects", nargs="+", default=list(ALL_SUBJECTS), help="Target subjects to evaluate")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=42, help="Must equal the baseline's --seed")
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--pretrain-patience", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    parser.add_argument("--finetune-patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers for the tangent-space C search")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--baseline", default="models/repro_check_8ch_v1/metrics.json")
    parser.add_argument("--output", default="models/nemar_8ch_ensemble_v3")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    import torch
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    started = perf_counter()
    out = Path(args.output)
    units, export_dir = out / "units", out / "export"
    cfg = config_of(args)
    if out.exists() and not args.resume:
        parser.error(f"{out} exists. Use --resume to continue it or --output for a new run.")
    if out.exists():
        saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
        # Units are keyed by (subject, seed), so a resume may add seeds or subjects,
        # but every training setting must be unchanged.
        fixed = lambda c: {k: v for k, v in c.items() if k not in ("seeds", "subjects")}
        if fixed(saved) != fixed(cfg):
            parser.error("Existing run used a different configuration; use a new --output.")
    units.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "run_status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")

    rows, names = montage_rows("8ch")
    assert names == CHANNELS
    root = Path(args.data_dir)
    provenance = json.loads((root / "sourcedata/sourcedata_provenance.json").read_text(encoding="utf-8"))
    hashes = {row["file"]: row["sha256"] for row in provenance["files"]}
    data = {}
    for path in select_source_paths(root, set(ALL_SUBJECTS)):
        subject = f"sub-{int(path.stem.split('-')[-1]):02d}"
        x, y, rep, digest = load_subject(path, rows, hashes.get(path.name))
        data[subject] = {"x": x, "y": y, "rep": rep, "sha256": digest}
    if set(data) != set(ALL_SUBJECTS):
        raise ValueError(f"All 6 subjects are needed as pretraining sources; found {sorted(data)}.")
    print(f"Device {device} | threads {torch.get_num_threads()} | targets {args.subjects} | seeds {args.seeds} | "
          f"folds {args.folds} (seed {args.fold_seed})", flush=True)

    baseline = None
    if Path(args.baseline).is_file():
        baseline = {s["subject"]: s["accuracy_percent"]
                    for s in json.loads(Path(args.baseline).read_text(encoding="utf-8"))["per_subject"]}

    results = {}
    for subject in args.subjects:
        x, y = data[subject]["x"], data[subject]["y"]
        fold_of_trial = outer_folds(y, args.folds, args.fold_seed)
        ts_file = units / f"{subject}_ts.npz"
        t0 = perf_counter()
        if ts_file.is_file():
            with np.load(ts_file) as f:
                p_ts = f["proba"]
        else:
            p_ts, ts_fold, chosen, models = evaluate_subject(covariances(make_epochs(x)), y, args.folds,
                                                             args.inner_folds, args.fold_seed, args.n_jobs,
                                                             return_models=True)
            np.testing.assert_array_equal(ts_fold, fold_of_trial)    # identical folds to the baseline
            import joblib
            (export_dir / subject).mkdir(parents=True, exist_ok=True)
            joblib.dump(models[0], export_dir / subject / "ts.joblib")
            np.savez(ts_file, proba=p_ts, chosen_c=np.asarray(chosen))
        ts_acc = accuracy(p_ts, y)
        if baseline and subject in baseline and not np.isclose(ts_acc, baseline[subject], atol=1e-6):
            print(f"WARNING {subject}: tangent space {ts_acc:.2f}% differs from baseline "
                  f"{baseline[subject]:.2f}% (library versions?)", flush=True)
        print(f"{subject}: tangent space {ts_acc:.2f}%  [{perf_counter() - t0:.0f}s]", flush=True)
        per_seed = []
        for seed_index in range(args.seeds):
            unit = units / f"{subject}_seed{seed_index}.npz"
            t1 = perf_counter()
            if unit.is_file():
                with np.load(unit) as f:
                    p_eeg = f["proba"]
            else:
                p_eeg, info = run_unit(subject, seed_index, data, fold_of_trial, args, device, export_dir)
                (units / f"{subject}_seed{seed_index}_history.json").write_text(json.dumps(info), encoding="utf-8")
                np.savez(unit, proba=p_eeg)
            p_ens = (p_eeg + p_ts) / 2
            per_seed.append({"eegnet": p_eeg, "ensemble": p_ens})
            print(f"  seed {seed_index}: EEGNet {accuracy(p_eeg, y):5.2f}% | ensemble {accuracy(p_ens, y):5.2f}%  "
                  f"[{perf_counter() - t1:.0f}s]", flush=True)
        results[subject] = {"y": y, "fold": fold_of_trial, "ts": p_ts, "seeds": per_seed}

    # ---------- aggregate ----------
    from sklearn.metrics import confusion_matrix
    subjects = list(results)
    ts_by_subject = {s: accuracy(results[s]["ts"], results[s]["y"]) for s in subjects}
    seed_means = {"eegnet": [], "ensemble": []}
    per_subject = []
    for s in subjects:
        r = results[s]
        e = [accuracy(p["eegnet"], r["y"]) for p in r["seeds"]]
        n = [accuracy(p["ensemble"], r["y"]) for p in r["seeds"]]
        avg = accuracy(np.mean([p["ensemble"] for p in r["seeds"]], axis=0), r["y"])
        per_subject.append({"subject": s, "tangent_space_percent": ts_by_subject[s],
                            "eegnet_percent_per_seed": e, "ensemble_percent_per_seed": n,
                            "eegnet_mean_percent": float(np.mean(e)), "ensemble_mean_percent": float(np.mean(n)),
                            "five_seed_averaged_ensemble_percent": avg,
                            "baseline_percent": None if not baseline else baseline.get(s)})
    for i in range(args.seeds):
        for kind in seed_means:
            seed_means[kind].append(float(np.mean([accuracy(results[s]["seeds"][i][kind], results[s]["y"])
                                                   for s in subjects])))
    y_all = np.concatenate([np.tile(results[s]["y"], args.seeds) for s in subjects])
    p_all = np.concatenate([np.concatenate([p["ensemble"].argmax(1) for p in results[s]["seeds"]]) for s in subjects])
    cm = confusion_matrix(y_all, p_all, labels=[0, 1, 2])
    ts_mean = float(np.mean(list(ts_by_subject.values())))
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    summary = {
        "purpose": "Phase 2: 8-channel EEGNet (pretrain other subjects + target calibration, EA, crops) "
                   "+ tangent-space ensemble on the baseline's exact 5-fold trial-level CV",
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "channels": CHANNELS, "channel_mapping_version": CHANNEL_MAPPING_VERSION, "classes": CLASSES,
        "sample_rate": SAMPLE_RATE, "extra_filtering": None, "per_window_normalization": None,
        "baseline_percent": BASELINE_PERCENT, "tangent_space_mean_percent": ts_mean,
        "eegnet_seed_means_percent": seed_means["eegnet"], "ensemble_seed_means_percent": seed_means["ensemble"],
        "eegnet_mean_percent": float(np.mean(seed_means["eegnet"])), "eegnet_sd_across_seeds": sd(seed_means["eegnet"]),
        "ensemble_mean_percent": float(np.mean(seed_means["ensemble"])),
        "ensemble_sd_across_seeds": sd(seed_means["ensemble"]),
        "ensemble_sd_across_subjects": sd([p["ensemble_mean_percent"] for p in per_subject]),
        "per_subject": per_subject,
        "ensemble_confusion_matrix_all_seeds_rows_true": cm.tolist(),
        "per_subject_p05_threshold_percent": significance_threshold(300),
        "sha256": {s: data[s]["sha256"] for s in data},
        "notes": ["Within-session CV; not a new-session test.",
                  "EEGNet hyperparameters fixed a priori; early stopping uses training-side splits only."],
    }
    if len(subjects) == len(ALL_SUBJECTS):
        summary["paired_gain_vs_baseline_points"] = summary["ensemble_mean_percent"] - ts_mean

    # ---------- export (seed 0, fold 0) for the demo ----------
    exportable = [s for s in subjects if (export_dir / s / "eegnet.pt").is_file() and (export_dir / s / "ts.joblib").is_file()]
    if exportable:
        demo_x, demo_y, demo_s, demo_ids, demo_pred = [], [], [], [], []
        for s in exportable:
            r = results[s]
            test = np.flatnonzero(r["fold"] == 0)
            demo_x.append(data[s]["x"][test]), demo_y.append(r["y"][test])
            demo_s += [s] * len(test)
            demo_ids += [f"{s}:{CLASSES[c]}:{int(k):03d}" for c, k in zip(r["y"][test], data[s]["rep"][test])]
            demo_pred.append(r["seeds"][0]["ensemble"][test])
        demo_x, demo_y, demo_pred = np.concatenate(demo_x), np.concatenate(demo_y), np.concatenate(demo_pred)
        np.savez_compressed(export_dir / "heldout_demo.npz", data=demo_x.astype(np.float32), labels=demo_y,
                            subjects=np.asarray(demo_s), trial_ids=np.asarray(demo_ids),
                            channel_names=np.asarray(CHANNELS), sample_rate=np.asarray(float(SAMPLE_RATE)))
        manifest = {"contract_version": E.CONTRACT_VERSION, "channel_names": CHANNELS, "class_names": CLASSES,
                    "sample_rate": SAMPLE_RATE, "n_window": E.N_WINDOW, "subjects": exportable,
                    "selection": "seed 0, outer fold 0: each subject's model calibrated on its fold-0 training "
                                 "trials; demo trials are that fold's untouched test trials"}
        (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Restore from disk and confirm identical predictions on the float32 demo signals.
        predictor = E.EnsemblePredictor(export_dir)
        restored = np.concatenate([predictor.predict_proba(demo_x[np.asarray(demo_s) == s], SAMPLE_RATE, CHANNELS, s)[0]
                                   for s in exportable])
        np.testing.assert_allclose(restored, demo_pred, atol=1e-4)
        demo_acc = float(np.mean(restored.argmax(1) == demo_y) * 100)
        (export_dir / "metrics.json").write_text(json.dumps({
            "demo_accuracy_percent": demo_acc, "demo_trials": int(len(demo_y)), "subjects": exportable,
            "cv_ensemble_mean_percent": summary["ensemble_mean_percent"],
            "cv_ensemble_sd_across_seeds": summary["ensemble_sd_across_seeds"],
            "baseline_percent": BASELINE_PERCENT,
            "demo_predictions": restored.argmax(1).tolist()}, indent=2), encoding="utf-8")
        (export_dir / "run_status.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
        summary["export"] = {"folder": str(export_dir), "subjects": exportable, "demo_accuracy_percent": demo_acc}

    summary["runtime_seconds_this_invocation"] = perf_counter() - started
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "run_status.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"Same 5-fold trial-level CV as baseline | chance 33.33% | per-subject p<0.05 above "
          f"{summary['per_subject_p05_threshold_percent']:.1f}%")
    print(f"{'subject':8} {'TS (base)':>10} {'EEGNet':>8} {'Ensemble':>9} {'5-seed avg':>11}")
    for p in per_subject:
        print(f"{p['subject']:8} {p['tangent_space_percent']:10.2f} {p['eegnet_mean_percent']:8.2f} "
              f"{p['ensemble_mean_percent']:9.2f} {p['five_seed_averaged_ensemble_percent']:11.2f}")
    print(f"Tangent space (baseline): {ts_mean:.2f}%")
    print(f"EEGNet:   {summary['eegnet_mean_percent']:.2f} +/- {summary['eegnet_sd_across_seeds']:.2f}% (SD across seeds)")
    print(f"Ensemble: {summary['ensemble_mean_percent']:.2f} +/- {summary['ensemble_sd_across_seeds']:.2f}% "
          f"(SD across seeds) | baseline {BASELINE_PERCENT:.2f}%")
    print("Ensemble confusion, all seeds (rows = true; out, in, up):")
    for name, row in zip(CLASSES, cm):
        print(f"  {name:>4}: " + "  ".join(f"{v:5d}" for v in row))
    if "export" in summary:
        print(f"Demo export: {export_dir} ({len(exportable)} subjects, fold-0 test accuracy "
              f"{summary['export']['demo_accuracy_percent']:.2f}%)")
    print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds_this_invocation'] / 60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
