"""Experiment 3: EEGNet baseline vs the MindSpeak model on the same trial-level split (BCI2020, 8 channels).

Split (identical for both models): per subject, the 350 development trials are the only training data;
the official 50 held-out test trials are scored once. Chance 20% (5 words).

MindSpeak model (unchanged): fbts_three, fit on all 350 development trials exactly as repro_bci2020.py does
(same seed), then scored on the test trials. This reproduces the 28.80% reference.

EEGNet (braindecode EEGNet, Lawhern et al. 2018; settings fixed a priori, not tuned on the test set):
  zero-phase Butterworth 1-40 Hz on the whole epoch per trial -> 256 -> 128 Hz -> 0-2 s (256 samples)
  -> Euclidean Alignment fitted on the development trials only -> EEGNet(kernel_length 64, dropout 0.5,
  the within-subject setting of the original paper). AdamW lr 1e-3, weight decay 1e-3, batch 32, up to
  300 epochs, early stopping (patience 40) on a stratified 15% validation split of the DEVELOPMENT trials.
  3 seeds per subject; the reported EEGNet = mean of the 3 seeds' probabilities (also: mean single seed).

Decision rule, fixed before running: EEGNet replaces the current model only if it CLEARLY wins:
  mean test accuracy at least 5 points higher AND Wilcoxon p < 0.05 across subjects AND pooled McNemar p < 0.05.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B exp_eegnet_bci2020.py
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import bci2020_data as D
import exp_stats as S
from repro_bci2020 import SCHEMES, bandpass, configs, features, fit_search, trial_proba

CHANCE = 0.2
RATE = 128
EEGNET_KWARGS = {"kernel_length": 64, "drop_prob": 0.5}
CONFIG = next(c for c in configs() if c["name"] == "fbts_three")


def eegnet_input(x_raw):
    from scipy.signal import resample_poly
    x = resample_poly(bandpass(np.asarray(x_raw, float), 1.0, 40.0), 1, D.SAMPLE_RATE // RATE, axis=-1)
    onset = D.ONSET_INDEX // (D.SAMPLE_RATE // RATE)
    return x[..., onset:onset + 2 * RATE]


def ea_matrix(x):
    c = x - x.mean(-1, keepdims=True)
    r = np.einsum("tcs,tds->cd", c, c) / (len(x) * x.shape[-1])
    w, v = np.linalg.eigh((r + r.T) / 2)
    return (v * w ** -0.5) @ v.T


def build_eegnet(n_ch, n_classes, n_times):
    from eeg_pipeline import build_model
    return build_model(n_ch, n_classes, n_times, EEGNET_KWARGS)


def train_eegnet(x_tr, y_tr, x_va, y_va, args, seed, device):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_eegnet(x_tr.shape[1], len(D.CLASSES), x_tr.shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.int64))
    xv, yv = torch.from_numpy(x_va).to(device), torch.from_numpy(y_va.astype(np.int64)).to(device)
    gen = torch.Generator().manual_seed(seed)
    best, state, best_epoch, waited = np.inf, deepcopy(model.state_dict()), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            F.cross_entropy(model(xt[b].to(device)), yt[b].to(device)).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            val = F.cross_entropy(model(xv), yv).item()
        if val < best - 1e-4:
            best, state, best_epoch, waited = val, deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= args.patience:
                break
    model.load_state_dict(state)
    return model, best_epoch


def eegnet_proba(model, x, device):
    import torch
    model.eval()
    with torch.inference_mode():
        return torch.softmax(model(torch.from_numpy(x).to(device)), 1).cpu().numpy()


def run_subject(d, args, device):
    from sklearn.model_selection import train_test_split
    n_ep = len(SCHEMES[CONFIG["scheme"]])
    search = fit_search(features(d["x_dev"], CONFIG), d["y_dev"], n_ep, "fbts", args.inner_folds, args.seed, args.n_jobs)
    p_fbts = trial_proba(search, features(d["x_test"], CONFIG), n_ep)

    x_dev, x_test = eegnet_input(d["x_dev"]), eegnet_input(d["x_test"])
    m = ea_matrix(x_dev)                                         # development trials only
    x_dev = np.einsum("cd,tds->tcs", m, x_dev).astype(np.float32)
    x_test = np.einsum("cd,tds->tcs", m, x_test).astype(np.float32)
    seeds, probs, epochs = [], [], []
    for k in range(args.seeds):
        seed = args.seed * 10 + k
        tr, va = train_test_split(np.arange(len(d["y_dev"])), test_size=0.15, stratify=d["y_dev"], random_state=seed)
        model, best_epoch = train_eegnet(x_dev[tr], d["y_dev"][tr], x_dev[va], d["y_dev"][va], args, seed, device)
        p = eegnet_proba(model, x_test, device)
        probs.append(p), epochs.append(best_epoch)
        seeds.append(float(np.mean(p.argmax(1) == d["y_test"]) * 100))
    return p_fbts, np.mean(probs, 0), seeds, epochs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/jeong2022")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(D.SUBJECTS))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", default="models/exp3_eegnet_bci2020")
    args = parser.parse_args(argv)
    import torch
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    started = perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    print(f"EXPERIMENT 3 | EEGNet vs MindSpeak fbts_three | BCI2020 official test, 8 channels | 5 words, chance 20% | "
          f"device {device}", flush=True)
    rows, yt, pf, pe = [], [], [], []
    for s in args.subjects:
        t0 = perf_counter()
        d = D.load_subject(args.data_dir, s, D.DEVICE_CHANNELS, verify=not args.no_verify)
        p_fbts, p_eeg, seed_acc, epochs = run_subject(d, args, device)
        cf, ce = p_fbts.argmax(1) == d["y_test"], p_eeg.argmax(1) == d["y_test"]
        mp, e_only1, f_only1 = S.mcnemar_p(ce, cf)
        rows.append({"subject": s, "fbts": S.subject_summary(cf, CHANCE), "eegnet": S.subject_summary(ce, CHANCE),
                     "eegnet_single_seed_percent": seed_acc, "eegnet_best_epochs": epochs,
                     "mcnemar_p": mp, "eegnet_only_correct": e_only1, "fbts_only_correct": f_only1,
                     "fbts_predictions": p_fbts.argmax(1).tolist(), "eegnet_predictions": p_eeg.argmax(1).tolist(),
                     "test_labels": d["y_test"].tolist()})
        yt.append(d["y_test"]), pf.append(p_fbts.argmax(1)), pe.append(p_eeg.argmax(1))
        print(f"  S{s:02d}: fbts {rows[-1]['fbts']['accuracy_percent']:5.1f}% | EEGNet {rows[-1]['eegnet']['accuracy_percent']:5.1f}% "
              f"(seeds {', '.join(f'{a:.0f}' for a in seed_acc)}; best epochs {epochs})  [{perf_counter() - t0:.0f}s]", flush=True)

    y, f, e = map(np.concatenate, (yt, pf, pe))
    acc_f = [r["fbts"]["accuracy_percent"] for r in rows]
    acc_e = [r["eegnet"]["accuracy_percent"] for r in rows]
    pooled_mc, e_only, f_only = S.mcnemar_p(e == y, f == y)
    diff = float(np.mean(acc_e) - np.mean(acc_f))
    wil = S.wilcoxon_p(acc_e, acc_f)
    clearly = diff >= 5 and wil < 0.05 and pooled_mc < 0.05 and e_only > f_only
    summary = {"experiment": "3 (EEGNet baseline)", "dataset": "BCI Competition 2020 Track 3, official test",
               "channels": D.DEVICE_CHANNELS, "chance_percent": 20.0, "eegnet_kwargs": EEGNET_KWARGS,
               "settings": vars(args) | {"device": str(device)}, "per_subject": rows,
               "fbts": S.group_summary(rows, "fbts", CHANCE), "eegnet": S.group_summary(rows, "eegnet", CHANCE),
               "eegnet_single_seed_mean_percent": float(np.mean([np.mean(r["eegnet_single_seed_percent"]) for r in rows])),
               "pooled": {"fbts_percent": float(np.mean(f == y) * 100), "eegnet_percent": float(np.mean(e == y) * 100),
                          "mcnemar_p": pooled_mc, "eegnet_only_correct": e_only, "fbts_only_correct": f_only},
               "difference_points": diff, "wilcoxon_p": wil, "eegnet_clearly_wins": bool(clearly),
               "decision_rule": ">= +5 points mean AND Wilcoxon p < 0.05 AND pooled McNemar p < 0.05",
               "p05_threshold_percent": {"one_subject_50": S.p05_threshold(50, CHANCE),
                                         "pooled": S.p05_threshold(len(y), CHANCE)},
               "created_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": perf_counter() - started}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    th = summary["p05_threshold_percent"]
    print("\n" + "=" * 90)
    print(f"EXPERIMENT 3 RESULT | chance 20% | p<0.05: one subject >= {th['one_subject_50']:.0f}%, pooled >= {th['pooled']:.1f}% "
          f"| * = above chance")
    print(f"{'subject':8}{'fbts_three':>12}{'EEGNet':>10}{'McNemar p':>11}")
    for r in rows:
        st = lambda d: "*" if d["p_vs_chance"] < 0.05 else " "
        print(f"S{r['subject']:02d}     {r['fbts']['accuracy_percent']:11.1f}{st(r['fbts'])}"
              f"{r['eegnet']['accuracy_percent']:9.1f}{st(r['eegnet'])}{r['mcnemar_p']:10.3f}")
    for k in ("fbts", "eegnet"):
        g = summary[k]
        print(f"{k:8} mean {g['mean_percent']:5.2f} +/- {g['sd_percent']:.2f}% | pooled {summary['pooled'][k + '_percent']:5.2f}% "
              f"| above chance {g['significant_p05']}/{g['subjects']} (Holm {g['significant_holm']})")
    print(f"EEGNet single seed (mean): {summary['eegnet_single_seed_mean_percent']:.2f}%")
    print(f"EEGNet - fbts: {diff:+.2f} points | Wilcoxon p = {wil:.3f} | pooled McNemar p = {pooled_mc:.3f} "
          f"(EEGNet-only correct {e_only}, fbts-only correct {f_only})")
    print(f"Decision ({summary['decision_rule']}): "
          f"{'EEGNet CLEARLY WINS -> discuss replacing the model' if clearly else 'keep fbts_three (EEGNet does not clearly win)'}")
    print(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    return summary


if __name__ == "__main__":
    main()
