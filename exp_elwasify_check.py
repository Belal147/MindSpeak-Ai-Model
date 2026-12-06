"""Experiment 2: Elwasify et al. 2026 leakage check on BCI Competition 2020 Track 3, 8 MindSpeak channels.

Same data, same model, two evaluation protocols. Only the split changes.

Model: CNN-2-Bi-LSTM reconstructed from the paper's Table 1 (the public repository holds only NetTraST code):
  Conv1D(128, k=3) + ReLU + BatchNorm + MaxPool(2) -> BiLSTM(256, sequences) -> Dropout 0.5
  -> BiLSTM(256, last step) -> Dropout 0.5 -> Dense(128, ReLU) -> Dense(5). About 2.44 M parameters
  with 8 input channels (paper: 2.45 M with 14 channels).
Preprocessing (paper's FD-F without ICA): 256 -> 128 Hz (polyphase, whole epoch), zero-phase FFT band-reject
  4-15 Hz with 2 Hz cosine ramps (frequencies below 4 Hz are kept, as in the paper), crop 0-2 s after onset,
  windows of 32 samples (250 ms) with stride 8 (62.5 ms) = "Scheme A" -> 29 windows per trial,
  channel-wise z-score with training-window statistics. ICA is omitted: with 8 channels it would leave
  8 components, and the paper fitted it on the whole dataset before splitting.
Training (paper: Adam 1e-3, batch 256, early stopping on validation loss, ReduceLROnPlateau x0.1):
  up to --epochs (default 100), early-stop patience 15, LR-plateau patience 5 (scaled down from 500/30/10
  for runtime). Validation data always come from the training side (the paper used its test set).
  One model pooled over all 15 subjects in both protocols (the paper pooled its 20 participants).

  (a) her way:  all 400 trials x 15 subjects -> windows -> random 90/10 split of WINDOWS
                (overlapping windows of the same trial land in both train and test). Score = window accuracy.
                Validation = random 10% of the training windows.
  (b) our way:  train on the 350 development trials per subject (windows), validation = 10% of the
                development TRIALS; test on the official held-out 50 trials per subject, untouched until the end.
                Score = trial accuracy: mean of the window softmax per trial (also: majority vote, window accuracy).

Chance is 20% (5 words). Per-subject significance: exact binomial on 50 test trials.

Usage (from F:\\MindSpeak):
  .\\venv\\Scripts\\python.exe -B exp_elwasify_check.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

import bci2020_data as D
import exp_stats as S

CHANCE = 0.2
RATE = 128
WIN, STRIDE = 32, 8
REJECT = (4.0, 15.0)
RAMP_HZ = 2.0


def band_reject_fft(x, fs=RATE, band=REJECT, ramp=RAMP_HZ):
    """Zero-phase FFT band-reject with cosine ramps; keeps DC and everything below band[0]."""
    n = x.shape[-1]
    f = np.fft.rfftfreq(n, 1 / fs)
    gain = np.ones_like(f)
    lo, hi = band
    gain[(f >= lo) & (f <= hi)] = 0.0
    up = (f > lo - ramp) & (f < lo)
    gain[up] = 0.5 * (1 + np.cos(np.pi * (f[up] - (lo - ramp)) / ramp))
    down = (f > hi) & (f < hi + ramp)
    gain[down] = 0.5 * (1 - np.cos(np.pi * (f[down] - hi) / ramp))
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * gain, n=n, axis=-1)


def preprocess(x_raw):
    """(trials, ch, 795) raw at 256 Hz -> (trials, ch, 256) at 128 Hz, 0-2 s after onset, band-rejected."""
    from scipy.signal import resample_poly
    x = resample_poly(np.asarray(x_raw, float), 1, D.SAMPLE_RATE // RATE, axis=-1)
    x = band_reject_fft(x)
    onset = D.ONSET_INDEX // (D.SAMPLE_RATE // RATE)
    return x[..., onset:onset + 2 * RATE]


def windows(x):
    """(trials, ch, 256) -> (trials, n_win, WIN, ch) time-major windows (Keras Conv1D layout)."""
    starts = range(0, x.shape[-1] - WIN + 1, STRIDE)
    return np.stack([x[..., s:s + WIN] for s in starts], axis=1).transpose(0, 1, 3, 2).astype(np.float32)


def build_model(n_ch, n_classes, filters=128, units=256, dense=128):
    import torch.nn as nn

    class CNN2BiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(n_ch, filters, 3, padding=1)
            self.bn = nn.BatchNorm1d(filters)
            self.pool = nn.MaxPool1d(2)
            self.lstm1 = nn.LSTM(filters, units, batch_first=True, bidirectional=True)
            self.lstm2 = nn.LSTM(2 * units, units, batch_first=True, bidirectional=True)
            self.drop1, self.drop2 = nn.Dropout(0.5), nn.Dropout(0.5)
            self.fc = nn.Linear(2 * units, dense)
            self.out = nn.Linear(dense, n_classes)
            self.act = nn.ReLU()

        def forward(self, x):                      # x: (batch, time, channels)
            h = self.pool(self.bn(self.act(self.conv(x.transpose(1, 2))))).transpose(1, 2)
            h, _ = self.lstm1(h)
            h, _ = self.lstm2(self.drop1(h))
            return self.out(self.drop2(self.act(self.fc(h[:, -1]))))

    return CNN2BiLSTM()


def zscore_fit(x_win):
    m = x_win.mean(axis=(0, 1), keepdims=True)
    s = x_win.std(axis=(0, 1), keepdims=True) + 1e-8
    return m, s


def train(x_tr, y_tr, x_va, y_va, args, seed, device, log):
    import torch
    import torch.nn.functional as F
    from copy import deepcopy
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(x_tr.shape[-1], len(D.CLASSES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=args.lr_patience)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.int64))
    xv, yv = torch.from_numpy(x_va), torch.from_numpy(y_va.astype(np.int64))
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, waited = np.inf, deepcopy(model.state_dict()), 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = perf_counter()
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = F.cross_entropy(model(xt[b].to(device)), yt[b].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        val, acc = evaluate_loss(model, xv, yv, device)
        sched.step(val)
        if val < best - 1e-4:
            best, best_state, best_epoch, waited = val, deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
        log(f"    epoch {epoch:3d} train loss {total / len(xt):.4f} | val loss {val:.4f} acc {acc:5.1f}% | "
            f"lr {opt.param_groups[0]['lr']:.0e} [{perf_counter() - t0:.0f}s]")
        if waited >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch


def evaluate_loss(model, x, y, device, batch=2048):
    import torch
    import torch.nn.functional as F
    model.eval()
    loss, correct = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            out = model(x[i:i + batch].to(device))
            loss += F.cross_entropy(out, y[i:i + batch].to(device), reduction="sum").item()
            correct += int((out.argmax(1).cpu() == y[i:i + batch]).sum())
    return loss / len(x), correct / len(x) * 100


def predict(model, x, device, batch=2048):
    import torch
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            out.append(torch.softmax(model(torch.from_numpy(x[i:i + batch]).to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def stratified_trial_holdout(y, frac, seed):
    from sklearn.model_selection import train_test_split
    tr, va = train_test_split(np.arange(len(y)), test_size=frac, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(va)


def protocol_a(data, args, device, log):
    """Random split of windows pooled over subjects and all 400 trials (the paper's random split)."""
    from sklearn.model_selection import train_test_split
    xw, yw, sw = [], [], []
    for s, d in data.items():
        for x, y in ((d["w_dev"], d["y_dev"]), (d["w_test"], d["y_test"])):
            xw.append(x.reshape(-1, WIN, x.shape[-1])), yw.append(np.repeat(y, x.shape[1]))
            sw.append(np.full(x.shape[0] * x.shape[1], s))
    xw, yw, sw = np.concatenate(xw), np.concatenate(yw), np.concatenate(sw)
    i_tr, i_te = train_test_split(np.arange(len(yw)), test_size=0.1, random_state=args.seed)
    i_fit, i_va = train_test_split(i_tr, test_size=0.1, random_state=args.seed + 1)
    m, sd = zscore_fit(xw[i_fit])
    z = lambda i: ((xw[i] - m) / sd).astype(np.float32)
    log(f"  (a) windows: train {len(i_fit)}, validation {len(i_va)}, test {len(i_te)}")
    model, best_epoch = train(z(i_fit), yw[i_fit], z(i_va), yw[i_va], args, args.seed, device, log)
    pred = predict(model, z(i_te), device).argmax(1)
    correct = pred == yw[i_te]
    per = {int(s): float(correct[sw[i_te] == s].mean() * 100) for s in np.unique(sw)}
    return {"window_accuracy_percent": float(correct.mean() * 100), "test_windows": int(len(i_te)),
            "best_epoch": best_epoch, "per_subject_window_accuracy": per,
            "p_vs_chance": S.binom_p(int(correct.sum()), len(correct), CHANCE)}


def protocol_b(data, args, device, log):
    """Trial-level: dev trials -> train/validation by trial; official test trials untouched until the end."""
    xs_tr, ys_tr, xs_va, ys_va = [], [], [], []
    for k, (s, d) in enumerate(data.items()):
        tr, va = stratified_trial_holdout(d["y_dev"], 0.1, args.seed + k)
        for t, xs, ys in ((tr, xs_tr, ys_tr), (va, xs_va, ys_va)):
            w = d["w_dev"][t]
            xs.append(w.reshape(-1, WIN, w.shape[-1])), ys.append(np.repeat(d["y_dev"][t], w.shape[1]))
    x_tr, y_tr, x_va, y_va = map(np.concatenate, (xs_tr, ys_tr, xs_va, ys_va))
    m, sd = zscore_fit(x_tr)
    z = lambda a: ((a - m) / sd).astype(np.float32)
    log(f"  (b) windows: train {len(y_tr)}, validation {len(y_va)} (from development trials only)")
    model, best_epoch = train(z(x_tr), y_tr, z(x_va), y_va, args, args.seed, device, log)
    rows, all_soft, all_vote, all_win, all_y = [], [], [], [], []
    for s, d in data.items():
        w = d["w_test"]
        p = predict(model, z(w.reshape(-1, WIN, w.shape[-1])), device).reshape(w.shape[0], w.shape[1], -1)
        soft = p.mean(1).argmax(1)
        vote = np.array([np.bincount(r.argmax(1), minlength=p.shape[2]).argmax() for r in p])
        win_correct = p.argmax(2) == d["y_test"][:, None]
        c = soft == d["y_test"]
        rows.append({"subject": int(s), "trial_accuracy_percent": float(c.mean() * 100),
                     "majority_vote_percent": float(np.mean(vote == d["y_test"]) * 100),
                     "window_accuracy_percent": float(win_correct.mean() * 100), "n": int(len(c)),
                     "p_vs_chance": S.binom_p(int(c.sum()), len(c), CHANCE),
                     "test_predictions": soft.tolist(), "test_labels": d["y_test"].tolist()})
        all_soft.append(soft), all_vote.append(vote), all_win.append(win_correct), all_y.append(d["y_test"])
    y_all = np.concatenate(all_y)
    pooled = np.concatenate(all_soft) == y_all
    acc = [r["trial_accuracy_percent"] for r in rows]
    return {"per_subject": rows, "best_epoch": best_epoch,
            "trial_accuracy_mean_percent": float(np.mean(acc)), "trial_accuracy_sd_percent": float(np.std(acc, ddof=1)),
            "trial_accuracy_pooled_percent": float(pooled.mean() * 100),
            "majority_vote_pooled_percent": float(np.mean(np.concatenate(all_vote) == y_all) * 100),
            "window_accuracy_pooled_percent": float(np.concatenate(all_win).mean() * 100),
            "pooled_p_vs_chance": S.binom_p(int(pooled.sum()), len(pooled), CHANCE),
            "significant_p05": int(sum(r["p_vs_chance"] < 0.05 for r in rows)),
            "significant_holm": int(S.holm([r["p_vs_chance"] for r in rows]).sum())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="Data/jeong2022")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(D.SUBJECTS))
    parser.add_argument("--epochs", type=int, default=None, help="default 100 on GPU, 50 on CPU (runtime)")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--output", default="models/exp2_elwasify_check")
    args = parser.parse_args(argv)
    import torch
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.epochs is None:
        args.epochs = 100 if device.type == "cuda" else 50
    started = perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    n_params = sum(p.numel() for p in build_model(len(D.DEVICE_CHANNELS), len(D.CLASSES)).parameters())
    log(f"EXPERIMENT 2 | Elwasify CNN-2-Bi-LSTM ({n_params:,} parameters) | BCI2020, 8 MindSpeak channels | "
        f"5 words, chance 20% | device {device} | max epochs {args.epochs}")
    data = {}
    for s in args.subjects:
        d = D.load_subject(args.data_dir, s, D.DEVICE_CHANNELS, verify=not args.no_verify)
        data[s] = {"w_dev": windows(preprocess(d["x_dev"])), "y_dev": d["y_dev"],
                   "w_test": windows(preprocess(d["x_test"])), "y_test": d["y_test"]}
    n_win = next(iter(data.values()))["w_dev"].shape[1]
    log(f"Loaded {len(data)} subjects | {n_win} windows of {WIN} samples ({WIN / RATE * 1000:.0f} ms), "
        f"stride {STRIDE} ({STRIDE / RATE * 1000:.1f} ms) per 2 s trial [{perf_counter() - started:.0f}s]")

    log("\n(a) HER WAY: random 90/10 split of windows")
    res_a = protocol_a(data, args, device, log)
    log(f"  (a) window accuracy {res_a['window_accuracy_percent']:.2f}% on {res_a['test_windows']} test windows (chance 20%)")
    log("\n(b) OUR WAY: trial-level, official held-out test, one decision per trial")
    res_b = protocol_b(data, args, device, log)

    th = S.p05_threshold(50, CHANCE)
    th_pool = S.p05_threshold(sum(r["n"] for r in res_b["per_subject"]), CHANCE)
    summary = {"experiment": "2 (Elwasify leakage check)", "dataset": "BCI Competition 2020 Track 3",
               "channels": D.DEVICE_CHANNELS, "chance_percent": 20.0, "model_parameters": n_params,
               "preprocessing": "FD-F without ICA: 128 Hz, FFT band-reject 4-15 Hz (2 Hz ramps), 0-2 s, 250 ms windows, "
                                "62.5 ms stride, z-score with training statistics",
               "training": vars(args) | {"device": str(device)}, "a_random_window_split": res_a,
               "b_trial_level_official_test": res_b,
               "gap_points_a_minus_b_trial": res_a["window_accuracy_percent"] - res_b["trial_accuracy_pooled_percent"],
               "p05_threshold_percent": {"one_subject_50_trials": th, "pooled_test": th_pool},
               "created_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": perf_counter() - started}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    log("\n" + "=" * 90)
    log(f"EXPERIMENT 2 RESULT | chance 20% | p<0.05: one subject >= {th:.0f}% (50 trials), pooled >= {th_pool:.1f}%")
    log(f"{'subject':8}{'(a) window acc':>16}{'(b) trial acc':>15}{'(b) vote':>10}{'(b) window':>12}{'p (b)':>9}")
    for r in res_b["per_subject"]:
        log(f"S{r['subject']:02d}     {res_a['per_subject_window_accuracy'][r['subject']]:16.1f}"
            f"{r['trial_accuracy_percent']:14.1f}{'*' if r['p_vs_chance'] < 0.05 else ' '}"
            f"{r['majority_vote_percent']:10.1f}{r['window_accuracy_percent']:12.1f}{r['p_vs_chance']:9.3f}")
    log(f"(a) her way, random window split:  {res_a['window_accuracy_percent']:6.2f}% (window accuracy)")
    log(f"(b) our way, official test:        {res_b['trial_accuracy_pooled_percent']:6.2f}% trial accuracy pooled "
        f"(mean {res_b['trial_accuracy_mean_percent']:.2f} +/- {res_b['trial_accuracy_sd_percent']:.2f}%), "
        f"majority vote {res_b['majority_vote_pooled_percent']:.2f}%, window accuracy {res_b['window_accuracy_pooled_percent']:.2f}%")
    log(f"    above chance: {res_b['significant_p05']}/{len(res_b['per_subject'])} subjects "
        f"(Holm {res_b['significant_holm']}), pooled p = {res_b['pooled_p_vs_chance']:.2g}")
    log(f"GAP (a) - (b): {summary['gap_points_a_minus_b_trial']:+.2f} points | reference: MindSpeak fbts_three, "
        f"8 ch, official test = 28.80% (repro_bci2020.py)")
    log(f"Saved {out / 'metrics.json'} | {summary['runtime_seconds'] / 60:.1f} min")
    (out / "log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
