"""Explicit local training. Never installs packages or downloads datasets."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from eeg_pipeline import CHANNELS, LABELS, Preprocessing, build_model, prepare_eeg, read_pressel


def subject_split(y, groups, seed=42):
    """One fixed group split; fail instead of searching test labels for a good split."""
    from sklearn.model_selection import GroupShuffleSplit
    if len(np.unique(groups)) < 5:
        raise ValueError("Need at least five subjects for a meaningful train/validation/test subject split.")
    all_indices = np.arange(len(y))
    train_val, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(all_indices, y, groups))
    train_rel, val_rel = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed+1).split(train_val, y[train_val], groups[train_val]))
    train, val = train_val[train_rel], train_val[val_rel]
    classes = set(np.unique(y))
    for name, indices in [("train", train), ("validation", val), ("test", test)]:
        if set(np.unique(y[indices])) != classes:
            raise ValueError(f"{name} is missing a class. Collect more data or revise the predefined split; do not tune on test performance.")
    return train, val, test


def train(data_dir, output, words=None, epochs=100, patience=12, seed=42,
          batch_size=32, device="auto", target_rate=128):
    import pandas as pd
    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
    from torch.utils.data import DataLoader, TensorDataset
    if epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("epochs, patience and batch size must be positive.")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    run_dir = Path(output)
    if run_dir.exists():
        raise FileExistsError(f"Choose a new run directory; refusing to overwrite {run_dir}.")
    paths = sorted(Path(data_dir).glob("S[0-1][0-9]/*.mat"))
    if not paths:
        raise FileNotFoundError(f"No local Pressel files in {data_dir}. No download will be attempted.")
    words = list(words or LABELS)
    raw_parts, labels, groups = [], [], []
    for path in paths:
        x, y = read_pressel(path, words)
        if len(y):
            raw_parts.append(x)
            labels.append(y)
            groups.extend([path.parent.name]*len(y))
    if not labels:
        raise ValueError("No clean trials match the selected words.")
    y = np.concatenate(labels)
    groups = np.array(groups)
    if set(np.unique(y)) != set(range(len(words))):
        raise ValueError("One or more requested words have no clean trials.")
    train_idx, val_idx, test_idx = subject_split(y, groups, seed)
    config = Preprocessing(target_rate=target_rate)
    print(f"Preparing {len(y)} local trials; target shape (6, {config.n_times}).", flush=True)
    # This preparation is per trial and fits no statistics across the data split.
    x = prepare_eeg(np.concatenate(raw_parts), 1024, config)
    del raw_parts
    selected_device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
    model_kwargs = {"drop_prob": .4}
    model = build_model(6, len(words), config.n_times, model_kwargs).to(selected_device)
    def loader(indices, shuffle=False):
        return DataLoader(TensorDataset(torch.from_numpy(x[indices]), torch.from_numpy(y[indices])),
                          batch_size=batch_size, shuffle=shuffle, num_workers=0,
                          pin_memory=selected_device.type == "cuda")
    train_loader, val_loader, test_loader = loader(train_idx, True), loader(val_idx), loader(test_idx)
    counts = np.bincount(y[train_idx], minlength=len(words))
    weights = len(train_idx) / (len(words) * counts)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=selected_device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=.5)
    def evaluate(batches):
        model.eval()
        total_loss, count, truth, predicted = 0., 0, [], []
        # Unweighted validation CE has an interpretable sample mean.
        with torch.inference_mode():
            for xb, yb in batches:
                logits = model(xb.to(selected_device))
                loss = torch.nn.functional.cross_entropy(logits, yb.to(selected_device))
                total_loss += float(loss)*len(yb)
                count += len(yb)
                truth.extend(yb.tolist())
                predicted.extend(logits.argmax(1).cpu().tolist())
        return total_loss/count, accuracy_score(truth, predicted)*100, truth, predicted
    history, best_state, best_loss, stale, best_epoch = [], None, float("inf"), 0, 0
    print(f"Device: {selected_device}; split sizes: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}", flush=True)
    for epoch in range(1, epochs+1):
        model.train()
        total_loss, correct, count = 0., 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(selected_device), yb.to(selected_device)
            # Small noise only on training examples; never on validation/test.
            xb = xb + torch.randn_like(xb)*.02
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())*len(yb)
            correct += int((logits.argmax(1) == yb).sum())
            count += len(yb)
        val_loss, val_acc, _, _ = evaluate(val_loader)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": total_loss/count, "train_accuracy": 100*correct/count,
                        "val_loss": val_loss, "val_accuracy": val_acc, "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:03d} train={100*correct/count:.2f}% val={val_acc:.2f}% val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss, stale, best_epoch = val_loss, 0, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            print(f"Early stopping; restoring epoch {best_epoch}.", flush=True)
            break
    model.load_state_dict(best_state)
    test_loss, test_accuracy, truth, predicted = evaluate(test_loader)
    majority_class = int(counts.argmax())
    metrics = {"test_loss": test_loss, "test_accuracy_percent": test_accuracy,
               "test_balanced_accuracy_percent": balanced_accuracy_score(truth, predicted)*100,
               "test_macro_f1": f1_score(truth, predicted, average="macro", zero_division=0),
               "train_majority_test_accuracy_percent": float(np.mean(y[test_idx] == majority_class)*100),
               "best_epoch": best_epoch, "split_type": "held_out_subjects"}
    splits = {name: sorted(np.unique(groups[idx]).tolist()) for name,idx in [("train",train_idx),("validation",val_idx),("test",test_idx)]}
    run_dir.mkdir(parents=True)
    checkpoint = {"model_state_dict": best_state, "n_chans": 6, "n_outputs": len(words),
                  "n_times": config.n_times, "channel_names": CHANNELS, "class_names": words,
                  "class_to_index": {name:i for i,name in enumerate(words)}, "model_kwargs": model_kwargs,
                  "preprocessing": config.to_dict(), "task": "Pressel clean imagined speech",
                  "source_sample_rate": 1024, "seed": seed, "split_subjects": splits,
                  "best_epoch": best_epoch, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "torch_version": str(torch.__version__)}
    torch.save(checkpoint, run_dir / "best_model.pt")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    pd.DataFrame({"subject": groups[test_idx], "actual_word": [words[i] for i in truth],
                  "predicted_word": [words[i] for i in predicted]}).to_csv(run_dir/"test_predictions.csv", index=False)
    pd.DataFrame(confusion_matrix(truth, predicted, labels=range(len(words))), index=words, columns=words).to_csv(run_dir/"confusion_matrix.csv")
    report = classification_report(truth, predicted, labels=range(len(words)), target_names=words, output_dict=True, zero_division=0)
    (run_dir/"metrics.json").write_text(json.dumps({**metrics,"per_class":report,"subjects":splits}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return run_dir / "best_model.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(Path(__file__).parent/"Data/zenodo data"))
    parser.add_argument("--output", required=True, help="New directory for this run; existing directories are not overwritten")
    parser.add_argument("--words", nargs="+", choices=LABELS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--target-rate", type=int, default=128, choices=[128,256])
    parser.add_argument("--device", default="auto", choices=["auto","cpu","cuda"])
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
