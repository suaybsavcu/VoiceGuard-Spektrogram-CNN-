"""VoiceGuard - Eğitim betiği.

Kullanım:
    python train.py --data-dir data --epochs 20 --batch-size 16 [--augment] [--spec-augment]
                    [--patience 5] [--history-json history.json] [--class-weights]
                    [--monitor val_bal_acc] [--lr-scheduler plateau]
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from collections import Counter
from typing import Optional, Sequence

from torch.utils.data import DataLoader, Subset, random_split

from dataset import VoiceDataset
from model import VoiceGuardNet


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so splits and training runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_dataset(dataset, val_ratio: float = 0.15, seed: int = 42,
                  labels: Optional[Sequence[int]] = None):
    """Split a dataset into (train, val) with a fixed generator so the split is repeatable.

    If ``labels`` is given (or the dataset exposes a ``labels`` attribute, like
    ``VoiceDataset``), the split is stratified: each class contributes
    ``round(val_ratio * class_size)`` samples to validation, so the real/fake
    ratio is the same in both splits. Deepfake datasets are often imbalanced and
    a plain random split can leave the minority class almost absent from
    validation, which makes val_acc (used for checkpoint selection) misleading.
    Without labels a plain random split is used.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if labels is None:
        labels = getattr(dataset, "labels", None)
    if labels is not None:
        return _stratified_split(dataset, list(labels), val_ratio, seed)
    val_size = int(val_ratio * len(dataset))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


def _stratified_split(dataset, labels: list, val_ratio: float, seed: int):
    if len(labels) != len(dataset):
        raise ValueError(f"got {len(labels)} labels for {len(dataset)} samples")
    generator = torch.Generator().manual_seed(seed)
    train_idx, val_idx = [], []
    for cls in sorted(set(labels)):
        idx = [i for i, lab in enumerate(labels) if lab == cls]
        perm = torch.randperm(len(idx), generator=generator).tolist()
        n_val = int(round(val_ratio * len(idx)))
        val_idx.extend(idx[p] for p in perm[:n_val])
        train_idx.extend(idx[p] for p in perm[n_val:])
    return Subset(dataset, sorted(train_idx)), Subset(dataset, sorted(val_idx))


def class_counts(labels: Sequence[int], indices: Sequence[int]) -> dict:
    """Number of real / fake samples among ``indices`` (for logging the split)."""
    counts = Counter(labels[i] for i in indices)
    return {"real": counts.get(0, 0), "fake": counts.get(1, 0)}


def balanced_class_weights(labels: Sequence[int], indices: Sequence[int],
                           num_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency class weights for ``nn.CrossEntropyLoss(weight=...)``.

    Uses the same formula as scikit-learn's ``class_weight="balanced"``:
    ``n_samples / (num_classes * count_c)``. Only the training ``indices`` are
    counted so validation data never influences training. A balanced split gets
    weights of 1.0; with 90 real / 10 fake, fake mistakes cost 9x more than real
    ones, so the model cannot reach a low loss by always predicting "real".
    """
    counts = Counter(labels[i] for i in indices)
    missing = [c for c in range(num_classes) if counts.get(c, 0) == 0]
    if missing:
        raise ValueError(f"class(es) {missing} have no training samples; cannot weight the loss")
    n = sum(counts[c] for c in range(num_classes))
    return torch.tensor([n / (num_classes * counts[c]) for c in range(num_classes)],
                        dtype=torch.float32)


def balanced_accuracy(preds: Sequence[int], labels: Sequence[int], num_classes: int = 2) -> float:
    """Mean per-class recall (``sklearn.metrics.balanced_accuracy_score``).

    Classes with no samples in ``labels`` are skipped. On imbalanced validation
    data (e.g. 90 real / 10 fake) a model that always says "real" gets 0.90
    accuracy but only 0.50 balanced accuracy, so it is a safer metric for
    choosing the checkpoint and for early stopping.
    """
    if len(preds) != len(labels):
        raise ValueError(f"got {len(preds)} predictions for {len(labels)} labels")
    recalls = []
    for c in range(num_classes):
        idx = [i for i, lab in enumerate(labels) if lab == c]
        if idx:
            recalls.append(sum(1 for i in idx if preds[i] == c) / len(idx))
    return sum(recalls) / len(recalls) if recalls else 0.0


class EarlyStopping:
    """Stop training when the monitored score has not improved for ``patience`` epochs.

    ``patience=0`` disables early stopping. Higher scores are better
    (we monitor validation accuracy).
    """

    def __init__(self, patience: int = 0, min_delta: float = 0.0):
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.bad_epochs = 0

    def step(self, score: float) -> bool:
        """Record ``score`` for one epoch and return True if training should stop."""
        if self.best is None or score > self.best + self.min_delta:
            self.best = score
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.patience > 0 and self.bad_epochs >= self.patience


def build_scheduler(optimizer, name: str = "none", epochs: int = 20,
                    factor: float = 0.5, patience: int = 2):
    """Learning-rate scheduler for ``train.py``.

    * ``"none"``: constant learning rate (returns None).
    * ``"plateau"``: ``ReduceLROnPlateau`` in ``max`` mode; multiplies the LR by
      ``factor`` when the monitored validation score has not improved for
      ``patience`` epochs. Call ``scheduler.step(score)`` after validation.
    * ``"cosine"``: ``CosineAnnealingLR`` over ``epochs`` epochs, from the start
      LR down to 0. Call ``scheduler.step()`` once per epoch.
    """
    if name == "none":
        return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=factor, patience=patience)
    if name == "cosine":
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1 for the cosine scheduler, got {epochs}")
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    raise ValueError(f"unknown lr scheduler {name!r}; expected none, plateau or cosine")


def scheduler_step(scheduler, score: float) -> None:
    """Advance ``scheduler`` by one epoch (plateau schedulers need the val score)."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(score)
    else:
        scheduler.step()


def current_lr(optimizer) -> float:
    """Learning rate of the first parameter group (the one used for logging)."""
    return float(optimizer.param_groups[0]["lr"])


def save_history(history: list, path: str) -> None:
    """Write per-epoch metrics (list of dicts) to ``path`` as JSON."""
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default="checkpoints/voiceguard.pt")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true",
                        help="apply speed/pitch/noise/gain/time-shift augmentation to the training split only")
    parser.add_argument("--spec-augment", action="store_true",
                        help="apply SpecAugment frequency/time masking to training mel-spectrograms only")
    parser.add_argument("--patience", type=int, default=0,
                        help="stop after N epochs without improvement of --monitor (0 = disabled)")
    parser.add_argument("--history-json", type=str, default=None,
                        help="save per-epoch train_loss / val_acc / val_bal_acc / lr to this JSON file")
    parser.add_argument("--class-weights", action="store_true",
                        help="weight the loss by inverse class frequency of the training split (for imbalanced data)")
    parser.add_argument("--monitor", choices=["val_acc", "val_bal_acc"], default="val_acc",
                        help="validation metric for checkpoint selection and early stopping "
                             "(val_bal_acc = mean per-class recall, better for imbalanced data)")
    parser.add_argument("--lr-scheduler", choices=["none", "plateau", "cosine"], default="none",
                        help="plateau = halve the LR after 2 epochs without --monitor improvement; "
                             "cosine = cosine decay to 0 over --epochs (default: constant LR)")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    dataset = VoiceDataset(args.data_dir)
    if len(dataset) == 0:
        raise SystemExit(f"No .wav files found under {args.data_dir}/real or {args.data_dir}/fake")
    train_set, val_set = split_dataset(dataset, args.val_ratio, args.seed)
    print(f"Eğitim: {class_counts(dataset.labels, train_set.indices)}  "
          f"Doğrulama: {class_counts(dataset.labels, val_set.indices)} (sınıf oranı korunur)")
    if args.augment or args.spec_augment:
        # Same indices, but read through an augmenting dataset; val stays clean.
        train_set = Subset(VoiceDataset(args.data_dir, augment=args.augment,
                                        spec_augment=args.spec_augment), train_set.indices)
        enabled = [name for name, on in [("dalga formu", args.augment),
                                         ("SpecAugment", args.spec_augment)] if on]
        print(f"Veri artırma açık: {', '.join(enabled)} (sadece eğitim kümesi)")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = VoiceGuardNet(mfcc_dim=40).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.class_weights:
        weights = balanced_class_weights(dataset.labels, train_set.indices)
        print(f"Sınıf ağırlıkları (real, fake): {[round(w, 3) for w in weights.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()
    scheduler = build_scheduler(optimizer, args.lr_scheduler, epochs=args.epochs)

    best_score = -1.0  # first epoch always saves a checkpoint
    stopper = EarlyStopping(patience=args.patience)
    history = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for mel, mfcc, label in train_loader:
            mel, mfcc, label = mel.to(device), mfcc.to(device), label.to(device)
            optimizer.zero_grad()
            out = model(mel, mfcc)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Doğrulama
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for mel, mfcc, label in val_loader:
                mel, mfcc = mel.to(device), mfcc.to(device)
                out = model(mel, mfcc)
                all_preds.extend(out.argmax(dim=1).cpu().tolist())
                all_labels.extend(label.tolist())

        total = len(all_labels)
        val_acc = sum(p == y for p, y in zip(all_preds, all_labels)) / total if total > 0 else 0.0
        val_bal_acc = balanced_accuracy(all_preds, all_labels)
        train_loss = total_loss / len(train_loader)
        lr = current_lr(optimizer)
        print(f"Epoch {epoch+1}/{args.epochs} - loss: {train_loss:.4f} - val_acc: {val_acc:.4f}"
              f" - val_bal_acc: {val_bal_acc:.4f} - lr: {lr:.2e}")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_acc": val_acc,
                        "val_bal_acc": val_bal_acc, "lr": lr})
        score = val_bal_acc if args.monitor == "val_bal_acc" else val_acc
        scheduler_step(scheduler, score)

        if score > best_score:
            best_score = score
            out_dir = os.path.dirname(args.output)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"  -> Yeni en iyi model kaydedildi ({args.monitor}={score:.4f})")

        if stopper.step(score):
            print(f"Erken durdurma: {args.patience} epoch boyunca {args.monitor} iyileşmedi")
            break

    if args.history_json:
        save_history(history, args.history_json)
        print(f"Eğitim geçmişi kaydedildi: {args.history_json}")
    print(f"Eğitim tamamlandı. En iyi {args.monitor}: {best_score:.4f}")


if __name__ == "__main__":
    train()
