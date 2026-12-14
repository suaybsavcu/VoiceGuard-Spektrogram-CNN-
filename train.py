"""VoiceGuard - Eğitim betiği.

Kullanım:
    python train.py --data-dir data --epochs 20 --batch-size 16 [--augment]
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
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


def split_dataset(dataset, val_ratio: float = 0.15, seed: int = 42):
    """Split a dataset into (train, val) with a fixed generator so the split is repeatable."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    val_size = int(val_ratio * len(dataset))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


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
                        help="apply noise/gain/time-shift augmentation to the training split only")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    dataset = VoiceDataset(args.data_dir)
    if len(dataset) == 0:
        raise SystemExit(f"No .wav files found under {args.data_dir}/real or {args.data_dir}/fake")
    train_set, val_set = split_dataset(dataset, args.val_ratio, args.seed)
    if args.augment:
        # Same indices, but read through an augmenting dataset; val stays clean.
        train_set = Subset(VoiceDataset(args.data_dir, augment=True), train_set.indices)
        print("Veri artırma açık (sadece eğitim kümesi)")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = VoiceGuardNet(mfcc_dim=40).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0  # first epoch always saves a checkpoint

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
        correct, total = 0, 0
        with torch.no_grad():
            for mel, mfcc, label in val_loader:
                mel, mfcc, label = mel.to(device), mfcc.to(device), label.to(device)
                out = model(mel, mfcc)
                preds = out.argmax(dim=1)
                correct += (preds == label).sum().item()
                total += label.size(0)

        val_acc = correct / total if total > 0 else 0.0
        print(f"Epoch {epoch+1}/{args.epochs} - loss: {total_loss/len(train_loader):.4f} - val_acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            out_dir = os.path.dirname(args.output)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"  -> Yeni en iyi model kaydedildi (val_acc={val_acc:.4f})")

    print(f"Eğitim tamamlandı. En iyi val_acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
