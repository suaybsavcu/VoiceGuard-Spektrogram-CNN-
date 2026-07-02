"""VoiceGuard - Eğitim betiği.

Kullanım:
    python src/train.py --data-dir data --epochs 20 --batch-size 16
"""
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import VoiceDataset
from model import VoiceGuardNet


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default="checkpoints/voiceguard.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    dataset = VoiceDataset(args.data_dir)
    val_size = int(0.15 * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = VoiceGuardNet(mfcc_dim=40).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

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
            import os
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"  -> Yeni en iyi model kaydedildi (val_acc={val_acc:.4f})")

    print(f"Eğitim tamamlandı. En iyi val_acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()
