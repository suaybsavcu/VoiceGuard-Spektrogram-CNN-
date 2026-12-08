"""VoiceGuard - Değerlendirme betiği: confusion matrix ve sınıf bazlı metrikler.

Kullanım:
    python evaluate.py --data-dir data_test --checkpoint checkpoints/voiceguard.pt

`--data-dir` eğitimde kullanılmamış, aynı yapıda (real/, fake/) bir klasör olmalı.
"""
import argparse
import json
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from infer import LABELS, load_model


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 2) -> np.ndarray:
    """Return a (num_classes, num_classes) matrix: rows = true label, cols = predicted label."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_metrics(cm: np.ndarray, labels: Optional[Dict[int, str]] = None) -> dict:
    """Compute accuracy plus per-class precision / recall / F1 from a confusion matrix.

    Undefined ratios (division by zero) are reported as 0.0.
    """
    labels = labels or {i: str(i) for i in range(cm.shape[0])}
    total = int(cm.sum())
    result = {"accuracy": float(np.trace(cm) / total) if total else 0.0, "per_class": {}}
    for i, name in labels.items():
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        result["per_class"][name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(cm[i, :].sum()),
        }
    result["macro_f1"] = float(np.mean([m["f1"] for m in result["per_class"].values()]))
    return result


def format_confusion_matrix(cm: np.ndarray, labels: Dict[int, str]) -> str:
    """Pretty-print the confusion matrix as a small text table."""
    names = [labels[i] for i in range(cm.shape[0])]
    width = max(len(n) for n in names + ["true\\pred"]) + 2
    lines = ["true\\pred".ljust(width) + "".join(n.rjust(width) for n in names)]
    for i, name in enumerate(names):
        lines.append(name.ljust(width) + "".join(str(v).rjust(width) for v in cm[i]))
    return "\n".join(lines)


@torch.no_grad()
def collect_predictions(model: torch.nn.Module, loader: DataLoader, device: str = "cpu"):
    """Run the model over a loader and return (y_true, y_pred) as numpy arrays."""
    y_true, y_pred = [], []
    for mel, mfcc, label in loader:
        logits = model(mel.to(device), mfcc.to(device))
        y_pred.append(logits.argmax(dim=1).cpu().numpy())
        y_true.append(label.numpy())
    if not y_true:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.concatenate(y_true), np.concatenate(y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a VoiceGuard checkpoint on a labelled folder.")
    parser.add_argument("--data-dir", type=str, required=True, help="Folder with real/ and fake/ subfolders")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/voiceguard.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", type=str, default=None, help="Optionally save metrics as JSON")
    args = parser.parse_args()

    from dataset import VoiceDataset  # imported here so the metric helpers stay lightweight

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = VoiceDataset(args.data_dir)
    if len(dataset) == 0:
        raise SystemExit(f"No .wav files found under {args.data_dir}/real or {args.data_dir}/fake")

    model = load_model(args.checkpoint, device=device)
    loader = DataLoader(dataset, batch_size=args.batch_size)
    y_true, y_pred = collect_predictions(model, loader, device)

    cm = confusion_matrix(y_true, y_pred, num_classes=len(LABELS))
    metrics = classification_metrics(cm, LABELS)
    metrics["confusion_matrix"] = cm.tolist()

    print(f"Örnek sayısı: {len(y_true)}")
    print(format_confusion_matrix(cm, LABELS))
    print(f"\naccuracy: {metrics['accuracy']:.4f}  macro_f1: {metrics['macro_f1']:.4f}")
    for name, m in metrics["per_class"].items():
        print(f"{name:>5}  precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
              f"f1={m['f1']:.4f}  support={m['support']}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrikler kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
