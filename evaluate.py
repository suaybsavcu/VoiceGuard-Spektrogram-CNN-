"""VoiceGuard - Değerlendirme betiği: confusion matrix, sınıf bazlı metrikler, ROC-AUC, EER ve kalibrasyon.

Kullanım:
    python evaluate.py --data-dir data_test --checkpoint checkpoints/voiceguard.pt [--roc-plot roc.png]
    python evaluate.py --data-dir data_test --threshold 0.42   # metrikleri EER eşiğiyle hesapla
    python evaluate.py --data-dir data_test --bootstrap 1000   # ROC-AUC ve EER için %95 güven aralığı
    python evaluate.py --data-dir data_test --errors-csv errors.csv   # yanlış sınıflanan dosyalar

`--data-dir` eğitimde kullanılmamış, aynı yapıda (real/, fake/) bir klasör olmalı.
"""
import argparse
import csv
import json
import os
from typing import Callable, Dict, Optional, Sequence, Tuple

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


def roc_curve(y_true: Sequence[int], y_score: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the ROC curve for binary labels (1 = positive class, here "fake").

    Returns (fpr, tpr, thresholds). The curve starts at (0, 0) with threshold +inf and
    each later point uses ``score >= threshold`` as the positive decision. Tied scores
    are grouped into a single point, matching scikit-learn's behaviour.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true and y_score must have the same shape, got {y_true.shape} and {y_score.shape}")
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC needs at least one positive and one negative sample")

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted, s_sorted = y_true[order], y_score[order]
    # Index of the last element of each group of tied scores.
    last_of_group = np.r_[np.where(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[last_of_group]
    fps = (last_of_group + 1) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    thresholds = np.r_[np.inf, s_sorted[last_of_group]]
    return fpr, tpr, thresholds


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Area under the ROC curve via the trapezoidal rule (0.5 = random, 1.0 = perfect)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def equal_error_rate(y_true: Sequence[int], y_score: Sequence[float]) -> Tuple[float, float]:
    """Equal Error Rate (EER), the standard anti-spoofing metric used by ASVspoof.

    EER is the operating point where the false positive rate (real flagged as fake) equals
    the false negative rate (fake missed). Lower is better: 0.0 = perfect, 0.5 = random.
    The crossing is linearly interpolated between the two neighbouring ROC points.

    Returns (eer, threshold), where threshold is the fake-probability closest to the
    crossing (``score >= threshold`` -> fake).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    diff = fnr - fpr  # starts at +1 (threshold = +inf) and decreases to <= 0
    idx = int(np.argmax(diff <= 0))  # first ROC point where fpr >= fnr
    if idx == 0 or diff[idx] == 0:
        return float(fpr[idx]), float(thresholds[idx])
    # Interpolate between point idx-1 (fnr > fpr) and idx (fnr <= fpr).
    w = diff[idx - 1] / (diff[idx - 1] - diff[idx])
    eer = fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1])
    threshold = thresholds[idx] if w >= 0.5 else thresholds[idx - 1]
    if not np.isfinite(threshold):
        threshold = thresholds[idx]
    return float(eer), float(threshold)


def bootstrap_ci(y_true: Sequence[int], y_score: Sequence[float],
                 metric: Callable[[np.ndarray, np.ndarray], float],
                 n_resamples: int = 1000, confidence: float = 0.95,
                 seed: Optional[int] = 0) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for a score-based metric (e.g. ROC-AUC, EER).

    Small test sets make a single AUC/EER number misleading, so this resamples the test
    set with replacement ``n_resamples`` times and returns the (lower, upper) percentiles.
    Resamples that contain only one class are skipped because ROC/EER are undefined there.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true and y_score must have the same shape, got {y_true.shape} and {y_score.shape}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if len(set(y_true.tolist())) < 2:
        raise ValueError("bootstrap CI needs at least one positive and one negative sample")

    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        values.append(metric(yt, y_score[idx]))
    if not values:
        raise ValueError("every bootstrap resample contained a single class")
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(values, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def brier_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Mean squared error between the fake probability and the 0/1 label (lower is better).

    0.0 = perfect and confident, 0.25 = always predicting 0.5. Unlike ROC-AUC/EER it also
    penalises badly calibrated probabilities, which matters because the API and
    ``infer.py --threshold`` act directly on these probabilities.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true and y_score must have the same shape, got {y_true.shape} and {y_score.shape}")
    if y_true.size == 0:
        raise ValueError("Brier score needs at least one sample")
    return float(np.mean((y_score - y_true) ** 2))


def expected_calibration_error(y_true: Sequence[int], y_score: Sequence[float], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) of the fake probability with equal-width bins.

    Scores are split into ``n_bins`` bins over [0, 1]; ECE is the sample-weighted mean of
    ``|fraction of fakes in bin - mean predicted fake probability in bin|``.
    0.0 = perfectly calibrated. A score of exactly 1.0 falls into the last bin.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true and y_score must have the same shape, got {y_true.shape} and {y_score.shape}")
    if y_true.size == 0:
        raise ValueError("ECE needs at least one sample")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    bins = np.minimum((y_score * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - y_score[mask].mean())
    return float(ece)


def save_roc_plot(fpr: np.ndarray, tpr: np.ndarray, auc: float, path: str) -> None:
    """Save the ROC curve as an image (PNG/PDF/SVG, inferred from the file extension).

    matplotlib is imported lazily with the non-interactive Agg backend, so this works on
    headless servers and the rest of evaluate.py does not depend on it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"VoiceGuard (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="random (AUC = 0.5)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("False positive rate (real flagged as fake)")
    ax.set_ylabel("True positive rate (fake detected)")
    ax.set_title("ROC curve - fake = positive class")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def apply_threshold(y_score: Sequence[float], threshold: Optional[float] = None) -> np.ndarray:
    """Turn fake-class probabilities into hard labels (0 = real, 1 = fake).

    With ``threshold=None`` this reproduces the argmax decision of a 2-class softmax
    (fake only if ``score > 0.5``). Otherwise ``score >= threshold`` -> fake, the same
    convention as ``infer.decide_label`` and the ROC/EER helpers, so the confusion matrix
    matches what ``infer.py --threshold`` and the API would predict.
    """
    scores = np.asarray(y_score, dtype=np.float64)
    if threshold is None:
        return (scores > 0.5).astype(np.int64)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    return (scores >= threshold).astype(np.int64)


def misclassified_rows(paths: Sequence[str], y_true: Sequence[int], y_pred: Sequence[int],
                       y_score: Sequence[float], labels: Dict[int, str] = LABELS) -> list:
    """List the samples the model got wrong, most confident mistakes first.

    Each row has the file path, true and predicted label and the fake probability.
    ``confidence`` is the probability the model gave to its (wrong) prediction, so the
    top rows are the files worth listening to first during error analysis.
    """
    if not len(paths) == len(y_true) == len(y_pred) == len(y_score):
        raise ValueError("paths, y_true, y_pred and y_score must have the same length")
    rows = []
    for path, t, p, s in zip(paths, y_true, y_pred, y_score):
        if int(t) == int(p):
            continue
        s = float(s)
        rows.append({
            "path": str(path),
            "true": labels[int(t)],
            "pred": labels[int(p)],
            "fake_proba": round(s, 6),
            "confidence": round(s if int(p) == 1 else 1.0 - s, 6),
        })
    rows.sort(key=lambda r: r["confidence"], reverse=True)
    return rows


def save_errors_csv(rows: list, path: str) -> None:
    """Write ``misclassified_rows`` output to CSV, creating the parent folder if needed."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fields = ["path", "true", "pred", "fake_proba", "confidence"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def collect_predictions(model: torch.nn.Module, loader: DataLoader, device: str = "cpu",
                        return_scores: bool = False):
    """Run the model over a loader and return (y_true, y_pred) as numpy arrays.

    With ``return_scores=True`` it also returns the softmax probability of class 1 ("fake")
    for each sample, which is what ROC-AUC needs: (y_true, y_pred, y_score).
    """
    y_true, y_pred, y_score = [], [], []
    for mel, mfcc, label in loader:
        logits = model(mel.to(device), mfcc.to(device))
        y_pred.append(logits.argmax(dim=1).cpu().numpy())
        y_score.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        y_true.append(label.numpy())
    if not y_true:
        empty = (np.array([], dtype=np.int64), np.array([], dtype=np.int64))
        return empty + (np.array([], dtype=np.float64),) if return_scores else empty
    out = (np.concatenate(y_true), np.concatenate(y_pred))
    return out + (np.concatenate(y_score),) if return_scores else out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a VoiceGuard checkpoint on a labelled folder.")
    parser.add_argument("--data-dir", type=str, required=True, help="Folder with real/ and fake/ subfolders")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/voiceguard.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", type=str, default=None, help="Optionally save metrics as JSON")
    parser.add_argument("--roc-plot", type=str, default=None,
                        help="Optionally save the ROC curve as an image, e.g. roc.png")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Decision threshold on the fake probability for the confusion matrix and "
                             "precision/recall/F1 (e.g. the EER threshold). Default: argmax")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N",
                        help="Report 95%% bootstrap confidence intervals for ROC-AUC and EER "
                             "using N resamples of the test set (e.g. 1000). Default: off")
    parser.add_argument("--errors-csv", type=str, default=None,
                        help="Save misclassified files (path, true, pred, fake probability) to CSV, "
                             "most confident mistakes first, for error analysis")
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap 0 veya pozitif olmalı")
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold 0 ile 1 arasında olmalı")

    from dataset import VoiceDataset  # imported here so the metric helpers stay lightweight

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = VoiceDataset(args.data_dir)
    if len(dataset) == 0:
        raise SystemExit(f"No .wav files found under {args.data_dir}/real or {args.data_dir}/fake")

    model = load_model(args.checkpoint, device=device)
    loader = DataLoader(dataset, batch_size=args.batch_size)
    y_true, y_pred, y_score = collect_predictions(model, loader, device, return_scores=True)
    if args.threshold is not None:
        y_pred = apply_threshold(y_score, args.threshold)

    cm = confusion_matrix(y_true, y_pred, num_classes=len(LABELS))
    metrics = classification_metrics(cm, LABELS)
    metrics["confusion_matrix"] = cm.tolist()
    metrics["decision_threshold"] = args.threshold  # None = argmax
    # ROC-AUC needs both classes in the test set; otherwise it is undefined.
    both_classes = len(set(y_true.tolist())) == 2
    metrics["roc_auc"] = roc_auc(y_true, y_score) if both_classes else None
    metrics["eer"], metrics["eer_threshold"] = equal_error_rate(y_true, y_score) if both_classes else (None, None)
    metrics["brier_score"] = brier_score(y_true, y_score)
    metrics["ece"] = expected_calibration_error(y_true, y_score)
    metrics["roc_auc_ci95"] = metrics["eer_ci95"] = None
    if args.bootstrap and both_classes:
        metrics["roc_auc_ci95"] = list(bootstrap_ci(y_true, y_score, roc_auc, n_resamples=args.bootstrap))
        metrics["eer_ci95"] = list(bootstrap_ci(y_true, y_score, lambda t, s: equal_error_rate(t, s)[0],
                                                n_resamples=args.bootstrap))

    print(f"Örnek sayısı: {len(y_true)}")
    print("Karar: " + ("argmax" if args.threshold is None else f"fake olasılığı >= {args.threshold:.4f}"))
    print(format_confusion_matrix(cm, LABELS))
    print(f"\naccuracy: {metrics['accuracy']:.4f}  macro_f1: {metrics['macro_f1']:.4f}")
    print(f"brier_score: {metrics['brier_score']:.4f}  ece (10 bin): {metrics['ece']:.4f}")
    if metrics["roc_auc"] is None:
        print("roc_auc: tanımsız (test setinde iki sınıf da olmalı)")
    else:
        print(f"roc_auc (fake = pozitif): {metrics['roc_auc']:.4f}")
        print(f"eer: {metrics['eer']:.4f}  (eşik: fake olasılığı >= {metrics['eer_threshold']:.4f})")
        if metrics["roc_auc_ci95"] is not None:
            lo, hi = metrics["roc_auc_ci95"]
            elo, ehi = metrics["eer_ci95"]
            print(f"%95 bootstrap GA ({args.bootstrap} örnekleme): roc_auc [{lo:.4f}, {hi:.4f}]  "
                  f"eer [{elo:.4f}, {ehi:.4f}]")
    for name, m in metrics["per_class"].items():
        print(f"{name:>5}  precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
              f"f1={m['f1']:.4f}  support={m['support']}")

    if args.roc_plot:
        if metrics["roc_auc"] is None:
            print("ROC grafiği atlandı: test setinde iki sınıf da olmalı")
        else:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            save_roc_plot(fpr, tpr, metrics["roc_auc"], args.roc_plot)
            print(f"ROC grafiği kaydedildi: {args.roc_plot}")

    if args.errors_csv:
        paths = [str(p) for p, _ in dataset.samples]  # loader is not shuffled, so order matches
        rows = misclassified_rows(paths, y_true, y_pred, y_score)
        save_errors_csv(rows, args.errors_csv)
        print(f"Yanlış sınıflanan {len(rows)} dosya kaydedildi: {args.errors_csv}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrikler kaydedildi: {args.output_json}")


if __name__ == "__main__":
    main()
