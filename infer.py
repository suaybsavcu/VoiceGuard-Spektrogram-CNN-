"""VoiceGuard - Ses dosyaları için çıkarım (inference).

Kullanım:
    python infer.py ornek.wav
    python infer.py a.wav b.flac --checkpoint checkpoints/voiceguard.pt --json
    python infer.py ornek.wav --threshold 0.42   # evaluate.py'nin raporladığı EER eşiği
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F

from model import VoiceGuardNet
from preprocessing import process_file

LABELS = {0: "real", 1: "fake"}


def load_model(checkpoint_path: str, device: str = "cpu") -> VoiceGuardNet:
    """Load VoiceGuardNet weights from ``checkpoint_path`` in eval mode."""
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(
            f"Checkpoint bulunamadı: {checkpoint_path} (önce train.py ile model eğitin)"
        )
    model = VoiceGuardNet(mfcc_dim=40)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def decide_label(fake_prob: float, threshold: Optional[float] = None) -> int:
    """Return the class index for a given fake-class probability.

    With ``threshold=None`` this is the argmax decision (fake if ``fake_prob > 0.5``).
    Otherwise the sample is labelled fake when ``fake_prob >= threshold``, matching the
    ``score >= threshold`` convention used by ``evaluate.py`` for ROC and EER.
    """
    if threshold is None:
        return 1 if fake_prob > 0.5 else 0
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    return 1 if fake_prob >= threshold else 0


def predict(
    file_path: str,
    model: VoiceGuardNet,
    device: str = "cpu",
    threshold: Optional[float] = None,
) -> dict:
    """Return the predicted label, its confidence and both class probabilities.

    ``threshold`` is an optional decision threshold on the fake probability
    (for example the EER threshold printed by ``evaluate.py``).
    """
    mel, mfcc_stats = process_file(file_path)
    mel_tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
    mfcc_tensor = torch.tensor(mfcc_stats).unsqueeze(0).to(device)       # (1, 40)

    with torch.no_grad():
        logits = model(mel_tensor, mfcc_tensor)
        probs = F.softmax(logits, dim=1)[0]

    pred_idx = decide_label(float(probs[1]), threshold)
    return {
        "label": LABELS[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {LABELS[i]: float(probs[i]) for i in range(len(LABELS))},
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VoiceGuard: ses dosyası gerçek mi deepfake mi?")
    parser.add_argument("files", nargs="+", help="Tahmin edilecek ses dosyaları (.wav, .mp3, .flac)")
    parser.add_argument("--checkpoint", default="checkpoints/voiceguard.pt", help="Model ağırlık dosyası")
    parser.add_argument("--device", default="cpu", help="cpu veya cuda")
    parser.add_argument("--json", action="store_true", help="Sonuçları JSON olarak yazdır")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Fake olasılığı için karar eşiği (0-1). Verilmezse argmax kullanılır; "
        "evaluate.py'nin raporladığı EER eşiği burada kullanılabilir.",
    )
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold 0 ile 1 arasında olmalı")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point. Returns 0 on success, 1 if any file could not be processed."""
    args = parse_args(argv)
    try:
        model = load_model(args.checkpoint, device=args.device)
    except FileNotFoundError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    results, failed = [], False
    for path in args.files:
        if not Path(path).is_file():
            print(f"Hata: dosya bulunamadı: {path}", file=sys.stderr)
            failed = True
            continue
        result = predict(path, model, device=args.device, threshold=args.threshold)
        results.append({"file": path, **result})
        if not args.json:
            print(f"{path}: {result['label']} (güven: {result['confidence']:.2%})")

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
