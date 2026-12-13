"""VoiceGuard - Ses dosyaları için çıkarım (inference).

Kullanım:
    python infer.py ornek.wav
    python infer.py a.wav b.flac --checkpoint checkpoints/voiceguard.pt --json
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


def predict(file_path: str, model: VoiceGuardNet, device: str = "cpu") -> dict:
    """Return the predicted label, its confidence and both class probabilities."""
    mel, mfcc_stats = process_file(file_path)
    mel_tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
    mfcc_tensor = torch.tensor(mfcc_stats).unsqueeze(0).to(device)       # (1, 40)

    with torch.no_grad():
        logits = model(mel_tensor, mfcc_tensor)
        probs = F.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs))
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
    return parser.parse_args(argv)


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
        result = predict(path, model, device=args.device)
        results.append({"file": path, **result})
        if not args.json:
            print(f"{path}: {result['label']} (güven: {result['confidence']:.2%})")

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
