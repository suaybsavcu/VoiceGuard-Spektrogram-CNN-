"""VoiceGuard - Ses dosyaları için çıkarım (inference).

Kullanım:
    python infer.py ornek.wav
    python infer.py a.wav b.flac --checkpoint checkpoints/voiceguard.pt --json
    python infer.py ornek.wav --threshold 0.42   # evaluate.py'nin raporladığı EER eşiği
    python infer.py kayitlar/ --json             # klasördeki tüm ses dosyaları (alt klasörler dahil)
    python infer.py uzun_kayit.wav --segments    # tüm kaydı 4 sn'lik pencerelerde tahmin et
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from model import VoiceGuardNet
from preprocessing import DURATION, process_file, process_file_segments

LABELS = {0: "real", 1: "fake"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}


def expand_inputs(paths: List[str]) -> List[str]:
    """Expand folders into the audio files they contain (recursively, sorted).

    Plain file paths are kept as given, in order, so missing files are still reported
    by ``main``. A folder contributes every file whose extension (case-insensitive) is in
    ``AUDIO_EXTENSIONS``; an empty folder contributes nothing.
    """
    expanded: List[str] = []
    for path in paths:
        p = Path(path)
        if p.is_dir():
            expanded.extend(
                str(f) for f in sorted(p.rglob("*"))
                if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS
            )
        else:
            expanded.append(path)
    return expanded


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


def predict_segments(
    file_path: str,
    model: VoiceGuardNet,
    device: str = "cpu",
    threshold: Optional[float] = None,
    max_segments: int = 0,
) -> dict:
    """Predict a whole recording by scoring every ``DURATION``-second window.

    ``predict`` only sees the first window, so a long clip with a spliced-in fake part can
    be missed. Here all windows go through the model in one batch; the decision uses the
    mean fake probability (same ``decide_label`` rule), and the per-window probabilities
    plus their maximum are returned so a single suspicious window stays visible.
    """
    feats = process_file_segments(file_path, max_segments=max_segments)
    mel = torch.tensor(np.stack([m for m, _ in feats])).unsqueeze(1).to(device)    # (N,1,H,W)
    mfcc = torch.tensor(np.stack([f for _, f in feats])).to(device)                 # (N, 40)

    with torch.no_grad():
        probs = F.softmax(model(mel, mfcc), dim=1)

    fake = probs[:, 1].cpu().numpy()
    mean_fake = float(fake.mean())
    pred_idx = decide_label(mean_fake, threshold)
    mean_probs = {"real": 1.0 - mean_fake, "fake": mean_fake}
    return {
        "label": LABELS[pred_idx],
        "confidence": mean_probs[LABELS[pred_idx]],
        "probabilities": mean_probs,
        "segments": len(feats),
        "segment_seconds": DURATION,
        "segment_fake_probs": [float(p) for p in fake],
        "max_fake_prob": float(fake.max()),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VoiceGuard: ses dosyası gerçek mi deepfake mi?")
    parser.add_argument("files", nargs="+", help="Tahmin edilecek ses dosyaları (.wav, .mp3, .flac) veya bunları içeren klasörler")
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
    parser.add_argument(
        "--segments",
        action="store_true",
        help=f"Kaydın tamamını {DURATION} sn'lik pencerelere bölüp her birini tahmin et; karar "
        "ortalama fake olasılığıyla verilir (varsayılan: yalnızca ilk pencere).",
    )
    parser.add_argument(
        "--max-segments",
        type=int,
        default=0,
        metavar="N",
        help="--segments ile en fazla ilk N pencere (0 = hepsi)",
    )
    args = parser.parse_args(argv)
    if args.max_segments < 0:
        parser.error("--max-segments negatif olamaz")
    if args.max_segments and not args.segments:
        parser.error("--max-segments yalnızca --segments ile kullanılabilir")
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

    files = expand_inputs(args.files)
    if not files:
        print("Hata: verilen yollarda ses dosyası bulunamadı (.wav, .mp3, .flac)", file=sys.stderr)
        return 1

    results, failed = [], False
    for path in files:
        if not Path(path).is_file():
            print(f"Hata: dosya bulunamadı: {path}", file=sys.stderr)
            failed = True
            continue
        if args.segments:
            result = predict_segments(path, model, device=args.device, threshold=args.threshold,
                                      max_segments=args.max_segments)
        else:
            result = predict(path, model, device=args.device, threshold=args.threshold)
        results.append({"file": path, **result})
        if not args.json:
            line = f"{path}: {result['label']} (güven: {result['confidence']:.2%})"
            if args.segments:
                line += (f" [{result['segments']} pencere, en yüksek fake olasılığı: "
                         f"{result['max_fake_prob']:.2%}]")
            print(line)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
