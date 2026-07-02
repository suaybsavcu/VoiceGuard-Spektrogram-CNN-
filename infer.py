"""VoiceGuard - Tek dosya için çıkarım (inference)."""
import torch
import torch.nn.functional as F

from model import VoiceGuardNet
from preprocessing import process_file

LABELS = {0: "real", 1: "fake"}


def load_model(checkpoint_path: str, device: str = "cpu") -> VoiceGuardNet:
    model = VoiceGuardNet(mfcc_dim=40)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict(file_path: str, model: VoiceGuardNet, device: str = "cpu") -> dict:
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


if __name__ == "__main__":
    import sys
    model = load_model("checkpoints/voiceguard.pt")
    result = predict(sys.argv[1], model)
    print(result)
