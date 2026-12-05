"""Tests for VoiceGuardNet and the inference helpers (model.py, infer.py)."""
import numpy as np
import soundfile as sf
import torch

from infer import LABELS, load_model, predict
from model import VoiceGuardNet
from preprocessing import SAMPLE_RATE


def test_forward_output_shape():
    model = VoiceGuardNet(mfcc_dim=40).eval()
    out = model(torch.randn(3, 1, 128, 126), torch.randn(3, 40))
    assert out.shape == (3, 2)


def test_forward_accepts_variable_time_length():
    """AdaptiveAvgPool2d should make the CNN branch independent of clip length."""
    model = VoiceGuardNet(mfcc_dim=40).eval()
    with torch.no_grad():
        for frames in (32, 126, 300):
            assert model(torch.randn(1, 1, 128, frames), torch.randn(1, 40)).shape == (1, 2)


def test_backward_pass_updates_weights():
    torch.manual_seed(0)
    model = VoiceGuardNet(mfcc_dim=40)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.classifier[-1].weight.detach().clone()
    loss = torch.nn.functional.cross_entropy(
        model(torch.randn(4, 1, 128, 126), torch.randn(4, 40)), torch.tensor([0, 1, 0, 1])
    )
    loss.backward()
    opt.step()
    assert not torch.equal(before, model.classifier[-1].weight)


def test_predict_returns_valid_probabilities(tmp_path):
    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    model = load_model(str(ckpt))

    wav = tmp_path / "tone.wav"
    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    sf.write(str(wav), 0.5 * np.sin(2 * np.pi * 220 * t), SAMPLE_RATE)

    result = predict(str(wav), model)
    assert result["label"] in LABELS.values()
    assert set(result["probabilities"]) == set(LABELS.values())
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert result["confidence"] == max(result["probabilities"].values())
