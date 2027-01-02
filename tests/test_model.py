"""Tests for VoiceGuardNet and the inference helpers (model.py, infer.py)."""
import numpy as np
import soundfile as sf
import torch

import json

import pytest

from infer import LABELS, decide_label, expand_inputs, load_model, main, predict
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


def _write_tone(path, seconds=1):
    t = np.arange(SAMPLE_RATE * seconds) / SAMPLE_RATE
    sf.write(str(path), 0.5 * np.sin(2 * np.pi * 220 * t), SAMPLE_RATE)


def test_load_model_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "yok.pt"))


def test_cli_json_output_for_multiple_files(tmp_path, capsys):
    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    files = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for f in files:
        _write_tone(f)

    code = main([str(f) for f in files] + ["--checkpoint", str(ckpt), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert [r["file"] for r in out] == [str(f) for f in files]
    assert all(r["label"] in LABELS.values() for r in out)


def test_cli_returns_error_code_for_missing_inputs(tmp_path, capsys):
    assert main([str(tmp_path / "x.wav"), "--checkpoint", str(tmp_path / "yok.pt")]) == 1

    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    assert main([str(tmp_path / "x.wav"), "--checkpoint", str(ckpt)]) == 1
    assert "dosya bulunamadı" in capsys.readouterr().err


def test_decide_label_default_is_argmax():
    assert decide_label(0.7) == 1
    assert decide_label(0.3) == 0


def test_decide_label_uses_threshold_inclusively():
    assert decide_label(0.42, threshold=0.42) == 1
    assert decide_label(0.41, threshold=0.42) == 0
    with pytest.raises(ValueError):
        decide_label(0.5, threshold=1.5)


def test_predict_threshold_overrides_argmax(tmp_path):
    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    model = load_model(str(ckpt))
    wav = tmp_path / "tone.wav"
    _write_tone(wav)

    always_fake = predict(str(wav), model, threshold=0.0)
    assert always_fake["label"] == "fake"
    assert always_fake["confidence"] == always_fake["probabilities"]["fake"]


def test_cli_rejects_out_of_range_threshold(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "a.wav"), "--threshold", "2"])


def test_expand_inputs_walks_folders_and_keeps_files(tmp_path):
    (tmp_path / "rec" / "sub").mkdir(parents=True)
    for name in ["rec/b.wav", "rec/a.FLAC", "rec/sub/c.mp3", "rec/notes.txt"]:
        (tmp_path / name).write_bytes(b"")
    single = str(tmp_path / "x.wav")  # missing file stays so main can report it

    out = expand_inputs([single, str(tmp_path / "rec")])
    assert out == [
        single,
        str(tmp_path / "rec" / "a.FLAC"),
        str(tmp_path / "rec" / "b.wav"),
        str(tmp_path / "rec" / "sub" / "c.mp3"),
    ]


def test_cli_accepts_folder(tmp_path, capsys):
    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    folder = tmp_path / "rec"
    folder.mkdir()
    _write_tone(folder / "a.wav")
    _write_tone(folder / "b.wav")

    assert main([str(folder), "--checkpoint", str(ckpt), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["file"] for r in out] == [str(folder / "a.wav"), str(folder / "b.wav")]


def test_cli_fails_for_folder_without_audio(tmp_path, capsys):
    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty"), "--checkpoint", str(ckpt)]) == 1
    assert "ses dosyası bulunamadı" in capsys.readouterr().err


def test_predict_segments_scores_every_window(tmp_path):
    from infer import predict_segments

    wav = tmp_path / "long.wav"
    _write_tone(wav, seconds=10)  # 4 + 4 + 2 sn -> 3 pencere
    model = VoiceGuardNet(mfcc_dim=40).eval()
    result = predict_segments(str(wav), model)
    assert result["segments"] == 3
    assert len(result["segment_fake_probs"]) == 3
    assert result["max_fake_prob"] == pytest.approx(max(result["segment_fake_probs"]))
    assert result["probabilities"]["fake"] == pytest.approx(np.mean(result["segment_fake_probs"]))
    assert result["label"] == LABELS[decide_label(result["probabilities"]["fake"])]

    capped = predict_segments(str(wav), model, max_segments=2)
    assert capped["segments"] == 2


def test_cli_segments_json_and_validation(tmp_path, capsys):
    ckpt = tmp_path / "voiceguard.pt"
    torch.save(VoiceGuardNet(mfcc_dim=40).state_dict(), ckpt)
    wav = tmp_path / "a.wav"
    _write_tone(wav, seconds=9)
    assert main([str(wav), "--checkpoint", str(ckpt), "--json", "--segments"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["segments"] == 3 and out[0]["segment_seconds"] == 4

    with pytest.raises(SystemExit):
        main([str(wav), "--checkpoint", str(ckpt), "--max-segments", "2"])
