"""Tests for the FastAPI service in main.py (model is stubbed, no checkpoint needed)."""
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import main


class _StubModel:
    """Placeholder; ``predict`` is monkeypatched so the model is never called."""


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("VOICEGUARD_THRESHOLD", raising=False)
    monkeypatch.setattr(main, "model", _StubModel())
    calls = {}

    def fake_predict(path, model, device="cpu", threshold=None):
        calls["threshold"] = threshold
        return {"label": "fake", "confidence": 0.7, "probabilities": {"real": 0.3, "fake": 0.7}}

    monkeypatch.setattr(main, "predict", fake_predict)
    return TestClient(main.app), calls


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    return buf.getvalue()


def test_predict_uses_query_threshold(client):
    c, calls = client
    resp = c.post("/predict?threshold=0.42", files={"file": ("a.wav", _wav_bytes())})
    assert resp.status_code == 200
    assert resp.json()["threshold"] == 0.42
    assert calls["threshold"] == 0.42


def test_predict_falls_back_to_env_threshold(client, monkeypatch):
    c, calls = client
    monkeypatch.setenv("VOICEGUARD_THRESHOLD", "0.3")
    resp = c.post("/predict", files={"file": ("a.wav", _wav_bytes())})
    assert resp.status_code == 200
    assert calls["threshold"] == 0.3


def test_predict_without_threshold_uses_argmax(client):
    c, calls = client
    resp = c.post("/predict", files={"file": ("a.wav", _wav_bytes())})
    assert resp.status_code == 200
    assert calls["threshold"] is None


def test_out_of_range_threshold_is_rejected(client):
    c, _ = client
    resp = c.post("/predict?threshold=1.5", files={"file": ("a.wav", _wav_bytes())})
    assert resp.status_code == 422


def test_unsupported_extension_is_rejected(client):
    c, _ = client
    resp = c.post("/predict", files={"file": ("a.txt", b"hello")})
    assert resp.status_code == 400


def test_corrupt_audio_returns_422(monkeypatch):
    monkeypatch.delenv("VOICEGUARD_THRESHOLD", raising=False)
    monkeypatch.setattr(main, "model", _StubModel())

    def broken_predict(*args, **kwargs):
        raise RuntimeError("cannot decode")

    monkeypatch.setattr(main, "predict", broken_predict)
    resp = TestClient(main.app).post("/predict", files={"file": ("a.wav", b"not audio")})
    assert resp.status_code == 422


def test_missing_model_returns_503(monkeypatch):
    monkeypatch.setattr(main, "model", None)
    resp = TestClient(main.app).post("/predict", files={"file": ("a.wav", _wav_bytes())})
    assert resp.status_code == 503


def test_invalid_env_threshold_raises(monkeypatch):
    monkeypatch.setenv("VOICEGUARD_THRESHOLD", "2")
    with pytest.raises(ValueError):
        main.default_threshold()
