"""Tests for the audio preprocessing pipeline (preprocessing.py)."""
import numpy as np
import pytest
import soundfile as sf

from preprocessing import (
    DURATION,
    HOP_LENGTH,
    N_MELS,
    SAMPLE_RATE,
    audio_to_melspectrogram,
    extract_mfcc_stats,
    load_audio,
    process_file,
)

TARGET_LEN = SAMPLE_RATE * DURATION
EXPECTED_FRAMES = TARGET_LEN // HOP_LENGTH + 1


def _write_sine(path, seconds: float, sr: int = SAMPLE_RATE, freq: float = 440.0) -> str:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    sf.write(str(path), 0.5 * np.sin(2 * np.pi * freq * t), sr)
    return str(path)


@pytest.mark.parametrize("seconds", [1.0, 4.0, 6.5])
def test_load_audio_fixed_length(tmp_path, seconds):
    """Short clips are zero-padded and long clips are cropped to DURATION seconds."""
    y = load_audio(_write_sine(tmp_path / "tone.wav", seconds))
    assert y.shape == (TARGET_LEN,)


def test_load_audio_resamples_to_16k(tmp_path):
    y = load_audio(_write_sine(tmp_path / "tone_44k.wav", 2.0, sr=44100))
    assert y.shape == (TARGET_LEN,)


def test_melspectrogram_shape_and_range():
    y = 0.5 * np.sin(2 * np.pi * 440 * np.arange(TARGET_LEN) / SAMPLE_RATE)
    mel = audio_to_melspectrogram(y.astype("float32"))
    assert mel.shape == (N_MELS, EXPECTED_FRAMES)
    assert mel.dtype == np.float32
    assert mel.min() >= 0.0 and mel.max() <= 1.0


def test_melspectrogram_silence_is_finite():
    """All-zero input must not produce NaNs thanks to the epsilon in normalization."""
    mel = audio_to_melspectrogram(np.zeros(TARGET_LEN, dtype="float32"))
    assert np.isfinite(mel).all()


def test_mfcc_stats_vector():
    y = np.random.default_rng(0).standard_normal(TARGET_LEN).astype("float32")
    stats = extract_mfcc_stats(y)
    assert stats.shape == (40,)  # 20 means + 20 variances
    assert stats.dtype == np.float32
    assert (stats[20:] >= 0).all()  # variances are non-negative


def test_process_file_end_to_end(tmp_path):
    mel, mfcc = process_file(_write_sine(tmp_path / "tone.wav", 3.0))
    assert mel.shape == (N_MELS, EXPECTED_FRAMES)
    assert mfcc.shape == (40,)
