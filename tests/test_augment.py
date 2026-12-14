"""Tests for waveform augmentation."""
import numpy as np
import pytest

from augment import add_noise, augment_waveform, random_gain, time_shift


def _tone(n: int = 16000) -> np.ndarray:
    t = np.arange(n) / 16000
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32")


def test_augment_keeps_shape_and_dtype():
    y = _tone()
    out = augment_waveform(y, rng=np.random.default_rng(0), p=1.0)
    assert out.shape == y.shape
    assert out.dtype == np.float32
    assert not np.allclose(out, y)


def test_p_zero_is_identity():
    y = _tone()
    out = augment_waveform(y, rng=np.random.default_rng(0), p=0.0)
    np.testing.assert_array_equal(out, y)


def test_same_seed_is_reproducible():
    y = _tone()
    a = augment_waveform(y, rng=np.random.default_rng(7), p=1.0)
    b = augment_waveform(y, rng=np.random.default_rng(7), p=1.0)
    np.testing.assert_array_equal(a, b)


def test_add_noise_matches_target_snr():
    y = _tone(160000)
    out = add_noise(y, np.random.default_rng(0), snr_db=20.0)
    noise = out - y
    snr = 10 * np.log10(np.mean(y ** 2) / np.mean(noise ** 2))
    assert snr == pytest.approx(20.0, abs=0.5)


def test_add_noise_on_silence_returns_silence():
    y = np.zeros(1000, dtype="float32")
    np.testing.assert_array_equal(add_noise(y, np.random.default_rng(0), 20.0), y)


def test_gain_and_shift_preserve_length():
    y = _tone()
    rng = np.random.default_rng(1)
    assert random_gain(y, rng).shape == y.shape
    assert time_shift(y, rng).shape == y.shape


def test_invalid_probability_raises():
    with pytest.raises(ValueError):
        augment_waveform(_tone(), p=1.5)
