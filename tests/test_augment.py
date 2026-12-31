"""Tests for waveform augmentation."""
import numpy as np
import pytest

from augment import (
    add_noise,
    augment_waveform,
    pitch_shift,
    random_gain,
    speed_perturb,
    time_shift,
)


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


def _dominant_freq(y: np.ndarray, sr: int = 16000) -> float:
    spectrum = np.abs(np.fft.rfft(y))
    return float(np.fft.rfftfreq(len(y), 1 / sr)[np.argmax(spectrum)])


def test_speed_perturb_preserves_length_and_dtype():
    y = _tone()
    for seed in range(5):
        out = speed_perturb(y, np.random.default_rng(seed))
        assert out.shape == y.shape
        assert out.dtype == np.float32


def test_speed_up_raises_pitch():
    y = _tone()
    out = speed_perturb(y, np.random.default_rng(0), min_rate=1.1, max_rate=1.1)
    # Faster playback: 440 Hz tone moves to ~484 Hz, tail is zero-padded.
    assert _dominant_freq(out[:14000]) == pytest.approx(484, abs=5)
    assert np.all(out[-1000:] == 0)


def test_slow_down_lowers_pitch():
    y = _tone()
    out = speed_perturb(y, np.random.default_rng(0), min_rate=0.9, max_rate=0.9)
    assert _dominant_freq(out) == pytest.approx(396, abs=5)


def test_speed_rate_one_is_identity():
    y = _tone()
    out = speed_perturb(y, np.random.default_rng(0), min_rate=1.0, max_rate=1.0)
    np.testing.assert_allclose(out, y, atol=1e-6)


def test_speed_perturb_invalid_range_raises():
    with pytest.raises(ValueError):
        speed_perturb(_tone(), np.random.default_rng(0), min_rate=1.2, max_rate=1.0)


class _MaxRng:
    """Stand-in RNG whose uniform() always returns the upper bound."""

    def uniform(self, low, high):
        return high


def test_pitch_shift_keeps_length_and_moves_pitch():
    y = _tone()
    out = pitch_shift(y, np.random.default_rng(0), max_semitones=2.0)
    assert out.shape == y.shape
    assert out.dtype == np.float32
    # Force +2 semitones: 440 Hz -> ~494 Hz, and the tail is not zero-padded.
    up = pitch_shift(y, _MaxRng(), max_semitones=2.0)
    assert _dominant_freq(up[2000:14000]) == pytest.approx(493.9, abs=8)
    assert np.abs(up[-1000:]).max() > 0.1


def test_pitch_shift_zero_is_identity_and_negative_raises():
    y = _tone()
    np.testing.assert_array_equal(pitch_shift(y, np.random.default_rng(0), max_semitones=0.0), y)
    with pytest.raises(ValueError):
        pitch_shift(y, np.random.default_rng(0), max_semitones=-1.0)


def _mel(n_mels: int = 128, frames: int = 126) -> np.ndarray:
    return np.random.default_rng(1).uniform(0.1, 1.0, size=(n_mels, frames)).astype("float32")


def test_spec_augment_masks_bands_and_keeps_shape():
    from augment import spec_augment

    mel = _mel()
    out = spec_augment(mel, rng=np.random.default_rng(3), n_freq_masks=1, max_freq_width=10,
                       n_time_masks=1, max_time_width=10)
    assert out.shape == mel.shape and out.dtype == mel.dtype
    # Input values are > 0, so every zero comes from a mask.
    masked_rows = np.where((out == 0).all(axis=1))[0]
    masked_cols = np.where((out == 0).all(axis=0))[0]
    assert len(masked_rows) <= 10 and len(masked_cols) <= 10
    # Masks are contiguous bands.
    for idx in (masked_rows, masked_cols):
        if len(idx):
            assert idx.max() - idx.min() + 1 == len(idx)
    # Input is not modified in place.
    assert (mel > 0).all()


def test_spec_augment_zero_masks_is_identity_and_widths_are_clipped():
    from augment import spec_augment

    mel = _mel(8, 5)
    same = spec_augment(mel, rng=np.random.default_rng(0), n_freq_masks=0, n_time_masks=0)
    np.testing.assert_array_equal(same, mel)
    out = spec_augment(mel, rng=np.random.default_rng(0), max_freq_width=100, max_time_width=100)
    assert out.shape == mel.shape


def test_spec_augment_rejects_bad_input():
    from augment import spec_augment

    with pytest.raises(ValueError):
        spec_augment(np.zeros((1, 8, 5), dtype="float32"))
    with pytest.raises(ValueError):
        spec_augment(_mel(), max_time_width=-1)
