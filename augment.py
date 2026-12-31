"""VoiceGuard - Waveform-level data augmentation for training.

Augmentations are applied to the raw 16 kHz waveform *before* feature
extraction, so the mel-spectrogram and MFCC branches see the same perturbed
signal. They are only meant for the training split; validation and test
audio stay untouched.
"""
from typing import Optional

import librosa
import numpy as np


def add_noise(y: np.ndarray, rng: np.random.Generator, snr_db: float) -> np.ndarray:
    """Add white Gaussian noise at the given signal-to-noise ratio (dB)."""
    signal_power = float(np.mean(y ** 2))
    if signal_power == 0.0:
        return y.copy()
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape)
    return (y + noise).astype(y.dtype)


def random_gain(y: np.ndarray, rng: np.random.Generator, max_db: float = 6.0) -> np.ndarray:
    """Scale the waveform by a random gain in [-max_db, +max_db] dB."""
    gain_db = rng.uniform(-max_db, max_db)
    return (y * (10 ** (gain_db / 20))).astype(y.dtype)


def time_shift(y: np.ndarray, rng: np.random.Generator, max_fraction: float = 0.1) -> np.ndarray:
    """Circularly shift the waveform by up to ``max_fraction`` of its length."""
    max_shift = int(len(y) * max_fraction)
    if max_shift == 0:
        return y.copy()
    shift = int(rng.integers(-max_shift, max_shift + 1))
    return np.roll(y, shift)


def speed_perturb(
    y: np.ndarray,
    rng: np.random.Generator,
    min_rate: float = 0.9,
    max_rate: float = 1.1,
) -> np.ndarray:
    """Change playback speed by a random factor in [min_rate, max_rate].

    The waveform is resampled with linear interpolation, so speed and pitch
    change together (like playing a tape faster or slower). The result is
    cropped or zero-padded back to the input length so clip duration stays
    fixed for feature extraction.
    """
    if not 0.0 < min_rate <= max_rate:
        raise ValueError(f"need 0 < min_rate <= max_rate, got {min_rate}, {max_rate}")
    n = len(y)
    if n < 2:
        return y.copy()
    rate = float(rng.uniform(min_rate, max_rate))
    new_len = max(2, int(round(n / rate)))
    # Sample the original signal at new_len evenly spaced positions.
    positions = np.linspace(0, n - 1, new_len)
    out = np.interp(positions, np.arange(n), y)
    if new_len >= n:
        out = out[:n]
    else:
        out = np.pad(out, (0, n - new_len))
    return out.astype(y.dtype)


def pitch_shift(
    y: np.ndarray,
    rng: np.random.Generator,
    sr: int = 16000,
    max_semitones: float = 2.0,
) -> np.ndarray:
    """Shift pitch by a random amount in [-max_semitones, +max_semitones].

    Unlike ``speed_perturb``, duration and speaking rate stay the same: only
    the pitch moves (librosa time-stretch + resample). Useful so the model
    does not learn a speaker's pitch as a real/fake cue.
    """
    if max_semitones < 0:
        raise ValueError(f"max_semitones must be >= 0, got {max_semitones}")
    if len(y) < 2 or max_semitones == 0:
        return y.copy()
    steps = float(rng.uniform(-max_semitones, max_semitones))
    out = librosa.effects.pitch_shift(y.astype("float32"), sr=sr, n_steps=steps)
    # librosa keeps the length, but guard against off-by-one rounding.
    out = librosa.util.fix_length(out, size=len(y))
    return out.astype(y.dtype)


def augment_waveform(
    y: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    p: float = 0.5,
    snr_range: tuple = (15.0, 35.0),
) -> np.ndarray:
    """Randomly apply speed, pitch, noise, gain and time shift, each with probability ``p``.

    The output always has the same length and dtype as the input, so it can be
    fed straight into ``audio_to_melspectrogram`` / ``extract_mfcc_stats``.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    rng = rng if rng is not None else np.random.default_rng()
    out = y.astype("float32", copy=True)
    if rng.random() < p:
        out = speed_perturb(out, rng)
    if rng.random() < p:
        out = pitch_shift(out, rng)
    if rng.random() < p:
        out = add_noise(out, rng, snr_db=float(rng.uniform(*snr_range)))
    if rng.random() < p:
        out = random_gain(out, rng)
    if rng.random() < p:
        out = time_shift(out, rng)
    return out


def spec_augment(
    mel: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    n_freq_masks: int = 2,
    max_freq_width: int = 16,
    n_time_masks: int = 2,
    max_time_width: int = 20,
    fill_value: float = 0.0,
) -> np.ndarray:
    """SpecAugment-style frequency and time masking on a (n_mels, time) spectrogram.

    Each mask zeroes (``fill_value``) a random band of up to ``max_freq_width``
    mel bins or ``max_time_width`` frames. Unlike the waveform augmentations,
    this works on the feature the CNN sees, so the model cannot rely on a
    single narrow frequency band (a common shortcut on deepfake data, e.g.
    vocoder artifacts in one band). Only the mel branch is masked; the MFCC
    statistics stay untouched. Widths are clipped to the spectrogram size.
    """
    if mel.ndim != 2:
        raise ValueError(f"expected a 2D (n_mels, time) array, got shape {mel.shape}")
    for name, value in [("n_freq_masks", n_freq_masks), ("max_freq_width", max_freq_width),
                        ("n_time_masks", n_time_masks), ("max_time_width", max_time_width)]:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    rng = rng if rng is not None else np.random.default_rng()
    out = mel.copy()
    n_mels, n_frames = out.shape
    for _ in range(n_freq_masks):
        width = int(rng.integers(0, min(max_freq_width, n_mels) + 1))
        start = int(rng.integers(0, n_mels - width + 1))
        out[start:start + width, :] = fill_value
    for _ in range(n_time_masks):
        width = int(rng.integers(0, min(max_time_width, n_frames) + 1))
        start = int(rng.integers(0, n_frames - width + 1))
        out[:, start:start + width] = fill_value
    return out
