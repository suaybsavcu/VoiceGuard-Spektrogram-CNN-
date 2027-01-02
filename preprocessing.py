"""VoiceGuard - Ses ön işleme: audio -> mel-spektrogram."""
import librosa
import numpy as np

SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
DURATION = 4  # saniye, sabit uzunluk için kırpma/doldurma


def load_audio(path: str, sr: int = SAMPLE_RATE, duration: int = DURATION):
    y, _ = librosa.load(path, sr=sr, duration=duration)
    target_len = sr * duration
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y


def audio_to_melspectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # 0-1 arasına normalize et
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_norm.astype("float32")


def extract_mfcc_stats(y: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = 20) -> np.ndarray:
    """MFCC ortalama + varyans -> modele ek özellik olarak verilecek küçük vektör."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.concatenate([mfcc.mean(axis=1), mfcc.var(axis=1)]).astype("float32")


def process_file(path: str):
    """Tam pipeline: dosya yolu -> (mel_spektrogram, mfcc_vektoru)"""
    y = load_audio(path)
    mel = audio_to_melspectrogram(y)
    mfcc_stats = extract_mfcc_stats(y)
    return mel, mfcc_stats


def split_segments(y: np.ndarray, sr: int = SAMPLE_RATE, duration: int = DURATION,
                   min_seconds: float = 1.0) -> list:
    """Split a full-length signal into consecutive fixed-length windows of ``duration`` seconds.

    The last window is zero-padded like ``load_audio``. A trailing piece shorter than
    ``min_seconds`` is dropped (it would be mostly padding), unless it is the only piece,
    so even a very short clip yields exactly one window.
    """
    win = sr * duration
    if len(y) == 0:
        return [np.zeros(win, dtype=np.float32)]
    segments = []
    for start in range(0, len(y), win):
        piece = y[start:start + win]
        if segments and len(piece) < min_seconds * sr:
            break
        if len(piece) < win:
            piece = np.pad(piece, (0, win - len(piece)))
        segments.append(piece.astype(np.float32))
    return segments


def process_file_segments(path: str, max_segments: int = 0):
    """Like ``process_file`` but for the whole recording, not only its first ``DURATION`` seconds.

    Returns a list of (mel_spektrogram, mfcc_vektoru) pairs, one per ``DURATION``-second
    window (see ``split_segments``). ``max_segments > 0`` keeps only the first N windows.
    """
    y, _ = librosa.load(path, sr=SAMPLE_RATE)
    segments = split_segments(y)
    if max_segments > 0:
        segments = segments[:max_segments]
    return [(audio_to_melspectrogram(seg), extract_mfcc_stats(seg)) for seg in segments]


if __name__ == "__main__":
    import sys
    mel, mfcc = process_file(sys.argv[1])
    print("Mel-spektrogram shape:", mel.shape)
    print("MFCC istatistik vektor boyutu:", mfcc.shape)
