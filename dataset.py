"""VoiceGuard - PyTorch Dataset sınıfı."""
from pathlib import Path

import torch
from torch.utils.data import Dataset

from augment import augment_waveform, spec_augment
from preprocessing import audio_to_melspectrogram, extract_mfcc_stats, load_audio


class VoiceDataset(Dataset):
    """
    Beklenen klasör yapısı:
        data_dir/real/*.wav
        data_dir/fake/*.wav

    Args:
        data_dir: root folder containing ``real/`` and ``fake/``.
        augment: if True, apply random waveform augmentation (speed, pitch, noise,
            gain, time shift) before feature extraction. Use only for training.
        spec_augment: if True, apply SpecAugment frequency/time masking to the
            mel-spectrogram (the MFCC vector is not masked). Use only for training.
    """

    def __init__(self, data_dir: str, augment: bool = False, spec_augment: bool = False):
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.spec_augment = spec_augment
        self.samples = []
        for label, folder in enumerate(["real", "fake"]):  # real=0, fake=1
            for f in sorted((self.data_dir / folder).glob("*.wav")):
                self.samples.append((f, label))

    def __len__(self):
        return len(self.samples)

    @property
    def labels(self) -> list:
        """Class label of every sample (0 = real, 1 = fake), without loading audio."""
        return [label for _, label in self.samples]

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        y = load_audio(str(path))
        if self.augment:
            y = augment_waveform(y)
        mel = audio_to_melspectrogram(y)
        mfcc_stats = extract_mfcc_stats(y)
        if self.spec_augment:
            mel = spec_augment(mel)
        mel_tensor = torch.tensor(mel).unsqueeze(0)  # (1, n_mels, time)
        mfcc_tensor = torch.tensor(mfcc_stats)
        return mel_tensor, mfcc_tensor, torch.tensor(label, dtype=torch.long)


if __name__ == "__main__":
    ds = VoiceDataset("data")
    print(f"Toplam örnek sayısı: {len(ds)}")
    if len(ds) > 0:
        mel, mfcc, label = ds[0]
        print("Mel shape:", mel.shape, "MFCC shape:", mfcc.shape, "Label:", label.item())
