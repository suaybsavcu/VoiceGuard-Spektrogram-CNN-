"""VoiceGuard - PyTorch Dataset sınıfı."""
from pathlib import Path

import torch
from torch.utils.data import Dataset

from preprocessing import process_file


class VoiceDataset(Dataset):
    """
    Beklenen klasör yapısı:
        data_dir/real/*.wav
        data_dir/fake/*.wav
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.samples = []
        for label, folder in enumerate(["real", "fake"]):  # real=0, fake=1
            for f in (self.data_dir / folder).glob("*.wav"):
                self.samples.append((f, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        mel, mfcc_stats = process_file(str(path))
        mel_tensor = torch.tensor(mel).unsqueeze(0)  # (1, n_mels, time)
        mfcc_tensor = torch.tensor(mfcc_stats)
        return mel_tensor, mfcc_tensor, torch.tensor(label, dtype=torch.long)


if __name__ == "__main__":
    ds = VoiceDataset("data")
    print(f"Toplam örnek sayısı: {len(ds)}")
    if len(ds) > 0:
        mel, mfcc, label = ds[0]
        print("Mel shape:", mel.shape, "MFCC shape:", mfcc.shape, "Label:", label.item())
