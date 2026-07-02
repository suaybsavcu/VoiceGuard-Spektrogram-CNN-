"""VoiceGuard - CNN + MFCC füzyon modeli (PyTorch)."""
import torch
import torch.nn as nn


class VoiceGuardNet(nn.Module):
    def __init__(self, mfcc_dim: int = 40, num_classes: int = 2):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.conv_out_dim = 64 * 4 * 4

        self.mfcc_branch = nn.Sequential(
            nn.Linear(mfcc_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.conv_out_dim + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, mel, mfcc):
        x = self.conv(mel)
        x = x.view(x.size(0), -1)

        m = self.mfcc_branch(mfcc)

        fused = torch.cat([x, m], dim=1)
        return self.classifier(fused)


if __name__ == "__main__":
    model = VoiceGuardNet(mfcc_dim=40)
    dummy_mel = torch.randn(2, 1, 128, 126)
    dummy_mfcc = torch.randn(2, 40)
    out = model(dummy_mel, dummy_mfcc)
    print("Çıktı shape:", out.shape)  # (2, 2)
