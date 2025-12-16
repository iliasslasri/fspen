import torch
import torch.nn as nn


class FeatureSplit(nn.Module):
    """Feature Split Module."""

    def __init__(self):
        """Initializes the FeatureSplit module."""
        super().__init__()
        self.conv = nn.Conv1d(16, 32, kernel_size=1, stride=1, padding=0)
        self.fc = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 64)
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor):
        """Forward pass of the FeatureSplit module."""
        x = self.conv(x)
        x = x.transpose(1, 2)  # (B, L, C)
        x = self.fc(x)
        x = x.transpose(1, 2)  # (B, C, L)
        x = self.elu(x)
        x = self.fc2(x)
        return x
