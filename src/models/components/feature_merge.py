import torch
import torch.nn as nn


class FeatureMerge(nn.Module):
    """Feature merging module."""

    def __init__(self):
        """Initializes the FeatureMerge module."""
        super().__init__()
        self.fc = nn.Linear(64, 32)
        self.elu = nn.ELU()
        self.conv = nn.Conv1d(in_channels=32, out_channels=16, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Merges features by applying a linear transformation followed by ELU activation and a 1D
        convolution.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, L) where C=64.

        Returns:
            torch.Tensor: Merged feature tensor of shape (B, 16, L).
        """
        x = torch.concat([x, y], dim=1)  # (B, 64, L)
        assert x.shape[1] == 64, "Input tensor must have 64 channels."
        x = x.transpose(1, 2)  # (B, C, L) -> (B, L, C)
        x = self.fc(x)  # (B, L, 64) -> (B, L, 32)
        x = self.elu(x)
        x = x.transpose(1, 2)  # (B, L, 32) -> (B, 32, L)
        x = self.conv(x)  # (B, 32, L) -> (B, 16, L)
        return x
