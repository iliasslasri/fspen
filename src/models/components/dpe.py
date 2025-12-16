import torch
import torch.nn as nn


class DPE(nn.Module):
    """Dual-Path Encoder (DPE)"""

    def __init__(self):
        """Initializes the DPE module."""
        super().__init__()

        # send warnings that it's not implemented yet
        import warnings

        warnings.warn("DPE module is not implemented yet.", UserWarning)

    def forward(self, x: torch.Tensor):
        """Forward pass of the DPE module."""
        return x  # Identity for now
