import torch
import torch.nn as nn


class SubBandEncoder(nn.Module):
    """Sub-band encoder used in the FSPEN speech enhancement model.

    This module applies grouped 1D convolutions to split the input full-band representation into
    multiple sub-band feature groups. Each group processes a frequency partition independently,
    producing a compact latent representation.
    """

    def __init__(self, n_groups=5, in_channels=1, hidden_channels=32, kernel_size=5):
        """n_groups (int): number of sub-bands (each has an independent Conv1D) in_channels (int):

        channels per sub-band (usually 1) hidden_channels (int): output channels of each Conv1D
        kernel_size (int): Conv1D kernel size.
        """
        super().__init__()

        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels, hidden_channels, kernel_size),
                    nn.ReLU(inplace=True),
                )
                for _ in range(n_groups)
            ]
        )

    def forward(self, subband_inputs):
        """
        subband_inputs: List of tensors, each shaped (B, C, T)
                        Length of list = n_groups
            Note that |X| should be split to subbands before passing to this module.
        """
        assert len(subband_inputs) == len(
            self.convs
        ), f"Expected {len(self.convs)} sub-bands, got {len(subband_inputs)}"

        encoded = [conv(x) for conv, x in zip(self.convs, subband_inputs)]

        return torch.cat(encoded, dim=1)
