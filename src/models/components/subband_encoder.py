import torch
import torch.nn as nn

KERNEL_SZ_STRIDE = [(4, 2, 1), (7, 3, 2), (11, 5, 2), (20, 10, 4), (30, 20, 5)]


class SubBandEncoder(nn.Module):
    """Sub-band encoder."""

    def __init__(self, n_splits=5, in_channels=1, hidden_channels=32):
        """n_splits (int): number of sub-bands (each has an independent Conv1D) in_channels (int):

        channels per sub-band (usually 1) hidden_channels (int): output channels of each Conv1D
        kernel_size (int): Conv1D kernel size.
        """
        super().__init__()

        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        in_channels,
                        hidden_channels,
                        KERNEL_SZ_STRIDE[i][0],
                        KERNEL_SZ_STRIDE[i][1],
                        KERNEL_SZ_STRIDE[i][2],
                    ),
                    nn.ReLU(inplace=True),
                )
                for i in range(n_splits)
            ]
        )
        import warnings

        warnings.warn("No skip connections used in SubBandDecoder. ")

    def forward(self, subband_inputs):
        """
        subband_inputs: List of tensors, each shaped (B, C, T)
                        Length of list = n_splits
            Note that the magnitude should be split to subbands before passing to this module.
        """
        assert len(subband_inputs) == len(
            self.convs
        ), f"Expected {len(self.convs)} sub-bands, got {len(subband_inputs)}"

        encoded = [conv(x) for conv, x in zip(self.convs, subband_inputs)]

        return torch.cat(encoded, dim=-1)
