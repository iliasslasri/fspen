import torch
import torch.nn as nn


class FullBandDecoder(nn.Module):
    """Full-band decoder used in the FSPEN speech enhancement model.

    This module reconstructs the full-band representation from the latent features produced by the
    encoder. It uses a series of transposed convolutions to upsample the feature maps back to the
    original temporal resolution.
    """

    def __init__(
        self,
        in_channels=64,
        out_channels=2,
        hidden_channels_1=16,
        hidden_channels_2=4,
    ):
        """"""
        super().__init__()

        self.deconvs = nn.Sequential(
            FullBandDecoderBlock(
                # in_channels, hidden_channels_1, kernel_size=5, stride=1, padding=18
                in_channels,
                hidden_channels_1,
                kernel_size=5,
                stride=1,
                padding=18,
            ),
            FullBandDecoderBlock(
                hidden_channels_1 * 2,
                hidden_channels_2,
                kernel_size=7,
                stride=1,
                padding=35,
            ),
            FullBandDecoderBlock(
                hidden_channels_2 * 2, out_channels, kernel_size=6, stride=1, padding=1
            ),
        )
        import warnings

        warnings.warn(
            "The final fully connected layer in FullBandDecoder is hardcoded to output 257 bins. "
            "In does not exist in the original paper."
        )
        self.fc = nn.Linear(125, 257)

    def forward(self, x, y):
        """
        x: Tensor of shape (B, C, T)
        y: Tensor of shape (number_encoder_layers, B, C, T)
        """
        for i, deconv in enumerate(self.deconvs):
            x = deconv(x, y[i])
        return self.fc(x)


class FullBandDecoderBlock(nn.Module):
    """A single block of the FullBandDecoder, consisting of a concatenation of input and skip
    connection, followed by a Conv1D, ELU activation, and Batch Normalization."""

    def __init__(self, in_channels, out_channels, kernel_size, padding, stride):
        """Initializes the FullBandDecoderBlock."""
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
        )
        self.elu = nn.ELU()
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x, y):
        """Forward pass of the FullBandDecoderBlock."""
        x = torch.concat([x, y], dim=1)
        x = self.conv(x)
        x = self.elu(x)
        x = self.bn(x)
        return x
