import torch
from torch import nn

IN_OUT_CHANNELS = [(2, 4), (4, 16), (16, 32)]
KERNEL_SZ_STRIDE = [(6, 2, 2), (8, 2, 3), (6, 2, 2)]

class FullBandEncoder(nn.Module):
    """Implements the Full-Band Encoder The FBE processes a wideband input audio and gradually
    downsamples it to a compressed feature representation.

    It uses a series of ConvNormELU blocks followed by a final 1x1 convolution for feature
    transformation.
    """

    def __init__(self, n_conv1d=3):
        super().__init__()
        assert n_conv1d == len(IN_OUT_CHANNELS)
        layers = []
        for i in range(n_conv1d):
            in_channels, out_channels = IN_OUT_CHANNELS[i]
            kernel_sz, stride, padding = KERNEL_SZ_STRIDE[i]
            layers.append(ConvNormELU(in_channels, out_channels, kernel_sz, stride, padding))
        self.convs = nn.ModuleList(layers)
        self.last_conv = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x (torch.Tensor): Input full-band tensor of shape (B*F, C, L),
                              where C=2 (complex STFT), and F number of Frames.

        Returns:
            torch.Tensor: Compressed feature tensor of shape (B*F, C', L')
                          where C'=32 and L' is the downsampled length.
        """
        if x.shape[1] != 2:
            raise RuntimeError(f"Expected 2 input channels, got {x.shape[1]}")
        latent_features = []
        for layer in self.convs:
            x = layer(x)
            latent_features.append(x)
        return self.last_conv(x), latent_features


class ConvNormELU(nn.Module):
    """A foundational convolutional block used in the Full-Band Encoder.

    It consists of:
    1. 1D Convolution (nn.Conv1d) for feature extraction and downsampling.
    2. Layer Normalization (nn.LayerNorm) applied across the channel dimension
       (C) after transposing.
    3. Exponential Linear Unit (nn.ELU) activation function.
    """

    def __init__(self, in_channels, out_channels, kernel, stride, padding):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel, stride, padding)
        self.norm = nn.LayerNorm(out_channels)
        self.activation = nn.ELU()

    def forward(self, x: torch.Tensor):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, L).

        Returns:
            torch.Tensor: Output tensor of shape (B, C_out, L_out).
        """
        x = self.conv1d(x)
        x = x.transpose(1, 2)  # (B, C_out, L_out) to (B, L_out, C_out)
        x = self.norm(x)
        x = x.transpose(1, 2)  # back to (B, C_out, L_out)
        return self.activation(x)
