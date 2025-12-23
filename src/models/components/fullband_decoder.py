import torch
import torch.nn as nn

class FullBandDecoder(nn.Module):
    """Full-band decoder used in the FSPEN speech enhancement model.

    This module reconstructs the full-band representation from the latent features produced by the
    encoder. It uses a series of transposed convolutions to upsample the feature maps back to the
    original temporal resolution, integrating skip connections from the encoder.
    """

    def __init__(self):
        super().__init__()
        
        # "ConvT1d+ Norm+ELU (32,16), (16,4), (4,2)"
        # And kernels/strides: "(6,2), (8,4), (6,2)"
        
        self.deconvs = nn.ModuleList([
            FullBandDecoderBlock(
                in_channels=64, 
                out_channels=16, 
                kernel_size=6, 
                stride=2, 
                padding=2
            ),
            FullBandDecoderBlock(
                in_channels=32, 
                out_channels=4, 
                kernel_size=8, 
                stride=2,
                padding=3
            ),
            FullBandDecoderBlock(
                in_channels=8, 
                out_channels=2, 
                kernel_size=6, 
                stride=2,
                padding=2,
                output_padding=1
            ),
        ])

    def forward(self, x, y):
        """
        Args:
            x: Tensor of shape (B, C, T) - Input from the bottleneck/feature merge.
            y: List of Tensors - Skip connections from the encoder. 
               Expected order: [Deepest Encoder Output, ..., Shallowest Encoder Output]
        """
        for i, deconv in enumerate(self.deconvs):
            x = deconv(x, y[i])
            
        return x


class FullBandDecoderBlock(nn.Module):
    """A single block of the FullBandDecoder consisting of concatenation, 
    Transposed Convolution, BatchNorm, and ELU activation."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0, output_padding=0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.elu = nn.ELU()

    def forward(self, x, y):
        """
        Args:
            x: Input feature map from previous layer.
            y: Skip connection feature map from encoder.
        """
        # Concatenate along the channel dimension (dim=1) 
        x = torch.cat([x, y], dim=1)
        
        x = self.conv_transpose(x)
        x = self.bn(x)
        x = self.elu(x)
        return x