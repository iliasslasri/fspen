import torch
import torch.nn as nn

from .components.dpe import DPE
from .components.feature_merge import FeatureMerge
from .components.feature_split import FeatureSplit
from .components.fullband_decoder import FullBandDecoder
from .components.fullband_encoder import FullBandEncoder
from .components.subband_decoder import SubBandDecoder
from .components.subband_encoder import SubBandEncoder

slices = [(0, 16), (16, 34), (34, 70), (70, 136), (136, 257)]


class FSPEN(nn.Module):
    """FSPEN model combining full-band and sub-band processing for speech enhancement."""

    def __init__(self, *args, **kwargs):
        """Initializes the FSPEN model."""
        super().__init__(*args, **kwargs)

        self.fullband_encoder = FullBandEncoder()
        self.subband_encoder = SubBandEncoder()
        self.feature_merge = FeatureMerge()
        self.dpe = DPE()
        self.feature_split = FeatureSplit()
        self.subband_decoder = SubBandDecoder()
        self.fullband_decoder = FullBandDecoder()

    def forward(self, x):
        """Forward pass of the FSPEN model.

        x: Tensor of shape (B*T, 2, F) - complex spectrogram with real and imaginary parts
        """
        # x: (B*T, 2, F)
        fullband_features, latent_features = self.fullband_encoder(x)
        mag_x = torch.complex(x[:, 0], x[:, 1]).abs()  # (B*T, F)
        subband_inputs = [mag_x[:, start:end].unsqueeze(1) for start, end in slices]
        encoded_subbands = self.subband_encoder(subband_inputs)

        # Merge
        merged_features = self.feature_merge(fullband_features, encoded_subbands)

        # dpe
        merged_features = self.dpe(merged_features)

        # Split
        features = self.feature_split(merged_features)
        print("features after fullband_features:", fullband_features.shape)
        print("features after split:", features.shape)
        fullband = features[:, :, : features.shape[-1] // 2]
        subbands = features[:, :, features.shape[-1] // 2 :]
        print("fullband:", fullband.shape)
        print("latent_features shapes", [f.shape for f in latent_features])
        decoded_fullband = self.fullband_decoder(fullband, latent_features[::-1])
        print("decoded_fullband:", decoded_fullband.shape)
        print("subbands:", subbands.shape)
        decoded_subbands = self.subband_decoder(subbands)
        print("decoded_subbands:", decoded_subbands.shape)

        Z_sub = decoded_subbands * mag_x.unsqueeze(1)
        Z_full = decoded_fullband * x
        Z_full = torch.complex(Z_full[:, 0], Z_full[:, 1])
        Z_full_mag = Z_full.abs()
        output = (Z_sub + Z_full_mag.unsqueeze(1)) / 2 * torch.exp(1j * torch.angle(Z_full))
        return output
