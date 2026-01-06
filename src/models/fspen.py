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
        self.dpe = DPE(F=16, M=32, P=8, num_blocks=3)
        self.feature_split = FeatureSplit()
        self.subband_decoder = SubBandDecoder()
        self.fullband_decoder = FullBandDecoder()

    def forward(self, x):
        """Forward pass of the FSPEN model.

        x: Tensor of shape (B, T, 2, F) - complex spectrogram with real and imaginary parts
        """
        B, T, C, F = x.shape
        assert C==2, f"expected complex spectrogram with real and imaginary parts in the channel dim, got {x.shape}"
        x = x.reshape(B * T, C, F)
        fullband_features, latent_features = self.fullband_encoder(x)
        mag_x = torch.complex(x[:, 0], x[:, 1]).abs()  # (B*T, F)
        subband_inputs = [mag_x[:, start:end].unsqueeze(1) for start, end in slices]
        encoded_subbands = self.subband_encoder(subband_inputs)

        # Merge
        merged_features = self.feature_merge(fullband_features, encoded_subbands)
        # dpe
        _, C_merged, F_merged = merged_features.shape
        merged_features = merged_features.view(B, T, C_merged, F_merged).permute(0, 1, 3, 2)
        merged_features = self.dpe(merged_features)
        merged_features = merged_features.permute(0, 1, 3, 2).reshape(B * T, C_merged, F_merged)

        # Split
        features = self.feature_split(merged_features)
        half_channels = features.shape[1] // 2
        fullband = features[:, :half_channels, :]
        subbands = features[:, half_channels:, :]
        decoded_fullband = self.fullband_decoder(fullband, latent_features[::-1])
        decoded_subbands = self.subband_decoder(subbands, encoded_subbands)

        Z_sub = decoded_subbands * mag_x.unsqueeze(1)
        Z_full = decoded_fullband * x
        Z_full = torch.complex(Z_full[:, 0], Z_full[:, 1])
        Z_full_mag = Z_full.abs()
        output = (Z_sub.squeeze(1) + Z_full_mag) / 2 * torch.exp(1j * torch.angle(Z_full))
        output = torch.stack([output.real, output.imag], dim=1)
        output = output.view(B, T, C, F).permute(0, 2, 3, 1)
        return output


class FSPENNoSubband(nn.Module):
    """FSPEN sans branche sub-band : full-band encoder + DPE + full-band decoder + masque complexe."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.fullband_encoder = FullBandEncoder()
        # 32 -> 16 pour créer les features d'entrée du DPE (comme FeatureMerge le ferait)
        self.fb_merge = nn.Conv1d(in_channels=32, out_channels=16, kernel_size=1)
        self.dpe = DPE(F=16, M=32, P=8, num_blocks=3)
        # 16 -> 32 pour alimenter le fullband_decoder
        self.fb_proj = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=1)
        self.fullband_decoder = FullBandDecoder()

    def forward(self, x):
        """
        x: (B, T, 2, F) - STFT complexe (réel/imag) à 16 kHz, n_fft=512
        """
        B, T, C, F = x.shape
        assert C == 2, f"expected complex spectrogram with real and imaginary parts in the channel dim, got {x.shape}"

        # (B, T, 2, F) -> (B*T, 2, F)
        x_reshaped = x.reshape(B * T, C, F)

        # Full-band encoder
        fullband_features, latent_features = self.fullband_encoder(x_reshaped)  # (B*T, 32, 32)

        # Pas de sub-band encoder : on projette fullband_features vers 16 canaux
        merged_features = self.fb_merge(fullband_features)  # (B*T, 16, 32)

        # ===== DPE =====
        # (B*T, 16, 32) -> (B, T, 32, 16)
        _, C_merged, F_merged = merged_features.shape  # C_merged=16, F_merged=32
        fb = merged_features.view(B, T, C_merged, F_merged).permute(0, 1, 3, 2)  # (B, T, 32, 16)

        fb = self.dpe(fb)  # (B, T, 32, 16)
        fb = fb.permute(0, 1, 3, 2).reshape(B * T, 16, 32)  # (B*T, 16, 32)

        # 16 -> 32 canaux pour le décodeur full-band
        fb = self.fb_proj(fb)  # (B*T, 32, 32)

        decoded_fullband = self.fullband_decoder(fb, latent_features[::-1])  # (B*T, 2, F)

        # Masque complexe full-band uniquement
        Z_full = decoded_fullband * x_reshaped                # (B*T, 2, F)
        Z_full = torch.complex(Z_full[:, 0], Z_full[:, 1])    # (B*T, F)
        output = torch.stack([Z_full.real, Z_full.imag], dim=1)  # (B*T, 2, F)

        # Retour (B, 2, F, T)
        output = output.view(B, T, C, F).permute(0, 2, 3, 1)
        return output

if __name__ == "__main__":
    from torchinfo import summary

    model = FSPEN()
    summary(
        model, 
        input_size=(1, 1025, 2, 512//2 + 1),
        col_names=["input_size", "output_size", "num_params", "mult_adds"],
        depth=3
    )

    from thop import profile
    macs, params = profile(model, inputs=(torch.randn(1, 1025, 2, 512//2 + 1).to(torch.device("cuda")),))

    print(f"MACs: {macs}, Parameters: {params}")
