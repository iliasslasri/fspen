import torch
import torch.nn as nn

FC_IN_OUT = [(64, 16), (64, 18), (64, 36), (64, 66), (64, 121)]


class SubBandDecoder(nn.Module):
    """Sub-band decoder."""

    def __init__(self, n_layers=5, input_channels=32, latent_freq_dim=32):
        super().__init__()
        assert n_layers == len(FC_IN_OUT), f"n_layers should be {len(FC_IN_OUT)}"
        
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(
                nn.Sequential(
                    # Input is 64 (channels) after pooling
                    nn.Linear(FC_IN_OUT[i][0], FC_IN_OUT[i][1]),
                    nn.ReLU(inplace=True),
                )
            )

    def forward(self, subband_inputs, latent_features):
        """
        subband_inputs: (B, 32, 32)
        latent_features: (B, 32, 32)
        """
        x = torch.cat([subband_inputs, latent_features], dim=1)
        
        x = torch.mean(x, dim=-1)
        
        decoded = []
        for layer in self.layers:
            decoded.append(layer(x))
            
        return torch.cat(decoded, dim=1).unsqueeze(1)