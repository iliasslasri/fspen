import torch
import torch.nn as nn

FC_IN_OUT = [(32, 2), (32, 3), (32, 6), (32, 11), (32, 20)]
slices = [(0, 16), (16, 34), (34, 70), (70, 136), (136, 257)]


class SubBandDecoder(nn.Module):
    """Sub-band decoder."""

    def __init__(self, n_layers=5, input_channels=32, latent_freq_dim=32):
        super().__init__()
        assert n_layers == len(FC_IN_OUT), f"n_layers should be {len(FC_IN_OUT)}"
        self.input_dim = input_channels * latent_freq_dim

        self.layers = nn.ModuleList()
        import warnings

        warnings.warn("No skip connections used in SubBandDecoder. ")
        for start, end in slices:
            output_bins = end - start
            self.layers.append(
                nn.Sequential(
                    nn.Linear(self.input_dim, output_bins),
                    nn.ReLU(inplace=True),
                    # nn.Sigmoid(),
                )
            )

    def forward(self, subband_inputs):
        """
        subband_inputs: List of tensors, each shaped (B, C, F)
        """
        decoded = []
        subband_inputs = subband_inputs.reshape(subband_inputs.size(0), -1)
        for layer in self.layers:
            decoded.append(layer(subband_inputs))

        return torch.cat(decoded, dim=1).unsqueeze(1)
