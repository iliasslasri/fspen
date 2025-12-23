import torch
import torch.nn as nn


class DPEBlock(nn.Module):
    def __init__(self, F=16, M=16, P=8):
        """
        Args:
            F (int): Feature dimension (Hidden size). Default 16.
            M (int): Number of sub-bands. Default 32.
            P (int): Number of groups for Path Extension. Default 8.
        """
        super().__init__()

        self.F = F
        self.M = M
        self.P = P

        # Ensure sub-bands can be evenly split into P groups
        assert M % P == 0, f"Number of sub-bands ({M}) must be divisible by groups ({P})"
        self.group_size = M // P

        # --- Intra-Frame RNN ---
        # Bi-Directional GRU that runs over the Frequency axis (M)
        # Input: F, Hidden: F//2 (so bidirectional output is F)
        self.intra_rnn = nn.GRU(
            input_size=F, hidden_size=F // 2, bidirectional=True, batch_first=True
        )
        self.intra_fc = nn.Linear(F, F)
        self.intra_norm = nn.LayerNorm(F)

        # --- Inter-Frame RNN (Path Extension) ---
        # We need P separate GRUs. Each handles a specific group of frequencies.
        # Unidirectional (Causal) GRU that runs over the Time axis (L)
        self.inter_grus = nn.ModuleList(
            [
                nn.GRU(input_size=16, hidden_size=16, bidirectional=False, batch_first=True)
                for _ in range(P)
            ]
        )

        # Each group also gets its own Linear projection
        self.inter_fcs = nn.ModuleList([nn.Linear(16, 16) for _ in range(P)])
        self.inter_norm = nn.LayerNorm(16)

    def forward(self, x):
        """
        Input x: [Batch, Time (L), Sub-bands (M), Features (F)]
        """
        B, L, M, F = x.shape

        # ==========================================
        # Intra-Frame Stage (Frequency Modeling)
        # ==========================================
        residual = x

        # Reshape to treat Time as Batch: [B*L, M, F]
        x_intra = x.view(B * L, M, F)
        # Run BiGRU across Frequency dimension (M)
        # Output shape: [B*L, M, F] (since hidden is F//2 * 2 directions)
        x_intra, _ = self.intra_rnn(x_intra)

        # Linear projection and restore shape
        x_intra = self.intra_fc(x_intra)
        x_intra = x_intra.view(B, L, M, F)

        # Residual Connection + Norm
        x_intra = self.intra_norm(x_intra + residual)

        # ==========================================
        # Inter-Frame Stage (Path Extension)
        # ==========================================
        residual = x_intra

        # We process the P groups independently.
        # We need to collect the outputs of each group to stitch them back together.
        group_outputs = []

        # Reshape to separate the groups: [B, L, P, Group_Size, F]
        x_grouped = x_intra.view(B, L, self.P, self.group_size, F)

        for i in range(self.P):
            # Extract the i-th group: [B, L, Group_Size, F]
            current_group = x_grouped[:, :, i, :, :]

            # Prepare for GRU:
            # We want to run over Time (L).
            # The "Batch" for the GRU is (Real_Batch * Group_Size).
            # Permute to: [B, Group_Size, L, F] -> [B*Group_Size, L, F]
            gru_input = current_group.permute(0, 2, 1, 3).reshape(B * self.group_size, L, F)

            # Run the specific GRU expert for this group
            gru_out, _ = self.inter_grus[i](gru_input)

            # Run the specific Linear layer
            gru_out = self.inter_fcs[i](gru_out)

            # Restore dimensions: [B*GS, L, F] -> [B, GS, L, F] -> [B, L, GS, F]
            gru_out = gru_out.view(B, self.group_size, L, F).permute(0, 2, 1, 3)

            group_outputs.append(gru_out)

        # Stitch the groups back together along the frequency/group dimension
        # Result shape: [B, L, M, F]
        x_inter = torch.cat(group_outputs, dim=2)

        # Residual Connection + Norm
        output = self.inter_norm(x_inter + residual)

        return output


class DPE(nn.Module):
    """The full DPE module consists of 3 cascaded DPE Blocks."""

    def __init__(self, F=16, M=32, P=8, num_blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList([DPEBlock(F=F, M=M, P=P) for _ in range(num_blocks)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


# --- Example Usage ---
if __name__ == "__main__":
    # Batch=1, Time=100 frames, Sub-bands=32, Features=16
    input_tensor = torch.randn(1, 100, 32, 16)
    model = DPE(F=16, M=32, P=8)

    output = model(input_tensor)

    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")

    params = sum(p.numel() for p in model.parameters())
    print(f"DPE Module Parameters: {params}")
