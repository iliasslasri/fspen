import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.audio import ScaleInvariantSignalDistortionRatio

class SingleResolutionSTFTLoss(nn.Module):
    def __init__(self, n_fft, hop_length, win_length):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self._hann_window = torch.hann_window(self.win_length)

    def forward(self, y_pred, y_true):
        """y_pred, y_true: Waveforms (Batch, Time)"""
        # Compute STFT
        pred_stft = torch.stft(
            y_pred,
            self.n_fft,
            self.hop_length,
            self.win_length,
            return_complex=True,
            window=self._hann_window.to(y_pred.device),
        )
        true_stft = torch.stft(
            y_true,
            self.n_fft,
            self.hop_length,
            self.win_length,
            return_complex=True,
            window=self._hann_window.to(y_true.device),
        )

        # Amplitude Loss (Compressed 0.3)
        pred_mag = torch.abs(pred_stft) + 1e-8
        true_mag = torch.abs(true_stft) + 1e-8
        loss_mag = F.mse_loss(pred_mag**0.3, true_mag**0.3)

        # Complex Loss (Compressed)
        # We compress the magnitude but keep the phase
        pred_compress = (pred_mag**0.3) * torch.exp(1j * torch.angle(pred_stft))
        true_compress = (true_mag**0.3) * torch.exp(1j * torch.angle(true_stft))

        # PyTorch MSE supports complex numbers in recent versions,
        # but to be safe calculate on real/imag parts separately usually:
        loss_complex = F.mse_loss(
            torch.view_as_real(pred_compress), torch.view_as_real(true_compress)
        )

        return loss_mag + loss_complex


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=[128, 256, 512, 1024]):
        super().__init__()
        self.losses = nn.ModuleList()
        for n_fft in fft_sizes:
            self.losses.append(
                SingleResolutionSTFTLoss(n_fft=n_fft, hop_length=n_fft // 2, win_length=n_fft)
            )

    def forward(self, y_pred, y_true):
        loss = 0.0
        for criterion in self.losses:
            loss += criterion(y_pred, y_true)
        return loss / len(self.losses)


class SISDRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.metric = ScaleInvariantSignalDistortionRatio()

    def forward(self, y_pred, y_true):
        if y_pred.dim() == 3: y_pred = y_pred.squeeze(1)
        if y_true.dim() == 3: y_true = y_true.squeeze(1)
        
        score = self.metric(y_pred, y_true)
        return -score