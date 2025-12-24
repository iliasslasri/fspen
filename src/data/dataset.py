import glob
import os
import random

import torch
import torchaudio
from torch.utils.data import Dataset


class SpeechEnhancementDataset(Dataset):
    def __init__(
        self,
        noisy_dir: str,
        clean_dir: str,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
        segment_len: float = 4.0,  # Length in seconds
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.segment_samples = int(segment_len * sample_rate)
        self._hann_window = torch.hann_window(self.win_length)
        # Get all file paths (assuming filenames match in both dirs)
        # Sort to ensure alignment between noisy and clean lists
        self.noisy_files = sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))
        self.clean_files = sorted(glob.glob(os.path.join(clean_dir, "*.wav")))

        assert len(self.noisy_files) == len(
            self.clean_files
        ), "Mismatch in number of noisy and clean files"

        # check if files correspond
        for n_file, c_file in zip(self.noisy_files, self.clean_files):
            n_base = os.path.basename(n_file)
            c_base = os.path.basename(c_file)
            assert n_base == c_base, f"File mismatch: {n_base} and {c_base}"

    def __len__(self):
        return len(self.noisy_files)

    def _compute_stft(self, audio: torch.Tensor):
        """
        Computes STFT and returns (T, 2, F) - Real/Imag channels
        """
        # audio shape: (1, Time) -> squeeze to (Time)
        audio = audio.squeeze(0)
        window = torch.hann_window(self.win_length).to(audio.device)

        # STFT: returns (Freq, Time)
        stft = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
        )

        # Stack Real and Imaginary parts: (Complex) -> (F, 2, T)
        stft = torch.stack([stft.real, stft.imag], dim=1)

        return stft.permute(2, 1, 0) # (T, 2, F)

    def __getitem__(self, idx):
        noisy_path = self.noisy_files[idx]
        clean_path = self.clean_files[idx]

        noisy_wav, sr_n = torchaudio.load(noisy_path)
        clean_wav, sr_c = torchaudio.load(clean_path)
        # Ensure sample rate matches
        if sr_n != self.sample_rate:
            noisy_wav = torchaudio.functional.resample(noisy_wav, sr_n, self.sample_rate)
        if sr_c != self.sample_rate:
            clean_wav = torchaudio.functional.resample(clean_wav, sr_c, self.sample_rate)

        # Random Crop (for fixed batch sizes)
        # Check if audio is long enough
        num_frames = noisy_wav.shape[-1]

        if num_frames > self.segment_samples:
            start = random.randint(0, num_frames - self.segment_samples)
            end = start + self.segment_samples
            noisy_wav = noisy_wav[:, start:end]
            clean_wav = clean_wav[:, start:end]

        noisy_stft = self._compute_stft(noisy_wav)
        clean_stft = self._compute_stft(clean_wav)

        return noisy_stft, clean_stft


def collate_trim(batch):
    """
    Trim to min number of frames.
    """
    noisy_list, clean_list = zip(*batch)
    min_frames = min(x.shape[0] for x in noisy_list)
    noisy_trimmed = [x[:min_frames] for x in noisy_list]
    clean_trimmed = [x[:min_frames] for x in clean_list]
    return torch.stack(noisy_trimmed), torch.stack(clean_trimmed)