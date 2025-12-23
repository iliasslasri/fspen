import torch
import torchaudio
from lightning import LightningModule
from models import FSPENLitModule 

def enhance_audio(checkpoint_path, input_path, output_path="enhanced.wav"):
    """
    Loads model, enhances audio, and saves the output.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # We use strict=False to avoid errors if optimizer configs are missing/different
    print(f"Loading checkpoint: {checkpoint_path}")
    model = FSPENLitModule.load_from_checkpoint(checkpoint_path)
    model.to(device)
    model.eval()

    # FSPEN expects 16kHz audio. 
    waveform, sr = torchaudio.load(input_path)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        waveform = resampler(waveform)
    
    waveform = waveform.to(device)

    # Create STFT features matching your training Logic
    # Expected Input to model forward(): (Batch, Time, Channels=2, Freq)
    window = torch.hann_window(512).to(device)
    
    # Get Complex STFT: (B, F, T)
    stft_complex = torch.stft(
        waveform, 
        n_fft=512, 
        hop_length=128, 
        win_length=512, 
        window=window, 
        return_complex=True
    )
    
    # Convert to Real/Imag and Permute
    # (B, F, T) -> (B, F, T, 2) -> (B, T, 2, F)
    stft_input = torch.view_as_real(stft_complex).permute(0, 2, 3, 1)

    with torch.no_grad():
        enhanced_stft = model(stft_input)
        
        enhanced_wav = model.istft(enhanced_stft)

    length = waveform.shape[-1]
    enhanced_wav = enhanced_wav[..., :length]
    
    torchaudio.save(output_path, enhanced_wav.cpu(), 16000)
    print(f"Saved enhanced audio to: {output_path}")

if __name__ == "__main__":
    # Example Usage
    CHECKPOINT = "/home/infres/lasri-22/mva-proj/logs/train/runs/2025-12-23_17-15-06/checkpoints/epoch_010.ckpt"
    INPUT_WAV = "/home/infres/lasri-22/mva-proj/data/test/Jules_Verne_-_L_ile_mysterieuse_Partie1_Chap03_21_.wav"
    
    enhance_audio(CHECKPOINT, INPUT_WAV)