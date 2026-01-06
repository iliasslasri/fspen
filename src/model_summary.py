import torch
import time
import numpy as np
from thop import profile
from models.fspen import FSPEN

def measure_efficiency():
    device = torch.device('cpu') 
    model = FSPEN().to(device)
    model.eval()

    # 16kHz audio, ~62 frames for 1 second given FSPEN window/hop
    # Shape: (Batch, Frames, Channels, Freq)
    dummy_input = torch.randn(1, 62, 2, 257).to(device)

    print("--- 1. Model Complexity (MACs & Params) ---")
    
    try:
        macs, params = profile(model, inputs=(dummy_input, ), verbose=False)
        print(f"Model Parameters: {params / 1e3:.2f} k") 
        print(f"MACs per second:  {macs / 1e6:.2f} M")
    except Exception as e:
        print(f"Error profiling MACs: {e}")

    print("\n--- 2. Real-Time Factor (RTF) Analysis ---")

    # Measure Inference Time (RTF)
    num_iterations = 100
    audio_duration = 1.0  # seconds (since our input corresponds to 1 sec)
    
    # Warm-up (crucial to load libraries/caches so first run isn't slow)
    print("Warming up CPU...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Timing Loop
    print(f"Running {num_iterations} iterations for average timing...")
    latencies = []
    
    with torch.no_grad():
        for _ in range(num_iterations):
            start_time = time.time()
            _ = model(dummy_input)
            latencies.append(time.time() - start_time)

    # Compute Metrics
    avg_latency = np.mean(latencies)
    rtf = avg_latency / audio_duration
    speedup = 1 / rtf if rtf > 0 else 0

    print(f"Average Inference Time (1 sec audio): {avg_latency*1000:.2f} ms")
    print(f"Real-Time Factor (RTF): {rtf:.4f}")
    
    if rtf < 1.0:
        print(f"REAL-TIME CAPABLE (Speedup: {speedup:.1f}x faster than real-time)")
    else:
        print(f"NOT REAL-TIME (Lag: {avg_latency:.2f}s per second of audio)")

if __name__ == "__main__":
    measure_efficiency()