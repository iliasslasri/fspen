# FSPEN — Experiments 


## 1. Experimental setup

### Dataset
- Noisy speech recordings with background noise
- Clean speech recordings provided for supervision
- Train / test split provided by the course
- Sample rate: 8 kHz (resampled to 16 kHz)

### Preprocessing
- Short-Time Fourier Transform (STFT)
  - `n_fft = 512`
  - `hop_length = 128`
- Complex spectrum represented by real and imaginary parts

### Evaluation metrics
- **PESQ** (Perceptual Evaluation of Speech Quality)
- **STOI** (Short-Time Objective Intelligibility)

---

## 2. Baselines

### 2.1 Noisy input

This corresponds to the original noisy speech without any enhancement.

| Model | PESQ | STOI |
|------|------|------|
| Noisy | 2.47 | 0.925 |

---

### 2.2 Signal processing baseline (DSP)

A classical signal processing approach is used as a baseline
(e.g., spectral subtraction).

| Model | PESQ | STOI |
|------|------|------|
| DSP | 2.84 | 0.933 |

This baseline provides a simple reference point before applying
deep learning–based methods.

---

## 3. FSPEN (full model)

### Architecture overview
The full FSPEN model consists of:
- A full-band encoder operating on the complex spectrum
- A sub-band encoder extracting local spectral features
- A Dual Path Enhancer (DPE) modeling time–frequency dependencies
- A full-band decoder predicting a complex spectral mask
- A sub-band decoder predicting a magnitude mask
- An output merge combining both branches

Training configuration is defined in `configs/model/fspen.yaml`.

### Results

| Model | PESQ     | STOI      |
|-------|----------|-----------|
| FSPEN | **3.48** | **0.951** |

The model significantly improves both speech quality and intelligibility
compared to noisy and DSP baselines.

---

## 4. Ablation study — FSPEN without sub-band branch

### 4.1 Model description

To evaluate the contribution of the sub-band architecture,
we implement a full-band-only variant of FSPEN by removing:
- the sub-band encoder
- the sub-band decoder
- the feature merge and split modules related to sub-band processing

The resulting architecture is:

Full-band encoder
→ 1×1 Conv (32 → 16)
→ Dual Path Enhancer (DPE)
→ 1×1 Conv (16 → 32)
→ Full-band decoder
→ Complex spectral mask

Training configuration is defined in `configs/model/fspen_no_sub.yaml`.

### 4.2 Results

| Model       | PESQ     | STOI      |
|-------------|----------|-----------|
| FSPEN noSub | **3.36** | **0.945** |



