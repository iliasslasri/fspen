<div align="center">

# FSPEN (Unofficial Implementation)

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://pytorchlightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white"></a>
<a href="https://hydra.cc/"><img alt="Config: Hydra" src="https://img.shields.io/badge/Config-Hydra-89b8cd"></a>
<a href="https://github.com/ashleve/lightning-hydra-template"><img alt="Template" src="https://img.shields.io/badge/-Lightning--Hydra--Template-017F2F?style=flat&logo=github&labelColor=gray"></a><br>
[![Paper](http://img.shields.io/badge/paper-arxiv.1001.2234-B31B1B.svg)](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10446016)

</div>

## Description

This repository contains an unofficial **PyTorch** implementation of **FSPEN** (Frequency-domain Sub-band Phase Estimation Network).

**Paper:** [FSPEN: AN ULTRA-LIGHTWEIGHT NETWORK FOR REAL TIME SPEECH ENAHNCMENT](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10446016)  
**Status:** Under development.

## Installation

#### Pip

```bash
# clone project
git clone https://github.com/iliasslasri/fspen
cd fspen

# [OPTIONAL] create conda environment
conda create -n myenv python=3.9
conda activate myenv

pip install \
  "torch==2.0.1+cu118" \
  "torchvision==0.15.2+cu118" \
  "torchaudio==2.0.2+cu118" \
  "lightning==2.0.9" \
  "torchmetrics==0.11.4" \
  "numpy<2.0" \
  "pesq" \
  "hydra-colorlog" \
  --extra-index-url https://download.pytorch.org/whl/cu118
```


## How to run

Train model with default configuration

```bash
# train on CPU
python src/train.py trainer=cpu

# train on GPU
python src/train.py trainer=gpu
```

Train model with chosen experiment configuration from [configs/experiment/](configs/experiment/)

```bash
python src/train.py experiment=experiment_name.yaml
```

You can override any parameter from command line like this

```bash
python src/train.py trainer.max_epochs=20 data.batch_size=64
```

To eval with the correct model config:

```bash
python eval.py \
  --config-dir ./logs/run_name/runs/XX_XX_XX/.hydra/ \
  --config-name config.yaml \
  ckpt_path="CKPT_PATH"
```

## Credits

- [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) for the main structure of the code
