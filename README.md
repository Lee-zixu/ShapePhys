<a id="top"></a>
<div align="center">

  <h1>ShapePhys: Struct-Harmonized Adaptive Physical Rectification for Robust Composed Image Retrieval</h1>

  <p>
      <a href="https://arxiv.org/abs/coming soon"><img alt='arXiv' src="https://img.shields.io/badge/arXiv-Coming.Soon-b31b1b.svg"></a>
    <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?&logo=pytorch&logoColor=white"></a>
    <img src="https://img.shields.io/badge/python-≥3.8-blue?style=flat-square" alt="Python">
    <a href="https://github.com/Lee-zixu/ShapePhys"><img alt='stars' src="https://img.shields.io/github/stars/lee-zixu/ShapePhys?style=social"></a>
    <img alt="Task" src="https://img.shields.io/badge/Task-Composed_Image_Retrieval-orange">
  </p>

  <p>
    <b>Official implementation of ShapePhys</b>, a robust composed image retrieval framework for learning under Noisy Triplet Correspondence (NTC).
  </p>
</div>



## 📌 Introduction

**ShapePhys** (**Struct-Harmonized AdaPtivE Physical rectification**) is a robust learning framework for **Composed Image Retrieval (CIR)**, where the goal is to retrieve a target image according to a multimodal query consisting of a reference image and a modification text.

Existing CIR methods typically assume that each training triplet has a correct correspondence among the reference image, modification text, and target image. However, real-world CIR datasets inevitably contain **Noisy Triplet Correspondence (NTC)** due to annotation cost, subjective bias, and ambiguous multimodal descriptions. Such noise can severely degrade cross-modal alignment and retrieval robustness.

ShapePhys addresses NTC from a new perspective of **explicit structural verification** and **orthogonal physical isolation**. Instead of relying only on fragile high-level semantic similarity, ShapePhys decouples visual physical structure, audits triplet self-consistency, and adaptively rectifies composed features under confidence-aware supervision.

[⬆ Back to top](#top)



## 📢 News

- **[2026-06]** The implementation of **ShapePhys** is released.

[⬆ Back to top](#top)



## ✨ Key Features

- 🧭 **Physical Structure Auditor (PSA)**: Decouples visual physical structure through a non-parametric mechanism and establishes explicit structural verification criteria beyond unstable high-level semantics.
- 🎼 **Harmony Score**: Quantifies triplet self-consistency by comparing the expected transformation implied by the reference image and modification text with the actual structural transformation between the reference and target images.
- 🧩 **Structure-Adaptive Feature Rectification (SAFR)**: Introduces an orthogonal isolation mechanism guided by the Harmony Score to block cross-modal alignment pollution from mismatched triplet elements.
- 🎯 **Harmony-Modulated Contrastive Optimization (HMCO)**: Builds a confidence-aware multi-track supervision paradigm that dynamically calibrates optimization gradients for mixed-quality data.
- 🛡️ **Robustness to NTC**: Supports controlled noisy-triplet training via `--noise_ratio`, including reference-image, modification-text, and target-image mismatch simulation.

[⬆ Back to top](#top)



## 🏗️ Method Overview

<p align="center">
  <img src="assets/shapephys_framework.png" alt="ShapePhys architecture" width="1000">
  <figcaption><strong>Figure 1.</strong> Overall framework of ShapePhys. </figcaption>
</p>

ShapePhys consists of three tightly connected modules:

1. **Physical Structure Auditor (PSA)**
   - Extracts visual physical fingerprints from image embeddings.
   - Audits structural consistency between the query-side transformation and the image-pair-side transformation.
   - Produces a Harmony Score to estimate triplet reliability.

2. **Structure-Adaptive Feature Rectification (SAFR)**
   - Uses the Harmony Score to control feature rectification strength.
   - Projects structural residuals into an orthogonal subspace to avoid unconstrained semantic pollution.
   - Produces robust composed query representations for retrieval.

3. **Harmony-Modulated Contrastive Optimization (HMCO)**
   - Combines negative-oriented and rectification-oriented contrastive learning.
   - Adds distribution regularization and physical-structure consistency constraints.
   - Dynamically adjusts supervision according to triplet reliability.

[⬆ Back to top](#top)
<!-- 


## 🏃‍♂️ Experiment Results

ShapePhys is designed for robust CIR benchmarking under different NTC ratios, e.g., `0%`, `20%`, `50%`, and `80%`. The paper reports extensive experiments on mainstream CIR benchmarks and shows consistent gains over recent robust CIR methods.

The current codebase provides training and evaluation pipelines for:

- **FashionIQ** validation evaluation
- **CIRR** validation evaluation
- **CIRR** test-set submission generation

[⬆ Back to top](#top) -->



## Table of Contents

- [Introduction](#-introduction)
- [News](#-news)
- [Key Features](#-key-features)
- [Method Overview](#️-method-overview)
<!-- - [Experiment Results](#️-experiment-results) -->
- [Install](#-install)
- [Data Preparation](#-data-preparation)
- [Quick Start](#-quick-start)
  - [Training](#1-training)
  - [Evaluation and Submission](#2-evaluation-and-submission)
- [Project Structure](#-project-structure)
- [Acknowledgement](#-acknowledgement)
- [Contact](#️-contact)
- [Citation](#️-citation)



## 📦 Install

**1. Clone the repository**

```bash
git clone https://github.com/Lee-zixu/CoMini.git
cd CoMini
```

If you already have this code locally, enter the repository root directly:

```bash
cd /path/to/ShapePhys
```

**2. Create the Python environment**

We recommend using Anaconda with Python 3.8+ and a CUDA-enabled PyTorch installation.

```bash
conda create -n shapephys python=3.8 -y
conda activate shapephys

# Example for CUDA 12.1. Please adjust according to your CUDA driver.
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
```

**3. Install dependencies**

```bash
pip install numpy pillow tqdm scikit-learn transformers==4.25.0 timm==0.9.16 setproctitle
pip install salesforce-lavis==1.0.2
pip install git+https://github.com/openai/CLIP.git
```

> **Note:** ShapePhys is implemented on top of the BLIP-2/LAVIS codebase. The core ShapePhys model is registered as `ShapePhys` in `lavis/models/blip2_models/shapephys.py`.

[⬆ Back to top](#top)



## 📂 Data Preparation

This repository follows the original dataset formats of **FashionIQ** and **CIRR**. Please download the datasets from their official sources first:

- [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq)
- [CIRR](https://github.com/Cuberick-Orion/CIRR)

### FashionIQ Directory Structure

```text
FashionIQ/
├── captions/
│   ├── cap.dress.train.json
│   ├── cap.dress.val.json
│   ├── cap.shirt.train.json
│   ├── cap.shirt.val.json
│   ├── cap.toptee.train.json
│   ├── cap.toptee.val.json
│   ├── correction_dict_dress.json
│   ├── correction_dict_shirt.json
│   └── correction_dict_toptee.json
├── image_splits/
│   ├── split.dress.train.json
│   ├── split.dress.val.json
│   ├── split.shirt.train.json
│   ├── split.shirt.val.json
│   ├── split.toptee.train.json
│   └── split.toptee.val.json
├── dress/
│   └── *.jpg
├── shirt/
│   └── *.jpg
└── toptee/
    └── *.jpg
```

### CIRR Directory Structure

```text
CIRR/
├── captions/
│   ├── cap.rc2.train.json
│   ├── cap.rc2.val.json
│   └── cap.rc2.test1.json
├── image_splits/
│   ├── split.rc2.train.json
│   ├── split.rc2.val.json
│   └── split.rc2.test1.json
├── train/
│   └── ...
├── dev/
│   └── ...
└── test1/
    └── ...
```

The dataloader will cache processed metadata files such as `fashion_iq_data.json`, `cirr_val_queries.pkl`, and `cirr_test_queries.pkl` under the dataset root after the first run.

[⬆ Back to top](#top)



## 🚀 Quick Start

### 1. Training

The training entry point is `train.py`. The key option is `--noise_ratio`, which simulates NTC by randomly perturbing a given proportion of triplets. The implementation distributes the perturbation across reference-image, modification-text, and target-image mismatches.

#### Training on CIRR

```bash
python train.py \
  --dataset cirr \
  --cirr_path /path/to/CIRR/ \
  --model_dir ./checkpoints/shapephys_cirr_noise0.2 \
  --noise_ratio 0.2 \
  --batch_size 256 \
  --num_epochs 20 \
  --lr 2e-5 \
  --device cuda:0
```

#### Training on FashionIQ

```bash
python train.py \
  --dataset fashioniq \
  --fashioniq_path /path/to/FashionIQ/ \
  --model_dir ./checkpoints/shapephys_fashioniq_noise0.2 \
  --noise_ratio 0.2 \
  --batch_size 256 \
  --num_epochs 20 \
  --lr 2e-5 \
  --device cuda:0
```


### 2. Evaluation and Submission

#### CIRR validation

For CIRR, validation metrics are automatically computed during training via `test_BLIP2.py`, including:

```text
R@1, R@5, R@10, R@50
Rsub@1, Rsub@2, Rsub@3
```

#### CIRR test submission

To generate prediction files for the [CIRR Evaluation Server](https://cirr.cecs.anu.edu.au/), run:

```bash
python cirr_sub_BLIP2.py ./checkpoints/shapephys_cirr_noise0.2/
```

This script will load `.pt` checkpoints in the specified directory and generate:

```text
CIRR_pred_ranks_recall*.json
CIRR_pred_ranks_recall_subset*.json
```

These files can be submitted to the official CIRR evaluation server.

[⬆ Back to top](#top)



## 📁 Project Structure

```text
ShapePhys/
├── train.py                              # Training entry point
├── datasets.py                           # FashionIQ/CIRR dataset loading and NTC simulation
├── test_BLIP2.py                         # Validation evaluation for FashionIQ and CIRR
├── cirr_sub_BLIP2.py                     # CIRR test-set submission generation
├── data_utils.py                         # Image preprocessing utilities
├── utils.py                              # Logging, metrics, and helper functions
├── lavis/
│   ├── models/
│   │   ├── __init__.py                   # Registers ShapePhys in the LAVIS model zoo
│   │   └── blip2_models/
│   │       └── shapephys.py              # Core ShapePhys implementation: PSA, SAFR, HMCO
│   ├── configs/
│   │   └── models/blip2/                 # BLIP-2 model configuration files
│   └── ...                               # Customized LAVIS framework components
└── README.md
```

[⬆ Back to top](#top)



## 🔧 Important Arguments


| Argument | Description | Default |
| --- | --- | --- |
| `--dataset` | Dataset name: `cirr`, `fashioniq`, or `shoes` | `cirr` |
| `--cirr_path` | Root path of CIRR dataset | `.` |
| `--fashioniq_path` | Root path of FashionIQ dataset | `.` |
| `--model_dir` | Directory for checkpoints, logs, and metrics | `./test` |
| `--noise_ratio` | Ratio of noisy triplets for NTC simulation | `0.8` |
| `--batch_size` | Training batch size | `256` |
| `--num_epochs` | Number of training epochs | `20` |
| `--lr` | Base learning rate | `2e-5` |
| `--device` | CUDA device | `cuda:0` |
| `--lambda_phy` | Weight for physical consistency loss | `1.0` |
| `--beta_kl` | Weight for KL regularization | `0.05` |
| `--gamma_decay` | Decay coefficient for Harmony Score | `0.05` |


[⬆ Back to top](#top)



## 🤝 Acknowledgement

This repository is built upon the excellent [LAVIS](https://github.com/salesforce/LAVIS) framework and BLIP-2 architecture. We also thank the creators of [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq), [CIRR](https://github.com/Cuberick-Orion/CIRR), and prior robust CIR/NCL studies for their valuable contributions to the community.

[⬆ Back to top](#top)



## ✉️ Contact

If you have any questions, please open an issue in the GitHub repository or contact the authors.

[⬆ Back to top](#top)

<!-- 

## 📝 Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@article{shapephys2026,
  title   = {ShapePhys: Struct-Harmonized Adaptive Physical Rectification for Robust Composed Image Retrieval},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026}
}
```

[⬆ Back to top](#top) -->



## 🫡 Support & Contributing

We welcome all forms of contributions\! If you have any questions, ideas, or find a bug, please feel free to:

  - Open an [Issue](https://github.com/Lee-zixu/ShapePhys/issues) for discussions or bug reports.
  - Submit a [Pull Request](https://github.com/Lee-zixu/ShapePhys/pulls) to improve the codebase.

[⬆ Back to top](#top)

<div align="center">
<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="500" alt="ShapePhys Demo">

<br><br>

  <a href="https://github.com/Lee-zixu/ShapePhys">
    <img src="https://img.shields.io/badge/⭐_Star_US-000000?style=for-the-badge&logo=github&logoColor=00D9FF" alt="Star">
  </a>
  <a href="https://github.com/Lee-zixu/ShapePhys/issues">
    <img src="https://img.shields.io/badge/🐛_Report_Issues-000000?style=for-the-badge&logo=github&logoColor=FF6B6B" alt="Issues">
  </a>
  <a href="https://github.com/Lee-zixu/ShapePhys/pulls">
    <img src="https://img.shields.io/badge/🧐_Pull_Requests-000000?style=for-the-badge&logo=github&logoColor=4ECDC4" alt="Pull Request">
  </a>

<br><br>
<a href="https://github.com/Lee-zixu/ShapePhys">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=00D9FF&center=true&vCenter=true&width=500&lines=Thank+you+for+visiting+ShapePhys!;Looking+forward+to+your+attention!" alt="Typing SVG">
  </a>

</div>

