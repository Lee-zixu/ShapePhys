<a id="top"></a>
<div align="center">

  <h1>ShapePhys: Structural Harmony-guided Adaptive Physical Rectification for Robust Composed Image Retrieval</h1>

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

**ShapePhys** (**Structural Harmony-guided AdaPtivE Physical rectification**) is a robust learning framework for **Composed Image Retrieval (CIR)**, where the goal is to retrieve a target image according to a multimodal query consisting of a reference image and a modification text.

Existing CIR methods typically assume that each training triplet has a correct correspondence among the reference image, modification text, and target image. However, real-world CIR datasets inevitably contain **Noisy Triplet Correspondence (NTC)** due to annotation cost, subjective bias, and ambiguous multimodal descriptions. Such noise can severely degrade cross-modal alignment and retrieval robustness.

ShapePhys addresses NTC from a new perspective of **explicit structural verification** and **orthogonal physical isolation**. Instead of relying only on fragile high-level semantic similarity, ShapePhys decouples visual physical structure, audits triplet self-consistency, and adaptively rectifies composed features under confidence-aware supervision.

[⬆ Back to top](#top)



## 📢 News

- **[2026-06-18]** The implementation of **ShapePhys** is released.
- **[2026-07-02]** Release the implementation of the extended benchmark suite: **OACIR**, **M-CIRR**, and **M-FashionIQ**.

[⬆ Back to top](#top)



## ✨ Key Features

- 🧭 **Physical Structure Auditor (PSA)**: Decouples visual physical structure through a non-parametric mechanism and establishes explicit structural verification criteria beyond unstable high-level semantics.
- 🎼 **Harmony Score**: Quantifies triplet self-consistency by comparing the expected transformation implied by the reference image and modification text with the actual structural transformation between the reference and target images.
- 🧩 **Structure-Adaptive Feature Rectification (SAFR)**: Introduces an orthogonal isolation mechanism guided by the Harmony Score to block cross-modal alignment pollution from mismatched triplet elements.
- 🎯 **Harmony-Modulated Contrastive Optimization (HMCO)**: Builds a confidence-aware multi-track supervision paradigm that dynamically calibrates optimization gradients for mixed-quality data.
- 🛡️ **Robustness to NTC**: Supports controlled noisy-triplet training via `--noise_ratio`, including reference-image, modification-text, and target-image mismatch simulation.
- 🌍 **Five-benchmark CIR coverage**: Supports conventional **CIRR/FashionIQ**, open-domain **OACIR**, and multi-modification **M-CIRR/M-FashionIQ** benchmarks.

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
git clone https://github.com/Lee-zixu/ShapePhys.git
cd ShapePhys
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

> **Note:** ShapePhys is implemented on top of the BLIP-2/LAVIS codebase. The core ShapePhys model is registered as `ShapePhys` in `lavis/models/blip2_models/ShapePhys.py`.

[⬆ Back to top](#top)



## 📂 Data Preparation

ShapePhys now supports the five-benchmark suite reported in the TPAMI submission:

- **FashionIQ** and **CIRR**: conventional composed image retrieval benchmarks.
- **OACIR**: open-domain attribute/object-aware CIR benchmark with Fashion, Car, Product, and Landmark domains.
- **M-FashionIQ** and **M-CIRR**: multi-modification CIR benchmarks using richer modification texts.

Please download each dataset from its official source and keep the file names expected by the loaders. The first run may generate cache files such as `fashion_iq_data.json`, `cirr_val_queries.pkl`, `m_fashion_iq_data.json`, `mcirr_val_queries.pkl`, and `mcirr_test_queries.pkl` under the dataset root.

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
└── resized_image/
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

### OACIR Directory Structure

The unified OACIR loader is implemented as `OACIRRDataset` in `data_utils.py`. By default, `train.py --task oacir` expects the root path `./Datasets/OACIRR` and supports the following variants:

| Variant | Image directory | Annotation directory |
| --- | --- | --- |
| `Union` | `OACIRR-Union` | `OACIRR-Union/oacirr-union` |
| `Fashion` | `OACIRR-Subset/OACIRR-Fashion` | `OACIRR-Subset/OACIRR-Fashion/oacirr-fashion` |
| `Car` | `OACIRR-Subset/OACIRR-Car` | `OACIRR-Subset/OACIRR-Car/oacirr-car` |
| `Product` | `OACIRR-Subset/OACIRR-Product` | `OACIRR-Subset/OACIRR-Product/oacirr-product` |
| `Landmark` | `OACIRR-Subset/OACIRR-Landmark` | `OACIRR-Subset/OACIRR-Landmark/oacirr-landmark` |

Expected root layout:

```text
OACIRR/
├── OACIRR-Union/
│   └── oacirr-union/
│       ├── quadruple_captions/
│       │   ├── caption_full.train.json
│       │   └── caption_full.val.json
│       ├── image_splits/
│       │   ├── split.train.json
│       │   └── split.val.json
│       └── image_bounding_box/
│           ├── bounding_box.train.json
│           └── bounding_box.val.json
├── OACIRR-Subset/
│   ├── OACIRR-Fashion/
│   ├── OACIRR-Car/
│   ├── OACIRR-Product/
│   └── OACIRR-Landmark/
└── OACIRR-CrossDomain/
    ├── WO-Fashion/
    ├── WO-Car/
    ├── WO-Product/
    └── WO-Landmark/
```

Each OACIR annotation directory should contain `quadruple_captions/`, `image_splits/`, and `image_bounding_box/`. The loader uses `modification_text_mllm`, `reference`, `target`, `reference_bounding_box`, and `object_category` fields, and can optionally use entity prompts or region highlighting.

### M-FashionIQ Directory Structure

M-FashionIQ follows the FashionIQ image split and resized image layout, but uses multi-modification caption files with the `.mmt.json` suffix:

```text
M-FashionIQ/
├── captions/
│   ├── cap.dress.train.mmt.json
│   ├── cap.dress.val.mmt.json
│   ├── cap.shirt.train.mmt.json
│   ├── cap.shirt.val.mmt.json
│   ├── cap.toptee.train.mmt.json
│   └── cap.toptee.val.mmt.json
├── image_splits/
│   ├── split.dress.train.json
│   ├── split.dress.val.json
│   ├── split.shirt.train.json
│   ├── split.shirt.val.json
│   ├── split.toptee.train.json
│   └── split.toptee.val.json
└── resized_image/
    ├── dress/
    ├── shirt/
    └── toptee/
```

The `M_FashionIQ` loader reads the `mmt` field as the modification text and reports R@10/R@50 for Dress, Shirt, and Toptee.

### M-CIRR Directory Structure

M-CIRR follows CIRR image splits but uses multi-modification captions with `.mmt.json` files:

```text
M-CIRR/
├── captions/
│   ├── cap.rc2.train.mmt.json
│   ├── cap.rc2.val.mmt.json
│   └── cap.rc2.test1.json
├── image_splits/
│   ├── split.rc2.train.json
│   ├── split.rc2.val.json
│   └── split.rc2.test1.json
├── train/
├── dev/
└── test1/
```

The `M_CIRR` loader uses `reference`, `mmt`, `target_hard`, and `img_set['members']` for validation. Metrics include R@1/R@5/R@10/R@50 and subset recall Rsub@1/Rsub@2/Rsub@3.

[⬆ Back to top](#top)



## 🚀 Quick Start

### 1. Training

The unified training entry point is `train.py`. It has two task modes:

- `--task mcir`: conventional and multi-modification CIR benchmarks, including `cirr`, `fashioniq`, `mcirr`, and `mfashioniq`.
- `--task oacir`: OACIR benchmark variants, including `Fashion`, `Car`, `Product`, `Landmark`, and `Union`.

The key robustness option is `--noise_ratio` / `--noise-ratio`, which simulates NTC by perturbing a given proportion of triplets. The implementation distributes the perturbation across reference-image, modification-text, and target-image mismatches.

#### Training on CIRR

```bash
python train.py \
  --task mcir \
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
  --task mcir \
  --dataset fashioniq \
  --fashioniq_path /path/to/FashionIQ/ \
  --model_dir ./checkpoints/shapephys_fashioniq_noise0.2 \
  --noise_ratio 0.2 \
  --batch_size 256 \
  --num_epochs 20 \
  --lr 2e-5 \
  --device cuda:0
```

#### Training on OACIR

Train on the unified OACIR training set and validate on all four OACIR domains:

```bash
python train.py \
  --task oacir \
  --dataset Union \
  --data-root /path/to/OACIRR/ \
  --save-dir ./checkpoints \
  --noise-ratio 0.2 \
  --batch-size 128 \
  --num-epochs 50 \
  --learning-rate 1e-5 \
  --save-training \
  --save-best
```

Train a single OACIR domain:

```bash
python train.py \
  --task oacir \
  --dataset Fashion \
  --data-root /path/to/OACIRR/ \
  --save-dir ./checkpoints \
  --noise-ratio 0.2
```

Available OACIR `--dataset` values are `Fashion`, `Car`, `Product`, `Landmark`, and `Union`.

#### Training on M-CIRR

```bash
python train.py \
  --task mcir \
  --dataset mcirr \
  --mcirr_path /path/to/M-CIRR/ \
  --model_dir ./checkpoints/shapephys_mcirr_noise0.2 \
  --noise_ratio 0.2 \
  --batch_size 256 \
  --num_epochs 20 \
  --lr 2e-5 \
  --device cuda:0
```

#### Training on M-FashionIQ

```bash
python train.py \
  --task mcir \
  --dataset mfashioniq \
  --mfashioniq_path /path/to/M-FashionIQ/ \
  --model_dir ./checkpoints/shapephys_mfashioniq_noise0.2 \
  --noise_ratio 0.2 \
  --batch_size 256 \
  --num_epochs 20 \
  --lr 2e-5 \
  --device cuda:0
```

### 2. Evaluation and Submission

Validation is integrated into the training loops:

- **OACIR**: `train.py --task oacir` reports RID@1/RID@3/RID@5 and R@1/R@5/R@10/R@50 for each selected OACIR variant.
- **M-CIRR**: `train.py --task mcir --dataset mcirr` reports R@K and Rsub@K via `test.test_mcirr_valset`.
- **M-FashionIQ**: `train.py --task mcir --dataset mfashioniq` reports category-wise Dress/Shirt/Toptee R@10/R@50 via `test.test`.
- **CIRR/FashionIQ**: conventional validation follows the original CIRR/FashionIQ protocols.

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
├── datasets.py                           # MCIR loaders: FashionIQ/CIRR/M-FashionIQ/M-CIRR and NTC simulation
├── test.py                               # MCIR validation utilities for FashionIQ/M-FashionIQ/M-CIRR
├── evaluate.py                           # OACIR/FashionIQ/CIRR validation utilities
├── cirr_sub_BLIP2.py                     # CIRR test-set submission generation
├── data_utils.py                         # OACIRRDataset, BLIP-style CIR loaders, and preprocessing utilities
├── utils.py                              # Logging, metrics, and helper functions
├── lavis/
│   ├── models/
│   │   ├── __init__.py                   # Registers ShapePhys in the LAVIS model zoo
│   │   └── blip2_models/
│   │       └── ShapePhys.py              # Core ShapePhys implementation: PSA, SAFR, HMCO
│   ├── configs/
│   │   └── models/blip2/                 # BLIP-2 model configuration files
│   └── ...                               # Customized LAVIS framework components
└── README.md
```

[⬆ Back to top](#top)



## 🔧 Important Arguments


| Argument | Description | Default |
| --- | --- | --- |
| `--task` | Training mode: `mcir` for CIRR/FashionIQ/M-CIRR/M-FashionIQ, `oacir` for OACIR | required |
| `--dataset` | MCIR: `cirr`, `fashioniq`, `mcirr`, `mfashioniq`; OACIR: `Fashion`, `Car`, `Product`, `Landmark`, `Union` | task-dependent |
| `--cirr_path` | Root path of CIRR dataset in `--task mcir` | `./cirr_data/CIRR/` |
| `--fashioniq_path` | Root path of FashionIQ dataset in `--task mcir` | `./data/CIR_data/fashion_iq_data/` |
| `--mcirr_path` | Root path of M-CIRR dataset in `--task mcir` | `./cirr_data/CIRR/` |
| `--mfashioniq_path` | Root path of M-FashionIQ dataset in `--task mcir` | `./data/CIR_data/fashion_iq_data/` |
| `--data-root` | Root path of OACIR/OACIRR in `--task oacir` | `./Datasets/OACIRR` |
| `--model_dir` | MCIR directory for checkpoints, logs, and metrics | `./test` |
| `--save-dir` | OACIR directory for checkpoints and validation CSVs | `./checkpoints` |
| `--noise_ratio` | MCIR noisy-triplet ratio for NTC simulation | `0.8` |
| `--noise-ratio` | OACIR noisy-triplet ratio for NTC simulation | `0.0` |
| `--batch_size` / `--batch-size` | Training batch size for MCIR / OACIR | `256` / `128` |
| `--num_epochs` / `--num-epochs` | Number of training epochs for MCIR / OACIR | `20` / `50` |
| `--lr` / `--learning-rate` | Base learning rate for MCIR / OACIR | `2e-5` / `1e-5` |
| `--device` | CUDA device for MCIR mode | `cuda:0` |
| `--lambda_phy` | Weight for physical consistency loss in MCIR mode | `1.0` |
| `--beta_kl` | Weight for KL regularization in MCIR mode | `0.05` |
| `--gamma_decay` | Decay coefficient for Harmony Score in MCIR mode | `0.05` |
| `--highlight-training` / `--highlight-inference` | Optional OACIR region-highlight strategy | disabled |
| `--text-entity` | Optional OACIR personalized entity prompt | disabled |


[⬆ Back to top](#top)



## 🤝 Acknowledgement

This repository is built upon the excellent [LAVIS](https://github.com/salesforce/LAVIS) framework and BLIP-2 architecture. We also thank the creators of [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq), [CIRR](https://github.com/Cuberick-Orion/CIRR), OACIR, M-CIRR, M-FashionIQ, and prior robust CIR/NCL studies for their valuable contributions to the community.

[⬆ Back to top](#top)



## ✉️ Contact

If you have any questions, please open an issue in the GitHub repository or contact the authors.

[⬆ Back to top](#top)

<!-- 

## 📝 Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@article{shapephys2026,
  title   = {ShapePhys: Structural Harmony-guided Adaptive Physical Rectification for Robust Composed Image Retrieval},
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

