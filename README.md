# Conformal Maps for LLM Evaluation: Learning Behavior-Aware Instruction Geometry

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Paper](https://img.shields.io/badge/Paper-CC%20BY%204.0-orange)

<img src="https://github.com/kasia-kobalczyk/conformal-maps/blob/master/assets/featured.png?raw=true" width="800"/>


## Overview
This repository contains the official implementation of the ICLR 2027 paper [*Conformal Maps for LLM Evaluation: Learning Behavior-Aware Instruction Geometry*](https://openreview.net/pdf?id=rXNJlCzWCL).
It provides code to:
- Train conformal maps and the end-to-end classifier baseline
- Select, calibrate and evaluate the six conformal pipelines compared in the paper
- Reproduce the main results: Figure 4 and the geometry analyses (Figure 3 and Table 2)

It covers the five benchmarks, the Qwen3-4B-Thinking target model and data split seed 0.

**Hardware requirements:** a GPU is needed to fine-tune the `Qwen/Qwen3-Embedding-0.6B` encoder.

### Repository Structure

```
.
├── conformal_maps/       # Core library code
│   ├── data.py              # loading and the seed-determined 80/6.7/6.7/6.7 split
│   ├── losses.py            # map objective (NCA + λ · distance penalty), classifier head and BCE
│   ├── training.py          # shared trainer, collator, embedding snapshots
│   ├── train_map.py         # trains one map; also writes the pretrained (raw) embeddings
│   ├── train_classifier.py  # trains the classifier baseline; saves pre-head embeddings and head weights
│   ├── conformal.py         # kernel score, conformal thresholds and sets, K-fold selection
│   ├── evaluate.py          # candidate generation, selection, calibration, test evaluation
│   ├── figure.py            # Figure 4 (macro singleton rate with a joint bootstrap interval)
│   └── geometry.py          # Figure 3 (B_K vs CLRP_K) and Table 2 (neighborhood statistics)
├── configs/              # Training configs: map/<benchmark>.yaml, classifier/<benchmark>.yaml
├── data/                 # <benchmark>.jsonl.gz: instruction text, subject, binary outcome
├── scripts/              # End-to-end run script
├── requirements.txt      # Pinned dependencies
└── README.md
```

### Pipelines

| pipeline | representation | score |
|---|---|---|
| raw + kernel | pretrained encoder | kernel support |
| raw + logistic | pretrained encoder | logistic regression |
| raw + MLP | pretrained encoder | MLP |
| classifier probability | fine-tuned classifier | its own sigmoid head |
| classifier + kernel | fine-tuned classifier (pre-head) | kernel support |
| **map + kernel (ours)** | learned map | kernel support |

All pipelines share one protocol:

- D_train is the reference bank for the kernel score and is used to fit every model.
- D_val selects every configuration choice by stratified 5-fold conformal cross-validation. The
  criterion is the singleton rate at α = 0.1.
- D_calib gives the label-conditional split-conformal thresholds, computed once after selection.
- D_test is evaluated once.

## Step 0. Environment

Install and activate the conda environment with:

```
conda create -n cmaps python=3.11 -y
conda activate cmaps
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The encoder is `Qwen/Qwen3-Embedding-0.6B`, pinned to the revision in the configs, and is
downloaded from the Hugging Face Hub. Pin scikit-learn to 1.9.1: other versions can fit slightly
different logistic-regression and MLP baselines.

## Step 1. Data

The instruction–outcome data is included under `data/`: one file per benchmark with the instruction
text, the subject and the binary outcome of Qwen3-4B-Thinking-2507. The benchmarks are MMLU, TriviaQA,
CommonsenseQA (`cqa`), HellaSwag (`swag`) and MedMCQA. MedMCQA uses four subjects: Dental, Physiology,
Biochemistry and Pediatrics. The outcome files contain only the fields the pipeline uses. The row
order fixes the split, so do not reorder the files.

Note: External datasets are subject to their original licenses and are not covered by this repository’s license.

## Step 2. Training and Conformal Evaluation (paper Figure 4)

To train all models and evaluate the six pipelines run:

```
bash scripts/run_qwen_seed0.sh
```

To run a subset of the benchmarks, pass their names:

```
bash scripts/run_qwen_seed0.sh swag
```

For every benchmark this trains four maps (λ ∈ {0, 0.1, 1, 10}) and one classifier. Each run
stores embeddings of all four splits at ten evenly spaced steps and at the end of training, under
`runs/<benchmark>/`. The script then runs

```
python -m conformal_maps.evaluate --runs runs --out results
python -m conformal_maps.figure --results results
```

This writes `results/singleton_rates.csv` (selected configuration, singleton rate, class-wise
coverage and bootstrap interval per benchmark and pipeline), `results/indicators.npz` and
`results/figure4_alpha0.1.{pdf,png}`.

`--seed k` in `train_map.py`, `train_classifier.py` and `evaluate.py` changes the data split and the
training seed together.

### Expected results

Singleton rate at α = 0.1 (Figure 4):

| benchmark | raw + kernel | raw + logistic | raw + MLP | classifier prob. | classifier + kernel | map + kernel |
|---|---|---|---|---|---|---|
| MMLU | 0.337 | 0.372 | 0.409 | 0.482 | 0.477 | 0.456 |
| TriviaQA | 0.654 | 0.538 | 0.707 | 0.585 | 0.589 | 0.719 |
| CQA | 0.261 | 0.248 | 0.224 | 0.206 | 0.239 | 0.255 |
| HellaSwag | 0.261 | 0.293 | 0.252 | 0.251 | 0.231 | 0.270 |
| MedMCQA | 0.417 | 0.376 | 0.447 | 0.348 | 0.378 | 0.556 |
| **macro** | 0.386 | 0.365 | 0.408 | 0.374 | 0.383 | **0.451** |

## Step 3. Neighborhood Geometry (paper Figure 3 and Table 2)

```bash
python -m conformal_maps.geometry --runs runs --results results
```

Queries are D_test and the reference bank is D_train.

- **Figure 3** (`figure3_K50.pdf`, `geometry_tradeoff.csv`) plots behavioral ordering B_K against
  conditional local rank preservation CLRP_K. Both are computed on the pretrained K-neighborhoods,
  for K ∈ {25, 50, 100}. Each λ is shown at its final checkpoint, with 95% bootstrap intervals
  over test queries.
- **Table 2** (`table2.csv`, `geometry_table2.csv`) gives four statistics of each representation's
  own 50-nearest neighborhoods: behavioral coherence, topical retention, homogeneous share and
  outcome AUC. They are reported for the pretrained encoder, as a level, and for the map and the
  classifier, as changes against it. The map and classifier checkpoints are those selected by
  `evaluate.py`.

The paper's Table 2 averages three training seeds; the table written here is computed from the
seed-0 runs of this repository.

---

## Citation

```bibtex
@inproceedings{
pouplin2027conformal,
title={Conformal Maps for {LLM} Evaluation: Learning Behavior-Aware Instruction Geometry},
author={Thomas Pouplin and Katarzyna Kobalczyk and Mihaela van der Schaar},
booktitle={The Fifteenth International Conference on Learning Representations},
year={2027},
url={https://openreview.net/forum?id=rXNJlCzWCL}
}
```
