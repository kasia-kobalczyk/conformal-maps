# Conformal Maps for LLM Evaluation: Learning Behavior-Aware Instruction Geometry

Thomas Pouplin\*, Katarzyna Kobalczyk\*, Mihaela van der Schaar (University of Cambridge). \*Equal contribution.

Published as a conference paper at ICLR 2027.

This is the code to reproduce the main results of the paper: Figure 4 and the geometry
analyses (Figure 3, Table 2). It covers the five benchmarks, the Qwen3-4B-Thinking target policy and
data split seed 0. The comparison has six pipelines:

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

## Layout

```
data/<benchmark>.jsonl.gz     instruction text, subject, binary outcome of Qwen3-4B-Thinking-2507
configs/map/<benchmark>.yaml         map training (λ is passed on the command line)
configs/classifier/<benchmark>.yaml  classifier baseline training
conformal_maps/
  data.py              loading and the seed-determined 80/6.7/6.7/6.7 split
  losses.py            map objective (NCA + λ · distance penalty), classifier head and BCE
  training.py          shared trainer, collator, embedding snapshots
  train_map.py         trains one map; also writes the pretrained (raw) embeddings
  train_classifier.py  trains the classifier baseline; saves pre-head embeddings and head weights
  conformal.py         kernel score, conformal thresholds and sets, K-fold selection
  evaluate.py          candidate generation, selection, calibration, test evaluation
  figure.py            Figure 4 (macro singleton rate with a joint bootstrap interval)
  geometry.py          Figure 3 (B_K vs CLRP_K) and Table 2 (neighborhood statistics)
scripts/run_qwen_seed0.sh
```

The benchmarks are MMLU, TriviaQA, CommonsenseQA (`cqa`), HellaSwag (`swag`) and MedMCQA. MedMCQA
uses four subjects: Dental, Physiology, Biochemistry and Pediatrics. The outcome files contain only
the fields the pipeline uses. The row order fixes the split, so do not reorder the files.

## Setup

```bash
conda create -n cmaps python=3.11 -y && conda activate cmaps
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The encoder is `Qwen/Qwen3-Embedding-0.6B`, pinned to the revision in the configs, and is
downloaded from the Hugging Face Hub. Pin scikit-learn to 1.9.1: other versions can fit slightly
different logistic-regression and MLP baselines.

## Reproducing Figure 4

```bash
bash scripts/run_qwen_seed0.sh                 # all five benchmarks
bash scripts/run_qwen_seed0.sh swag            # or a subset
```

For every benchmark this trains four maps (λ ∈ {0, 0.1, 1, 10}) and one classifier. Each run
stores embeddings of all four splits at ten evenly spaced steps and at the end of training, under
`runs/<benchmark>/`. The script then runs

```bash
python -m conformal_maps.evaluate --runs runs --out results
python -m conformal_maps.figure --results results
```

This writes `results/singleton_rates.csv` (selected configuration, singleton rate, class-wise
coverage and bootstrap interval per benchmark and pipeline), `results/indicators.npz` and
`results/figure4_alpha0.1.{pdf,png}`.


## Expected results

Singleton rate at α = 0.1 (Figure 4):

| benchmark | raw + kernel | raw + logistic | raw + MLP | classifier prob. | classifier + kernel | map + kernel |
|---|---|---|---|---|---|---|
| MMLU | 0.337 | 0.372 | 0.409 | 0.482 | 0.477 | 0.456 |
| TriviaQA | 0.654 | 0.538 | 0.707 | 0.585 | 0.589 | 0.719 |
| CQA | 0.261 | 0.248 | 0.224 | 0.206 | 0.239 | 0.255 |
| HellaSwag | 0.261 | 0.293 | 0.252 | 0.251 | 0.231 | 0.270 |
| MedMCQA | 0.417 | 0.376 | 0.447 | 0.348 | 0.378 | 0.556 |
| **macro** | 0.386 | 0.365 | 0.408 | 0.374 | 0.383 | **0.451** |


## Neighborhood geometry (Figure 3 and Table 2)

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

`--seed k` in `train_map.py`, `train_classifier.py` and `evaluate.py` changes the data split and the
training seed together.


## Citation

```bibtex
@inproceedings{pouplin2027conformal,
  title     = {Conformal Maps for {LLM} Evaluation: Learning Behavior-Aware Instruction Geometry},
  author    = {Pouplin, Thomas and Kobalczyk, Katarzyna and van der Schaar, Mihaela},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
