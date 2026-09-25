"""Train the classifier baseline: the same encoder with a linear sigmoid head, fine-tuned end to end
with binary cross-entropy on the policy outcomes.

Writes, under <runs>/<benchmark>/classifier/:
    step_<n>/embeddings_<split>.npy, head_w.npy, head_b.npy   ten evenly spaced snapshots
    final/embeddings_<split>.npy                              the final encoder

The saved embeddings are the encoder output before the head (for classifier + kernel); the head
weights give the classifier's own probability (classifier probability).

    python -m conformal_maps.train_classifier --config configs/classifier/mmlu.yaml
"""
import argparse
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from conformal_maps.data import SPLITS, load_splits
from conformal_maps.losses import BCELoss, PredictionHead
from conformal_maps.training import Snapshots, base_model, load_config, seed_everything, to_training_ds, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="data split and training seed")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    cfg = load_config(a.config, seed=a.seed)
    seed_everything(cfg["seed"])

    b = cfg["benchmark"]
    splits = load_splits(b, cfg["seed"])
    run_dir = f"{a.runs}/{b}/classifier"
    os.makedirs(run_dir, exist_ok=True)
    bs = cfg["training"]["per_device_eval_batch_size"]

    encoder = base_model(cfg)
    model = SentenceTransformer(modules=[encoder, PredictionHead(encoder.get_sentence_embedding_dimension())])

    def encode(m, texts):                       # the representation before the head
        return m[0].encode(texts, convert_to_numpy=True, show_progress_bar=False, batch_size=bs)

    def save_head(m, out):
        lin = m[1].linear[0]
        np.save(f"{out}/head_w.npy", lin.weight.detach().float().cpu().numpy().reshape(-1))
        np.save(f"{out}/head_b.npy", lin.bias.detach().float().cpu().numpy().reshape(-1))

    snap = Snapshots(splits, run_dir, encode, save_head, n=cfg.get("n_snapshots", 10))
    trainer = train(cfg, model, BCELoss(), to_training_ds(splits["train"]), [snap], run_dir)

    model = trainer.model
    model.eval()
    os.makedirs(f"{run_dir}/final", exist_ok=True)
    with torch.no_grad():
        for s in SPLITS:
            np.save(f"{run_dir}/final/embeddings_{s}.npy",
                    encode(model, list(splits[s]["question"])).astype(np.float16))
    print(f"done: {run_dir} (step {trainer.state.global_step})", flush=True)


if __name__ == "__main__":
    main()
