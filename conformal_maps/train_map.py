"""Train the performance-aware map (full fine-tuning of the encoder) for one benchmark and lambda.

Writes, under <runs>/<benchmark>/:
    raw/embeddings_<split>.npy                 pretrained encoder (if not already there)
    map_lam<lambda>/step_<n>/embeddings_*.npy  ten evenly spaced training snapshots
    map_lam<lambda>/final/embeddings_*.npy     the final model

    python -m conformal_maps.train_map --config configs/map/mmlu.yaml --lam 1
"""
import argparse
import os

import numpy as np

from conformal_maps.data import SPLITS, load_splits
from conformal_maps.losses import MapLoss
from conformal_maps.training import Snapshots, base_model, load_config, seed_everything, to_training_ds, train


def encode(model, texts):
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False, batch_size=24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--seed", type=int, default=None, help="data split and training seed")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--save-model", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, seed=a.seed)
    seed_everything(cfg["seed"])

    b = cfg["benchmark"]
    splits = load_splits(b, cfg["seed"])
    run_dir = f"{a.runs}/{b}/map_lam{a.lam:g}"
    raw_dir = f"{a.runs}/{b}/raw"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    print(" | ".join(f"{s} {len(splits[s]['question'])}" for s in SPLITS), flush=True)

    model = base_model(cfg)
    raw = {s: encode(model, list(splits[s]["question"])) for s in SPLITS}
    for s in SPLITS:
        if not os.path.exists(f"{raw_dir}/embeddings_{s}.npy"):
            np.save(f"{raw_dir}/embeddings_{s}.npy", raw[s])

    snap = Snapshots(splits, run_dir, lambda m, t: m.encode(t, convert_to_numpy=True, show_progress_bar=False,
                                                           batch_size=cfg["training"]["per_device_eval_batch_size"]),
                     n=cfg.get("n_snapshots", 10))
    trainer = train(cfg, model, MapLoss(a.lam), to_training_ds(splits["train"], raw["train"]), [snap], run_dir)

    model = trainer.model
    model.eval()
    os.makedirs(f"{run_dir}/final", exist_ok=True)
    for s in SPLITS:
        np.save(f"{run_dir}/final/embeddings_{s}.npy", encode(model, list(splits[s]["question"])))
    if a.save_model:
        model.save(f"{run_dir}/final/model")
    print(f"done: {run_dir} (step {trainer.state.global_step})", flush=True)


if __name__ == "__main__":
    main()
