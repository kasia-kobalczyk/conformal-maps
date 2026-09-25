"""Shared training utilities: config, dataset conversion, collator, trainer and embedding snapshots."""
import json
import os
import random

import numpy as np
import torch
import transformers
import yaml
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments


def load_config(path, **overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def base_model(cfg):
    return SentenceTransformer(cfg["base_model"], revision=cfg.get("revision"))


def to_training_ds(split, original_embeddings=None):
    """Instruction text, outcome, and (for the map) the frozen pretrained embedding of each row."""
    rows = [dict(sentence=q, label=float(r)) for q, r in zip(split["question"], split["reward"])]
    if original_embeddings is not None:
        for row, e in zip(rows, original_embeddings):
            row["original_embedding"] = e
    return Dataset.from_list(rows)


class Collator:
    valid_label_columns = ["label"]

    def __init__(self, model):
        self.model = model

    def __call__(self, features):
        out = {"sentence_features": self.model.tokenize([f["sentence"] for f in features]),
               "labels": [f["label"] for f in features]}
        if "original_embedding" in features[0]:
            out["original_embeddings"] = torch.stack(
                [torch.tensor(f["original_embedding"], dtype=torch.float) for f in features])
        return out


class Trainer(SentenceTransformerTrainer):
    """The loss module receives the whole batch (text features, labels, original embeddings)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = self.loss(model, inputs)
        return (loss, {}) if return_outputs else loss


class SetEpoch(transformers.TrainerCallback):
    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kwargs):
        bs = getattr(train_dataloader, "batch_sampler", None)
        if bs is not None and hasattr(bs, "set_epoch"):
            bs.set_epoch(int(state.epoch))


class Snapshots(transformers.TrainerCallback):
    """Embed all four splits at n evenly spaced optimizer steps -> <run>/step_<n>/embeddings_<split>.npy.

    `encode(model, texts)` returns the representation; `extra(model, dir)` may save more (the head).
    """

    def __init__(self, splits, run_dir, encode, extra=None, n=10):
        self.splits, self.run_dir, self.encode, self.extra, self.n = splits, run_dir, encode, extra, n
        self.steps = set()

    def on_train_begin(self, args, state, control, **kwargs):
        m = state.max_steps
        self.steps = {max(1, round(m * i / self.n)) for i in range(1, self.n + 1)}
        print(f"[snapshots] max_steps={m}, saving at steps {sorted(self.steps)}", flush=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.steps:
            return
        out = f"{self.run_dir}/step_{state.global_step}"
        os.makedirs(out, exist_ok=True)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for s, ds in self.splits.items():
                np.save(f"{out}/embeddings_{s}.npy", self.encode(model, list(ds["question"])).astype(np.float16))
        if self.extra is not None:
            self.extra(model, out)
        if was_training:
            model.train()
        with open(f"{out}/state.json", "w") as f:
            json.dump({"global_step": state.global_step, "epoch": state.epoch, "max_steps": state.max_steps}, f)
        print(f"[snapshots] step {state.global_step} -> {out}", flush=True)


def train(cfg, model, loss, train_ds, callbacks, run_dir):
    args = SentenceTransformerTrainingArguments(
        output_dir=f"{run_dir}/_trainer", seed=cfg["seed"], save_strategy="no", eval_strategy="no",
        report_to=[], remove_unused_columns=False, **cfg["training"])
    # Constant learning rate after a linear warmup, AdamW with PyTorch defaults.
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"])
    sched = transformers.get_constant_schedule_with_warmup(opt, num_warmup_steps=cfg.get("warmup_steps", 100))
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, loss=loss,
                      callbacks=[SetEpoch(), *callbacks], optimizers=(opt, sched),
                      data_collator=Collator(model))
    trainer.train()
    return trainer
