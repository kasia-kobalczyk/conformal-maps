"""Figure 4: six pipelines, each selected on D_val by 5-fold CV and evaluated once on D_test.

    raw_kernel   pretrained encoder + kernel-support score
    raw_logreg   pretrained encoder + logistic regression
    raw_mlp      pretrained encoder + MLP
    clf_prob     fine-tuned classifier, its own probability
    clf_kernel   fine-tuned classifier encoder + kernel-support score
    map_kernel   learned map + kernel-support score (ours)

Every pipeline uses D_train (reference bank / probe fitting), D_val (selection), D_calib (the
thresholds, computed once after selection) and D_test (evaluated once) in the same way.

Expected layout under --runs (written by train_map.py and train_classifier.py):

    <runs>/<benchmark>/raw/embeddings_<split>.npy
    <runs>/<benchmark>/map_lam<lambda>/{step_<n>,final}/embeddings_<split>.npy
    <runs>/<benchmark>/classifier/{step_<n>,final}/embeddings_<split>.npy   (+ head_w.npy, head_b.npy)

    python -m conformal_maps.evaluate --runs runs --out results
"""
import argparse
import copy
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from conformal_maps.conformal import (ETAS, FOLD_SEED, cosine_distances, cp_metrics, kernel_probs,
                                      normalize, prediction_sets, select, val_folds)
from conformal_maps.data import BENCHMARKS, SPLITS, labels

PIPELINES = ["raw_kernel", "raw_logreg", "raw_mlp", "clf_prob", "clf_kernel", "map_kernel"]
LAMBDAS = [0.0, 0.1, 1.0, 10.0]
CS = [0.01, 0.1, 1.0, 10.0, 100.0]
HIDDEN = [128, 256, 512]
MLP_EPOCHS, MLP_SNAPSHOTS = 60, 10


def load(d, splits=SPLITS):
    return {s: normalize(np.load(f"{d}/embeddings_{s}.npy")) for s in splits}


def checkpoints(run):
    """[(step, kind, dir)] for the snapshots and the final model of one training run.

    The final model is at the same step as the last snapshot; both are candidates.
    """
    out = [(json.load(open(f"{d}/state.json"))["global_step"], "snapshot", d)
           for d in sorted(glob.glob(f"{run}/step_*"))]
    if os.path.exists(f"{run}/final/embeddings_test.npy"):
        out.append((max((o[0] for o in out), default=0), "final", f"{run}/final"))
    return sorted(out, key=lambda o: (o[0], o[1]))


# ----------------------------------------------------------------- candidates
# A candidate carries its D_val probabilities `pv` (for selection) and a recipe that produces the
# D_calib / D_test probabilities once it has been selected.

def kernel_cands(E, bank_y, src, tag=""):
    Dv = cosine_distances(E["val"], E["train"])
    return [dict(cfg=f"{tag}eta={eta:g}", pv=kernel_probs(Dv, bank_y, eta),
                 recipe=dict(kind="kernel", src=src, eta=eta)) for eta in ETAS]


def logreg_cands(E, y, src):
    out = []
    for C in CS:
        with threadpool_limits(limits=1):          # BLAS thread count changes the fitted weights
            m = LogisticRegression(max_iter=3000, C=C).fit(E["train"], y["train"])
            pv = m.predict_proba(E["val"])
        out.append(dict(cfg=f"C={C:g}", pv=(pv[:, 1], pv[:, 0]), recipe=dict(kind="probe", src=src, model=m)))
    return out


def mlp_cands(E, y, src, seed=0):
    """Fixed budget of 60 epochs with ten evenly spaced snapshots, like the learned representations."""
    marks = {max(1, round(MLP_EPOCHS * i / MLP_SNAPSHOTS)) for i in range(1, MLP_SNAPSHOTS + 1)}
    out = []
    for h in HIDDEN:
        est = MLPClassifier(hidden_layer_sizes=(h,), max_iter=1, warm_start=True,
                            early_stopping=False, random_state=seed)
        for epoch in range(1, MLP_EPOCHS + 1):
            with warnings.catch_warnings(), threadpool_limits(limits=1):
                warnings.simplefilter("ignore", ConvergenceWarning)
                est.fit(E["train"], y["train"])
            if epoch in marks:
                m = copy.deepcopy(est)
                with threadpool_limits(limits=1):
                    pv = m.predict_proba(E["val"])
                out.append(dict(cfg=f"hidden={h},epoch={epoch}", pv=(pv[:, 1], pv[:, 0]),
                                recipe=dict(kind="probe", src=src, model=m)))
    return out


def head_probs(E, wb):
    w, b = wb
    p = 1.0 / (1.0 + np.exp(-(E.astype(np.float64) @ w + b)))
    return p, 1 - p


def realise(recipe, bank_y):
    """(p1, p0) on D_calib and D_test for the selected candidate."""
    E = load(recipe["src"])
    if recipe["kind"] == "kernel":
        return {s: kernel_probs(cosine_distances(E[s], E["train"]), bank_y, recipe["eta"])
                for s in ("calib", "test")}
    if recipe["kind"] == "probe":
        with threadpool_limits(limits=1):
            return {s: (recipe["model"].predict_proba(E[s])[:, 1], recipe["model"].predict_proba(E[s])[:, 0])
                    for s in ("calib", "test")}
    return {s: head_probs(E[s], recipe["wb"]) for s in ("calib", "test")}


def candidates(root, y, lambdas):
    """{pipeline: [candidate]} for one benchmark, in a fixed generation order (the last tie-break)."""
    bank = y["train"]
    raw = load(f"{root}/raw", ("train", "val"))
    fam = {"raw_kernel": kernel_cands(raw, bank, f"{root}/raw"),
           "raw_logreg": logreg_cands(raw, y, f"{root}/raw"),
           "raw_mlp": mlp_cands(raw, y, f"{root}/raw")}
    fam["clf_prob"], fam["clf_kernel"] = [], []
    for step, kind, d in checkpoints(f"{root}/classifier"):
        E = load(d, ("train", "val"))
        fam["clf_kernel"] += kernel_cands(E, bank, d, f"step={step}({kind}),")
        if os.path.exists(f"{d}/head_w.npy"):
            wb = (np.load(f"{d}/head_w.npy").astype(np.float64), float(np.load(f"{d}/head_b.npy").reshape(-1)[0]))
            fam["clf_prob"].append(dict(cfg=f"step={step}", pv=head_probs(E["val"], wb),
                                        recipe=dict(kind="head", src=d, wb=wb)))
    fam["map_kernel"] = []
    for lam in sorted(lambdas):
        for step, kind, d in checkpoints(f"{root}/map_lam{lam:g}"):
            fam["map_kernel"] += kernel_cands(load(d, ("train", "val")), bank, d,
                                              f"lam={lam:g},step={step}({kind}),")
    return {k: v for k, v in fam.items() if v}


def evaluate(probs, y, alpha, draws):
    (p1c, p0c), (p1t, p0t) = probs["calib"], probs["test"]
    conf = np.where(y["calib"] == 1, p1c, p0c)
    in0, in1 = prediction_sets(conf, y["calib"], p1t, p0t, alpha)
    m = cp_metrics(in0, in1, y["test"])
    single = (in0.astype(int) + in1.astype(int)) == 1
    b = [single[ix].mean() for ix in draws]
    m["singleton_rate_lo"], m["singleton_rate_hi"] = np.percentile(b, [2.5, 97.5])
    return m, single


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--benchmarks", nargs="*", default=BENCHMARKS)
    ap.add_argument("--lambdas", type=float, nargs="*", default=LAMBDAS)
    ap.add_argument("--alphas", type=float, nargs="*", default=[0.1])
    ap.add_argument("--alpha-sel", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0, help="data split seed")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, indicators = [], {}
    for b in args.benchmarks:
        y = labels(b, args.seed)
        folds = val_folds(y["val"], 5, FOLD_SEED)
        print(f"\n=== {b}: " + " | ".join(f"{s} {len(y[s])}" for s in SPLITS), flush=True)
        rng = np.random.default_rng(0)             # test bootstrap, stratified by outcome
        pools = [np.flatnonzero(y["test"] == c) for c in (0, 1)]
        draws = [np.concatenate([rng.choice(p, len(p), replace=True) for p in pools])
                 for _ in range(args.n_boot)]
        indicators[f"{b}|_y_test"] = y["test"]
        for name, cands in candidates(f"{args.runs}/{b}", y, args.lambdas).items():
            w = select(cands, y["val"], folds, args.alpha_sel)
            probs = realise(w["recipe"], y["train"])
            for alpha in args.alphas:
                m, single = evaluate(probs, y, alpha, draws)
                indicators[f"{b}|{name}|{alpha:g}"] = single
                rows.append(dict(benchmark=b, pipeline=name, alpha=alpha, config=w["cfg"],
                                 source=w["recipe"]["src"],
                                 n_candidates=len(cands), cv_singleton=w["cv_singleton"], **m))
                if alpha == args.alpha_sel:
                    print(f"  {name:11s} {len(cands):4d} cands  cv={w['cv_singleton']:.3f}  "
                          f"{w['cfg']:40s} singleton={m['singleton_rate']:.3f}  "
                          f"coverage {m['coverage_y0']:.3f}/{m['coverage_y1']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out}/singleton_rates.csv", index=False)
    np.savez_compressed(f"{args.out}/indicators.npz", **indicators)
    t = df[df.alpha == args.alpha_sel].pivot(index="benchmark", columns="pipeline", values="singleton_rate")
    t = t[[p for p in PIPELINES if p in t.columns]]
    t.loc["macro"] = t.mean()
    print(f"\nsingleton rate at alpha={args.alpha_sel:g}\n" + t.round(3).to_string())
    print(f"\nwrote {args.out}/singleton_rates.csv and {args.out}/indicators.npz")


if __name__ == "__main__":
    main()
