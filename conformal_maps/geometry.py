"""Neighborhood geometry of a representation: Figure 3 (B_K vs CLRP_K) and Table 2.

Queries are the D_test instructions, the reference bank is D_train, distances are cosine.

Figure 3, on the K nearest bank points of each query under the *pretrained* embedding:
  B_K      behavioral ordering: P[d(x, x+) < d(x, x-)] over same-outcome x+ and opposite-outcome x-
           in the raw neighborhood, ties 1/2. Averaged within succeeding and within failing queries,
           then over the two, so 0.5 means no association whatever the base rate.
  CLRP_K   conditional local rank preservation: Spearman correlation between raw and learned
           distances within each outcome branch of the raw neighborhood (branches with fewer than 5
           members skipped; a branch collapsed to one distance scores 0). Averaged over the four
           (query outcome, branch outcome) cells. The raw embedding has CLRP_K = 1.

Table 2, on the K nearest bank points of each query under the representation itself (K = 50):
  behavioral coherence  max(f, 1 - f) for the base-rate-corrected success fraction
                        f = (k1 / n1) / (k1 / n1 + k0 / n0) of the neighborhood
  topical retention     fraction of neighbors sharing the query's subject label
  homogeneous share     fraction of queries with coherence >= 0.8
  outcome AUC           ROC AUC of f against the query's held-out outcome

    python -m conformal_maps.geometry --runs runs --results results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from conformal_maps.conformal import normalize
from conformal_maps.data import BENCHMARKS, load_splits
from conformal_maps.evaluate import LAMBDAS

CHUNK = 512
HOMOG_MIN = 0.8
NAMES = {"mmlu": "MMLU", "trivia": "TriviaQA", "cqa": "CQA", "swag": "HellaSwag", "medmcqa": "MedMCQA"}


def load(d, split):
    return normalize(np.load(f"{d}/embeddings_{split}.npy"))


def topk(Q, R, K):
    """Indices of the K nearest bank rows per query, nearest first (cosine)."""
    idx = np.empty((len(Q), K), dtype=np.int64)
    for s in range(0, len(Q), CHUNK):
        sim = Q[s:s + CHUNK] @ R.T
        part = np.argpartition(-sim, K - 1, axis=1)[:, :K]
        order = np.argsort(-np.take_along_axis(sim, part, axis=1), axis=1)
        idx[s:s + CHUNK] = np.take_along_axis(part, order, axis=1)
    return idx


def gathered_distances(Q, R, idx):
    out = np.empty(idx.shape, dtype=np.float64)
    for s in range(0, len(Q), CHUNK):
        out[s:s + CHUNK] = 1.0 - np.einsum("id,ikd->ik", Q[s:s + CHUNK], R[idx[s:s + CHUNK]])
    return out


# ----------------------------------------------------------------- Figure 3

def behavioral_ordering(d, y_nb, y_q):
    out = np.full(len(y_q), np.nan)
    for i in range(len(y_q)):
        same = y_nb[i] == y_q[i]
        a, b = d[i, same], d[i, ~same]
        if len(a) and len(b):
            diff = a[:, None] - b[None, :]
            out[i] = (diff < 0).mean() + 0.5 * (diff == 0).mean()
    return out


def _spearman(u, v):
    ru, rv = rankdata(u), rankdata(v)
    ru, rv = ru - ru.mean(), rv - rv.mean()
    return float((ru * rv).sum() / np.sqrt((ru ** 2).sum() * (rv ** 2).sum()))


def rank_preservation(d_raw, d, y_nb, min_branch=5):
    rho = np.full((len(d_raw), 2), np.nan)
    for i in range(len(d_raw)):
        for c in (0, 1):
            m = y_nb[i] == c
            if m.sum() >= min_branch:
                rho[i, c] = 0.0 if np.ptp(d[i, m]) == 0 else _spearman(d_raw[i, m], d[i, m])
    return rho


def balanced_mean(v, y):
    return float(np.mean([np.nanmean(v[y == c]) for c in (0, 1)]))


def balanced_clrp(rho, y):
    return float(np.nanmean([np.nanmean(rho[y == yq, c]) for yq in (0, 1) for c in (0, 1)]))


def bootstrap(stat, v, y, n_boot=1000, seed=0):
    """95% interval, resampling queries within each outcome."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(y == c) for c in (0, 1)]
    b = np.empty(n_boot)
    for i in range(n_boot):
        ix = np.concatenate([rng.choice(p, len(p), replace=True) for p in pools])
        b[i] = stat(v[ix], y[ix])
    return np.percentile(b, [2.5, 97.5])


def tradeoff(raw_dir, rep_dir, y, Ks=(25, 50, 100), n_boot=1000):
    """[{K, B, CLRP, ...}] for one representation, on the raw neighborhoods."""
    Qr, Rr = load(raw_dir, "test"), load(raw_dir, "train")
    idx = topk(Qr, Rr, max(Ks))
    d_raw = gathered_distances(Qr, Rr, idx)
    d_rep = gathered_distances(load(rep_dir, "test"), load(rep_dir, "train"), idx)
    rows = []
    for K in Ks:
        y_nb = y["train"][idx[:, :K]]
        b = behavioral_ordering(d_rep[:, :K], y_nb, y["test"])
        rho = rank_preservation(d_raw[:, :K], d_rep[:, :K], y_nb)
        B_lo, B_hi = bootstrap(balanced_mean, b, y["test"], n_boot)
        C_lo, C_hi = bootstrap(balanced_clrp, rho, y["test"], n_boot)
        rows.append(dict(K=K, B=balanced_mean(b, y["test"]), B_lo=B_lo, B_hi=B_hi,
                         CLRP=balanced_clrp(rho, y["test"]), CLRP_lo=C_lo, CLRP_hi=C_hi))
    return rows


# ----------------------------------------------------------------- Table 2

def neighborhood_stats(rep_dir, y, subj, K=50):
    """Per-query f, coherence and topical retention in the representation's own neighborhoods."""
    nn = topk(load(rep_dir, "test"), load(rep_dir, "train"), K)
    yb = y["train"]
    n1, n0 = (yb == 1).sum(), (yb == 0).sum()
    k1 = yb[nn].mean(1) * K
    f = (k1 / n1) / (k1 / n1 + (K - k1) / n0)
    topical = ((subj["train"][nn] == subj["test"][:, None]).mean(1)
               if len(set(subj["train"])) > 1 else np.full(len(nn), np.nan))
    return f, np.maximum(f, 1 - f), topical


def table_row(rep_dir, y, subj, K=50):
    f, coh, topical = neighborhood_stats(rep_dir, y, subj, K)
    return dict(coherence=float(coh.mean()),
                topical_retention=float(np.nanmean(topical)) if np.isfinite(topical).any() else np.nan,
                homogeneous_share=float((coh >= HOMOG_MIN).mean()),
                outcome_auc=float(roc_auc_score(y["test"], f)))


def selected_dir(results, bench, pipeline):
    s = pd.read_csv(f"{results}/singleton_rates.csv")
    return s[(s.benchmark == bench) & (s.pipeline == pipeline)].source.iloc[0]


# ----------------------------------------------------------------- driver

def figure3(df, path, K=50):
    fig, axes = plt.subplots(1, df.benchmark.nunique(), figsize=(2.15 * df.benchmark.nunique(), 2.55),
                             squeeze=False, sharey=True)
    for ax, b in zip(axes[0], [b for b in BENCHMARKS if b in set(df.benchmark)]):
        d = df[(df.benchmark == b) & (df.K == K)]
        m, r = d[d.representation == "map"].sort_values("lam"), d[d.representation == "raw"]
        ax.axhline(0.5, color="#52514e", lw=0.7, ls=(0, (3, 3)))
        for k in sorted(set(df.K) - {K}):
            a = df[(df.benchmark == b) & (df.K == k) & (df.representation == "map")].sort_values("lam")
            ax.plot(a.CLRP, a.B, ls=(0, (2, 1.5)), color="#a9a8a3", lw=0.8)
        ax.errorbar(m.CLRP, m.B, xerr=[m.CLRP - m.CLRP_lo, m.CLRP_hi - m.CLRP],
                    yerr=[m.B - m.B_lo, m.B_hi - m.B], fmt="-o", color="#2a78d6", ms=4, lw=1.2,
                    elinewidth=0.6)
        for row in m.itertuples():
            ax.annotate(f"λ={row.lam:g}", (row.CLRP, row.B), xytext=(0, 6), ha="center",
                        textcoords="offset points", fontsize=6.3)
        ax.errorbar(r.CLRP, r.B, yerr=[r.B - r.B_lo, r.B_hi - r.B], fmt="s", color="#52514e", ms=5,
                    elinewidth=0.6)
        ax.set_title(NAMES[b], fontsize=9)
        ax.set_xlabel(f"CLRP$_{{{K}}}$")
        ax.set_xlim(-0.06, 1.12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].set_ylabel(f"B$_{{{K}}}$")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=220, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results",
                    help="holds singleton_rates.csv from evaluate.py; outputs are written here too")
    ap.add_argument("--benchmarks", nargs="*", default=BENCHMARKS)
    ap.add_argument("--lambdas", type=float, nargs="*", default=LAMBDAS)
    ap.add_argument("--seed", type=int, default=0, help="data split seed")
    ap.add_argument("--K", type=int, default=50)
    args = ap.parse_args()

    trade, table = [], []
    for b in args.benchmarks:
        sp = load_splits(b, args.seed)
        y = {s: np.asarray(sp[s]["reward"], dtype=int) for s in ("train", "test")}
        subj = {s: np.asarray(sp[s]["subject"], dtype=object) for s in ("train", "test")}
        root = f"{args.runs}/{b}"

        # Figure 3: every lambda at its final checkpoint, plus the raw embedding
        for r in tradeoff(f"{root}/raw", f"{root}/raw", y):
            trade.append(dict(benchmark=b, representation="raw", lam=np.nan, **r))
        for lam in args.lambdas:
            for r in tradeoff(f"{root}/raw", f"{root}/map_lam{lam:g}/final", y):
                trade.append(dict(benchmark=b, representation="map", lam=lam, **r))

        # Table 2: raw, and the map and classifier configurations selected by evaluate.py
        for name, d in (("raw", f"{root}/raw"),
                        ("map", selected_dir(args.results, b, "map_kernel")),
                        ("classifier", selected_dir(args.results, b, "clf_kernel"))):
            table.append(dict(benchmark=b, representation=name, source=d, **table_row(d, y, subj, args.K)))
        print(f"{b} done", flush=True)

    t = pd.DataFrame(trade)
    t.to_csv(f"{args.results}/geometry_tradeoff.csv", index=False)
    figure3(t, f"{args.results}/figure3_K{args.K}", args.K)
    s = pd.DataFrame(table)
    s.to_csv(f"{args.results}/geometry_table2.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nFigure 3 (K={args.K}): B / CLRP")
    print(t[t.K == args.K].pivot_table(index="benchmark", columns=["representation", "lam"],
                                       values=["B", "CLRP"], dropna=False).round(3).to_string())
    stats = ["coherence", "topical_retention", "homogeneous_share", "outcome_auc"]
    w = s.pivot(index="benchmark", columns="representation", values=stats)
    out = {}
    for st in stats:
        out[(st, "raw")] = w[(st, "raw")]
        out[(st, "Δmap")] = w[(st, "map")] - w[(st, "raw")]
        out[(st, "Δclf")] = w[(st, "classifier")] - w[(st, "raw")]
    out = pd.DataFrame(out).reindex([b for b in BENCHMARKS if b in w.index])
    out.loc["macro"] = out.mean()
    out.round(3).to_csv(f"{args.results}/table2.csv")
    print("\nTable 2: raw level and change under the map and the classifier")
    print(out.round(3).to_string())
    print(f"\nwrote {args.results}/geometry_tradeoff.csv, figure3_K{args.K}.pdf/png, table2.csv")


if __name__ == "__main__":
    main()
