"""Figure 4: macro singleton rate over the five benchmarks, with a joint bootstrap interval.

The interval resamples test instructions within every benchmark (stratified by outcome) and
re-averages, so it reflects test sampling rather than the spread between benchmarks.

    python -m conformal_maps.figure --results results
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conformal_maps.evaluate import PIPELINES

LABELS = {"raw_kernel": ("raw + kernel", "#52514e"), "raw_logreg": ("raw + logistic", "#7d7b77"),
          "raw_mlp": ("raw + MLP", "#a8a6a2"), "clf_prob": ("classifier probability", "#eb6834"),
          "clf_kernel": ("classifier + kernel", "#f3ab8c"), "map_kernel": ("map + kernel (ours)", "#2a78d6")}


def macro_ci(z, pipelines, alpha, n_boot=2000, seed=0):
    bench = sorted({k.split("|")[0] for k in z.files})
    rng = np.random.default_rng(seed)
    draws = {}
    for b in bench:
        pools = [np.flatnonzero(z[f"{b}|_y_test"] == c) for c in (0, 1)]
        draws[b] = [np.concatenate([rng.choice(p, len(p), replace=True) for p in pools]) for _ in range(n_boot)]
    out = {}
    for m in pipelines:
        ind = {b: z[f"{b}|{m}|{alpha:g}"] for b in bench}
        boot = [np.mean([ind[b][draws[b][i]].mean() for b in bench]) for i in range(n_boot)]
        out[m] = (np.mean([ind[b].mean() for b in bench]), *np.percentile(boot, [2.5, 97.5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()

    df = pd.read_csv(f"{args.results}/singleton_rates.csv")
    df = df[df.alpha == args.alpha]
    order = [p for p in PIPELINES if (df.pipeline == p).any()]
    ci = macro_ci(np.load(f"{args.results}/indicators.npz"), order, args.alpha)

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ypos = np.arange(len(order))[::-1]
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5e4e0", lw=0.5)
    for y, m in zip(ypos, order):
        v, lo, hi = ci[m]
        ax.barh(y, v, height=0.72, color=LABELS[m][1], edgecolor="white", linewidth=0.8, zorder=3)
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="#1f1f1d", elinewidth=0.9,
                    capsize=2.5, capthick=0.9, alpha=0.7, zorder=4)
        ax.text(hi + 0.014, y, f"{v:.3f}", va="center", fontsize=7.5,
                fontweight="bold" if m == "map_kernel" else "normal", zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABELS[m][0] for m in order], fontsize=8)
    ax.set_xlabel(f"macro singleton rate (α={args.alpha:g})")
    ax.set_xlim(0, max(v[2] for v in ci.values()) * 1.30)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    base = f"{args.results}/figure4_alpha{args.alpha:g}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200, bbox_inches="tight")

    t = df.pivot(index="benchmark", columns="pipeline", values="singleton_rate")[order]
    t.loc["macro"] = t.mean()
    t.round(3).to_csv(f"{base}_table.csv")
    print(t.round(3).to_string())
    print("\nmacro singleton rate, joint bootstrap 95% interval:")
    for m in order:
        print(f"  {m:11s} {ci[m][0]:.3f} [{ci[m][1]:.3f}, {ci[m][2]:.3f}]")
    print(f"\nwrote {base}.pdf/png and {base}_table.csv")


if __name__ == "__main__":
    main()
