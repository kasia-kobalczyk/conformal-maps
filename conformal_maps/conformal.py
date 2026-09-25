"""Label-conditional split conformal prediction and cross-validated model selection.

Binary outcome y in {0, 1}. A score gives p_1(x) and p_0(x); the conformity score of a calibration
point is the probability of its own label, the threshold for class c is the exact finite-sample
order statistic among calibration points of class c, and the prediction set is {c : p_c(x) >= q_c}.
A set is a singleton, empty, or ambiguous ({0, 1}); efficiency is the singleton rate.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

ETAS = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]   # kernel bandwidths searched on D_val
FOLD_SEED = 42
CHUNK = 512


def normalize(E):
    E = np.asarray(E, dtype=np.float32)            # embeddings may be stored as fp16
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def cosine_distances(Q, R):
    """(n_q, n_r) cosine distances, chunked over queries."""
    Q, R = normalize(Q), normalize(R)
    out = np.empty((len(Q), len(R)), dtype=np.float32)
    for s in range(0, len(Q), CHUNK):
        out[s:s + CHUNK] = 1.0 - Q[s:s + CHUNK] @ R.T
    return out


def kernel_probs(D, y_bank, eta):
    """Kernel-support score: p_c = g(x,c) / (g(x,0) + g(x,1)), g(x,c) = sum_{i: y_i=c} exp(-eta d(x,x_i))."""
    eps = 1e-6
    g1 = np.exp(-eta * D[:, y_bank == 1].astype(np.float64)).sum(1)
    g0 = np.exp(-eta * D[:, y_bank == 0].astype(np.float64)).sum(1)
    return g1 / (g0 + g1 + eps), g0 / (g0 + g1 + eps)


def threshold(conf, alpha):
    """floor(alpha * (n + 1))-th smallest conformity score (-inf if that index is 0)."""
    s = np.sort(conf)
    k = int(np.floor(alpha * (len(s) + 1))) - 1
    return s[k] if k >= 0 else -np.inf


def prediction_sets(conf_cal, y_cal, p1, p0, alpha):
    """(in_set_0, in_set_1) for the query points, with one threshold per class."""
    return p0 >= threshold(conf_cal[y_cal == 0], alpha), p1 >= threshold(conf_cal[y_cal == 1], alpha)


def cp_metrics(in0, in1, y):
    size = in0.astype(int) + in1.astype(int)
    covered = np.where(y == 1, in1, in0)
    return dict(coverage=float(covered.mean()),
                coverage_y0=float(covered[y == 0].mean()), coverage_y1=float(covered[y == 1].mean()),
                singleton_rate=float((size == 1).mean()), empty_rate=float((size == 0).mean()),
                ambiguous_rate=float((size == 2).mean()), mean_set_size=float(size.mean()))


# ----------------------------------------------------------------- selection on D_val

def val_folds(y_val, k=5, seed=FOLD_SEED):
    """One stratified fold assignment of D_val, shared by every candidate so comparisons are paired."""
    folds = np.empty(len(y_val), dtype=int)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, ev) in enumerate(skf.split(np.zeros(len(y_val)), y_val)):
        folds[ev] = i
    return folds


def cv_score(p1v, p0v, y_val, folds, alpha):
    """K-fold conformal score on D_val: K-1 folds calibrate, the held-out fold is scored.

    Returns the fold-size-weighted singleton and empty-set rates.
    """
    sing = empty = tot = 0.0
    for k in np.unique(folds):
        cal, ev = folds != k, folds == k
        conf = np.where(y_val[cal] == 1, p1v[cal], p0v[cal])
        in0, in1 = prediction_sets(conf, y_val[cal], p1v[ev], p0v[ev], alpha)
        m = cp_metrics(in0, in1, y_val[ev])
        n = int(ev.sum())
        sing += m["singleton_rate"] * n
        empty += m["empty_rate"] * n
        tot += n
    return sing / tot, empty / tot


def select(cands, y_val, folds, alpha):
    """The candidate with the highest CV singleton rate; ties go to the lower empty-set rate, then to
    the earlier candidate in generation order. Uses D_train and D_val only."""
    for i, c in enumerate(cands):
        c["cv_singleton"], c["cv_empty"] = cv_score(c["pv"][0], c["pv"][1], y_val, folds, alpha)
        c["order"] = i
    return min(cands, key=lambda c: (-c["cv_singleton"], c["cv_empty"], c["order"]))
