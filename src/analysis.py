"""Error analysis and figure helpers used by the notebook and the report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EVENTS, N_CLASSES


def per_class_table(y, p):
    rows = []
    for c in range(N_CLASSES):
        m = y == c
        if m.sum() == 0:
            continue
        rows.append(dict(event=EVENTS[c], support=int(m.sum()), share=float(m.mean()),
                         mean_p_true=float(p[m, c].mean()), nll=float(-np.log(np.clip(p[m, c], 1e-15, 1)).mean()),
                         nll_contrib=float(-np.log(np.clip(p[m, c], 1e-15, 1)).sum() / len(y)),
                         recall=float((p[m].argmax(1) == c).mean()),
                         precision=float((y[p.argmax(1) == c] == c).mean()) if (p.argmax(1) == c).any() else np.nan))
    return pd.DataFrame(rows).sort_values("nll_contrib", ascending=False)


def reliability(y, p, n_bins=15):
    """Top-label calibration curve + expected calibration error."""
    conf = p.max(1)
    pred = p.argmax(1)
    corr = (pred == y).astype(float)
    bins = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(bins, conf, side="right") - 1, 0, n_bins - 1)
    df = pd.DataFrame(dict(conf=conf, corr=corr, b=idx)).groupby("b").agg(conf=("conf", "mean"),
                                                                          acc=("corr", "mean"),
                                                                          n=("corr", "size"))
    ece = float((df.n * (df.conf - df.acc).abs()).sum() / df.n.sum())
    return df, ece


def classwise_ece(y, p, n_bins=10):
    """Average over classes of the calibration error of p[:, c] vs 1[y == c]."""
    eces = []
    for c in range(N_CLASSES):
        q = p[:, c]
        t = (y == c).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(q, bins) - 1, 0, n_bins - 1)
        e = 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                e += m.mean() * abs(q[m].mean() - t[m].mean())
        eces.append(e)
    return float(np.mean(eces))


def loss_by(values, y, p, bins):
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    df = pd.DataFrame(dict(v=values, nll=nll))
    df["bin"] = pd.cut(df.v, bins)
    return df.groupby("bin", observed=True).nll.agg(["mean", "size"])


def bootstrap_ci(y, p, n=2000, seed=0, groups=None):
    """Bootstrap CI of log loss (resampling sequences if `groups` is given)."""
    rng = np.random.default_rng(seed)
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    if groups is None:
        stats = [nll[rng.integers(0, len(nll), len(nll))].mean() for _ in range(n)]
    else:
        g = pd.Series(nll).groupby(groups).agg(["sum", "size"])
        s, c = g["sum"].to_numpy(), g["size"].to_numpy()
        stats = []
        for _ in range(n):
            i = rng.integers(0, len(s), len(s))
            stats.append(s[i].sum() / c[i].sum())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_diff_ci(y, p1, p2, groups, n=2000, seed=0):
    """CI of logloss(p1) - logloss(p2), bootstrapping whole sequences."""
    rng = np.random.default_rng(seed)
    d = (-np.log(np.clip(p1[np.arange(len(y)), y], 1e-15, 1))) - (-np.log(np.clip(p2[np.arange(len(y)), y], 1e-15, 1)))
    g = pd.Series(d).groupby(groups).agg(["sum", "size"])
    s, c = g["sum"].to_numpy(), g["size"].to_numpy()
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        stats.append(s[i].sum() / c[i].sum())
    return float(np.mean(d)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
