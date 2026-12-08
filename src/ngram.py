"""Smoothed n-gram (variable-order Markov) models over event identities.

p_k(y | last k events) = (c(ctx, y) + alpha * p_{k-1}(y | last k-1)) / (c(ctx) + alpha)
This recursive Dirichlet smoothing backs off gracefully to shorter contexts.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .config import N_CLASSES
from .data import target_matrix


class NGram:
    def __init__(self, order: int = 3, alpha: float = 2.0):
        self.order, self.alpha = order, alpha

    def fit(self, ev: np.ndarray):
        y = target_matrix(ev)
        self.uni = np.bincount(y[y >= 0], minlength=N_CLASSES).astype(float) + 1.0
        self.uni /= self.uni.sum()
        self.tables = []
        for k in range(1, self.order + 1):
            tab = defaultdict(lambda: np.zeros(N_CLASSES))
            for i in range(ev.shape[0]):
                e, yy = ev[i], y[i]
                for t in range(k - 1, ev.shape[1]):
                    if yy[t] < 0:
                        break
                    tab[tuple(e[t - k + 1:t + 1])][yy[t]] += 1
            self.tables.append(dict(tab))
        return self

    def predict_ctx(self, ctx: tuple) -> np.ndarray:
        p = self.uni
        for k in range(1, self.order + 1):
            if len(ctx) < k:
                break
            c = self.tables[k - 1].get(tuple(ctx[-k:]))
            if c is None:
                break
            p = (c + self.alpha * p) / (c.sum() + self.alpha)
        return p

    def predict_positions(self, ev: np.ndarray, rows: np.ndarray, ts: np.ndarray) -> np.ndarray:
        out = np.zeros((len(rows), N_CLASSES))
        for j, (i, t) in enumerate(zip(rows, ts)):
            out[j] = self.predict_ctx(tuple(ev[i, max(0, t - self.order + 1):t + 1]))
        return out
