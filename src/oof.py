"""Out-of-fold bookkeeping shared by all model runners.

Every model produces
  * OOF probabilities for all test-like positions of the training set
    (each predicted by the fold model that did not see that sequence), and
  * probabilities for the 900 test prefixes (average of the fold models,
    or a refit on all training data for count-based baselines).
These files are what the ensemble, the error analysis and the report use.
"""
from __future__ import annotations

import numpy as np

from .config import PRED_DIR
from .data import eval_mask, fold_ids, target_matrix
from .metrics import logloss


def eval_index(tr: dict):
    """Rows / positions / labels / folds of all test-like training positions."""
    m = eval_mask(tr["ev"])
    rows, ts = np.nonzero(m)
    y = target_matrix(tr["ev"])[rows, ts]
    folds = fold_ids(len(tr["ids"]))[rows]
    return rows, ts, y, folds


def save_preds(name: str, oof: np.ndarray, test: np.ndarray):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PRED_DIR / f"{name}_oof.npy", oof.astype(np.float32))
    np.save(PRED_DIR / f"{name}_test.npy", test.astype(np.float32))


def load_preds(name: str):
    return np.load(PRED_DIR / f"{name}_oof.npy"), np.load(PRED_DIR / f"{name}_test.npy")


def available():
    return sorted(p.name[:-8] for p in PRED_DIR.glob("*_oof.npy"))


def summarize(name: str, oof: np.ndarray, test: np.ndarray, tr: dict, y_test: np.ndarray) -> dict:
    rows, ts, y, folds = eval_index(tr)
    per_fold = [logloss(y[folds == k], oof[folds == k]) for k in np.unique(folds)]
    return dict(name=name, cv_logloss=logloss(y, oof), cv_fold_std=float(np.std(per_fold)),
                cv_acc=float((oof.argmax(1) == y).mean()), test_logloss=logloss(y_test, test),
                test_acc=float((test.argmax(1) == y_test).mean()))
