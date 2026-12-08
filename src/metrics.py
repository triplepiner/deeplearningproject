"""Evaluation helpers and the experiment log."""
from __future__ import annotations

import datetime as _dt
import json

import numpy as np
import pandas as pd

from .config import LOG_PATH

EPS = 1e-15


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(p.argmax(1) == y))


def log_experiment(name: str, family: str, val_logloss: float, test_logloss: float | None = None,
                   notes: str = "", **extra) -> None:
    """Append one row to results/experiment_log.csv."""
    row = dict(time=_dt.datetime.now().isoformat(timespec="seconds"), name=name, family=family,
               val_logloss=round(val_logloss, 5),
               test_logloss=None if test_logloss is None else round(test_logloss, 5),
               notes=notes, extra=json.dumps(extra, default=str))
    df = pd.DataFrame([row])
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False)
