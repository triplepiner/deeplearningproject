"""Loading, encoding and validation-split utilities.

Sequences are converted into padded arrays of shape (n_seq, MAX_LEN, ...) so
that every model (n-gram, GBDT feature builder, neural nets) works from the
same representation. Nothing here is fitted on data, so it is leakage-free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import (CATS, DATA_DIR, EV2ID, EVAL_T_MAX, EVAL_T_MIN, MAX_LEN,
                     N_FOLDS, RANDOM_STATE, SENSORS)


def _read(name: str) -> pd.DataFrame:
    pq = DATA_DIR / f"{name}.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    df = pd.read_csv(DATA_DIR / f"eventflow_{name}.csv")
    try:
        df.to_parquet(pq)
    except Exception:  # pyarrow missing: just keep CSV
        pass
    return df


def load_raw():
    train = _read("train")
    test = _read("test")
    labels = pd.read_csv(DATA_DIR / "eventflow_test_labels.csv")
    return train, test, labels


CAT_MAPS = {
    "severity": {0: 0, 1: 1, 2: 2, 3: 3},
    "shift_code": {0: 0, 1: 1, 2: 2},
    "operator_group": {f"G{i}": i for i in range(5)},
    "device_family": {f"F{i}": i for i in range(4)},
    "firmware_channel": {f"FW{i}": i for i in range(4)},
}


def encode(df: pd.DataFrame) -> dict:
    """Turn a long event table into padded per-sequence arrays.

    Returns dict with
      ids     : (n,) sequence ids
      length  : (n,) number of observed events
      ev      : (n, MAX_LEN) int event ids, -1 for padding
      ts      : (n, MAX_LEN) float timestamps
      dt      : (n, MAX_LEN) float gap to previous event (first = timestamp)
      x       : (n, MAX_LEN, n_sensors) float sensors, NaN when missing
      cat     : (n, MAX_LEN, n_cats) int categorical context
    """
    df = df.sort_values(["sequence_id", "event_index"], kind="stable")
    ids, starts = np.unique(df["sequence_id"].to_numpy(), return_index=True)
    order = np.argsort(starts)
    ids, starts = ids[order], starts[order]
    lengths = np.diff(np.append(starts, len(df)))
    n = len(ids)
    pos = df.groupby("sequence_id", sort=False).cumcount().to_numpy()
    row = np.repeat(np.arange(n), lengths)

    ev = np.full((n, MAX_LEN), -1, np.int64)
    ev[row, pos] = df["event_type"].map(EV2ID).to_numpy()
    ts = np.zeros((n, MAX_LEN), np.float32)
    ts[row, pos] = df["timestamp"].to_numpy()
    dt = np.zeros_like(ts)
    dt[:, 0] = ts[:, 0]
    dt[:, 1:] = ts[:, 1:] - ts[:, :-1]
    mask = ev >= 0
    dt[~mask] = 0.0

    x = np.full((n, MAX_LEN, len(SENSORS)), np.nan, np.float32)
    x[row, pos] = df[SENSORS].to_numpy(np.float32)
    cat = np.zeros((n, MAX_LEN, len(CATS)), np.int64)
    for j, c in enumerate(CATS):
        cat[row, pos, j] = df[c].map(CAT_MAPS[c]).to_numpy()
    return dict(ids=ids, length=lengths, ev=ev, ts=ts, dt=dt, x=x, cat=cat)


def get_encoded(cache: bool = True):
    """Encoded train and test arrays plus test labels aligned to test ids."""
    path = DATA_DIR / "encoded.npz"
    if cache and path.exists():
        z = np.load(path, allow_pickle=True)
        tr = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
        te = {k[3:]: z[k] for k in z.files if k.startswith("te_")}
        y_test = z["y_test"]
        return tr, te, y_test
    train, test, labels = load_raw()
    tr, te = encode(train), encode(test)
    lab = labels.set_index("sequence_id").loc[te["ids"], "next_event"]
    y_test = lab.map(EV2ID).to_numpy()
    if cache:
        np.savez_compressed(path, y_test=y_test,
                            **{f"tr_{k}": v for k, v in tr.items()},
                            **{f"te_{k}": v for k, v in te.items()})
    return tr, te, y_test


def fold_ids(n_seq: int, n_folds: int = N_FOLDS, seed: int = RANDOM_STATE) -> np.ndarray:
    """Assign each training *sequence* to a fold (group split by system)."""
    folds = np.zeros(n_seq, np.int64)
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(kf.split(np.arange(n_seq))):
        folds[va] = k
    return folds


def target_matrix(ev: np.ndarray) -> np.ndarray:
    """y[i, t] = event at t+1 (the target after observing 0..t), -1 if none."""
    y = np.full_like(ev, -1)
    y[:, :-1] = ev[:, 1:]
    return y


def eval_mask(ev: np.ndarray, t_min: int = EVAL_T_MIN, t_max: int = EVAL_T_MAX) -> np.ndarray:
    """Positions whose prediction mirrors the test setting (prefix length 90..220)."""
    y = target_matrix(ev)
    t = np.arange(ev.shape[1])[None, :]
    return (y >= 0) & (t >= t_min) & (t <= t_max)


def test_like_cuts(length: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """One random test-like cut per sequence (index of last observed event)."""
    rng = np.random.default_rng(seed)
    hi = np.minimum(length - 2, EVAL_T_MAX)
    return rng.integers(EVAL_T_MIN, hi + 1)
