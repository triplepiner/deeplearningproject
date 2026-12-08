"""Reference baselines: uniform, class prior, transition table, smoothed n-gram,
and the template's current-row logistic regression.

    python -m src.run_baselines
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import N_CLASSES, N_FOLDS
from .data import get_encoded, target_matrix
from .metrics import log_experiment
from .ngram import NGram
from .oof import eval_index, save_preds, summarize


def last_positions(te):
    return np.arange(len(te["ids"])), te["length"] - 1


def run_ngram(tr, te, y_test, order, alpha, name):
    rows, ts, y, folds = eval_index(tr)
    oof = np.zeros((len(y), N_CLASSES))
    fold_of_seq = np.zeros(len(tr["ids"]), int)
    fold_of_seq[rows] = folds
    for k in range(N_FOLDS):
        g = NGram(order, alpha).fit(tr["ev"][fold_of_seq != k])
        sel = folds == k
        oof[sel] = g.predict_positions(tr["ev"], rows[sel], ts[sel])
    g = NGram(order, alpha).fit(tr["ev"])
    test = g.predict_positions(te["ev"], *last_positions(te))
    save_preds(name, oof, test)
    return summarize(name, oof, test, tr, y_test)


def current_row_frame(enc, rows, ts):
    """Current-event record exactly as in the template baseline."""
    from .config import CATS, EVENTS, SENSORS
    import pandas as pd
    d = {"event_type": np.array(EVENTS)[enc["ev"][rows, ts]]}
    for j, c in enumerate(CATS):
        d[c] = enc["cat"][rows, ts, j]
    for j, s in enumerate(SENSORS):
        d[s] = enc["x"][rows, ts, j]
    return pd.DataFrame(d)


def run_template_lr(tr, te, y_test, name="template_logreg"):
    from .config import SENSORS
    rows, ts, y, folds = eval_index(tr)
    Y = target_matrix(tr["ev"])
    fold_of_seq = np.zeros(len(tr["ids"]), int)
    fold_of_seq[rows] = folds
    cat_cols = ["event_type", "shift_code", "operator_group", "device_family", "firmware_channel"]
    num_cols = ["severity"] + SENSORS

    def model():
        pre = ColumnTransformer([
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)])
        return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=400))])

    all_r, all_t = np.nonzero(Y >= 0)
    oof = np.zeros((len(y), N_CLASSES))
    for k in range(N_FOLDS):
        m = fold_of_seq[all_r] != k
        mdl = model().fit(current_row_frame(tr, all_r[m], all_t[m]), Y[all_r[m], all_t[m]])
        sel = folds == k
        oof[sel] = mdl.predict_proba(current_row_frame(tr, rows[sel], ts[sel]))
    mdl = model().fit(current_row_frame(tr, all_r, all_t), Y[all_r, all_t])
    test = mdl.predict_proba(current_row_frame(te, *last_positions(te)))
    save_preds(name, oof, test)
    return summarize(name, oof, test, tr, y_test)


def main():
    tr, te, y_test = get_encoded()
    rows, ts, y, folds = eval_index(tr)
    out = []
    # uniform and class prior
    oof = np.full((len(y), N_CLASSES), 1.0 / N_CLASSES)
    test = np.full((len(y_test), N_CLASSES), 1.0 / N_CLASSES)
    save_preds("uniform", oof, test)
    out.append(summarize("uniform", oof, test, tr, y_test))
    Y = target_matrix(tr["ev"])
    fold_of_seq = np.zeros(len(tr["ids"]), int)
    fold_of_seq[rows] = folds
    oof = np.zeros((len(y), N_CLASSES))
    for k in range(N_FOLDS):
        yy = Y[fold_of_seq != k]
        prior = np.bincount(yy[yy >= 0], minlength=N_CLASSES) / (yy >= 0).sum()
        oof[folds == k] = prior
    prior = np.bincount(Y[Y >= 0], minlength=N_CLASSES) / (Y >= 0).sum()
    test = np.tile(prior, (len(y_test), 1))
    save_preds("class_prior", oof, test)
    out.append(summarize("class_prior", oof, test, tr, y_test))
    out.append(run_ngram(tr, te, y_test, 1, 1.0, "markov1_transition"))
    for order, alpha in ((3, 8.0), (4, 16.0)):
        out.append(run_ngram(tr, te, y_test, order, alpha, f"ngram{order}"))
    out.append(run_template_lr(tr, te, y_test))
    for r in out:
        print(r)
        log_experiment(r["name"], "baseline", r["cv_logloss"], r["test_logloss"], cv_acc=r["cv_acc"],
                       test_acc=r["test_acc"], cv_fold_std=r["cv_fold_std"])


if __name__ == "__main__":
    main()
