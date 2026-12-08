"""Classical models on hand-crafted history features (5-fold OOF + test).

    python -m src.run_tabular --model lgbm
    python -m src.run_tabular --model logreg
"""
from __future__ import annotations

import argparse
import json
import re
import time

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import ART_DIR, N_CLASSES, N_FOLDS, RANDOM_STATE
from .data import fold_ids, get_encoded, target_matrix
from .features import build_features
from .metrics import log_experiment, logloss
from .oof import eval_index, save_preds, summarize

LGB_PARAMS = dict(objective="multiclass", num_class=N_CLASSES, learning_rate=0.04, num_leaves=31,
                  min_data_in_leaf=800, feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1,
                  lambda_l2=5.0, cat_smooth=50, cat_l2=10, max_bin=127, verbose=-1, num_threads=12,
                  seed=RANDOM_STATE)


def train_rows_mask(tr, k, folds_seq, t_min=10, frac=1.0, seed=0):
    Y = target_matrix(tr["ev"])
    T = np.arange(Y.shape[1])[None]
    m = (Y >= 0) & (T >= t_min) & (folds_seq[:, None] != k)
    if frac < 1:
        m &= np.random.default_rng(seed + k).random(m.shape) < frac
    return m


def fit_lgbm(Xtr, ytr, Xva, yva, names, cats, params, n_iter=None):
    dtr = lgb.Dataset(Xtr, ytr, feature_name=names, categorical_feature=cats, free_raw_data=True)
    if n_iter is None:
        dva = lgb.Dataset(Xva, yva, reference=dtr)
        return lgb.train(params, dtr, 5000, valid_sets=[dva],
                         callbacks=[lgb.early_stopping(100, verbose=False)])
    return lgb.train(params, dtr, n_iter)


def run(model: str, groups=None, sensors=None, frac=1.0, t_min=10, name=None, params=None, folds_to_run=None):
    tr, te, y_test = get_encoded()
    name = name or model
    F, names, cats = build_features(tr, groups=groups, sensors=sensors)
    Fte, _, _ = build_features(te, groups=groups, sensors=sensors)
    Xte = Fte[np.arange(len(te["ids"])), te["length"] - 1]
    del Fte
    rows, ts, y, folds = eval_index(tr)
    folds_seq = fold_ids(len(tr["ids"]))
    Y = target_matrix(tr["ev"])
    oof = np.zeros((len(y), N_CLASSES), np.float32)
    test = np.zeros((len(y_test), N_CLASSES))
    info = []
    ks = range(N_FOLDS) if folds_to_run is None else folds_to_run
    for k in ks:
        t0 = time.time()
        m = train_rows_mask(tr, k, folds_seq, t_min, frac)
        Xtr, ytr = F[m], Y[m]
        sel = folds == k
        Xva = F[rows[sel], ts[sel]]
        if model == "lgbm":
            p = {**LGB_PARAMS, **(params or {})}
            mdl = fit_lgbm(Xtr, ytr, Xva, y[sel], names, cats, p)
            oof[sel] = mdl.predict(Xva, num_iteration=mdl.best_iteration)
            test += mdl.predict(Xte, num_iteration=mdl.best_iteration) / len(ks)
            info.append(dict(fold=k, best_iter=mdl.best_iteration))
            if k == 0:
                imp = sorted(zip(mdl.feature_importance("gain").tolist(), names), reverse=True)
                safe = re.sub(r"[^A-Za-z0-9_.+-]+", "_", name)
                (ART_DIR / f"{safe}_importance.json").write_text(json.dumps(imp))
        elif model == "logreg":
            # multinomial logistic regression on the same features (cats one-hot)
            Xtr2, Xva2, Xte2 = _logreg_design(Xtr, Xva, Xte, names, cats)
            C = (params or {}).get("C", 0.05)
            mdl = LogisticRegression(C=C, max_iter=300, tol=1e-4)
            mdl.fit(Xtr2, ytr)
            oof[sel] = mdl.predict_proba(Xva2)
            test += mdl.predict_proba(Xte2) / len(ks)
            info.append(dict(fold=k))
        print(f"[{name}] fold {k} val={logloss(y[sel], oof[sel]):.5f} n_train={len(ytr)} "
              f"{time.time() - t0:.0f}s", flush=True)
    if folds_to_run is not None:  # partial run (ablations): score only the folds trained
        sel = np.isin(folds, list(ks))
        return dict(name=name, val_logloss=logloss(y[sel], oof[sel]), info=info)
    save_preds(name, oof, test)
    s = summarize(name, oof, test, tr, y_test)
    print(s)
    log_experiment(name, "tabular", s["cv_logloss"], s["test_logloss"], cv_acc=s["cv_acc"],
                   test_acc=s["test_acc"], cv_fold_std=s["cv_fold_std"], frac=frac, t_min=t_min,
                   params=params, folds=info)
    return s


def _logreg_design(Xtr, Xva, Xte, names, cats):
    """One-hot encode categorical columns, impute + standardise numerics (fit on train)."""
    ci = [names.index(c) for c in cats]
    ni = [i for i in range(len(names)) if i not in ci]
    med = np.nanmedian(Xtr[:, ni], 0)
    sc = StandardScaler().fit(np.where(np.isnan(Xtr[:, ni]), med, Xtr[:, ni]))

    def tf(X):
        num = sc.transform(np.where(np.isnan(X[:, ni]), med, X[:, ni]))
        num = np.clip(num, -8, 8)
        miss = np.isnan(X[:, ni]).astype(np.float32)
        oh = []
        for j in ci:
            v = np.nan_to_num(X[:, j], nan=-1).astype(int)
            levels = np.arange(-1, int(np.nanmax(Xtr[:, j])) + 1)
            oh.append((v[:, None] == levels[None]).astype(np.float32))
        keep_miss = miss[:, miss_cols] if len(miss_cols) else miss[:, :0]
        return np.hstack([num.astype(np.float32), keep_miss] + oh)

    miss_cols = np.where(np.isnan(Xtr[:, ni]).mean(0) > 0.001)[0]
    return tf(Xtr), tf(Xva), tf(Xte)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "logreg"])
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--t_min", type=int, default=10)
    ap.add_argument("--name", default=None)
    ap.add_argument("--params", default="{}")
    a = ap.parse_args()
    run(a.model, frac=a.frac, t_min=a.t_min, name=a.name, params=json.loads(a.params))
