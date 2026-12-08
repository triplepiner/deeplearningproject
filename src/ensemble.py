"""Blend model probabilities and calibrate, using only out-of-fold predictions.

Two combiners, both evaluated with nested CV (fit on the OOF predictions of 4
folds, score the 5th, so the reported CV number is itself out-of-sample):

  geo   : p = softmax( sum_m w_m * log p_m / T ), a weighted geometric mean with
          a temperature; M + 1 parameters fitted by minimising log loss.
  stack : multinomial logistic regression on the concatenated log-probabilities
          (14 * M inputs, L2-regularised), i.e. class-specific blending weights.

    python -m src.ensemble --models gru transformer lgbm --method stack
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .config import N_CLASSES as N_CLASSES_, N_FOLDS, RESULTS_DIR
from .data import get_encoded
from .metrics import log_experiment, logloss
from .oof import eval_index, load_preds, save_preds


def _blend(logps, w, T):
    z = np.tensordot(w, logps, axes=1) / T
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def fit_weights(logps, y):
    M = len(logps)

    def obj(v):
        w, T = np.abs(v[:M]), np.exp(v[M])
        return logloss(y, _blend(logps, w, T))

    v0 = np.r_[np.full(M, 1.0 / M), 0.0]
    r = minimize(obj, v0, method="Nelder-Mead" if M > 6 else "Powell", options=dict(maxiter=4000, xtol=1e-4))
    return np.abs(r.x[:M]), float(np.exp(r.x[M]))


STACK_C = 0.01


def _fit_stack(X, y):
    return LogisticRegression(C=STACK_C, max_iter=500).fit(X, y)


def run(models, name="ensemble", sub=200_000, method="geo"):
    tr, te, y_test = get_encoded()
    rows, ts, y, folds = eval_index(tr)
    oofs, tests = zip(*[load_preds(m) for m in models])
    L = np.stack([np.log(np.clip(o, 1e-7, 1)) for o in oofs])
    Lt = np.stack([np.log(np.clip(t, 1e-7, 1)) for t in tests])
    rng = np.random.default_rng(0)
    # nested CV of the blending step
    nested = np.zeros_like(oofs[0])
    for k in range(N_FOLDS):
        fit_idx = np.where(folds != k)[0]
        fit_idx = rng.choice(fit_idx, min(sub, len(fit_idx)), replace=False)
        if method == "geo":
            w, T = fit_weights(L[:, fit_idx], y[fit_idx])
            nested[folds == k] = _blend(L[:, folds == k], w, T)
        else:
            X = np.concatenate(list(L), 1)
            nested[folds == k] = _fit_stack(X[fit_idx], y[fit_idx]).predict_proba(X[folds == k])
    idx = rng.choice(len(y), min(sub, len(y)), replace=False)
    if method == "geo":
        w, T = fit_weights(L[:, idx], y[idx])
        test = _blend(Lt, w, T)
    else:
        X, Xt = np.concatenate(list(L), 1), np.concatenate(list(Lt), 1)
        st = _fit_stack(X[idx], y[idx])
        test = st.predict_proba(Xt)
        # report the average absolute coefficient mass per member as its "weight"
        coef = np.abs(st.coef_).reshape(N_CLASSES_, len(models), N_CLASSES_).sum((0, 2))
        w, T = coef / coef.sum(), 1.0
    save_preds(name, nested, test)
    res = dict(models=list(models), method=method, weights=dict(zip(models, np.round(w, 4).tolist())),
               temperature=round(T, 4),
               nested_cv_logloss=logloss(y, nested), test_logloss=logloss(y_test, test),
               test_acc=float((test.argmax(1) == y_test).mean()),
               members={m: dict(cv=logloss(y, o), test=logloss(y_test, t)) for m, o, t in zip(models, oofs, tests)})
    print(json.dumps(res, indent=1))
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(res, indent=1))
    log_experiment(name, f"ensemble-{method}", res["nested_cv_logloss"], res["test_logloss"],
                   weights=res["weights"], temperature=T)
    return res


def calibrate_singles(models):
    """Nested temperature scaling of each model alone (separates calibration from diversity gains)."""
    out = {}
    for m in models:
        r = run([m], name=f"{m}_tempscaled", method="geo")
        w = sum(r["weights"].values())
        out[m] = dict(raw=r["members"][m]["cv"], calibrated=r["nested_cv_logloss"], T_eff=r["temperature"] / w,
                      test_raw=r["members"][m]["test"], test_cal=r["test_logloss"])
    (RESULTS_DIR / "single_model_calibration.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--name", default="ensemble")
    ap.add_argument("--method", default="stack", choices=["geo", "stack"])
    ap.add_argument("--calibrate_singles", action="store_true",
                    help="temperature-scale each listed model on its own instead of blending")
    a = ap.parse_args()
    if a.calibrate_singles:
        calibrate_singles(a.models)
    else:
        run(a.models, a.name, method=a.method)
