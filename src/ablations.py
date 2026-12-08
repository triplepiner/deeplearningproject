"""Controlled ablations on the development fold (fold 0).

LightGBM feature groups: drop one group at a time (and a few "only" settings);
30% of training positions are used so each run takes a few minutes. GRU input
ablations remove one input family at a time with everything else fixed.

    python -m src.ablations --part gbdt
    python -m src.ablations --part gru
"""
from __future__ import annotations

import argparse
import json


from .config import RESULTS_DIR
from .features import DEFAULT_GROUPS

ABL_PATH = RESULTS_DIR / "ablations.jsonl"

GBDT_ABL_PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, lambda_l2=5,
                       feature_fraction=0.3, cat_smooth=50, cat_l2=10)


def _record(part, setting, val, **extra):
    with open(ABL_PATH, "a") as f:
        f.write(json.dumps(dict(part=part, setting=setting, val_logloss=val, **extra)) + "\n")
    print(part, setting, round(val, 5), flush=True)


def gbdt():
    from .run_tabular import run
    base = set(DEFAULT_GROUPS)
    settings = {"full": base}
    for g in sorted(base):
        settings[f"-{g}"] = base - {g}
    settings["+rle"] = base | {"rle"}
    settings["short context only (lags, last 10 events)"] = {"lags"}
    settings["lags+counts+recency (no sensors/time/context)"] = {"lags", "counts", "recency", "ewm", "runs"}
    for name, groups in settings.items():
        r = run("lgbm", groups=sorted(groups), frac=0.3, name=f"abl_{name}", params=GBDT_ABL_PARAMS,
                folds_to_run=[0])
        _record("gbdt", name, r["val_logloss"], groups=sorted(groups))
    # model-class control: same features, linear instead of boosted trees
    r = run("logreg", frac=0.3, name="abl_logreg", params=dict(C=0.05), folds_to_run=[0])
    _record("gbdt", "linear model (multinomial LR) on same features", r["val_logloss"])


def gru(epochs=25):
    from .run_seq import run
    core = list(range(12))
    settings = {
        "full": {},
        "-sensors": dict(input_kw=dict(use_sensors=False)),
        "-telemetry ch (core sensors only)": dict(input_kw=dict(sensor_idx=core)),
        "-time gaps/timestamps": dict(input_kw=dict(use_time=False)),
        "-context (shift/operator/device/fw)": dict(input_kw=dict(use_context=False)),
        "1 layer": dict(model_kw=dict(n_layers=1)),
        "d_model 256": dict(model_kw=dict(d_model=256, dropout=0.25)),
        "loss only on test-like positions": dict(train_kw=dict(early_w=0.0)),
        # run-to-run noise floor: identical configuration, different seeds
        "full, seed 1 (noise check)": dict(seed=1),
        "full, seed 2 (noise check)": dict(seed=2),
    }
    for name, kw in settings.items():
        r = run("gru", name=f"abl_gru_{name}", epochs=epochs, folds_to_run=[0], save=False, **kw)
        _record("gru", name, r["val_logloss"], curve=[round(h["val_ll"], 4) for h in r["hist"][0]], **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gbdt", "gru"], required=True)
    a = ap.parse_args()
    {"gbdt": gbdt, "gru": gru}[a.part]()
