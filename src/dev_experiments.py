"""Development-fold experiments that guided model selection (fold 0 only).

Each entry re-runs one configuration with the same seeds used during
development and appends the result to results/dev_experiments.jsonl.

    python -m src.dev_experiments --which gbdt_frac      # LightGBM data/regularisation
    python -m src.dev_experiments --which seq_arch       # GRU/Transformer/TCN variants
"""
from __future__ import annotations

import argparse
import json

from .config import RESULTS_DIR

DEV_PATH = RESULTS_DIR / "dev_experiments.jsonl"

GBDT_RUNS = {
    "lgbm 30% pos, lr.05 leaves63, categorical lags": dict(frac=0.3, params=dict(
        learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5, lambda_l2=1.0)),
    "lgbm 30% pos, lr.03 leaves31 + stronger reg": dict(frac=0.3, params=dict(
        learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, lambda_l2=5, feature_fraction=0.3,
        cat_smooth=50, cat_l2=10)),
    "lgbm 100% pos, lr.04 leaves31 + stronger reg (final)": dict(frac=1.0, params={}),
}

SEQ_RUNS = {
    "gru d192 L2 (final)": dict(kind="gru", epochs=30),
    "gru d256 L2 dropout.25": dict(kind="gru", epochs=25, model_kw=dict(d_model=256, dropout=0.25)),
    "transformer learned-pos d128 L4": dict(kind="transformer", epochs=30, model_kw=dict(pos="learned")),
    "transformer ALiBi dropout.2 wd.05 lr1e-3": dict(kind="transformer", epochs=25,
                                                     model_kw=dict(dropout=0.2, pos="alibi"),
                                                     train_kw=dict(weight_decay=0.05, lr=1e-3)),
    "tcn d160 k3 dil1..32 dropout.15": dict(kind="tcn", epochs=25),
    "tcn dropout.3 wd.05 12 epochs": dict(kind="tcn", epochs=12, model_kw=dict(dropout=0.3),
                                          train_kw=dict(weight_decay=0.05)),
}


def _rec(name, val, **kw):
    with open(DEV_PATH, "a") as f:
        f.write(json.dumps(dict(name=name, val_logloss=val, **kw)) + "\n")
    print(name, round(val, 5), flush=True)


def main(which):
    if which == "gbdt_frac":
        from .run_tabular import run
        for name, kw in GBDT_RUNS.items():
            r = run("lgbm", name="dev", folds_to_run=[0], **kw)
            _rec(name, r["val_logloss"], **kw)
    else:
        from .run_seq import run
        for name, kw in SEQ_RUNS.items():
            kw = dict(kw)
            kind = kw.pop("kind")
            r = run(kind, name="dev", folds_to_run=[0], save=False, **kw)
            _rec(name, r["val_logloss"], curve=[round(h["val_ll"], 4) for h in r["hist"][0]], kind=kind, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["gbdt_frac", "seq_arch"], required=True)
    main(ap.parse_args().which)
