"""5-fold training of a deep sequence model -> OOF + test probabilities.

The number of epochs is fixed in advance (chosen on the development fold), so
the OOF predictions are not tuned on the fold they score.

    python -m src.run_seq --model gru --epochs 30
    python -m src.run_seq --model transformer --epochs 30
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .config import ART_DIR, N_CLASSES, N_FOLDS, RANDOM_STATE
from .data import fold_ids, get_encoded
from .metrics import log_experiment, logloss
from .oof import eval_index, save_preds, summarize
from .seqmodels import make_inputs
from .train_seq import get_device, predict_all, train_model


def run(kind, name=None, epochs=30, folds_to_run=None, seed=RANDOM_STATE, input_kw=None, model_kw=None,
        train_kw=None, save=True):
    tr, te, y_test = get_encoded()
    name = name or kind
    rows, ts, y, folds = eval_index(tr)
    fseq = fold_ids(len(tr["ids"]))
    device = get_device()
    oof = np.zeros((len(y), N_CLASSES), np.float32)
    test = np.zeros((len(y_test), N_CLASSES))
    ks = list(range(N_FOLDS)) if folds_to_run is None else list(folds_to_run)
    hists = []
    for k in ks:
        t0 = time.time()
        tr_rows, va_rows = np.where(fseq != k)[0], np.where(fseq == k)[0]
        model, norm, hist, _ = train_model(kind, tr, tr_rows, va_rows, fixed_epochs=epochs, seed=seed + k,
                                           input_kw=input_kw, model_kw=model_kw, verbose=False,
                                           **(train_kw or {}))
        hists.append(hist)
        va_inp = make_inputs(tr, va_rows, norm, **(input_kw or {}))
        P = predict_all(model, va_inp, device)
        pos_of = {r: i for i, r in enumerate(va_rows)}
        sel = folds == k
        oof[sel] = P[[pos_of[r] for r in rows[sel]], ts[sel]]
        te_inp = make_inputs(te, np.arange(len(te["ids"])), norm, **(input_kw or {}))
        Pt = predict_all(model, te_inp, device)
        test += Pt[np.arange(len(te["ids"])), te["length"] - 1] / len(ks)
        if save:
            torch.save(dict(state=model.state_dict(), norm=norm.state(), kind=kind, model_kw=model_kw,
                            input_kw=input_kw), ART_DIR / f"{name}_fold{k}.pt")
        print(f"[{name}] fold {k} val={logloss(y[sel], oof[sel]):.5f} "
              f"curve={[round(h['val_ll'], 4) for h in hist]} {time.time() - t0:.0f}s", flush=True)
    if folds_to_run is not None and len(ks) < N_FOLDS:
        sel = np.isin(folds, ks)
        return dict(name=name, val_logloss=logloss(y[sel], oof[sel]), hist=hists)
    save_preds(name, oof, test)
    s = summarize(name, oof, test, tr, y_test)
    print(s)
    log_experiment(name, kind, s["cv_logloss"], s["test_logloss"], cv_acc=s["cv_acc"], test_acc=s["test_acc"],
                   cv_fold_std=s["cv_fold_std"], epochs=epochs, model_kw=model_kw, input_kw=input_kw,
                   train_kw=train_kw)
    (ART_DIR / f"{name}_history.json").write_text(json.dumps(hists))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gru", "transformer", "tcn"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--folds", default=None, help="comma-separated subset, e.g. 0")
    ap.add_argument("--model_kw", default="{}")
    ap.add_argument("--input_kw", default="{}")
    ap.add_argument("--train_kw", default="{}")
    a = ap.parse_args()
    fl = None if a.folds is None else [int(f) for f in a.folds.split(",")]
    run(a.model, a.name, a.epochs, fl, a.seed, json.loads(a.input_kw), json.loads(a.model_kw),
        json.loads(a.train_kw))
