"""Training / inference loop shared by all deep sequence models."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import EVAL_T_MAX, EVAL_T_MIN, MAX_LEN, N_CLASSES, RANDOM_STATE
from .seqmodels import MODELS, Normalizer, make_inputs


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_t(d, idx, device):
    return {k: torch.from_numpy(d[k][idx]).to(device) for k in ("ev", "cat", "cont", "y")}


def _eval_weight_mask(y: torch.Tensor, early_w: float) -> torch.Tensor:
    t = torch.arange(y.shape[1], device=y.device)[None]
    w = torch.where((t >= EVAL_T_MIN) & (t <= EVAL_T_MAX), 1.0, early_w)
    return w * (y >= 0)


@torch.no_grad()
def predict_all(model, inp: dict, device, batch: int = 256) -> np.ndarray:
    """Softmax probabilities at every position: (n_seq, MAX_LEN, N_CLASSES)."""
    model.eval()
    n = len(inp["ev"])
    out = np.zeros((n, MAX_LEN, N_CLASSES), np.float32)
    for s in range(0, n, batch):
        idx = np.arange(s, min(n, s + batch))
        b = _to_t(inp, idx, device)
        T = int(inp["length"][idx].max())
        logits = model(b["ev"][:, :T], b["cat"][:, :T], b["cont"][:, :T])
        out[idx, :T] = torch.softmax(logits.float(), -1).cpu().numpy()
    return out


def eval_ll(probs: np.ndarray, inp: dict) -> float:
    y = inp["y"]
    t = np.arange(MAX_LEN)[None]
    m = (y >= 0) & (t >= EVAL_T_MIN) & (t <= EVAL_T_MAX)
    i, tt = np.nonzero(m)
    p = np.clip(probs[i, tt, y[i, tt]], 1e-15, 1)
    return float(-np.log(p).mean())


def train_model(kind: str, enc: dict, tr_rows: np.ndarray, va_rows: np.ndarray | None, *, epochs: int = 40,
                batch: int = 64, lr: float = 2e-3, weight_decay: float = 0.01, early_w: float = 1.0,
                label_smoothing: float = 0.0, patience: int = 6, seed: int = RANDOM_STATE,
                input_kw: dict | None = None, model_kw: dict | None = None, fixed_epochs: int | None = None,
                verbose: bool = True):
    """Train one model. If va_rows is given, early-stop on test-like validation log loss.

    Returns (best_model, normalizer, history, best_epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    input_kw = input_kw or {}
    norm = Normalizer().fit(enc, tr_rows)
    tr = make_inputs(enc, tr_rows, norm, **input_kw)
    va = make_inputs(enc, va_rows, norm, **input_kw) if va_rows is not None else None
    model = MODELS[kind](n_cont=tr["cont"].shape[-1], **(model_kw or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_ep = fixed_epochs or epochs
    steps = n_ep * math.ceil(len(tr_rows) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    best, best_state, best_ep, bad, hist = float("inf"), None, -1, 0, []
    for ep in range(n_ep):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0.0
        perm = rng.permutation(len(tr_rows))
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            b = _to_t(tr, idx, device)
            T = int(tr["length"][idx].max())
            logits = model(b["ev"][:, :T], b["cat"][:, :T], b["cont"][:, :T])
            y = b["y"][:, :T]
            w = _eval_weight_mask(y, early_w)
            loss_el = F.cross_entropy(logits.reshape(-1, N_CLASSES), y.clamp(min=0).reshape(-1),
                                      reduction="none", label_smoothing=label_smoothing)
            loss = (loss_el * w.reshape(-1)).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
            cnt += len(idx)
        rec = dict(epoch=ep, train_loss=tot / cnt, sec=time.time() - t0)
        if va is not None:
            rec["val_ll"] = eval_ll(predict_all(model, va, device), va)
            if rec["val_ll"] < best - 1e-4:
                best, best_state, best_ep, bad = rec["val_ll"], copy.deepcopy(model.state_dict()), ep, 0
            else:
                bad += 1
        hist.append(rec)
        if verbose:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        if va is not None and fixed_epochs is None and bad >= patience:
            break
    # With a fixed epoch budget the final weights are kept (no selection on the
    # validation fold); otherwise restore the early-stopping checkpoint.
    if fixed_epochs is None and best_state is not None:
        model.load_state_dict(best_state)
    return model, norm, hist, best_ep
