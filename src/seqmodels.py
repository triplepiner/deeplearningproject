"""Deep sequence models for next-event prediction (PyTorch).

All models read the same per-step input tensor built by `StepEncoder` and emit
next-event logits at every position, so one forward pass over a sequence gives
a (causal) prediction after each observed event.

  GRUModel          : multi-layer recurrent network (compact hidden state)
  TransformerModel  : causal self-attention over the full history
  TCNModel          : stack of dilated causal 1-D convolutions
"""
from __future__ import annotations


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CATS, MAX_LEN, N_CLASSES, SENSORS

PAD_EV = N_CLASSES  # padding / "no event" token


class Normalizer:
    """Per-sensor standardisation fitted on training-fold sequences only."""

    def fit(self, enc: dict, rows: np.ndarray):
        x = enc["x"][rows]
        valid = enc["ev"][rows] >= 0
        xv = x[valid]
        self.mu = np.nanmean(xv, 0).astype(np.float32)
        self.sd = (np.nanstd(xv, 0) + 1e-6).astype(np.float32)
        dt = enc["dt"][rows][valid]
        ldt = np.log(np.maximum(dt, 1e-3))
        self.ldt_mu, self.ldt_sd = float(ldt.mean()), float(ldt.std() + 1e-6)
        return self

    def state(self):
        return dict(mu=self.mu, sd=self.sd, ldt_mu=self.ldt_mu, ldt_sd=self.ldt_sd)


def make_inputs(enc: dict, rows: np.ndarray, norm: Normalizer, sensor_idx: list[int] | None = None,
                use_time: bool = True, use_sensors: bool = True, use_context: bool = True) -> dict:
    """Tensor-ready numpy inputs for the given sequences."""
    ev = enc["ev"][rows]
    valid = ev >= 0
    sensor_idx = list(range(len(SENSORS))) if sensor_idx is None else sensor_idx
    x = (enc["x"][rows][..., sensor_idx] - norm.mu[sensor_idx]) / norm.sd[sensor_idx]
    miss = np.isnan(x)
    x = np.nan_to_num(x, nan=0.0)
    x = np.clip(x, -6, 6)
    ldt = (np.log(np.maximum(enc["dt"][rows], 1e-3)) - norm.ldt_mu) / norm.ldt_sd
    ldt[~valid] = 0.0
    ldt[:, 0] = 0.0  # first gap = offset from origin, not an inter-arrival time
    pos = np.broadcast_to(np.arange(MAX_LEN, dtype=np.float32)[None] / MAX_LEN, ev.shape)
    ts = enc["ts"][rows] / 300.0
    cont = [ldt[..., None]] if use_time else []
    if use_time:
        cont += [ts[..., None]]
    cont += [pos[..., None]]
    if use_sensors:
        cont += [x, miss.astype(np.float32)]
    cont = np.concatenate(cont, -1).astype(np.float32)
    cont[~valid] = 0.0
    cat = enc["cat"][rows].copy()
    if not use_context:
        for c in ("shift_code", "operator_group", "device_family", "firmware_channel"):
            cat[..., CATS.index(c)] = 0
    ev_in = np.where(valid, ev, PAD_EV)
    y = np.full_like(ev, -1)
    y[:, :-1] = ev[:, 1:]
    return dict(ev=ev_in.astype(np.int64), cat=cat.astype(np.int64), cont=cont, y=y.astype(np.int64),
                length=valid.sum(1))


class StepEncoder(nn.Module):
    """Embeds event id, severity and context codes, projects continuous inputs."""

    CAT_SIZES = (4, 3, 5, 4, 4)  # severity, shift, operator, device, firmware

    def __init__(self, n_cont: int, d_model: int, d_ev: int = 32, d_cat: int = 8, dropout: float = 0.1):
        super().__init__()
        self.ev_emb = nn.Embedding(N_CLASSES + 1, d_ev)
        self.cat_embs = nn.ModuleList([nn.Embedding(n, d_cat) for n in self.CAT_SIZES])
        d_in = d_ev + d_cat * len(self.CAT_SIZES) + n_cont
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ev, cat, cont):
        parts = [self.ev_emb(ev)] + [emb(cat[..., j]) for j, emb in enumerate(self.cat_embs)] + [cont]
        return self.norm(self.proj(torch.cat(parts, -1)))


class GRUModel(nn.Module):
    def __init__(self, n_cont: int, d_model: int = 192, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.enc = StepEncoder(n_cont, d_model, dropout=dropout)
        self.rnn = nn.GRU(d_model, d_model, n_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, N_CLASSES))

    def forward(self, ev, cat, cont):
        h, _ = self.rnn(self.enc(ev, cat, cont))
        return self.head(h)


class _CausalBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask):
        a = self.ln1(h)
        a, _ = self.attn(a, a, a, attn_mask=mask, need_weights=False)
        h = h + self.drop(a)
        return h + self.drop(self.ff(self.ln2(h)))


class TransformerModel(nn.Module):
    """Pre-LN causal transformer.

    pos="alibi" adds a per-head linear recency penalty to the attention logits
    (Press et al., 2022) instead of absolute position embeddings, giving the
    model a built-in notion of "how long ago" an event happened.
    """

    def __init__(self, n_cont: int, d_model: int = 128, n_layers: int = 4, heads: int = 4, dropout: float = 0.1,
                 pos: str = "alibi"):
        super().__init__()
        self.enc = StepEncoder(n_cont, d_model, dropout=dropout)
        self.heads, self.pos_kind = heads, pos
        if pos == "learned":
            self.pos = nn.Embedding(MAX_LEN, d_model)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, heads, dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_CLASSES))
        causal = torch.triu(torch.full((MAX_LEN, MAX_LEN), float("-inf")), 1)
        if pos == "alibi":
            slopes = torch.tensor([2 ** (-8 * (i + 1) / heads) for i in range(heads)])
            idx = torch.arange(MAX_LEN)
            dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()
            bias = -slopes[:, None, None] * dist[None] + causal[None]
        else:
            bias = causal[None].expand(heads, -1, -1).clone()
        self.register_buffer("bias", bias)

    def forward(self, ev, cat, cont):
        B, T = ev.shape
        h = self.enc(ev, cat, cont)
        if self.pos_kind == "learned":
            h = h + self.pos(torch.arange(T, device=ev.device))[None]
        m = self.bias[:, :T, :T].repeat(B, 1, 1)  # (B*heads, T, T)
        for b in self.blocks:
            h = b(h, m)
        return self.head(h)


class _TCNBlock(nn.Module):
    def __init__(self, d, k, dil, dropout):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(d, d, k, dilation=dil)
        self.c2 = nn.Conv1d(d, d, k, dilation=dil)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d)

    def forward(self, h):  # h: (B, T, d)
        z = h.transpose(1, 2)
        z = self.drop(F.gelu(self.c1(F.pad(z, (self.pad, 0)))))
        z = self.drop(self.c2(F.pad(z, (self.pad, 0))))
        return self.ln(h + z.transpose(1, 2))


class TCNModel(nn.Module):
    """Dilated causal convolutions; receptive field = 1 + 2*(k-1)*sum(dilations)."""

    def __init__(self, n_cont: int, d_model: int = 160, kernel: int = 3, dilations=(1, 2, 4, 8, 16, 32),
                 dropout: float = 0.15):
        super().__init__()
        self.enc = StepEncoder(n_cont, d_model, dropout=dropout)
        self.blocks = nn.ModuleList([_TCNBlock(d_model, kernel, d, dropout) for d in dilations])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_CLASSES))

    def forward(self, ev, cat, cont):
        h = self.enc(ev, cat, cont)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


MODELS = {"gru": GRUModel, "transformer": TransformerModel, "tcn": TCNModel}
