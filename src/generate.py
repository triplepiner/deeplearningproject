"""Generative event-sequence analysis.

A reduced GRU ("event/time generator") is trained on event identities and
inter-arrival gaps only (sensor readings are not available once we start
sampling). It factorises p(e_{t+1}, g_{t+1} | history) = p(e) * p(g | e), with
the gap discretised into quantile bins of log-gap.

From held-out prefixes we draw several stochastic continuations by ancestral
sampling and compare them with the real continuations using:
  * marginal realism  : Jensen-Shannon divergence of event frequencies
  * local transitions : JS of bigram / trigram distributions, run-length stats
  * order sensitivity : the same diagnostics for order-shuffled generations
  * diversity / memorisation : distinct-n, duplicate rate, novel 8-gram rate,
                               nearest-neighbour similarity to training windows
  * timing            : inter-arrival distribution (Wasserstein / KS)
  * prefix conditioning: correlation of generated vs real per-prefix counts

    python -m src.generate
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from .config import ART_DIR, CATS, EVENTS, MAX_LEN, N_CLASSES, RANDOM_STATE, RESULTS_DIR
from .data import fold_ids, get_encoded
from .ngram import NGram
from .train_seq import get_device

PAD = N_CLASSES
N_GAP_BINS = 24
PREFIX_LEN = 100
HORIZON = 50
N_SAMPLES = 10


class GenGRU(nn.Module):
    def __init__(self, d=192, layers=2, dropout=0.15):
        super().__init__()
        self.ev = nn.Embedding(N_CLASSES + 1, 48)
        self.gap = nn.Embedding(N_GAP_BINS + 1, 16)
        self.dev = nn.Embedding(4, 8)
        self.fw = nn.Embedding(4, 8)
        self.inp = nn.Linear(48 + 16 + 16 + 1, d)
        self.rnn = nn.GRU(d, d, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.ev_head = nn.Linear(d, N_CLASSES)
        self.next_ev = nn.Embedding(N_CLASSES, d)
        self.gap_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_GAP_BINS))

    def step_input(self, ev, gb, dev, fw, pos):
        return self.inp(torch.cat([self.ev(ev), self.gap(gb), self.dev(dev), self.fw(fw), pos[..., None]], -1))

    def forward(self, ev, gb, dev, fw, pos, h=None):
        out, h = self.rnn(self.step_input(ev, gb, dev, fw, pos), h)
        return self.drop(out), h

    def gap_logits(self, out, next_ev):
        return self.gap_head(out + self.next_ev(next_ev))


def gap_bins(tr_dt_valid: np.ndarray):
    """Quantile bin edges of log inter-arrival time (fit on training fold)."""
    lg = np.log(np.maximum(tr_dt_valid, 1e-3))
    edges = np.quantile(lg, np.linspace(0, 1, N_GAP_BINS + 1))
    edges[0], edges[-1] = lg.min() - 1e-6, lg.max() + 1e-6
    return edges


def to_bins(dt, edges):
    return np.clip(np.searchsorted(edges, np.log(np.maximum(dt, 1e-3))) - 1, 0, N_GAP_BINS - 1)


def gen_inputs(enc, rows, edges):
    ev = enc["ev"][rows]
    valid = ev >= 0
    gb = to_bins(enc["dt"][rows], edges)
    gb[:, 0] = N_GAP_BINS  # first gap is not an inter-arrival time
    gb[~valid] = N_GAP_BINS
    dev = enc["cat"][rows, 0, CATS.index("device_family")]
    fw = enc["cat"][rows, 0, CATS.index("firmware_channel")]
    return dict(ev=np.where(valid, ev, PAD), gb=gb, dev=dev, fw=fw, length=valid.sum(1))


def train_generator(enc, tr_rows, edges, epochs=25, batch=64, lr=2e-3, seed=RANDOM_STATE, verbose=True):
    torch.manual_seed(seed)
    device = get_device()
    d = gen_inputs(enc, tr_rows, edges)
    model = GenGRU().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr_rows) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    pos = torch.arange(MAX_LEN, device=device, dtype=torch.float32)[None] / MAX_LEN
    for ep in range(epochs):
        model.train()
        tot = 0.0
        perm = rng.permutation(len(tr_rows))
        for s in range(0, len(tr_rows), batch):
            idx = perm[s:s + batch]
            ev = torch.from_numpy(d["ev"][idx]).to(device)
            gb = torch.from_numpy(d["gb"][idx]).to(device)
            dev = torch.from_numpy(d["dev"][idx]).to(device)[:, None].expand_as(ev)
            fw = torch.from_numpy(d["fw"][idx]).to(device)[:, None].expand_as(ev)
            out, _ = model(ev, gb, dev, fw, pos.expand(len(idx), -1))
            y_ev = ev[:, 1:]
            y_gb = gb[:, 1:]
            m = y_ev != PAD
            o = out[:, :-1][m]
            loss_ev = F.cross_entropy(model.ev_head(o), y_ev[m])
            loss_gap = F.cross_entropy(model.gap_logits(o, y_ev[m]), y_gb[m])
            loss = loss_ev + loss_gap
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        if verbose:
            print(f"gen epoch {ep} loss {tot / math.ceil(len(tr_rows) / batch):.4f}", flush=True)
    return model


@torch.no_grad()
def sample_continuations(model, d, rows_local, prefix_len, horizon, n_samples, edges, temperature=1.0,
                         greedy=False, seed=0):
    """Ancestral sampling of (event, gap) continuations after `prefix_len` real events."""
    device = get_device()
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = len(rows_local) * n_samples
    rep = np.repeat(rows_local, n_samples)
    ev = torch.from_numpy(d["ev"][rep, :prefix_len]).to(device)
    gb = torch.from_numpy(d["gb"][rep, :prefix_len]).to(device)
    dev = torch.from_numpy(d["dev"][rep]).to(device)
    fw = torch.from_numpy(d["fw"][rep]).to(device)
    pos = torch.arange(prefix_len, device=device, dtype=torch.float32)[None].expand(B, -1) / MAX_LEN
    out, h = model(ev, gb, dev[:, None].expand_as(ev), fw[:, None].expand_as(ev), pos)
    last = out[:, -1]
    gen_ev = np.zeros((B, horizon), np.int64)
    gen_gap = np.zeros((B, horizon), np.float32)
    lo, hi = edges[:-1], edges[1:]
    for k in range(horizon):
        logits = model.ev_head(last) / temperature
        if greedy:
            e = logits.argmax(-1)
        else:
            e = torch.multinomial(torch.softmax(logits, -1).cpu(), 1, generator=g)[:, 0].to(device)
        gl = model.gap_logits(last, e) / temperature
        b = gl.argmax(-1) if greedy else torch.multinomial(torch.softmax(gl, -1).cpu(), 1, generator=g)[:, 0].to(device)
        bn = b.cpu().numpy()
        u = np.random.default_rng(seed + k).random(B)
        gen_gap[:, k] = np.exp(lo[bn] + u * (hi[bn] - lo[bn]))
        gen_ev[:, k] = e.cpu().numpy()
        p = torch.full((B, 1), (prefix_len + k) / MAX_LEN, device=device)
        o, h = model(e[:, None], b[:, None], dev[:, None], fw[:, None], p, h)
        last = o[:, -1]
    return gen_ev.reshape(len(rows_local), n_samples, horizon), gen_gap.reshape(len(rows_local), n_samples, horizon)


def markov_sample(ngram: NGram, prefixes, horizon, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((len(prefixes), n_samples, horizon), np.int64)
    for i, pre in enumerate(prefixes):
        for s in range(n_samples):
            ctx = list(pre[-ngram.order:])
            for k in range(horizon):
                p = ngram.predict_ctx(tuple(ctx[-ngram.order:]))
                e = rng.choice(N_CLASSES, p=p / p.sum())
                out[i, s, k] = e
                ctx.append(e)
    return out


# ---------------------------------------------------------------- diagnostics
def _freq(seqs, n=1):
    c = Counter()
    for s in seqs:
        for i in range(len(s) - n + 1):
            c[tuple(s[i:i + n])] += 1
    return c


def _js(c1: Counter, c2: Counter):
    keys = sorted(set(c1) | set(c2))
    p = np.array([c1.get(k, 0) for k in keys], float)
    q = np.array([c2.get(k, 0) for k in keys], float)
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def _runs(seqs, cls):
    lens = []
    for s in seqs:
        r = 0
        for e in s:
            if e == cls:
                r += 1
            elif r:
                lens.append(r)
                r = 0
        if r:
            lens.append(r)
    return np.array(lens) if lens else np.array([0])


def _distinct(seqs, n):
    c = _freq(seqs, n)
    return len(c) / max(1, sum(c.values()))


def diagnostics(real, gen_arr, train_ngrams8=None, real_gaps=None, gen_gaps=None, train_windows=None):
    """Compare generated continuations with the real ones.

    real    : (P, H) real continuations, one per held-out prefix
    gen_arr : (P, S, H) S generated continuations per prefix
    Count-based statistics (JS divergences, distinct-n, run lengths) depend on
    sample size, so they are computed on each sample slice gen_arr[:, s] (same
    size as `real`) and averaged over s.
    """
    real = [np.asarray(r) for r in real]
    gen_arr = np.asarray(gen_arr)
    P, S, H = gen_arr.shape
    slices = [list(gen_arr[:, s]) for s in range(S)]
    d = {}
    for n, key in ((1, "JS_unigram"), (2, "JS_bigram"), (3, "JS_trigram")):
        fr = _freq(real, n)
        d[key] = float(np.mean([_js(fr, _freq(sl, n)) for sl in slices]))
    for c in ("RECOVERY", "COOLING_FAULT", "TEMP_WARNING"):
        ci = EVENTS.index(c)
        d[f"mean_run_{c}_real"] = float(_runs(real, ci).mean())
        d[f"mean_run_{c}_gen"] = float(np.mean([_runs(sl, ci).mean() for sl in slices]))
    for n in (2, 4):
        d[f"distinct{n}_real"] = _distinct(real, n)
        d[f"distinct{n}_gen"] = float(np.mean([_distinct(sl, n) for sl in slices]))
    if S > 1:
        d["within_prefix_duplicate_rate"] = float(np.mean([1 - len({tuple(x) for x in g}) / S for g in gen_arr]))
        # mean pairwise Hamming agreement between samples of the same prefix
        agree = [(g[:, None, :] == g[None, :, :]).mean(-1)[np.triu_indices(S, 1)].mean() for g in gen_arr]
        d["within_prefix_similarity"] = float(np.mean(agree))
    gen = [x for g in gen_arr for x in g]
    if train_ngrams8 is not None:
        def novel(seqs):
            tot = nov = 0
            for x in seqs:
                for i in range(len(x) - 7):
                    tot += 1
                    nov += tuple(x[i:i + 8]) not in train_ngrams8
            return nov / max(tot, 1)
        d["novel8_real"] = novel(real)
        d["novel8_gen"] = novel(gen)
    if train_windows is not None:
        def nn_sim(seqs, k=300, seed=0):
            rng = np.random.default_rng(seed)
            pick = rng.choice(len(seqs), min(k, len(seqs)), replace=False)
            W = train_windows
            return float(np.mean([(W == np.asarray(seqs[i])[None]).mean(1).max() for i in pick]))
        d["nn_hamming_sim_real"] = nn_sim(real)
        d["nn_hamming_sim_gen"] = nn_sim(gen)
    if real_gaps is not None and gen_gaps is not None:
        d["gap_wasserstein"] = float(wasserstein_distance(real_gaps, gen_gaps))
        d["gap_KS"] = float(ks_2samp(real_gaps, gen_gaps).statistic)
        d["gap_mean_real"], d["gap_mean_gen"] = float(np.mean(real_gaps)), float(np.mean(gen_gaps))
    return d


def burst_lengths(gaps, thr=0.3):
    """Lengths of bursts = consecutive gaps below `thr` time units."""
    out = []
    for g in gaps:
        r = 0
        for v in g:
            if v < thr:
                r += 1
            elif r:
                out.append(r)
                r = 0
        if r:
            out.append(r)
    return np.array(out) if out else np.array([0])


def main(dev_fold: int = 0, epochs: int = 25):
    t0 = time.time()
    tr, te, _ = get_encoded()
    fseq = fold_ids(len(tr["ids"]))
    tr_rows = np.where(fseq != dev_fold)[0]
    ho_rows = np.where((fseq == dev_fold) & (tr["length"] >= PREFIX_LEN + HORIZON))[0]
    valid = tr["ev"][tr_rows] >= 0
    dtv = tr["dt"][tr_rows][:, 1:][valid[:, 1:]]
    edges = gap_bins(dtv)
    model = train_generator(tr, tr_rows, edges, epochs=epochs)
    torch.save(dict(state=model.state_dict(), edges=edges), ART_DIR / "generator_gru.pt")

    d = gen_inputs(tr, ho_rows, edges)
    real = [tr["ev"][r, PREFIX_LEN:PREFIX_LEN + HORIZON] for r in ho_rows]
    real_gaps = np.concatenate([tr["dt"][r, PREFIX_LEN:PREFIX_LEN + HORIZON] for r in ho_rows])
    prefixes = [tr["ev"][r, :PREFIX_LEN] for r in ho_rows]
    loc = np.arange(len(ho_rows))

    train_seqs = [tr["ev"][r, :tr["length"][r]] for r in tr_rows]
    train_ng8 = set(_freq(train_seqs, 8))
    rng = np.random.default_rng(0)
    win = []
    for r in rng.choice(tr_rows, 2000, replace=False):
        L = tr["length"][r]
        for s in range(0, L - HORIZON, 10):
            win.append(tr["ev"][r, s:s + HORIZON])
    train_windows = np.array(win)

    results, samples_store = {}, {}
    settings = {"gru_T1.0": dict(temperature=1.0), "gru_T0.7": dict(temperature=0.7),
                "gru_greedy": dict(greedy=True)}
    for name, kw in settings.items():
        ns = 1 if kw.get("greedy") else N_SAMPLES
        ge, gg = sample_continuations(model, d, loc, PREFIX_LEN, HORIZON, ns, edges, seed=1, **kw)
        results[name] = diagnostics(real, ge, train_ng8, real_gaps, gg.ravel(), train_windows)
        samples_store[name] = (ge, gg)
        print(name, json.dumps({k: round(v, 4) for k, v in results[name].items()}), flush=True)

    # count-based baselines: bigram Markov chain and i.i.d. unigram sampler
    ng = NGram(1, 1.0).fit(tr["ev"][tr_rows])
    me = markov_sample(ng, prefixes, HORIZON, N_SAMPLES, seed=2)
    results["markov1"] = diagnostics(real, me, train_ng8, train_windows=train_windows)
    uni = np.bincount(np.concatenate(train_seqs), minlength=N_CLASSES) / sum(map(len, train_seqs))
    ue = np.random.default_rng(3).choice(N_CLASSES, size=(len(loc), N_SAMPLES, HORIZON), p=uni)
    results["iid_unigram"] = diagnostics(real, ue, train_ng8, train_windows=train_windows)
    # order-shuffled GRU generations: same marginals, destroyed ordering
    ge = samples_store["gru_T1.0"][0]
    sh = np.array([[np.random.default_rng(i * 31 + j).permutation(s) for j, s in enumerate(g)] for i, g in enumerate(ge)])
    results["gru_T1.0_shuffled"] = diagnostics(real, sh, train_ng8, train_windows=train_windows)
    # real vs real: a second disjoint set of real held-out windows as a noise floor
    other = np.stack([tr["ev"][r, PREFIX_LEN - HORIZON:PREFIX_LEN] for r in ho_rows])[:, None]
    results["real_other_window"] = diagnostics(real, other, train_ng8, train_windows=train_windows)

    # prefix conditioning: does the generator track the real future of *this* prefix?
    def per_prefix_counts(arr):
        return np.stack([np.bincount(a.ravel(), minlength=N_CLASSES) / a.size for a in arr])
    real_cnt = per_prefix_counts([r[None] for r in real])
    cond = {}
    for name, arr in (("gru_T1.0", samples_store["gru_T1.0"][0]), ("markov1", me)):
        g_cnt = per_prefix_counts(arr)
        cond[name] = {EVENTS[c]: float(np.corrcoef(real_cnt[:, c], g_cnt[:, c])[0, 1]) for c in range(N_CLASSES)}
    results["prefix_conditioning_corr"] = cond

    gg = samples_store["gru_T1.0"][1]
    results["burst_len_mean"] = dict(
        real=float(burst_lengths([tr["dt"][r, PREFIX_LEN:PREFIX_LEN + HORIZON] for r in ho_rows]).mean()),
        gen=float(burst_lengths(gg.reshape(-1, HORIZON)).mean()))

    # step-wise marginal drift: JS(unigram) in horizon windows
    drift = {}
    for name, arr in (("gru_T1.0", samples_store["gru_T1.0"][0]), ("markov1", me)):
        drift[name] = []
        for a, b in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50)):
            drift[name].append(_js(_freq([r[a:b] for r in real], 1), _freq([s[a:b] for g in arr for s in g], 1)))
    results["js_unigram_by_horizon"] = drift

    np.savez_compressed(RESULTS_DIR / "generation_samples.npz", ho_rows=ho_rows,
                        gru_ev=samples_store["gru_T1.0"][0], gru_gap=samples_store["gru_T1.0"][1],
                        markov_ev=me, greedy_ev=samples_store["gru_greedy"][0])
    (RESULTS_DIR / "generation_diagnostics.json").write_text(json.dumps(results, indent=1))
    print(f"done in {time.time() - t0:.0f}s")
    return results


if __name__ == "__main__":
    main()
