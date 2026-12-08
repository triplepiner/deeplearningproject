"""Hand-crafted history features for the tabular (GBDT / logistic) models.

Every feature for position t is computed from events 0..t of the same sequence
only (causal), so the same function serves training positions, validation
positions and the last observed position of each test prefix.

Feature groups (used for ablations):
  pos      : absolute position / time
  lags     : identities, severities and gaps of the last K events
  counts   : per-class counts in sliding windows + whole-history fractions
  recency  : events / time elapsed since each class last occurred
  ewm      : exponentially-weighted class frequencies (several half-lives)
  runs     : run length of the current event, distinct classes in window
  rle      : run-length-encoded history (last few phases and their durations)
  timing   : gap statistics / event-rate (burstiness) features
  sev      : severity statistics
  sensors  : current value, lags, rolling mean/std, slope, EWM, z-score vs own history
  context  : device family, firmware channel, shift, operator group
"""
from __future__ import annotations

import numpy as np

from .config import CATS, N_CLASSES, EVENTS, SENSORS

# Sensors kept by default. The four telemetry channels are uncorrelated with all
# other signals and with events (EDA); they are tested separately in ablations.
CORE_SENSORS = [s for s in SENSORS if not s.startswith("telemetry")]


def _shift(a: np.ndarray, k: int, fill=np.nan) -> np.ndarray:
    """a shifted right by k along axis 1 (value at t is a[t-k])."""
    out = np.full_like(a, fill, dtype=np.float32 if a.dtype.kind == "f" or np.isnan(fill) else a.dtype)
    if k == 0:
        return a.astype(out.dtype)
    out[:, k:] = a[:, :-k]
    return out


def _rolling_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Sum over window [t-w+1, t] along axis 1 (a must be NaN-free)."""
    cs = np.cumsum(a, axis=1, dtype=np.float64)
    out = cs.copy()
    out[:, w:] = cs[:, w:] - cs[:, :-w]
    return out.astype(np.float32)


def _ewm(a: np.ndarray, alpha: float) -> np.ndarray:
    """Causal EWM along axis 1 for 2D/3D arrays (NaN-free input)."""
    out = np.empty_like(a, dtype=np.float32)
    acc = a[:, 0].astype(np.float32)
    out[:, 0] = acc
    for t in range(1, a.shape[1]):
        acc = (1 - alpha) * acc + alpha * a[:, t]
        out[:, t] = acc
    return out


def _ewm_nan(a: np.ndarray, alpha: float) -> np.ndarray:
    """Causal EWM that skips NaNs (keeps previous state)."""
    out = np.empty_like(a, dtype=np.float32)
    acc = np.where(np.isnan(a[:, 0]), np.nan, a[:, 0]).astype(np.float32)
    out[:, 0] = acc
    for t in range(1, a.shape[1]):
        v = a[:, t]
        upd = (1 - alpha) * acc + alpha * v
        acc = np.where(np.isnan(v), acc, np.where(np.isnan(acc), v, upd))
        out[:, t] = acc
    return out


ALL_GROUPS = ("pos", "lags", "counts", "recency", "ewm", "runs", "rle", "timing", "sev", "sensors", "context")
# "rle" gave no validation gain on top of the other groups, so it is off by default.
DEFAULT_GROUPS = set(ALL_GROUPS) - {"rle"}


def build_features(enc: dict, groups: set[str] | None = None, sensors: list[str] | None = None,
                   n_lags: int = 10) -> tuple[np.ndarray, list[str], list[str]]:
    """Features for every (sequence, position) cell.

    Returns F with shape (n_seq, MAX_LEN, n_feat), feature names and the
    names of categorical features (for LightGBM).
    """
    groups = DEFAULT_GROUPS if groups is None else set(groups)
    sensors = CORE_SENSORS if sensors is None else sensors
    ev, dt, ts, x, cat = enc["ev"], enc["dt"], enc["ts"], enc["x"], enc["cat"]
    n, T = ev.shape
    valid = ev >= 0
    onehot = np.zeros((n, T, N_CLASSES), np.float32)
    onehot[valid] = np.eye(N_CLASSES, dtype=np.float32)[ev[valid]]
    tt = np.broadcast_to(np.arange(T, dtype=np.float32)[None, :], (n, T))
    sev = cat[..., CATS.index("severity")].astype(np.float32)
    sev = np.where(valid, sev, np.nan)
    feats, names, cat_names = [], [], []

    def add(arr, name, is_cat=False):
        feats.append(np.asarray(arr, np.float32))
        names.append(name)
        if is_cat:
            cat_names.append(name)

    if "pos" in groups:
        add(tt, "pos")
        add(ts, "time")

    evf = np.where(valid, ev, -1).astype(np.float32)
    evf[~valid] = np.nan
    if "lags" in groups:
        for k in range(n_lags):
            add(_shift(evf, k), f"ev_lag{k}", is_cat=True)
        for k in range(5):
            add(_shift(sev, k), f"sev_lag{k}")
        logdt = np.log(np.maximum(dt, 1e-3))
        for k in range(5):
            add(_shift(logdt, k), f"logdt_lag{k}")
        # joint codes for the last 2 / 3 events (lets trees split on exact n-grams)
        e0, e1, e2 = evf, _shift(evf, 1), _shift(evf, 2)
        add(e0 * N_CLASSES + e1, "bigram", is_cat=True)
        tri = e0 * N_CLASSES ** 2 + e1 * N_CLASSES + e2
        add(tri, "trigram_code")  # numeric: too many levels for a categorical

    if "counts" in groups:
        for w in (3, 5, 10, 25, 50):
            rs = _rolling_sum(onehot, w)
            for c in range(N_CLASSES):
                add(rs[..., c], f"cnt{w}_{EVENTS[c]}")
        cum = np.cumsum(onehot, axis=1) / (tt[..., None] + 1)
        for c in range(N_CLASSES):
            add(cum[..., c], f"frac_all_{EVENTS[c]}")

    if "recency" in groups:
        # index / time of the most recent occurrence of each class (<= t)
        idx = np.where(onehot > 0, tt[..., None], -1.0)
        last_idx = np.maximum.accumulate(idx, axis=1)
        tsb = np.broadcast_to(ts[..., None], onehot.shape)
        last_ts = np.where(onehot > 0, tsb, -np.inf)
        last_ts = np.maximum.accumulate(last_ts, axis=1)
        for c in range(N_CLASSES):
            since = np.where(last_idx[..., c] >= 0, tt - last_idx[..., c], np.nan)
            add(since, f"since_n_{EVENTS[c]}")
            tsince = np.where(np.isfinite(last_ts[..., c]), ts - last_ts[..., c], np.nan)
            add(tsince, f"since_t_{EVENTS[c]}")

    if "ewm" in groups:
        for a in (0.3, 0.1, 0.03):
            e = _ewm(onehot, a)
            for c in range(N_CLASSES):
                add(e[..., c], f"ewm{a}_{EVENTS[c]}")

    if "runs" in groups:
        same = np.zeros((n, T), np.float32)
        same[:, 1:] = (ev[:, 1:] == ev[:, :-1]) & valid[:, 1:]
        run = np.zeros((n, T), np.float32)
        for t in range(1, T):
            run[:, t] = np.where(same[:, t] > 0, run[:, t - 1] + 1, 0)
        add(run + 1, "run_len")
        # length of the previous run (before the current one)
        prev_run = np.zeros((n, T), np.float32)
        last_end_run = np.zeros(n, np.float32)
        for t in range(1, T):
            brk = same[:, t] == 0
            last_end_run = np.where(brk, run[:, t - 1] + 1, last_end_run)
            prev_run[:, t] = last_end_run
        add(prev_run, "prev_run_len")
        for w in (5, 10, 25):
            add((_rolling_sum(onehot, w) > 0).sum(-1), f"n_distinct{w}")
        add(_rolling_sum(same, 10), "n_repeats10")

    if "rle" in groups:
        # run-length-encoded history: identities and lengths of the last few
        # *runs* (phases), which repeated events would otherwise push out of the lag window
        K = 5
        run_ev = np.full((n, K), np.nan, np.float32)  # run_ev[:,0] = current run's event
        run_len = np.zeros((n, K), np.float32)
        out_ev = np.full((n, T, K), np.nan, np.float32)
        out_len = np.full((n, T, K), np.nan, np.float32)
        for t in range(T):
            e = np.where(valid[:, t], ev[:, t], -1).astype(np.float32)
            new = (e != run_ev[:, 0]) & valid[:, t]
            run_ev[new] = np.concatenate([e[new, None], run_ev[new, :-1]], 1)
            run_len[new] = np.concatenate([np.ones((new.sum(), 1), np.float32), run_len[new, :-1]], 1)
            cont = (~new) & valid[:, t]
            run_len[cont, 0] += 1
            out_ev[:, t], out_len[:, t] = run_ev, run_len
        for k in range(1, K):
            add(out_ev[..., k], f"rle_ev{k}", is_cat=True)
            add(out_len[..., k], f"rle_len{k}")
        c1, c2 = out_ev[..., 1], out_ev[..., 2]
        add(evf * N_CLASSES + c1, "rle_bigram", is_cat=True)
        add(evf * N_CLASSES ** 2 + c1 * N_CLASSES + c2, "rle_trigram_code")

    if "timing" in groups:
        d = np.where(valid, dt, 0.0).astype(np.float32)
        d[:, 0] = np.nan  # first gap is time since origin, not an inter-arrival
        d0 = np.nan_to_num(d)
        cnt = np.cumsum(np.isfinite(d), axis=1).astype(np.float32)
        mean_all = np.cumsum(d0, axis=1) / np.maximum(cnt, 1)
        add(mean_all, "dt_mean_all")
        for w in (3, 5, 10, 25):
            m = _rolling_sum(d0, w) / np.minimum(np.maximum(cnt, 1), w)
            add(m, f"dt_mean{w}")
            add(m / np.maximum(mean_all, 1e-3), f"dt_ratio{w}")
        sq = _rolling_sum(d0 ** 2, 10) / np.minimum(np.maximum(cnt, 1), 10)
        m10 = _rolling_sum(d0, 10) / np.minimum(np.maximum(cnt, 1), 10)
        add(np.sqrt(np.maximum(sq - m10 ** 2, 0)), "dt_std10")
        add(np.log(np.maximum(d0, 1e-3)) - np.log(np.maximum(mean_all, 1e-3)), "logdt_rel")
        # events per unit time in the last 5 time units
        tsf = np.where(valid, ts, np.inf)
        for win in (3.0, 10.0):
            c = np.zeros((n, T), np.float32)
            for t in range(T):
                lo = ts[:, t:t + 1] - win
                c[:, t] = ((tsf[:, :t + 1] > lo) & (tsf[:, :t + 1] <= ts[:, t:t + 1])).sum(1)
            add(c, f"n_events_last{int(win)}t")
        add(_ewm(d0, 0.2), "dt_ewm0.2")

    if "sev" in groups:
        s0 = np.nan_to_num(sev)
        for w in (5, 10, 25):
            add(_rolling_sum(s0, w) / np.minimum(tt + 1, w), f"sev_mean{w}")
            add(_rolling_sum((s0 >= 3).astype(np.float32), w), f"sev3_cnt{w}")
        add(_ewm(s0, 0.2), "sev_ewm0.2")
        smax5 = np.full((n, T), 0, np.float32)
        for k in range(5):
            smax5 = np.maximum(smax5, np.nan_to_num(_shift(sev, k), nan=0))
        add(smax5, "sev_max5")

    if "sensors" in groups:
        idx = [SENSORS.index(s) for s in sensors]
        X = x[..., idx]
        nanm = np.isnan(X)
        X0 = np.nan_to_num(X)
        nn = (~nanm).astype(np.float32)
        cnt_all = np.cumsum(nn, axis=1)
        mean_all = np.cumsum(X0, axis=1) / np.maximum(cnt_all, 1)
        sq_all = np.cumsum(X0 ** 2, axis=1) / np.maximum(cnt_all, 1)
        std_all = np.sqrt(np.maximum(sq_all - mean_all ** 2, 1e-6))
        rs = {w: _rolling_sum(X0, w) / np.maximum(_rolling_sum(nn, w), 1) for w in (3, 10, 25)}
        rsq10 = _rolling_sum(X0 ** 2, 10) / np.maximum(_rolling_sum(nn, 10), 1)
        std10 = np.sqrt(np.maximum(rsq10 - rs[10] ** 2, 0))
        ew = _ewm_nan(X, 0.2)
        # slope over last 10 positions (least squares on available points)
        w = 10
        tb = np.broadcast_to(tt[..., None], X.shape)
        st = _rolling_sum(tb * nn, w)
        stt = _rolling_sum(tb ** 2 * nn, w)
        sx = _rolling_sum(X0, w)
        stx = _rolling_sum(tb * X0, w)
        nw = _rolling_sum(nn, w)
        den = nw * stt - st ** 2
        slope = np.where(den > 1e-6, (nw * stx - st * sx) / np.where(den > 1e-6, den, 1), np.nan)
        for j, s in enumerate(sensors):
            add(X[..., j], f"{s}")
            add(_shift(X[..., j], 1), f"{s}_lag1")
            add(X[..., j] - _shift(X[..., j], 1), f"{s}_diff1")
            add(rs[3][..., j], f"{s}_m3")
            add(rs[10][..., j], f"{s}_m10")
            add(rs[25][..., j], f"{s}_m25")
            add(std10[..., j], f"{s}_sd10")
            add(slope[..., j], f"{s}_slope10")
            add(ew[..., j], f"{s}_ewm")
            add((ew[..., j] - mean_all[..., j]) / std_all[..., j], f"{s}_z_ewm")
            add(mean_all[..., j], f"{s}_mean_all")
        add(nanm.sum(-1), "n_missing_now")
        add(_rolling_sum(nanm.sum(-1).astype(np.float32), 10), "n_missing10")
        # redundant probe pairs: denoised average and disagreement
        for a, b in (("temperature_reading", "temp_probe_b"), ("vibration_reading", "vibration_probe_b")):
            if a in sensors and b in sensors:
                xa, xb = X[..., sensors.index(a)], X[..., sensors.index(b)]
                with np.errstate(invalid="ignore"):
                    avg = np.where(np.isnan(xa), xb, np.where(np.isnan(xb), xa, 0.5 * (xa + xb)))
                add(avg, f"{a}_avgprobe")
                add(xa - xb, f"{a}_probe_gap")

    if "context" in groups:
        for c in ("device_family", "firmware_channel", "shift_code", "operator_group"):
            v = cat[..., CATS.index(c)].astype(np.float32)
            add(np.where(valid, v, np.nan), c, is_cat=True)
        sc = cat[..., CATS.index("shift_code")]
        chg = np.zeros((n, T), np.float32)
        chg[:, 1:] = sc[:, 1:] != sc[:, :-1]
        add(chg, "shift_changed")

    F = np.stack(feats, axis=-1)
    return F, names, cat_names


def rows_from_mask(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    i, t = np.nonzero(mask)
    return F[i, t]
