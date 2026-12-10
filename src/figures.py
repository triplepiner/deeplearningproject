"""Figures for the notebook and the report (static matplotlib, saved as PDF+PNG)."""
from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .config import EVENTS, FIG_DIR, N_CLASSES, SENSORS

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#c4482b", "#eb6834", "#f3f2ef", "#3987e5", "#184f95"])
EVENT_COLORS = {
    "RECOVERY": "#d9d8d4", "COOLING_FAULT": "#e34948", "EMERGENCY_STOP": "#7a1716", "TEMP_WARNING": "#eb6834",
    "VIBRATION_WARNING": "#eda100", "COOLING_ACTIVATED": "#1baf7a", "MAINTENANCE_CHECK": "#2a78d6",
    "COMPONENT_REPLACED": "#6250d6", "ROUTINE_CHECK": "#86b6ef", "LOAD_INCREASE": "#008300",
    "LOAD_DECREASE": "#8fd18f", "SENSOR_RESET": "#e87ba4", "PRESSURE_WARNING": "#8a5a2b", "CONTROL_ALERT": "#2b2b2b",
}
SHORT = {e: e.replace("_", " ").title().replace("Warning", "Warn").replace("Activated", "Act.")
         .replace("Component Replaced", "Comp. Replaced").replace("Maintenance Check", "Maint. Check")
         for e in EVENTS}


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
        "font.family": "DejaVu Sans",
    })


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------- EDA
def fig_eda_overview(tr):
    style()
    ev = tr["ev"]
    valid = ev >= 0
    freq = np.bincount(ev[valid], minlength=N_CLASSES) / valid.sum()
    order = np.argsort(freq)
    y = np.full_like(ev, -1)
    y[:, :-1] = ev[:, 1:]
    m = (y >= 0)
    T = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(T, (ev[m], y[m]), 1)
    T = T / T.sum(1, keepdims=True)

    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.6, 1.1], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    ax.barh([SHORT[EVENTS[i]] for i in order], freq[order], color=SERIES[0], height=0.7)
    ax.set_xlabel("share of all events")
    ax.set_title("(a) Event-class frequencies")
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[1])
    im = ax.imshow(T, cmap=BLUES, vmin=0, vmax=0.75)
    ax.set_xticks(range(N_CLASSES), [SHORT[e] for e in EVENTS], rotation=90, fontsize=7)
    ax.set_yticks(range(N_CLASSES), [SHORT[e] for e in EVENTS], fontsize=7)
    ax.set_xlabel("next event")
    ax.set_ylabel("current event")
    ax.grid(False)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if T[i, j] >= 0.15:
                ax.text(j, i, f"{T[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if T[i, j] > 0.4 else INK)
    ax.set_title("(b) First-order transition matrix P(next | current)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax = fig.add_subplot(gs[2])
    L = tr["length"]
    ax.hist(L, bins=np.arange(115, 256, 5), color=SERIES[0], alpha=0.85, label="train sequence length",
            edgecolor="white", linewidth=0.5)
    ax.axvspan(90, 220, color=SERIES[1], alpha=0.12, label="test prefix length range")
    ax.set_xlabel("events")
    ax.set_ylabel("sequences")
    ax.set_xlim(80, 260)
    ax.set_title("(c) Sequence lengths")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    return save(fig, "eda_overview")


def fig_phase_structure(tr):
    """P(next class | events since last RECOVERY / last COOLING_FAULT)."""
    style()
    ev = tr["ev"]
    Tn = ev.shape[1]
    y = np.full_like(ev, -1)
    y[:, :-1] = ev[:, 1:]
    t = np.arange(Tn)[None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    show = ["RECOVERY", "COOLING_FAULT", "MAINTENANCE_CHECK", "TEMP_WARNING", "VIBRATION_WARNING",
            "COMPONENT_REPLACED"]
    for ax, anchor in zip(axes, ["RECOVERY", "COOLING_FAULT"]):
        a = EVENTS.index(anchor)
        idx = np.where(ev == a, t, -1)
        last = np.maximum.accumulate(idx, axis=1)
        since = np.where(last >= 0, t - last, 10 ** 6)
        m = (y >= 0) & (t >= 30) & (since <= 40)
        s, yy = since[m], y[m]
        for k, c in enumerate(show):
            ci = EVENTS.index(c)
            p = np.array([(yy[s == d] == ci).mean() for d in range(41)])
            ax.plot(range(41), p, color=SERIES[k], lw=2, label=SHORT[c])
        ax.set_xlabel(f"events since last {SHORT[anchor]}")
        ax.set_title(f"P(next event | events since last {SHORT[anchor]})")
    axes[0].set_ylabel("probability")
    axes[1].legend(fontsize=7, ncol=2, loc="upper right")
    return save(fig, "phase_structure")


def fig_sensors(tr):
    style()
    ev, x = tr["ev"], tr["x"]
    valid = ev >= 0
    xv, evv = x[valid], ev[valid]
    z = (xv - np.nanmean(xv, 0)) / np.nanstd(xv, 0)
    M = np.stack([np.nanmean(z[evv == c], 0) for c in range(N_CLASSES)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.55))
    ax = axes[0]
    im = ax.imshow(M, cmap=DIVERGE.reversed(), vmin=-1.2, vmax=1.2, aspect="auto")
    ax.set_yticks(range(N_CLASSES), [SHORT[e] for e in EVENTS], fontsize=7)
    ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=90, fontsize=7)
    ax.grid(False)
    ax.set_title("(a) Mean standardised sensor value by current event")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax = axes[1]
    C = pd.DataFrame(xv, columns=SENSORS).corr().to_numpy()
    im = ax.imshow(C, cmap=DIVERGE.reversed(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=90, fontsize=6)
    ax.set_yticks(range(len(SENSORS)), SENSORS, fontsize=6)
    ax.grid(False)
    ax.set_title("(b) Sensor correlation")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return save(fig, "sensors")


# ------------------------------------------------------------------ results
def fig_model_comparison(df):
    """df columns: label, cv, test, family."""
    style()
    df = df.sort_values("cv", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(df) + 1.2))
    yy = np.arange(len(df))
    ax.barh(yy + 0.2, df.cv, height=0.38, color=SERIES[0], label="5-fold CV (test-like positions)")
    ax.barh(yy - 0.2, df.test, height=0.38, color=SERIES[1], label="provided test set (n=900)")
    ax.set_yticks(yy, df.label)
    lo = min(df.cv.min(), df.test.min()) - 0.05
    ax.set_xlim(lo, max(df.cv.max(), df.test.max()) + 0.08)
    for i, (c, t) in enumerate(zip(df.cv, df.test)):
        ax.text(c + 0.005, i + 0.2, f"{c:.3f}", va="center", fontsize=7, color=INK2)
        ax.text(t + 0.005, i - 0.2, f"{t:.3f}", va="center", fontsize=7, color=INK2)
    ax.set_xlabel("multiclass log loss (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    return save(fig, "model_comparison")


def fig_curves(hist_by_model):
    style()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for k, (name, hists) in enumerate(hist_by_model.items()):
        for j, h in enumerate(hists):
            ax.plot([r["val_ll"] for r in h], color=SERIES[k], lw=1.2 if j else 2, alpha=0.45 if j else 1,
                    label=name if j == 0 else None)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation log loss")
    ax.set_ylim(1.42, 1.62)
    ax.set_title("Validation curves (each fold, fixed epoch budget)")
    ax.legend()
    return save(fig, "training_curves")


def fig_ablation(abl, part, title, name):
    style()
    d = abl[abl.part == part].copy()
    base = d[d.setting == "full"].val_logloss.iloc[0]
    d = d[d.setting != "full"]
    d["delta"] = d.val_logloss - base
    d = d.sort_values("delta")
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(d) + 1))
    cols = [SERIES[1] if v > 0 else SERIES[2] for v in d.delta]
    ax.barh(d.setting, d.delta, color=cols, height=0.6)
    for i, v in enumerate(d.delta):
        ax.text(v + (0.001 if v >= 0 else -0.001), i, f"{v:+.4f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel(f"change in validation log loss vs full model ({base:.4f})")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    span = d.delta.abs().max()
    ax.set_xlim(min(d.delta.min(), 0) - 0.25 * span, d.delta.max() + 0.3 * span)
    return save(fig, name)


def fig_error_analysis(y, p, ts, reliability_df, per_class, name="error_analysis"):
    style()
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    ax = axes[0]
    bins = np.arange(89, 225, 10)
    b = np.digitize(ts, bins)
    mm = [nll[b == i].mean() for i in range(1, len(bins))]
    ax.plot(bins[:-1] + 5 + 1, mm, color=SERIES[0], lw=2, marker="o", ms=4)
    ax.set_xlabel("history length (events observed)")
    ax.set_ylabel("log loss")
    ax.set_ylim(1.25, 1.6)
    ax.set_title("(a) Loss vs history length")
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax.plot(reliability_df.conf, reliability_df.acc, color=SERIES[0], lw=2, marker="o", ms=4)
    ax.set_xlabel("predicted top-class probability")
    ax.set_ylabel("observed accuracy")
    ax.set_title("(b) Reliability (top label)")
    ax = axes[2]
    pc = per_class.sort_values("nll_contrib")
    ax.barh([SHORT[e] for e in pc.event], pc.nll_contrib, color=SERIES[0], height=0.65)
    for i, (v, nl) in enumerate(zip(pc.nll_contrib, pc.nll)):
        ax.text(v + 0.003, i, f"NLL {nl:.2f}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("contribution to total log loss")
    ax.set_title("(c) Where the loss comes from (by true class)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, pc.nll_contrib.max() * 1.3)
    fig.tight_layout()
    return save(fig, name)


def fig_generation(diag, samples, tr, real_rows, prefix_len, horizon, name="generation", examples=(3, 17, 26)):
    style()
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.55], hspace=0.5, wspace=0.55)
    ev_real = np.stack([tr["ev"][r, prefix_len:prefix_len + horizon] for r in real_rows])
    gen = samples["gru_ev"].reshape(-1, horizon)
    mk = samples["markov_ev"].reshape(-1, horizon)
    ax = fig.add_subplot(gs[0, 0])
    fr = np.bincount(ev_real.ravel(), minlength=N_CLASSES) / ev_real.size
    fg = np.bincount(gen.ravel(), minlength=N_CLASSES) / gen.size
    fm = np.bincount(mk.ravel(), minlength=N_CLASSES) / mk.size
    o = np.argsort(-fr)
    xx = np.arange(N_CLASSES)
    ax.bar(xx - 0.27, fr[o], 0.27, color=INK2, label="real")
    ax.bar(xx, fg[o], 0.27, color=SERIES[0], label="GRU T=1")
    ax.bar(xx + 0.27, fm[o], 0.27, color=SERIES[1], label="Markov-1")
    ax.set_xticks(xx, [SHORT[EVENTS[i]] for i in o], rotation=90, fontsize=6.5)
    ax.set_title("(a) Marginal event frequencies")
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[0, 1])
    from .generate import _runs
    for k, (lab, arr, col) in enumerate((("real", ev_real, INK2), ("GRU T=1", gen, SERIES[0]),
                                         ("Markov-1", mk, SERIES[1]))):
        r = _runs(arr, EVENTS.index("RECOVERY"))
        h = np.bincount(np.minimum(r, 15), minlength=16)[1:] / len(r)
        ax.plot(range(1, 16), h, color=col, lw=2, marker="o", ms=3, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("run length of RECOVERY (15 = 15+)")
    ax.set_title("(b) Run-length distribution")
    ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[0, 2])
    rows = ["iid_unigram", "markov1", "gru_T1.0_shuffled", "gru_T0.7", "gru_T1.0", "real_other_window"]
    labs = ["i.i.d. unigram", "Markov-1", "GRU (order shuffled)", "GRU T=0.7", "GRU T=1.0", "real (other window)"]
    metr = ["JS_unigram", "JS_bigram", "JS_trigram"]
    yy = np.arange(len(rows))
    for k, mtr in enumerate(metr):
        ax.barh(yy + (k - 1) * 0.27, [diag[r][mtr] for r in rows], 0.27, color=SERIES[k], label=mtr.replace("_", " "))
    ax.set_yticks(yy, labs, fontsize=7)
    ax.set_xlabel("Jensen-Shannon divergence to real (bits)")
    ax.set_title("(c) n-gram realism")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[1, :])
    from matplotlib.colors import ListedColormap
    # semantic colours: fault family warm, maintenance family blue/violet,
    # operational events green/neutral, RECOVERY a light neutral background
    pal = [EVENT_COLORS[e] for e in EVENTS]
    cmap = ListedColormap(pal)
    cmap.set_bad("white")
    tail = 20
    rows_, labels = [], []
    # three held-out prefixes cut in different phases: warnings, faults, recovery
    for tag, i0, n_s, greedy in (("A", examples[0], 2, True), ("B", examples[1], 2, False),
                                 ("C", examples[2], 2, False)):
        r = real_rows[i0]
        pre = tr["ev"][r, prefix_len - tail:prefix_len]
        if rows_:
            rows_.append(np.full(tail + horizon, np.nan))
            labels.append("")
        rows_.append(np.r_[pre, tr["ev"][r, prefix_len:prefix_len + horizon]].astype(float))
        labels.append(f"{tag}: real")
        for s in range(n_s):
            rows_.append(np.r_[pre, samples["gru_ev"][i0, s]].astype(float))
            labels.append(f"{tag}: GRU sample {s + 1}")
        if greedy:
            rows_.append(np.r_[pre, samples["greedy_ev"][i0, 0]].astype(float))
            labels.append(f"{tag}: GRU greedy")
    S = np.ma.masked_invalid(np.stack(rows_))
    ax.imshow(S, cmap=cmap, vmin=-0.5, vmax=13.5, aspect="auto", interpolation="nearest")
    ax.axvline(tail - 0.5, color="white", lw=3)
    ax.axvline(tail - 0.5, color=INK, lw=1)
    ax.set_yticks([k for k, l in enumerate(labels) if l], [l for l in labels if l], fontsize=7)
    ax.set_xticks([0, tail - 0.5, tail - 0.5 + horizon], [f"-{tail}", "cut", f"+{horizon}"])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(d) Three held-out prefixes: real continuation vs GRU samples (colour = event class)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pal[c]) for c in range(N_CLASSES)]
    ax.legend(handles, [SHORT[e] for e in EVENTS], ncol=7, fontsize=6.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.07))
    return save(fig, name)
