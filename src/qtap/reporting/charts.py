"""Chart helpers. Every function saves a PNG and returns its path."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qtap.analytics.risk import equity_curve, drawdown_series  # noqa: E402
from qtap.config import FIGURES_DIR  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def _save(fig, name, out_dir=FIGURES_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_equity_and_drawdown(returns: dict, name, title, log=True):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.2]})
    for label, r in returns.items():
        ax1.plot(equity_curve(r), label=label, lw=1.2)
        ax2.plot(drawdown_series(r) * 100, lw=0.9)
    if log:
        ax1.set_yscale("log")
    ax1.set_title(title)
    ax1.set_ylabel("Growth of 1")
    ax1.legend(loc="upper left", fontsize=8)
    ax2.set_ylabel("Drawdown %")
    return _save(fig, name)


def plot_price_indicators(data, ticker, name, out_dir=FIGURES_DIR):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]})
    ax = axes[0]
    ax.plot(data["Close"], label="Close", lw=1.1, color="black")
    ax.plot(data["SMA"], label="SMA 20", lw=0.9)
    ax.plot(data["SMA_50"], label="SMA 50", lw=0.9)
    ax.fill_between(data.index, data["BB_Lower"], data["BB_Upper"], alpha=0.12, label="Bollinger 20/2")
    ax.set_title(f"{ticker} - price, moving averages, Bollinger Bands")
    ax.legend(loc="upper left", fontsize=8)

    axes[1].plot(data["RSI"], color="purple", lw=0.9)
    axes[1].axhline(70, ls="--", color="red", lw=0.8)
    axes[1].axhline(30, ls="--", color="green", lw=0.8)
    axes[1].set_ylabel("RSI 14")

    axes[2].plot(data["MACD"], lw=0.9, label="MACD")
    axes[2].plot(data["Signal"], lw=0.9, label="Signal")
    axes[2].bar(data.index, data["Histogram"], color="grey", alpha=0.5)
    axes[2].legend(loc="upper left", fontsize=8)
    return _save(fig, name, out_dir)


def plot_ic_bars(ic_table, name, title="Mean daily rank IC by factor"):
    fig, ax = plt.subplots(figsize=(9, 4))
    vals = ic_table["Mean IC"].sort_values()
    colors = ["#c0392b" if v < 0 else "#27ae60" for v in vals]
    ax.barh(vals.index, vals.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title)
    return _save(fig, name)


def plot_quantile_returns(qr, name, title):
    ann = qr.mean() * 252 * 100
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(ann.index, ann.values, color=["#95a5a6"] * (len(ann) - 1) + ["#2c3e50"])
    ax.set_ylabel("Annualised return %")
    ax.set_title(title)
    return _save(fig, name)


def plot_correlation_heatmap(corr, name, title="Return correlation"):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [c.replace(".NS", "") for c in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    return _save(fig, name)


def plot_pair(close, y, x, zscore, position, name):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    norm = close[[y, x]] / close[[y, x]].iloc[0]
    ax1.plot(norm[y], label=y, lw=1)
    ax1.plot(norm[x], label=x, lw=1)
    ax1.legend(fontsize=8)
    ax1.set_title(f"Pair {y} / {x} (normalised prices)")
    ax2.plot(zscore, color="black", lw=0.8, label="spread z-score")
    for level in (-2, 2):
        ax2.axhline(level, ls="--", color="red", lw=0.7)
    ax2.fill_between(position.index, -4, 4, where=position > 0, color="green", alpha=0.1, label="long spread")
    ax2.fill_between(position.index, -4, 4, where=position < 0, color="red", alpha=0.1, label="short spread")
    ax2.set_ylim(-4, 4)
    ax2.legend(fontsize=8, loc="upper left")
    return _save(fig, name)


def plot_weights_area(weights, name, title):
    w = weights.resample("ME").last()
    w = w.loc[:, w.abs().sum() > 0]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(w.index, w.T.to_numpy(), labels=[c.replace(".NS", "") for c in w.columns], alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(ncol=8, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    return _save(fig, name)


def plot_risk_contributions(rc: pd.DataFrame, name):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    rc.plot(kind="bar", ax=ax, width=0.8)
    ax.set_xticklabels([t.get_text().replace(".NS", "") for t in ax.get_xticklabels()], fontsize=7)
    ax.set_ylabel("Share of portfolio variance")
    ax.set_title("Risk contributions on the latest rebalance")
    return _save(fig, name)


def plot_bar_series(series, name, title, xlabel=""):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    s = series.sort_values()
    ax.barh(s.index, s.values, color="#2980b9")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return _save(fig, name)


def plot_rolling_ic(ic, name, title, window=126):
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(ic.rolling(window).mean(), color="#8e44ad")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(ic.mean(), ls="--", color="grey", lw=0.8, label=f"full-sample mean {ic.mean():.3f}")
    ax.legend(fontsize=8)
    ax.set_title(title)
    return _save(fig, name)


def plot_heatmap_grid(table, name, title, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(table.to_numpy(dtype=float), cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    return _save(fig, name)
