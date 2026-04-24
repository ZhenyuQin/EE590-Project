from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd


STYLE = {
    "primary": "#0f172a",
    "benchmark": "#2563eb",
    "accent": "#c2410c",
    "grid": "#cbd5e1",
    "muted": "#94a3b8",
    "positive": "#15803d",
    "negative": "#b91c1c",
    "background": "#f8fafc",
}

SERIES_COLORS = [
    "#c2410c",
    "#0f766e",
    "#7c3aed",
    "#ca8a04",
    "#be123c",
    "#0369a1",
    "#15803d",
]


def _setup_axis(figsize: tuple[float, float] = (12.5, 6.8)) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(STYLE["background"])
    ax.grid(True, alpha=0.35, color=STYLE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(STYLE["muted"])
    ax.spines["bottom"].set_color(STYLE["muted"])
    ax.tick_params(colors=STYLE["primary"], labelsize=10)
    return fig, ax


def _finalize_axis(ax: plt.Axes, title: str, ylabel: str, xlabel: str = "Date") -> None:
    ax.set_title(title, fontsize=15, color=STYLE["primary"], pad=14, weight="bold")
    ax.set_ylabel(ylabel, fontsize=11, color=STYLE["primary"])
    ax.set_xlabel(xlabel, fontsize=11, color=STYLE["primary"])


def _format_date_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def save_strategy_comparison_chart(
    strategy_returns: dict[str, pd.Series],
    benchmark_returns: pd.Series,
    path: Path,
    title: str,
    benchmark_label: str = "S&P 500",
) -> None:
    fig, ax = _setup_axis(figsize=(13.2, 7.2))
    for idx, (strategy_name, returns) in enumerate(strategy_returns.items()):
        wealth = (1.0 + returns).cumprod()
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        ax.plot(
            wealth.index,
            wealth.values,
            label=strategy_name,
            color=color,
            linewidth=2.3,
            alpha=0.95,
            zorder=3,
        )

    benchmark_wealth = (1.0 + benchmark_returns).cumprod()
    ax.plot(
        benchmark_wealth.index,
        benchmark_wealth.values,
        label=benchmark_label,
        color=STYLE["benchmark"],
        linewidth=2.4,
        linestyle="--",
        zorder=3,
    )
    _finalize_axis(ax, title, "Growth of $1")
    _format_date_axis(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_metrics_table(metrics: pd.DataFrame, path: Path) -> None:
    metrics.to_csv(path, index=False, encoding="utf-8-sig")


def save_strategy_rank_chart(metrics: pd.DataFrame, path: Path, title: str, value_col: str = "excess_total_return") -> None:
    ranking = metrics.sort_values(value_col, ascending=True).copy()
    colors = [STYLE["positive"] if value >= 0 else STYLE["negative"] for value in ranking[value_col]]
    fig, ax = _setup_axis(figsize=(11.5, 6.6))
    ax.barh(ranking["name"], ranking[value_col], color=colors)
    ax.axvline(0.0, color=STYLE["primary"], linewidth=1.0, alpha=0.7)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    _finalize_axis(ax, title, "Excess Return vs S&P 500", "Strategy")
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_sortino_ratio_chart(metrics: pd.DataFrame, path: Path, title: str) -> None:
    ranking = metrics.sort_values("sortino_ratio", ascending=True).copy()
    colors = [STYLE["benchmark"] if name == "S&P 500" else SERIES_COLORS[idx % len(SERIES_COLORS)] for idx, name in enumerate(ranking["name"])]
    fig, ax = _setup_axis(figsize=(11.5, 6.6))
    ax.barh(ranking["name"], ranking["sortino_ratio"], color=colors)
    ax.axvline(0.0, color=STYLE["primary"], linewidth=1.0, alpha=0.7)
    _finalize_axis(ax, title, "Sortino Ratio", "Strategy")
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
