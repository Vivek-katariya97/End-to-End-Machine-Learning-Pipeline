"""Static figures for the README and the app."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ml_pipeline.config import TARGET  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _axes(title, width=7.0, height=4.0):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def purchase_rate_by_month(df: pd.DataFrame, path: Path):
    rates = df.groupby("Month")[TARGET].mean() * 100
    rates = rates.reindex([m for m in MONTHS if m in rates.index])
    fig, ax = _axes("Purchase rate by month (training data)")
    bars = ax.bar(rates.index, rates, width=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.0f%%", color=INK, fontsize=9, padding=3)
    ax.set_yticks([])
    ax.margins(y=0.12)
    _save(fig, path)


def roc_curves(curves: dict, path: Path):
    """curves: name -> (fpr, tpr, auc), in a fixed order so colours stay with their model."""
    fig, ax = _axes("ROC curves (cross-validated on training data)", 6.0, 5.0)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
    for (name, (fpr, tpr, auc)), color in zip(curves.items(), [BLUE, ORANGE, AQUA]):
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC {auc:.3f})")
    ax.set_xlabel("False positive rate", color=MUTED)
    ax.set_ylabel("True positive rate", color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    _save(fig, path)


def importance(values: pd.Series, path: Path, top: int = 10):
    values = values.sort_values().tail(top)
    fig, ax = _axes("What the model relies on (drop in test ROC-AUC when shuffled)", 7.5, 4.5)
    bars = ax.barh(values.index, values, height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.3f", color=INK, fontsize=9, padding=4)
    ax.set_xticks([])
    ax.margins(x=0.12)
    _save(fig, path)
