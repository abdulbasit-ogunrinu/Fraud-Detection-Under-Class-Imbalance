"""Shared plotting style and helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import OUT_FIG

PALETTE = {"legit": "#3B6EA5", "fraud": "#C0392B", "accent": "#E67E22",
           "neutral": "#7F8C8D", "green": "#2E8B57"}

STRATEGY_COLORS = {
    "none": "#4C72B0",
    "class_weight": "#DD8452",
    "undersample": "#55A868",
    "oversample": "#8172B3",
    "smote": "#C44E52",
}
MODEL_COLORS = {
    "logistic": "#4C72B0",
    "random_forest": "#55A868",
    "xgboost": "#C44E52",
    "lightgbm": "#8172B3",
}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 170,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#4D4D4D",
        "axes.linewidth": 0.8,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "legend.frameon": False,
        "grid.alpha": 0.25,
    })


def save(fig: plt.Figure, name: str, tight: bool = True) -> Path:
    path = OUT_FIG / name
    if tight:
        fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(OUT_FIG.parents[1])}")
    return path
