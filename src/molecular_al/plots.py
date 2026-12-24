"""Figures for the experiment report.

Matplotlib only, no seaborn, no styling that depends on the environment. Every
function takes a destination path and returns it, so scripts can collect the
list of figures they produced.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless: scripts must not try to open a window.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOGGER = logging.getLogger(__name__)

# A small, colour-blind-safe qualitative palette (Okabe-Ito subset).
PALETTE = {
    "random": "#0072B2",
    "uncertainty": "#D55E00",
    "ucb": "#009E73",
    "diverse_uncertainty": "#CC79A7",
}
FALLBACK_COLOURS = ["#56B4E9", "#E69F00", "#000000", "#F0E442"]


def _colour_for(name: str, index: int) -> str:
    return PALETTE.get(name, FALLBACK_COLOURS[index % len(FALLBACK_COLOURS)])


def _save(figure: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    LOGGER.info("Wrote figure %s", path)
    return path


def plot_learning_curves(
    summary: pd.DataFrame, path: Path, metric: str = "rmse", title: str | None = None
) -> Path:
    """Learning curves with a ±1 seed-SD band.

    The band is the point of the figure. A gap between strategies that sits
    inside the bands is not a result, and drawing it this way makes that
    impossible to overlook.
    """
    mean_column, std_column = f"{metric}_mean", f"{metric}_std"
    figure, axes = plt.subplots(figsize=(7.0, 4.5))

    for index, (strategy, group) in enumerate(summary.groupby("strategy")):
        group = group.sort_values("n_labelled")
        colour = _colour_for(str(strategy), index)
        axes.plot(
            group["n_labelled"],
            group[mean_column],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=colour,
            label=str(strategy),
        )
        if std_column in group.columns:
            lower = group[mean_column] - group[std_column]
            upper = group[mean_column] + group[std_column]
            axes.fill_between(
                group["n_labelled"], lower, upper, color=colour, alpha=0.18, linewidth=0
            )

    n_seeds = int(summary["n_seeds"].max()) if "n_seeds" in summary.columns else 0
    axes.set_xlabel("Labelled training molecules")
    axes.set_ylabel(f"Test {metric.upper()}" + (" (log10 mol/L)" if metric != "r2" else ""))
    axes.set_title(
        title or f"Active learning: test {metric.upper()} vs label budget"
    )
    axes.grid(alpha=0.25, linewidth=0.6)
    axes.spines[["top", "right"]].set_visible(False)
    legend_title = f"Acquisition (band = ±1 SD over {n_seeds} seeds)" if n_seeds else "Acquisition"
    axes.legend(title=legend_title, frameon=False, fontsize=9, title_fontsize=9)
    return _save(figure, path)


def plot_parity(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str = "Predicted vs measured"
) -> Path:
    """Predicted-vs-measured scatter with the y = x reference line."""
    figure, axes = plt.subplots(figsize=(5.0, 5.0))
    limits = [
        float(min(np.min(y_true), np.min(y_pred))) - 0.5,
        float(max(np.max(y_true), np.max(y_pred))) + 0.5,
    ]
    axes.plot(limits, limits, color="#888888", linewidth=1.0, linestyle="--", zorder=1)
    axes.scatter(y_true, y_pred, s=14, alpha=0.55, color="#0072B2", edgecolors="none", zorder=2)
    axes.set_xlim(limits)
    axes.set_ylim(limits)
    axes.set_xlabel("Measured log solubility (log10 mol/L)")
    axes.set_ylabel("Predicted log solubility (log10 mol/L)")
    axes.set_title(title)
    axes.grid(alpha=0.25, linewidth=0.6)
    axes.spines[["top", "right"]].set_visible(False)
    return _save(figure, path)


def plot_error_vs_uncertainty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    path: Path,
    binned: list[dict] | None = None,
    title: str = "Absolute error vs predicted uncertainty",
) -> Path:
    """Per-molecule |error| against predicted std, with binned RMSE overlaid."""
    abs_error = np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))
    figure, axes = plt.subplots(figsize=(6.5, 4.5))
    axes.scatter(y_std, abs_error, s=14, alpha=0.4, color="#0072B2", edgecolors="none", label="molecule")

    if binned:
        frame = pd.DataFrame(binned)
        axes.plot(
            frame["mean_predicted_std"],
            frame["rmse"],
            marker="s",
            color="#D55E00",
            linewidth=2.0,
            label="binned RMSE",
        )

    axes.set_xlabel("Predicted standard deviation")
    axes.set_ylabel("Absolute error (log10 mol/L)")
    axes.set_title(title)
    axes.grid(alpha=0.25, linewidth=0.6)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, fontsize=9)
    return _save(figure, path)


def plot_calibration(
    coverage: dict[str, float], path: Path, title: str = "Interval coverage"
) -> Path:
    """Nominal vs empirical coverage, against the ideal diagonal."""
    nominal = sorted(float(k) / 100.0 for k in coverage)
    empirical = [coverage[f"{level * 100:.0f}"] for level in nominal]

    figure, axes = plt.subplots(figsize=(4.8, 4.8))
    axes.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1.0, label="ideal")
    axes.plot(nominal, empirical, marker="o", color="#D55E00", linewidth=2.0, label="observed")
    for level, value in zip(nominal, empirical):
        axes.annotate(
            f"{value:.2f}", (level, value), textcoords="offset points", xytext=(6, -10), fontsize=9
        )
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.set_xlabel("Nominal coverage")
    axes.set_ylabel("Empirical coverage")
    axes.set_title(title)
    axes.grid(alpha=0.25, linewidth=0.6)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, fontsize=9)
    return _save(figure, path)
