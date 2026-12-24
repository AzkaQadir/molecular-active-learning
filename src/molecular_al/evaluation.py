"""Regression metrics and learning-curve aggregation."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

LOGGER = logging.getLogger(__name__)


@dataclass
class RegressionMetrics:
    mae: float
    rmse: float
    r2: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    """MAE, RMSE, and R² for a set of predictions."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty array.")

    return RegressionMetrics(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        # R² is undefined for a single point; sklearn warns and returns nan.
        r2=float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        n=int(len(y_true)),
    )


def summarise_learning_curves(curves: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed learning curves into mean ± std per round.

    Expects the long-format frame produced by
    :func:`molecular_al.active_learning.run_experiment`, with columns
    ``strategy``, ``round``, ``n_labelled``, ``seed``, and the metric columns.
    """
    metric_columns = [c for c in ("mae", "rmse", "r2") if c in curves.columns]
    grouped = curves.groupby(["strategy", "round"], as_index=False).agg(
        n_labelled=("n_labelled", "first"),
        n_seeds=("seed", "nunique"),
        **{
            f"{metric}_{statistic}": (metric, statistic)
            for metric in metric_columns
            for statistic in ("mean", "std")
        },
    )
    return grouped


def compare_strategies(
    summary: pd.DataFrame, metric: str = "rmse", baseline: str = "random"
) -> pd.DataFrame:
    """Difference between each strategy and the baseline, per round.

    A negative ``delta`` means the strategy beat the baseline on an
    error metric. ``delta_in_baseline_sds`` expresses that difference in units
    of the baseline's own seed-to-seed standard deviation -- the quantity that
    decides whether a gap is real or noise. Anything under roughly 1.0 should be
    read as "no clear difference", not as a win.
    """
    mean_column = f"{metric}_mean"
    std_column = f"{metric}_std"
    if mean_column not in summary.columns:
        raise ValueError(
            f"Summary has no column {mean_column!r}; available: {sorted(summary.columns)}"
        )
    if baseline not in set(summary["strategy"]):
        raise ValueError(
            f"Baseline strategy {baseline!r} not present; "
            f"found {sorted(set(summary['strategy']))}"
        )

    reference = summary.loc[summary["strategy"] == baseline].set_index("round")
    rows = []
    for _, row in summary.iterrows():
        if row["strategy"] == baseline:
            continue
        if row["round"] not in reference.index:
            continue
        base = reference.loc[row["round"]]
        baseline_sd = base.get(std_column, np.nan)
        delta = row[mean_column] - base[mean_column]
        rows.append(
            {
                "strategy": row["strategy"],
                "round": row["round"],
                "n_labelled": row["n_labelled"],
                f"{metric}_strategy": row[mean_column],
                f"{metric}_{baseline}": base[mean_column],
                "delta": delta,
                "delta_in_baseline_sds": (
                    float(delta / baseline_sd)
                    if baseline_sd and np.isfinite(baseline_sd) and baseline_sd > 0
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)
