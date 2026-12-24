"""Does the model's claimed uncertainty track its actual error?

A predicted standard deviation is a claim, and these functions test it three
different ways:

1. **Ranking** (:func:`error_uncertainty_correlation`) -- when the model says
   it is less sure, is it actually more wrong? Spearman is the honest statistic
   here, because we care about the ordering, not a linear relationship.
2. **Coverage** (:func:`interval_coverage`) -- do the nominal 68% / 95%
   intervals actually contain 68% / 95% of the truth?
3. **Sharpness** (reported alongside coverage as mean interval width) --
   coverage alone is trivially gamed by predicting enormous intervals, so the
   two must always be read together.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats

LOGGER = logging.getLogger(__name__)

#: Nominal two-sided coverage levels to report.
DEFAULT_LEVELS: tuple[float, ...] = (0.68, 0.95)


@dataclass
class UncertaintyReport:
    spearman_abs_error_vs_std: float
    spearman_pvalue: float
    pearson_abs_error_vs_std: float
    coverage: dict[str, float] = field(default_factory=dict)
    mean_interval_width: dict[str, float] = field(default_factory=dict)
    binned_error_by_uncertainty: list[dict[str, float]] = field(default_factory=list)
    mean_predicted_std: float = float("nan")
    rms_error: float = float("nan")

    def as_dict(self) -> dict:
        return asdict(self)


def error_uncertainty_correlation(
    y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray
) -> tuple[float, float, float]:
    """Return ``(spearman_rho, spearman_p, pearson_r)`` of |error| vs predicted std."""
    abs_error = np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))
    y_std = np.asarray(y_std, float)

    # A constant std (the mean-predictor baseline) has no ranking information;
    # scipy would return nan and warn. Report it as exactly zero correlation.
    if np.allclose(y_std, y_std[0]) or len(y_std) < 3:
        return 0.0, 1.0, 0.0

    spearman = stats.spearmanr(y_std, abs_error)
    pearson = stats.pearsonr(y_std, abs_error)
    return float(spearman.statistic), float(spearman.pvalue), float(pearson.statistic)


def interval_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
) -> tuple[dict[str, float], dict[str, float]]:
    """Empirical coverage and mean width of nominal Gaussian intervals.

    Returns ``(coverage, mean_width)`` keyed by the level as a percentage
    string, e.g. ``"95"``. Coverage well below nominal means the model is
    overconfident; well above means it is needlessly vague.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    y_std = np.asarray(y_std, float)

    coverage: dict[str, float] = {}
    mean_width: dict[str, float] = {}
    for level in levels:
        z = float(stats.norm.ppf(0.5 + level / 2.0))
        half_width = z * y_std
        inside = np.abs(y_true - y_pred) <= half_width
        key = f"{level * 100:.0f}"
        coverage[key] = float(np.mean(inside))
        mean_width[key] = float(np.mean(2.0 * half_width))
    return coverage, mean_width


def bin_error_by_uncertainty(
    y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray, n_bins: int = 5
) -> list[dict[str, float]]:
    """Group predictions into equal-count uncertainty bins and report their error.

    A well-behaved uncertainty estimate produces monotonically increasing RMSE
    across these bins. This is the most directly interpretable calibration
    check: it answers "if I filter out the model's least confident 20%, does the
    error on the rest actually drop?"
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    y_std = np.asarray(y_std, float)

    n = len(y_std)
    if n < n_bins:
        return []

    order = np.argsort(y_std)
    bins = np.array_split(order, n_bins)
    rows: list[dict[str, float]] = []
    for index, bin_indices in enumerate(bins):
        errors = y_true[bin_indices] - y_pred[bin_indices]
        rows.append(
            {
                "bin": index,
                "n": int(len(bin_indices)),
                "mean_predicted_std": float(np.mean(y_std[bin_indices])),
                "mae": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(errors**2))),
            }
        )
    return rows


def evaluate_uncertainty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    n_bins: int = 5,
) -> UncertaintyReport:
    """Run every uncertainty diagnostic and collect the results."""
    spearman_rho, spearman_p, pearson_r = error_uncertainty_correlation(
        y_true, y_pred, y_std
    )
    coverage, mean_width = interval_coverage(y_true, y_pred, y_std, levels=levels)
    residuals = np.asarray(y_true, float) - np.asarray(y_pred, float)

    return UncertaintyReport(
        spearman_abs_error_vs_std=spearman_rho,
        spearman_pvalue=spearman_p,
        pearson_abs_error_vs_std=pearson_r,
        coverage=coverage,
        mean_interval_width=mean_width,
        binned_error_by_uncertainty=bin_error_by_uncertainty(
            y_true, y_pred, y_std, n_bins=n_bins
        ),
        mean_predicted_std=float(np.mean(y_std)),
        rms_error=float(np.sqrt(np.mean(residuals**2))),
    )
