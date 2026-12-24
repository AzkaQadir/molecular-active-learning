"""Tests for metrics and learning-curve aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from molecular_al.evaluation import (
    compare_strategies,
    regression_metrics,
    summarise_learning_curves,
)


class TestRegressionMetrics:
    def test_perfect_predictions(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        metrics = regression_metrics(y, y)
        assert metrics.mae == pytest.approx(0.0)
        assert metrics.rmse == pytest.approx(0.0)
        assert metrics.r2 == pytest.approx(1.0)
        assert metrics.n == 4

    def test_known_values(self):
        y_true = np.array([0.0, 0.0, 0.0, 0.0])
        y_pred = np.array([1.0, -1.0, 2.0, -2.0])
        metrics = regression_metrics(y_true, y_pred)
        assert metrics.mae == pytest.approx(1.5)
        assert metrics.rmse == pytest.approx(np.sqrt(2.5))

    def test_rmse_is_at_least_mae(self):
        rng = np.random.default_rng(0)
        y_true = rng.normal(size=200)
        y_pred = y_true + rng.normal(scale=0.5, size=200)
        metrics = regression_metrics(y_true, y_pred)
        assert metrics.rmse >= metrics.mae

    def test_shape_mismatch_is_rejected(self):
        with pytest.raises(ValueError, match="Shape mismatch"):
            regression_metrics(np.zeros(5), np.zeros(4))

    def test_empty_input_is_rejected(self):
        with pytest.raises(ValueError, match="empty array"):
            regression_metrics(np.array([]), np.array([]))

    def test_single_point_gives_nan_r2_without_crashing(self):
        metrics = regression_metrics(np.array([1.0]), np.array([1.2]))
        assert np.isnan(metrics.r2)
        assert metrics.mae == pytest.approx(0.2)


@pytest.fixture
def curves() -> pd.DataFrame:
    """Two strategies, three seeds, three rounds."""
    rows = []
    for strategy, offset in (("random", 0.0), ("uncertainty", -0.1)):
        for seed in (0, 1, 2):
            for round_index in range(3):
                rows.append(
                    {
                        "strategy": strategy,
                        "seed": seed,
                        "round": round_index,
                        "n_labelled": 50 + 25 * round_index,
                        "mae": 1.0 - 0.1 * round_index + offset + 0.01 * seed,
                        "rmse": 1.4 - 0.1 * round_index + offset + 0.01 * seed,
                        "r2": 0.5 + 0.05 * round_index,
                    }
                )
    return pd.DataFrame(rows)


class TestSummarise:
    def test_one_row_per_strategy_and_round(self, curves):
        summary = summarise_learning_curves(curves)
        assert len(summary) == 2 * 3
        assert set(summary.columns) >= {"strategy", "round", "n_labelled", "n_seeds",
                                        "rmse_mean", "rmse_std"}

    def test_counts_the_seeds(self, curves):
        summary = summarise_learning_curves(curves)
        assert (summary["n_seeds"] == 3).all()

    def test_mean_matches_a_manual_computation(self, curves):
        summary = summarise_learning_curves(curves)
        row = summary[(summary["strategy"] == "random") & (summary["round"] == 0)]
        expected = curves[(curves["strategy"] == "random") & (curves["round"] == 0)]["rmse"].mean()
        assert row["rmse_mean"].iloc[0] == pytest.approx(expected)

    def test_n_labelled_is_preserved(self, curves):
        summary = summarise_learning_curves(curves)
        assert sorted(summary["n_labelled"].unique()) == [50, 75, 100]


class TestCompareStrategies:
    def test_reports_the_gap_against_the_baseline(self, curves):
        comparison = compare_strategies(summarise_learning_curves(curves), metric="rmse")
        assert set(comparison["strategy"]) == {"uncertainty"}
        # The fixture makes uncertainty better by a constant 0.1.
        assert comparison["delta"].to_numpy() == pytest.approx(np.full(3, -0.1))

    def test_expresses_the_gap_in_baseline_standard_deviations(self, curves):
        comparison = compare_strategies(summarise_learning_curves(curves), metric="rmse")
        assert np.isfinite(comparison["delta_in_baseline_sds"]).all()

    def test_baseline_is_excluded_from_its_own_comparison(self, curves):
        comparison = compare_strategies(summarise_learning_curves(curves), metric="rmse")
        assert "random" not in set(comparison["strategy"])

    def test_missing_baseline_is_an_error(self, curves):
        summary = summarise_learning_curves(curves)
        with pytest.raises(ValueError, match="not present"):
            compare_strategies(summary, metric="rmse", baseline="nonexistent")

    def test_missing_metric_is_an_error(self, curves):
        summary = summarise_learning_curves(curves)
        with pytest.raises(ValueError, match="no column"):
            compare_strategies(summary, metric="mape")
