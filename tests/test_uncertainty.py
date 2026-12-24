"""Tests for the uncertainty diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from molecular_al import uncertainty


@pytest.fixture
def informative_uncertainty():
    """Predictions whose error genuinely grows with the predicted std."""
    rng = np.random.default_rng(0)
    y_std = np.linspace(0.1, 2.0, 400)
    y_true = np.zeros(400)
    y_pred = rng.normal(scale=y_std)
    return y_true, y_pred, y_std


class TestErrorUncertaintyCorrelation:
    def test_positive_when_uncertainty_is_informative(self, informative_uncertainty):
        rho, p_value, _ = uncertainty.error_uncertainty_correlation(*informative_uncertainty)
        assert rho > 0.3
        assert p_value < 0.01

    def test_zero_for_constant_uncertainty(self):
        """The mean-predictor baseline carries no ranking information."""
        rho, p_value, pearson = uncertainty.error_uncertainty_correlation(
            np.arange(50.0), np.zeros(50), np.full(50, 1.5)
        )
        assert rho == 0.0
        assert p_value == 1.0
        assert pearson == 0.0

    def test_negative_when_uncertainty_is_inverted(self):
        y_std = np.linspace(0.1, 2.0, 200)
        y_true = np.zeros(200)
        y_pred = y_std[::-1]  # biggest error where std is smallest
        rho, _, _ = uncertainty.error_uncertainty_correlation(y_true, y_pred, y_std)
        assert rho < 0


class TestIntervalCoverage:
    def test_well_calibrated_gaussian_hits_nominal(self):
        rng = np.random.default_rng(1)
        n = 20_000
        y_std = np.full(n, 1.0)
        y_pred = np.zeros(n)
        y_true = rng.normal(scale=1.0, size=n)
        coverage, _ = uncertainty.interval_coverage(y_true, y_pred, y_std)
        assert coverage["68"] == pytest.approx(0.68, abs=0.02)
        assert coverage["95"] == pytest.approx(0.95, abs=0.01)

    def test_overconfident_model_undercovers(self):
        rng = np.random.default_rng(2)
        n = 5_000
        y_true = rng.normal(scale=3.0, size=n)
        coverage, _ = uncertainty.interval_coverage(
            y_true, np.zeros(n), np.full(n, 0.5)  # claims far more precision than it has
        )
        assert coverage["95"] < 0.3

    def test_vague_model_overcovers_with_wide_intervals(self):
        rng = np.random.default_rng(3)
        n = 2_000
        y_true = rng.normal(scale=0.2, size=n)
        coverage, width = uncertainty.interval_coverage(
            y_true, np.zeros(n), np.full(n, 10.0)
        )
        # Coverage alone looks perfect; the width is what exposes it.
        assert coverage["95"] == pytest.approx(1.0, abs=0.01)
        assert width["95"] > 30

    def test_wider_levels_give_wider_intervals(self):
        coverage, width = uncertainty.interval_coverage(
            np.zeros(10), np.zeros(10), np.ones(10)
        )
        assert width["95"] > width["68"]


class TestBinning:
    def test_bins_are_ordered_by_uncertainty(self, informative_uncertainty):
        rows = uncertainty.bin_error_by_uncertainty(*informative_uncertainty, n_bins=5)
        means = [row["mean_predicted_std"] for row in rows]
        assert means == sorted(means)

    def test_rmse_rises_with_uncertainty_when_calibrated(self, informative_uncertainty):
        rows = uncertainty.bin_error_by_uncertainty(*informative_uncertainty, n_bins=4)
        assert rows[-1]["rmse"] > rows[0]["rmse"]

    def test_counts_sum_to_the_sample_size(self, informative_uncertainty):
        rows = uncertainty.bin_error_by_uncertainty(*informative_uncertainty, n_bins=5)
        assert sum(row["n"] for row in rows) == 400

    def test_returns_empty_when_too_few_points(self):
        assert uncertainty.bin_error_by_uncertainty(
            np.zeros(3), np.zeros(3), np.ones(3), n_bins=5
        ) == []


class TestEvaluateUncertainty:
    def test_report_is_fully_populated(self, informative_uncertainty):
        report = uncertainty.evaluate_uncertainty(*informative_uncertainty)
        assert set(report.coverage) == {"68", "95"}
        assert set(report.mean_interval_width) == {"68", "95"}
        assert len(report.binned_error_by_uncertainty) == 5
        assert np.isfinite(report.rms_error)
        assert np.isfinite(report.mean_predicted_std)

    def test_serialises_to_a_plain_dict(self, informative_uncertainty):
        payload = uncertainty.evaluate_uncertainty(*informative_uncertainty).as_dict()
        assert isinstance(payload, dict)
        assert "coverage" in payload
        assert isinstance(payload["binned_error_by_uncertainty"], list)

    def test_honours_custom_levels(self, informative_uncertainty):
        report = uncertainty.evaluate_uncertainty(
            *informative_uncertainty, levels=(0.5, 0.9, 0.99)
        )
        assert set(report.coverage) == {"50", "90", "99"}
