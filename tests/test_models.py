"""Tests for the common model interface."""

from __future__ import annotations

import numpy as np
import pytest

from molecular_al.models import MODEL_NAMES, build_model


@pytest.fixture
def toy_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = X[:, 0] * 1.5 - X[:, 2] + rng.normal(scale=0.1, size=120)
    return X, y


@pytest.mark.parametrize("name", MODEL_NAMES)
class TestCommonInterface:
    def test_fits_and_predicts_the_right_shape(self, name, toy_regression):
        X, y = toy_regression
        model = build_model(name, seed=0).fit(X, y)
        predictions = model.predict(X)
        assert predictions.shape == y.shape
        assert np.isfinite(predictions).all()

    def test_predict_with_std_returns_two_finite_arrays(self, name, toy_regression):
        X, y = toy_regression
        model = build_model(name, seed=0).fit(X, y)
        mean, std = model.predict_with_std(X)
        assert mean.shape == std.shape == y.shape
        assert np.isfinite(mean).all()
        assert np.isfinite(std).all()

    def test_std_is_never_negative(self, name, toy_regression):
        X, y = toy_regression
        model = build_model(name, seed=0).fit(X, y)
        _, std = model.predict_with_std(X)
        assert (std >= 0).all()

    def test_is_reproducible_from_the_seed(self, name, toy_regression):
        X, y = toy_regression
        a = build_model(name, seed=7).fit(X, y).predict(X)
        b = build_model(name, seed=7).fit(X, y).predict(X)
        assert np.allclose(a, b)


class TestMeanRegressor:
    def test_predicts_the_training_mean_everywhere(self, toy_regression):
        X, y = toy_regression
        model = build_model("mean").fit(X, y)
        predictions = model.predict(X)
        assert np.allclose(predictions, y.mean())
        assert predictions.std() == pytest.approx(0.0)

    def test_std_is_the_residual_spread(self, toy_regression):
        X, y = toy_regression
        model = build_model("mean").fit(X, y)
        _, std = model.predict_with_std(X)
        assert np.allclose(std, np.std(y, ddof=1))

    def test_is_not_treated_as_uncertainty_aware(self):
        assert build_model("mean").provides_uncertainty is False


class TestLearningModels:
    @pytest.mark.parametrize("name", ["random_forest", "gpr"])
    def test_beats_the_mean_predictor(self, name, toy_regression):
        """A learnable signal must actually be learned."""
        X, y = toy_regression
        split = 90
        baseline = build_model("mean").fit(X[:split], y[:split])
        model = build_model(name, seed=0).fit(X[:split], y[:split])

        baseline_rmse = np.sqrt(np.mean((y[split:] - baseline.predict(X[split:])) ** 2))
        model_rmse = np.sqrt(np.mean((y[split:] - model.predict(X[split:])) ** 2))
        assert model_rmse < baseline_rmse

    @pytest.mark.parametrize("name", ["random_forest", "gpr"])
    def test_reports_itself_as_uncertainty_aware(self, name):
        assert build_model(name, seed=0).provides_uncertainty is True

    @pytest.mark.parametrize("name", ["random_forest", "gpr"])
    def test_uncertainty_varies_across_inputs(self, name, toy_regression):
        """A model whose std is constant cannot drive uncertainty sampling."""
        X, y = toy_regression
        model = build_model(name, seed=0).fit(X[:60], y[:60])
        _, std = model.predict_with_std(X[60:])
        assert std.std() > 0

    def test_gpr_is_less_certain_far_from_the_training_data(self, toy_regression):
        """The core property we rely on: extrapolation should widen the posterior."""
        X, y = toy_regression
        model = build_model("gpr", seed=0).fit(X, y)
        _, near_std = model.predict_with_std(X[:10])
        _, far_std = model.predict_with_std(np.full((10, 3), 25.0))
        assert far_std.mean() > near_std.mean()


class TestRegistry:
    def test_unknown_model_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown model"):
            build_model("transformer")

    def test_overrides_reach_the_estimator(self, toy_regression):
        X, y = toy_regression
        model = build_model("random_forest", seed=0, n_estimators=7).fit(X, y)
        assert len(model.estimator[-1].estimators_) == 7
