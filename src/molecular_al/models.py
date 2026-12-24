"""Regression models with a common mean-and-uncertainty interface.

Every model exposes ``fit(X, y)``, ``predict(X)``, and
``predict_with_std(X) -> (mean, std)``. That uniformity is what lets the
active-learning loop swap acquisition strategies and models without special
cases.

A word on what ``std`` means, because it is *not* the same quantity in each
model:

* ``gpr`` returns the Gaussian Process posterior predictive standard deviation.
  This is a principled uncertainty estimate **under the kernel's assumptions**,
  which are themselves an approximation of reality.
* ``random_forest`` returns the spread of the individual trees' predictions.
  This captures disagreement among ensemble members, which is a proxy for
  *epistemic* uncertainty only. It systematically understates total predictive
  uncertainty and is not a calibrated interval.
* ``mean`` returns a constant: the training residual standard deviation. It is
  a deliberate straw man, included so that calibration metrics have a floor to
  beat.

Calibration is therefore something to measure (see
:mod:`molecular_al.uncertainty`), never something to assume.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

MODEL_NAMES = ("mean", "random_forest", "gpr")
UNCERTAINTY_AWARE_MODELS = ("random_forest", "gpr")


class MeanRegressor(BaseEstimator, RegressorMixin):
    """Predicts the training mean, with a constant residual-based ``std``."""

    def fit(self, X, y):  # noqa: N803
        y = np.asarray(y, dtype=float)
        self.mean_ = float(np.mean(y))
        # ddof=1 is undefined for a single sample; fall back to 0.0.
        self.residual_std_ = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):  # noqa: N803
        return np.full(np.asarray(X).shape[0], self.mean_, dtype=float)

    def predict_std(self, X):  # noqa: N803
        return np.full(np.asarray(X).shape[0], self.residual_std_, dtype=float)


@dataclass
class ModelWrapper:
    """Adapts a fitted estimator to the ``predict_with_std`` interface."""

    name: str
    estimator: object
    uncertainty_kind: str  # "posterior", "ensemble_spread", or "constant"

    def fit(self, X, y) -> "ModelWrapper":  # noqa: N803
        self.estimator.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:  # noqa: N803
        return np.asarray(self.estimator.predict(X), dtype=float)

    def predict_with_std(self, X) -> tuple[np.ndarray, np.ndarray]:  # noqa: N803
        """Return ``(mean, std)`` predictions for ``X``."""
        if self.uncertainty_kind == "posterior":
            # Pipeline doesn't forward **kwargs to the final step's predict, so
            # transform explicitly and call the GPR directly.
            final = self.estimator[-1]
            transformed = self.estimator[:-1].transform(X)
            mean, std = final.predict(transformed, return_std=True)
            return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)

        if self.uncertainty_kind == "ensemble_spread":
            final = self.estimator[-1]
            transformed = self.estimator[:-1].transform(X)
            per_tree = np.stack(
                [tree.predict(transformed) for tree in final.estimators_], axis=0
            )
            return per_tree.mean(axis=0), per_tree.std(axis=0)

        if self.uncertainty_kind == "constant":
            final = self.estimator[-1] if isinstance(self.estimator, Pipeline) else self.estimator
            return self.predict(X), final.predict_std(X)

        raise ValueError(f"Unknown uncertainty_kind {self.uncertainty_kind!r}")

    @property
    def provides_uncertainty(self) -> bool:
        return self.uncertainty_kind in {"posterior", "ensemble_spread"}


def build_model(name: str, seed: int = 0, **overrides) -> ModelWrapper:
    """Construct an unfitted model by name.

    All models are wrapped in a pipeline that standardises features. Scaling is
    fitted on whatever training data is passed to ``fit``, which in the
    active-learning loop means the *currently labelled* subset only -- never the
    pool and never the test set.
    """
    if name == "mean":
        pipeline = Pipeline(
            [("scale", StandardScaler()), ("model", MeanRegressor())]
        )
        return ModelWrapper(name=name, estimator=pipeline, uncertainty_kind="constant")

    if name == "random_forest":
        params = {
            "n_estimators": 300,
            "min_samples_leaf": 1,
            "max_features": 1.0,
            "n_jobs": -1,
            "random_state": seed,
        }
        params.update(overrides)
        pipeline = Pipeline(
            [("scale", StandardScaler()), ("model", RandomForestRegressor(**params))]
        )
        return ModelWrapper(
            name=name, estimator=pipeline, uncertainty_kind="ensemble_spread"
        )

    if name == "gpr":
        # Matern(nu=2.5) is a less restrictive smoothness assumption than the RBF
        # default; WhiteKernel lets the model attribute some variance to
        # measurement noise rather than forcing the mean through every point.
        # An isotropic length scale (a scalar) keeps the hyperparameter count at
        # three, which is the right call for a few hundred labelled points. ARD
        # (one length scale per descriptor) is a documented extension, not a
        # default.
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5
        ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
        params = {
            "kernel": kernel,
            "normalize_y": True,
            "n_restarts_optimizer": 2,
            "random_state": seed,
        }
        params.update(overrides)
        pipeline = Pipeline(
            [("scale", StandardScaler()), ("model", GaussianProcessRegressor(**params))]
        )
        return ModelWrapper(name=name, estimator=pipeline, uncertainty_kind="posterior")

    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
