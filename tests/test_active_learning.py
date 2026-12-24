"""Tests for the active-learning loop.

The fairness guarantees are the experiment. If they break, the headline figure
still renders -- it is just wrong. So they get explicit tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from molecular_al.active_learning import (
    ActiveLearningConfig,
    _draw_initial_labelled,
    run_experiment,
    run_single,
)


@pytest.fixture
def toy_data():
    """A small, learnable regression problem: y is a smooth function of X."""
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(200, 4))
    y_train = X_train[:, 0] * 2.0 - X_train[:, 1] + rng.normal(scale=0.1, size=200)
    X_test = rng.normal(size=(60, 4))
    y_test = X_test[:, 0] * 2.0 - X_test[:, 1] + rng.normal(scale=0.1, size=60)
    return X_train, y_train, X_test, y_test


class TestInitialLabelledSet:
    def test_is_identical_for_a_given_seed(self):
        """The paired-comparison guarantee, at its source."""
        a = _draw_initial_labelled(200, 20, seed=3)
        b = _draw_initial_labelled(200, 20, seed=3)
        assert np.array_equal(a, b)

    def test_differs_across_seeds(self):
        a = _draw_initial_labelled(200, 20, seed=1)
        b = _draw_initial_labelled(200, 20, seed=2)
        assert not np.array_equal(a, b)

    def test_has_the_requested_size_without_duplicates(self):
        chosen = _draw_initial_labelled(200, 25, seed=0)
        assert len(chosen) == 25
        assert len(set(chosen.tolist())) == 25

    def test_rejects_an_oversized_request(self):
        with pytest.raises(ValueError, match="must be smaller than the training set"):
            _draw_initial_labelled(50, 50, seed=0)


class TestRunSingle:
    def test_label_count_grows_by_exactly_the_batch_size(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        records = run_single(
            X_train, y_train, X_test, y_test,
            strategy_name="random", model_name="random_forest", seed=0,
            initial_labelled=_draw_initial_labelled(len(y_train), 20, 0),
            batch_size=10, n_rounds=3,
        )
        assert [r["n_labelled"] for r in records] == [20, 30, 40, 50]

    def test_emits_one_record_per_round_plus_the_start(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        records = run_single(
            X_train, y_train, X_test, y_test,
            strategy_name="random", model_name="random_forest", seed=0,
            initial_labelled=_draw_initial_labelled(len(y_train), 20, 0),
            batch_size=10, n_rounds=4,
        )
        assert len(records) == 5
        assert [r["round"] for r in records] == [0, 1, 2, 3, 4]

    def test_strategies_share_the_identical_round_zero(self, toy_data):
        """Round 0 must be the same for every strategy at a given seed."""
        X_train, y_train, X_test, y_test = toy_data
        initial = _draw_initial_labelled(len(y_train), 20, 0)
        common = dict(
            model_name="random_forest", seed=0, initial_labelled=initial,
            batch_size=10, n_rounds=1,
        )
        random_run = run_single(X_train, y_train, X_test, y_test, strategy_name="random", **common)
        uncertainty_run = run_single(
            X_train, y_train, X_test, y_test, strategy_name="uncertainty", **common
        )
        assert random_run[0]["rmse"] == pytest.approx(uncertainty_run[0]["rmse"])
        assert random_run[0]["n_labelled"] == uncertainty_run[0]["n_labelled"]

    def test_strategies_diverge_after_acquiring(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        initial = _draw_initial_labelled(len(y_train), 20, 0)
        common = dict(
            model_name="random_forest", seed=0, initial_labelled=initial,
            batch_size=20, n_rounds=2,
        )
        random_run = run_single(X_train, y_train, X_test, y_test, strategy_name="random", **common)
        uncertainty_run = run_single(
            X_train, y_train, X_test, y_test, strategy_name="uncertainty", **common
        )
        assert random_run[-1]["rmse"] != pytest.approx(uncertainty_run[-1]["rmse"])

    def test_is_reproducible(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        common = dict(
            strategy_name="uncertainty", model_name="random_forest", seed=1,
            initial_labelled=_draw_initial_labelled(len(y_train), 20, 1),
            batch_size=10, n_rounds=2,
        )
        first = run_single(X_train, y_train, X_test, y_test, **common)
        second = run_single(X_train, y_train, X_test, y_test, **common)
        assert [r["rmse"] for r in first] == pytest.approx([r["rmse"] for r in second])

    def test_uncertainty_strategy_rejects_a_model_without_uncertainty(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        with pytest.raises(ValueError, match="needs predictive uncertainty"):
            run_single(
                X_train, y_train, X_test, y_test,
                strategy_name="uncertainty", model_name="mean", seed=0,
                initial_labelled=_draw_initial_labelled(len(y_train), 20, 0),
                batch_size=10, n_rounds=1,
            )

    def test_learning_actually_happens(self, toy_data):
        """A sanity check on the whole pipeline: more labels, less error."""
        X_train, y_train, X_test, y_test = toy_data
        records = run_single(
            X_train, y_train, X_test, y_test,
            strategy_name="random", model_name="random_forest", seed=0,
            initial_labelled=_draw_initial_labelled(len(y_train), 20, 0),
            batch_size=30, n_rounds=4,
        )
        assert records[-1]["rmse"] < records[0]["rmse"]

    def test_stops_cleanly_when_the_pool_runs_out(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        records = run_single(
            X_train, y_train, X_test, y_test,
            strategy_name="random", model_name="random_forest", seed=0,
            initial_labelled=_draw_initial_labelled(len(y_train), 180, 0),
            batch_size=15, n_rounds=10,
        )
        assert records[-1]["n_labelled"] <= len(y_train)


class TestRunExperiment:
    def test_covers_every_strategy_and_seed(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        config = ActiveLearningConfig(
            model="random_forest", strategies=["random", "uncertainty"],
            n_initial=20, batch_size=10, n_rounds=2, seeds=[0, 1],
        )
        curves = run_experiment(X_train, y_train, X_test, y_test, config, progress=False)

        assert set(curves["strategy"]) == {"random", "uncertainty"}
        assert set(curves["seed"]) == {0, 1}
        assert len(curves) == 2 * 2 * 3  # strategies x seeds x (rounds + 1)

    def test_round_zero_is_paired_within_each_seed(self, toy_data):
        """Across strategies, the same seed must start from the same error."""
        X_train, y_train, X_test, y_test = toy_data
        config = ActiveLearningConfig(
            model="random_forest", strategies=["random", "uncertainty", "ucb"],
            n_initial=20, batch_size=10, n_rounds=1, seeds=[0, 1, 2],
        )
        curves = run_experiment(X_train, y_train, X_test, y_test, config, progress=False)

        for seed, group in curves[curves["round"] == 0].groupby("seed"):
            assert group["rmse"].nunique() == 1, f"seed {seed} did not start paired"

    def test_rejects_a_budget_larger_than_the_training_set(self, toy_data):
        X_train, y_train, X_test, y_test = toy_data
        config = ActiveLearningConfig(
            model="random_forest", strategies=["random"],
            n_initial=50, batch_size=50, n_rounds=20, seeds=[0],
        )
        with pytest.raises(ValueError, match="exceeds the training set"):
            run_experiment(X_train, y_train, X_test, y_test, config, progress=False)

    def test_label_budget_arithmetic(self):
        config = ActiveLearningConfig(n_initial=50, batch_size=25, n_rounds=16)
        assert config.label_budget() == 450
