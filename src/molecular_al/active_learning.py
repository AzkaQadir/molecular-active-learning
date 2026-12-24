"""The simulated active-learning loop.

Labels already exist in ESOL; "acquiring" one means revealing a value we were
pretending not to know. This is an offline simulation, not a prospective
laboratory loop, and the report says so.

The fairness guarantees, which are the whole point of the experiment:

* For a given seed, **every strategy starts from the identical labelled set.**
  The initial set is drawn once, by :func:`run_experiment`, and handed to each
  strategy. No strategy gets a luckier start.
* Every strategy receives the same number of labels at every round.
* The test partition is never visible to acquisition and is never used to fit
  preprocessing.
* The model is refitted from scratch each round, so no strategy benefits from
  warm-start effects the others do not get.
"""

from __future__ import annotations

import logging
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .acquisition import REQUIRES_UNCERTAINTY, get_strategy
from .evaluation import regression_metrics
from .models import build_model
from .uncertainty import evaluate_uncertainty

LOGGER = logging.getLogger(__name__)


@dataclass
class ActiveLearningConfig:
    model: str = "gpr"
    strategies: list[str] = field(default_factory=lambda: ["random", "uncertainty"])
    n_initial: int = 50
    batch_size: int = 25
    n_rounds: int = 16
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    evaluate_uncertainty_each_round: bool = False

    def label_budget(self) -> int:
        return self.n_initial + self.batch_size * self.n_rounds


def _draw_initial_labelled(n_train: int, n_initial: int, seed: int) -> np.ndarray:
    """Draw the shared starting set for one seed.

    Keyed on the seed alone -- deliberately independent of which strategy will
    use it -- so that the comparison is paired.
    """
    if n_initial >= n_train:
        raise ValueError(
            f"n_initial={n_initial} must be smaller than the training set ({n_train})"
        )
    rng = np.random.default_rng([seed, 0])
    return np.sort(rng.choice(n_train, size=n_initial, replace=False))


def run_single(
    X_train: np.ndarray,  # noqa: N803
    y_train: np.ndarray,
    X_test: np.ndarray,  # noqa: N803
    y_test: np.ndarray,
    *,
    strategy_name: str,
    model_name: str,
    seed: int,
    initial_labelled: np.ndarray,
    batch_size: int,
    n_rounds: int,
    collect_uncertainty: bool = False,
) -> list[dict]:
    """Run one (strategy, seed) trajectory and return one record per round."""
    strategy = get_strategy(strategy_name)
    n_train = len(y_train)

    labelled = np.zeros(n_train, dtype=bool)
    labelled[initial_labelled] = True

    # Acquisition randomness is keyed on (seed, strategy) so that two strategies
    # at the same seed do not consume an identical random stream, while each
    # remains exactly reproducible. crc32 -- not the builtin hash() -- because
    # Python randomises string hashing per process, which would make runs
    # irreproducible across invocations.
    strategy_key = zlib.crc32(strategy_name.encode("utf-8"))
    rng = np.random.default_rng([seed, strategy_key])

    records: list[dict] = []

    for round_index in range(n_rounds + 1):
        labelled_indices = np.flatnonzero(labelled)
        model = build_model(model_name, seed=seed)

        started = time.perf_counter()
        model.fit(X_train[labelled_indices], y_train[labelled_indices])
        fit_seconds = time.perf_counter() - started

        if model.provides_uncertainty:
            test_mean, test_std = model.predict_with_std(X_test)
        else:
            test_mean, test_std = model.predict(X_test), None

        metrics = regression_metrics(y_test, test_mean)
        record = {
            "strategy": strategy_name,
            "model": model_name,
            "seed": seed,
            "round": round_index,
            "n_labelled": int(labelled.sum()),
            "fit_seconds": fit_seconds,
            **metrics.as_dict(),
        }

        if collect_uncertainty and test_std is not None:
            uncertainty_report = evaluate_uncertainty(y_test, test_mean, test_std)
            record["uncertainty_spearman"] = uncertainty_report.spearman_abs_error_vs_std
            record["coverage_95"] = uncertainty_report.coverage.get("95", float("nan"))
            record["mean_predicted_std"] = uncertainty_report.mean_predicted_std

        records.append(record)

        pool_indices = np.flatnonzero(~labelled)
        if round_index == n_rounds:
            break
        if len(pool_indices) == 0:
            LOGGER.info(
                "Pool exhausted after round %d (strategy=%s, seed=%d)",
                round_index,
                strategy_name,
                seed,
            )
            break

        if strategy_name in REQUIRES_UNCERTAINTY:
            if not model.provides_uncertainty:
                raise ValueError(
                    f"Strategy {strategy_name!r} needs predictive uncertainty, but "
                    f"model {model_name!r} does not provide it. Use 'gpr' or "
                    "'random_forest'."
                )
            pool_mean, pool_std = model.predict_with_std(X_train[pool_indices])
        else:
            pool_mean = model.predict(X_train[pool_indices])
            pool_std = np.zeros(len(pool_indices))

        kwargs = {}
        if strategy_name == "diverse_uncertainty":
            kwargs["pool_features"] = X_train[pool_indices]

        chosen_positions = strategy(
            pool_mean=pool_mean,
            pool_std=pool_std,
            batch_size=batch_size,
            rng=rng,
            **kwargs,
        )
        chosen = pool_indices[np.asarray(chosen_positions, dtype=int)]
        if labelled[chosen].any():
            raise AssertionError(
                "Acquisition selected an already-labelled molecule; "
                "strategies must index into the pool, not the full training set."
            )
        labelled[chosen] = True

    return records


def run_experiment(
    X_train: np.ndarray,  # noqa: N803
    y_train: np.ndarray,
    X_test: np.ndarray,  # noqa: N803
    y_test: np.ndarray,
    config: ActiveLearningConfig,
    progress: bool = True,
) -> pd.DataFrame:
    """Run every (strategy, seed) combination and return a long-format frame."""
    budget = config.label_budget()
    if budget > len(y_train):
        raise ValueError(
            f"Label budget {budget} exceeds the training set ({len(y_train)}). "
            "Reduce n_rounds, batch_size, or n_initial."
        )

    all_records: list[dict] = []
    total_runs = len(config.seeds) * len(config.strategies)
    run_number = 0

    for seed in config.seeds:
        # One shared starting set per seed -- the paired-comparison guarantee.
        initial_labelled = _draw_initial_labelled(
            len(y_train), config.n_initial, seed
        )
        for strategy_name in config.strategies:
            run_number += 1
            if progress:
                LOGGER.info(
                    "[%d/%d] model=%s strategy=%s seed=%d",
                    run_number,
                    total_runs,
                    config.model,
                    strategy_name,
                    seed,
                )
            all_records.extend(
                run_single(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    strategy_name=strategy_name,
                    model_name=config.model,
                    seed=seed,
                    initial_labelled=initial_labelled,
                    batch_size=config.batch_size,
                    n_rounds=config.n_rounds,
                    collect_uncertainty=config.evaluate_uncertainty_each_round,
                )
            )

    return pd.DataFrame(all_records)
