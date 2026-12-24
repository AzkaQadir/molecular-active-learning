"""Acquisition strategies: which molecules to label next.

Each strategy has the same signature and returns *positions into the pool
array*, not dataset indices. The loop in :mod:`molecular_al.active_learning`
owns the translation, which keeps the strategies pure and easy to test.

Every strategy receives its own ``numpy.random.Generator``. Nothing here reads
global random state, so a run is reproducible from its seed alone.
"""

from __future__ import annotations

import logging
from typing import Callable, Protocol

import numpy as np

LOGGER = logging.getLogger(__name__)


class AcquisitionFunction(Protocol):
    def __call__(
        self,
        *,
        pool_mean: np.ndarray,
        pool_std: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray: ...


def _clamp_batch_size(batch_size: int, n_pool: int) -> int:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if batch_size > n_pool:
        LOGGER.info(
            "Requested batch of %d but only %d candidates remain; taking all of them",
            batch_size,
            n_pool,
        )
        return n_pool
    return batch_size


def random_sampling(
    *,
    pool_mean: np.ndarray,
    pool_std: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select uniformly at random. The control condition."""
    n_pool = len(pool_mean)
    k = _clamp_batch_size(batch_size, n_pool)
    return rng.choice(n_pool, size=k, replace=False)


def uncertainty_sampling(
    *,
    pool_mean: np.ndarray,
    pool_std: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select the candidates with the largest predicted standard deviation.

    Ties are broken randomly rather than by array order, so that a model
    producing many identical uncertainties (early rounds, or a degenerate
    kernel fit) does not systematically favour whichever molecules happen to sit
    first in the pool.
    """
    n_pool = len(pool_std)
    k = _clamp_batch_size(batch_size, n_pool)
    tie_breaker = rng.random(n_pool)
    # Negate for descending order; lexsort's last key is primary.
    order = np.lexsort((tie_breaker, -np.asarray(pool_std, float)))
    return order[:k]


def upper_confidence_bound(
    *,
    pool_mean: np.ndarray,
    pool_std: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    beta: float = 1.0,
) -> np.ndarray:
    """Select by ``mean + beta * std``.

    Note what this does and does not mean here. UCB is an *optimisation*
    criterion: it trades off exploring uncertain regions against exploiting
    regions predicted to have a high target value. Our objective is accurate
    prediction everywhere, not discovery of the most soluble molecule, so UCB is
    included as a contrast rather than as a strategy we expect to win. Reported
    as such.
    """
    n_pool = len(pool_mean)
    k = _clamp_batch_size(batch_size, n_pool)
    score = np.asarray(pool_mean, float) + beta * np.asarray(pool_std, float)
    tie_breaker = rng.random(n_pool)
    order = np.lexsort((tie_breaker, -score))
    return order[:k]


def greedy_diverse_uncertainty(
    *,
    pool_mean: np.ndarray,
    pool_std: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    pool_features: np.ndarray | None = None,
) -> np.ndarray:
    """Uncertainty sampling with a crude redundancy penalty.

    Pure uncertainty sampling has a known failure mode in *batch* settings: the
    top-k most uncertain molecules are often near-duplicates of one another, so
    a batch of 20 buys little more information than a batch of 1. This picks
    greedily by uncertainty while down-weighting candidates close to anything
    already chosen in this batch.

    Falls back to plain uncertainty sampling when no features are supplied.
    """
    n_pool = len(pool_std)
    k = _clamp_batch_size(batch_size, n_pool)
    if pool_features is None:
        return uncertainty_sampling(
            pool_mean=pool_mean, pool_std=pool_std, batch_size=k, rng=rng
        )

    features = np.asarray(pool_features, float)
    std = np.asarray(pool_std, float)
    scale = np.std(features, axis=0)
    scale[scale == 0] = 1.0
    normalised = features / scale

    selected: list[int] = []
    remaining = np.ones(n_pool, dtype=bool)
    min_distance = np.full(n_pool, np.inf)

    for _ in range(k):
        score = std.copy()
        if selected:
            # Scale each candidate's utility by how far it sits from the batch.
            penalty = min_distance / (np.median(min_distance[remaining]) + 1e-12)
            score = score * np.clip(penalty, 0.0, 1.0)
        score[~remaining] = -np.inf
        choice = int(np.argmax(score))
        selected.append(choice)
        remaining[choice] = False
        distances = np.linalg.norm(normalised - normalised[choice], axis=1)
        min_distance = np.minimum(min_distance, distances)

    return np.asarray(selected, dtype=int)


#: Registry of strategies available from the configuration file.
STRATEGIES: dict[str, Callable[..., np.ndarray]] = {
    "random": random_sampling,
    "uncertainty": uncertainty_sampling,
    "ucb": upper_confidence_bound,
    "diverse_uncertainty": greedy_diverse_uncertainty,
}

#: Strategies that need a model capable of producing a predictive std.
REQUIRES_UNCERTAINTY = frozenset({"uncertainty", "ucb", "diverse_uncertainty"})


def get_strategy(name: str) -> Callable[..., np.ndarray]:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise ValueError(
            f"Unknown acquisition strategy {name!r}; "
            f"expected one of {sorted(STRATEGIES)}"
        ) from None
