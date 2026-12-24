"""Tests for the acquisition strategies.

These matter more than they look. If uncertainty sampling quietly indexed into
the wrong array, or if two strategies did not receive the same starting set, the
headline comparison would be meaningless while still producing a plausible
figure.
"""

from __future__ import annotations

import numpy as np
import pytest

from molecular_al import acquisition


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


class TestRandomSampling:
    def test_returns_requested_count_without_replacement(self, rng):
        chosen = acquisition.random_sampling(
            pool_mean=np.zeros(50), pool_std=np.zeros(50), batch_size=10, rng=rng
        )
        assert len(chosen) == 10
        assert len(set(chosen.tolist())) == 10

    def test_indices_are_within_the_pool(self, rng):
        chosen = acquisition.random_sampling(
            pool_mean=np.zeros(20), pool_std=np.zeros(20), batch_size=5, rng=rng
        )
        assert chosen.min() >= 0
        assert chosen.max() < 20

    def test_is_reproducible_from_the_seed(self):
        first = acquisition.random_sampling(
            pool_mean=np.zeros(100), pool_std=np.zeros(100), batch_size=10,
            rng=np.random.default_rng(42),
        )
        second = acquisition.random_sampling(
            pool_mean=np.zeros(100), pool_std=np.zeros(100), batch_size=10,
            rng=np.random.default_rng(42),
        )
        assert np.array_equal(first, second)

    def test_different_seeds_differ(self):
        first = acquisition.random_sampling(
            pool_mean=np.zeros(100), pool_std=np.zeros(100), batch_size=10,
            rng=np.random.default_rng(1),
        )
        second = acquisition.random_sampling(
            pool_mean=np.zeros(100), pool_std=np.zeros(100), batch_size=10,
            rng=np.random.default_rng(2),
        )
        assert not np.array_equal(first, second)


class TestUncertaintySampling:
    def test_selects_the_highest_std(self, rng):
        std = np.array([0.1, 5.0, 0.2, 4.0, 0.3])
        chosen = acquisition.uncertainty_sampling(
            pool_mean=np.zeros(5), pool_std=std, batch_size=2, rng=rng
        )
        assert set(chosen.tolist()) == {1, 3}

    def test_ignores_the_predicted_mean(self, rng):
        """Uncertainty sampling must not be swayed by the target value."""
        std = np.array([0.1, 5.0, 0.2])
        low = acquisition.uncertainty_sampling(
            pool_mean=np.array([100.0, 0.0, 0.0]), pool_std=std, batch_size=1, rng=rng
        )
        high = acquisition.uncertainty_sampling(
            pool_mean=np.array([-100.0, 0.0, 0.0]), pool_std=std,
            batch_size=1, rng=np.random.default_rng(0),
        )
        assert low.tolist() == high.tolist() == [1]

    def test_ties_are_broken_randomly_not_by_position(self):
        """All-equal uncertainty must not systematically pick the first items."""
        std = np.ones(100)
        picks = {
            tuple(
                sorted(
                    acquisition.uncertainty_sampling(
                        pool_mean=np.zeros(100), pool_std=std, batch_size=5,
                        rng=np.random.default_rng(seed),
                    ).tolist()
                )
            )
            for seed in range(10)
        }
        assert len(picks) > 1
        assert not all(set(p) == {0, 1, 2, 3, 4} for p in picks)

    def test_no_duplicates(self, rng):
        std = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
        chosen = acquisition.uncertainty_sampling(
            pool_mean=np.zeros(5), pool_std=std, batch_size=4, rng=rng
        )
        assert len(set(chosen.tolist())) == 4


class TestUpperConfidenceBound:
    def test_balances_mean_and_std(self, rng):
        mean = np.array([0.0, 10.0, 0.0])
        std = np.array([1.0, 0.0, 0.5])
        chosen = acquisition.upper_confidence_bound(
            pool_mean=mean, pool_std=std, batch_size=1, rng=rng, beta=1.0
        )
        assert chosen.tolist() == [1]  # 10.0 + 0 beats 0 + 1

    def test_large_beta_approaches_uncertainty_sampling(self, rng):
        mean = np.array([1.0, 0.0, 0.0])
        std = np.array([0.0, 9.0, 0.1])
        chosen = acquisition.upper_confidence_bound(
            pool_mean=mean, pool_std=std, batch_size=1, rng=rng, beta=100.0
        )
        assert chosen.tolist() == [1]


class TestDiverseUncertainty:
    def test_falls_back_cleanly_without_features(self, rng):
        std = np.array([0.1, 5.0, 0.2, 4.0])
        chosen = acquisition.greedy_diverse_uncertainty(
            pool_mean=np.zeros(4), pool_std=std, batch_size=2, rng=rng
        )
        assert set(chosen.tolist()) == {1, 3}

    def test_avoids_near_duplicate_candidates(self, rng):
        """Two identical, highly uncertain points should not both be chosen."""
        pool_features = np.array([[0.0, 0.0], [0.01, 0.01], [10.0, 10.0]])
        std = np.array([5.0, 4.9, 4.8])
        chosen = acquisition.greedy_diverse_uncertainty(
            pool_mean=np.zeros(3), pool_std=std, batch_size=2, rng=rng,
            pool_features=pool_features,
        )
        assert 0 in chosen.tolist()
        assert 2 in chosen.tolist()  # the distant point, not the near-duplicate

    def test_returns_unique_indices(self, rng):
        features = np.random.default_rng(1).normal(size=(30, 4))
        chosen = acquisition.greedy_diverse_uncertainty(
            pool_mean=np.zeros(30), pool_std=np.arange(30.0), batch_size=8,
            rng=rng, pool_features=features,
        )
        assert len(set(chosen.tolist())) == 8


class TestBatchSizeHandling:
    @pytest.mark.parametrize("name", list(acquisition.STRATEGIES))
    def test_clamps_to_pool_size(self, name, rng):
        strategy = acquisition.get_strategy(name)
        chosen = strategy(
            pool_mean=np.zeros(3), pool_std=np.ones(3), batch_size=10, rng=rng
        )
        assert len(chosen) == 3

    @pytest.mark.parametrize("name", list(acquisition.STRATEGIES))
    def test_rejects_non_positive_batch(self, name, rng):
        strategy = acquisition.get_strategy(name)
        with pytest.raises(ValueError, match="batch_size must be positive"):
            strategy(pool_mean=np.zeros(5), pool_std=np.ones(5), batch_size=0, rng=rng)


class TestRegistry:
    def test_known_names_resolve(self):
        for name in ("random", "uncertainty", "ucb", "diverse_uncertainty"):
            assert callable(acquisition.get_strategy(name))

    def test_unknown_name_lists_the_options(self):
        with pytest.raises(ValueError, match="Unknown acquisition strategy"):
            acquisition.get_strategy("magic")

    def test_random_does_not_require_uncertainty(self):
        assert "random" not in acquisition.REQUIRES_UNCERTAINTY
        assert "uncertainty" in acquisition.REQUIRES_UNCERTAINTY
