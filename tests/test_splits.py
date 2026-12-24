"""Tests for partitioning, including the no-scaffold-leakage guarantee."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from molecular_al import splits


@pytest.fixture
def molecules() -> pd.DataFrame:
    """A frame with several distinct scaffold classes and repeated members."""
    benzenes = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "CCCCc1ccccc1"]
    pyridines = ["c1ccncc1", "Cc1ccncc1", "CCc1ccncc1", "CCCc1ccncc1"]
    naphthalenes = ["c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "CCc1ccc2ccccc2c1"]
    acyclic = ["CCO", "CCCO", "CCCCO", "CCN", "CCCN", "CC(=O)O", "CCC(=O)O", "CCCC"]
    smiles = benzenes + pyridines + naphthalenes + acyclic
    return pd.DataFrame(
        {"canonical_smiles": smiles, "target": np.linspace(-5, 0, len(smiles))}
    )


@pytest.fixture
def many_scaffolds() -> pd.DataFrame:
    """Many distinct ring systems, i.e. realistic scaffold diversity."""
    cores = [
        "C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1", "C1CCCCCC1",
        "c1ccccc1", "c1ccncc1", "c1ccsc1", "c1cc[nH]c1", "c1ccoc1",
        "C1CCNCC1", "C1CCOCC1", "C1CCSCC1", "c1ccc2ccccc2c1", "c1ccc2ncccc2c1",
        "c1cnc2ccccc2n1", "C1CCC2CCCCC2C1", "c1ccc(-c2ccccc2)cc1",
        "c1cnn[nH]1", "c1ccc2[nH]ccc2c1", "C1CN1", "C1COC1",
    ]
    smiles: list[str] = []
    for core in cores:
        smiles.append(core)
        smiles.append("C" + core if core[0].isupper() else "C" + core)
    return pd.DataFrame(
        {"canonical_smiles": smiles, "target": np.linspace(-5, 0, len(smiles))}
    )


class TestMurckoScaffold:
    def test_substituted_rings_share_a_scaffold(self):
        assert splits.murcko_scaffold("Cc1ccccc1") == splits.murcko_scaffold("CCc1ccccc1")

    def test_different_ring_systems_differ(self):
        assert splits.murcko_scaffold("c1ccccc1") != splits.murcko_scaffold("c1ccncc1")

    def test_acyclic_molecules_collapse_together(self):
        assert splits.murcko_scaffold("CCO") == splits.murcko_scaffold("CCCCN") == ""

    def test_unparseable_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            splits.murcko_scaffold("nonsense")


class TestMakeSplit:
    @pytest.mark.parametrize("kind", ["scaffold", "random_scaffold", "random"])
    def test_partitions_are_exhaustive_and_disjoint(self, molecules, kind):
        split = splits.make_split(molecules, kind=kind, seed=0)
        combined = np.concatenate([split.train, split.validation, split.test])
        assert sorted(combined.tolist()) == list(range(len(molecules)))

    def test_scaffold_split_leaks_nothing(self, molecules):
        split = splits.make_split(molecules, kind="scaffold", seed=0)
        assert splits.scaffold_overlap(molecules, split) == 0

    def test_random_scaffold_split_also_leaks_nothing(self, molecules):
        for seed in range(5):
            split = splits.make_split(molecules, kind="random_scaffold", seed=seed)
            assert splits.scaffold_overlap(molecules, split) == 0

    def test_deterministic_scaffold_split_ignores_the_seed(self, molecules):
        a = splits.make_split(molecules, kind="scaffold", seed=0)
        b = splits.make_split(molecules, kind="scaffold", seed=999)
        assert np.array_equal(a.train, b.train)
        assert a.seed is None  # recorded honestly as seed-independent

    def test_random_scaffold_split_responds_to_the_seed(self, many_scaffolds):
        """Needs many scaffold groups to show up.

        With only a handful of groups, greedy largest-first allocation can land
        on the same partition whatever order the groups arrive in -- which is
        exactly what the small fixture does. Seed sensitivity is a property of
        the split at realistic scaffold diversity, so it is tested there.
        """
        test_sets = {
            tuple(np.sort(splits.make_split(many_scaffolds, kind="random_scaffold", seed=seed).test))
            for seed in range(6)
        }
        assert len(test_sets) > 1

    def test_random_split_is_reproducible(self, molecules):
        a = splits.make_split(molecules, kind="random", seed=3)
        b = splits.make_split(molecules, kind="random", seed=3)
        assert np.array_equal(a.train, b.train)

    def test_random_split_respects_requested_fractions(self, molecules):
        split = splits.make_split(
            molecules, kind="random", frac_train=0.5, frac_validation=0.2, frac_test=0.3, seed=0
        )
        n = len(molecules)
        assert len(split.train) == pytest.approx(0.5 * n, abs=1)
        assert len(split.validation) == pytest.approx(0.2 * n, abs=1)

    def test_fractions_must_sum_to_one(self, molecules):
        with pytest.raises(ValueError, match="sum to 1.0"):
            splits.make_split(molecules, frac_train=0.5, frac_validation=0.2, frac_test=0.1)

    def test_unknown_kind_is_rejected(self, molecules):
        with pytest.raises(ValueError, match="Unknown split kind"):
            splits.make_split(molecules, kind="stratified")

    def test_empty_frame_is_rejected(self):
        with pytest.raises(ValueError, match="empty frame"):
            splits.make_split(pd.DataFrame({"canonical_smiles": [], "target": []}))

    def test_sizes_property_matches_arrays(self, molecules):
        split = splits.make_split(molecules, kind="scaffold")
        assert split.sizes["train"] == len(split.train)
        assert sum(split.sizes.values()) == len(molecules)


class TestSplitInvariants:
    def test_overlapping_partitions_are_caught(self):
        with pytest.raises(AssertionError, match="Partitions overlap"):
            splits.Split(
                train=np.array([0, 1, 2]),
                validation=np.array([2, 3]),  # 2 appears twice
                test=np.array([4]),
                kind="manual",
                seed=0,
            )

    def test_scaffold_split_puts_the_largest_class_in_train(self, molecules):
        """Largest-first allocation is the documented behaviour; pin it."""
        split = splits.make_split(molecules, kind="scaffold", frac_train=0.7)
        train_scaffolds = {
            splits.murcko_scaffold(s) for s in molecules["canonical_smiles"].iloc[split.train]
        }
        groups = splits.group_by_scaffold(molecules["canonical_smiles"])
        largest = max(groups, key=lambda k: len(groups[k]))
        assert largest in train_scaffolds
