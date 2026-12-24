"""Train / validation / test partitioning.

Two families of split are provided:

``random``
    An ordinary seeded row shuffle. Optimistic: structurally near-identical
    analogues can land on both sides of the boundary.

``scaffold`` / ``random_scaffold``
    Bemis-Murcko scaffold splits. Every molecule sharing a scaffold is kept in
    the same partition, so the test set contains *structural* classes the model
    never trained on. This is the harder and more honest evaluation for
    molecular property prediction, and it is the project default.

``scaffold`` is deterministic (scaffold groups ordered largest-first, the
conventional choice) and therefore ignores the seed. ``random_scaffold`` shuffles
whole scaffold groups with the seed, which is what you want when reporting
variation across seeds.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

LOGGER = logging.getLogger(__name__)


@dataclass
class Split:
    """Row-position indices for each partition."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    kind: str
    seed: int | None

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }

    def __post_init__(self) -> None:
        all_indices = np.concatenate([self.train, self.validation, self.test])
        if len(np.unique(all_indices)) != len(all_indices):
            raise AssertionError("Partitions overlap: an index appears more than once.")


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Return the Bemis-Murcko scaffold SMILES for ``smiles``.

    Molecules with no ring system (and therefore an empty scaffold) all collapse
    to the empty string, which correctly groups them together as a single
    "acyclic" class rather than scattering them across partitions.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Could not parse {smiles!r} for scaffold assignment.")
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule, includeChirality=include_chirality
    )


def group_by_scaffold(smiles: pd.Series) -> dict[str, list[int]]:
    """Map scaffold SMILES -> row positions, for the given SMILES series."""
    groups: dict[str, list[int]] = defaultdict(list)
    for position, value in enumerate(smiles):
        groups[murcko_scaffold(value)].append(position)
    return dict(groups)


def _allocate_groups(
    ordered_groups: list[list[int]], n_total: int, frac_train: float, frac_validation: float
) -> tuple[list[int], list[int], list[int]]:
    """Greedily fill train, then validation, then test from whole groups."""
    n_train_target = frac_train * n_total
    n_validation_target = (frac_train + frac_validation) * n_total

    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []

    for group in ordered_groups:
        if len(train) + len(group) <= n_train_target:
            train.extend(group)
        elif len(train) + len(validation) + len(group) <= n_validation_target:
            validation.extend(group)
        else:
            test.extend(group)
    return train, validation, test


def make_split(
    frame: pd.DataFrame,
    kind: str = "scaffold",
    frac_train: float = 0.7,
    frac_validation: float = 0.1,
    frac_test: float = 0.2,
    seed: int = 0,
    smiles_column: str = "canonical_smiles",
) -> Split:
    """Partition ``frame`` into train / validation / test row positions."""
    total_fraction = frac_train + frac_validation + frac_test
    if not np.isclose(total_fraction, 1.0):
        raise ValueError(f"Fractions must sum to 1.0, got {total_fraction}")

    n_total = len(frame)
    if n_total == 0:
        raise ValueError("Cannot split an empty frame.")

    if kind == "random":
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(n_total)
        n_train = int(round(frac_train * n_total))
        n_validation = int(round(frac_validation * n_total))
        train = shuffled[:n_train]
        validation = shuffled[n_train : n_train + n_validation]
        test = shuffled[n_train + n_validation :]
        split = Split(
            train=np.asarray(train),
            validation=np.asarray(validation),
            test=np.asarray(test),
            kind=kind,
            seed=seed,
        )

    elif kind in {"scaffold", "random_scaffold"}:
        groups = group_by_scaffold(frame[smiles_column])
        group_lists = list(groups.values())

        if kind == "scaffold":
            # Deterministic: largest scaffold classes into train first.
            ordered = sorted(group_lists, key=lambda g: (-len(g), g[0]))
            used_seed = None
        else:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(group_lists))
            ordered = [group_lists[i] for i in order]
            used_seed = seed

        train, validation, test = _allocate_groups(
            ordered, n_total, frac_train, frac_validation
        )
        split = Split(
            train=np.asarray(train, dtype=int),
            validation=np.asarray(validation, dtype=int),
            test=np.asarray(test, dtype=int),
            kind=kind,
            seed=used_seed,
        )
        LOGGER.info(
            "Scaffold split over %d distinct scaffolds (%d molecules)",
            len(groups),
            n_total,
        )

    else:
        raise ValueError(
            f"Unknown split kind {kind!r}; expected 'scaffold', 'random_scaffold', or 'random'"
        )

    if min(split.sizes.values()) == 0:
        LOGGER.warning(
            "A partition is empty for kind=%r with fractions "
            "(%.2f, %.2f, %.2f): sizes=%s",
            kind,
            frac_train,
            frac_validation,
            frac_test,
            split.sizes,
        )
    LOGGER.info("Split sizes: %s", split.sizes)
    return split


def scaffold_overlap(frame: pd.DataFrame, split: Split, smiles_column: str = "canonical_smiles") -> int:
    """Count scaffolds appearing in both the train and test partitions.

    For a correct scaffold split this is zero. It is worth asserting, because a
    silent leak here would make the whole evaluation optimistic.
    """
    train_scaffolds = {
        murcko_scaffold(s) for s in frame[smiles_column].iloc[split.train]
    }
    test_scaffolds = {murcko_scaffold(s) for s in frame[smiles_column].iloc[split.test]}
    return len(train_scaffolds & test_scaffolds)
