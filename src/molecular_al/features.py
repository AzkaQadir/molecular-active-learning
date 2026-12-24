"""RDKit descriptor generation and feature-matrix validation.

This is a deliberately compact, conventional descriptor set. It is a baseline
representation, not a complete description of molecular structure: see the
limitations section of the report.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

LOGGER = logging.getLogger(__name__)

#: Name -> callable taking an RDKit ``Mol`` and returning a float.
#:
#: Keeping this as an explicit, ordered mapping (rather than pulling names out
#: of ``Descriptors.descList``) means the feature order is stable across runs
#: and RDKit versions, which matters for reproducibility.
DESCRIPTORS: dict[str, callable] = {
    "mol_weight": Descriptors.MolWt,
    "num_h_donors": Lipinski.NumHDonors,
    "num_h_acceptors": Lipinski.NumHAcceptors,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "logp": Crippen.MolLogP,
    "num_rotatable_bonds": Lipinski.NumRotatableBonds,
    "ring_count": rdMolDescriptors.CalcNumRings,
    "heavy_atom_count": Descriptors.HeavyAtomCount,
    "fraction_csp3": rdMolDescriptors.CalcFractionCSP3,
}

FEATURE_NAMES: tuple[str, ...] = tuple(DESCRIPTORS)


def compute_descriptors(canonical_smiles: str) -> dict[str, float]:
    """Compute the descriptor set for one canonical SMILES string.

    Raises
    ------
    ValueError
        If the SMILES cannot be parsed. Callers are expected to have filtered
        unparseable structures already (see :func:`molecular_al.data.prepare`),
        so reaching this is a bug rather than expected data loss.
    """
    molecule = Chem.MolFromSmiles(canonical_smiles)
    if molecule is None:
        raise ValueError(
            f"Could not parse {canonical_smiles!r}. Feature generation expects "
            "structures that have already passed data preparation."
        )
    return {name: float(function(molecule)) for name, function in DESCRIPTORS.items()}


def build_feature_frame(frame: pd.DataFrame, smiles_column: str = "canonical_smiles") -> pd.DataFrame:
    """Return a descriptor frame aligned to ``frame``'s index."""
    records = [compute_descriptors(smiles) for smiles in frame[smiles_column]]
    features = pd.DataFrame.from_records(records, index=frame.index)
    return features[list(FEATURE_NAMES)]


def validate_features(features: pd.DataFrame) -> dict[str, list[str]]:
    """Check a feature matrix for problems that would silently corrupt a fit.

    Returns a report of ``non_finite`` and ``constant`` columns. Non-finite
    values are raised as an error because they would propagate into every
    downstream metric; constant columns are only reported, since dropping them
    is a modelling decision made by the caller.
    """
    numeric = features.to_numpy(dtype=float)

    non_finite_mask = ~np.isfinite(numeric)
    non_finite = [
        name
        for name, has_bad in zip(features.columns, non_finite_mask.any(axis=0))
        if has_bad
    ]
    if non_finite:
        counts = {
            name: int(non_finite_mask[:, index].sum())
            for index, name in enumerate(features.columns)
            if name in non_finite
        }
        raise ValueError(
            f"Feature matrix contains non-finite values in {counts}. "
            "Investigate the offending molecules before training."
        )

    constant = [
        name for name in features.columns if features[name].nunique(dropna=False) <= 1
    ]
    if constant:
        LOGGER.warning(
            "Feature(s) %s are constant across the dataset and carry no signal", constant
        )

    return {"non_finite": non_finite, "constant": constant}


def drop_constant_features(
    features: pd.DataFrame, constant: list[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Drop constant columns, returning the reduced frame and the dropped names."""
    if constant is None:
        constant = [
            name
            for name in features.columns
            if features[name].nunique(dropna=False) <= 1
        ]
    if not constant:
        return features, []
    LOGGER.info("Dropping constant feature(s): %s", constant)
    return features.drop(columns=constant), constant
