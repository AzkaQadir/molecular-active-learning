"""Tests for descriptor generation and feature-matrix validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from molecular_al import features


class TestComputeDescriptors:
    def test_returns_every_declared_descriptor(self):
        values = features.compute_descriptors("CCO")
        assert set(values) == set(features.FEATURE_NAMES)

    def test_all_values_are_finite_floats(self):
        values = features.compute_descriptors("Cc1ccccc1")
        assert all(isinstance(v, float) and np.isfinite(v) for v in values.values())

    def test_known_values_are_chemically_sensible(self):
        ethanol = features.compute_descriptors("CCO")
        assert ethanol["mol_weight"] == pytest.approx(46.07, abs=0.1)
        assert ethanol["heavy_atom_count"] == 3      # C, C, O
        assert ethanol["num_h_donors"] == 1          # the hydroxyl
        assert ethanol["ring_count"] == 0
        assert ethanol["fraction_csp3"] == pytest.approx(1.0)

        benzene = features.compute_descriptors("c1ccccc1")
        assert benzene["ring_count"] == 1
        assert benzene["fraction_csp3"] == pytest.approx(0.0)
        assert benzene["heavy_atom_count"] == 6

    def test_logp_ordering_matches_chemical_intuition(self):
        # Hexane is far more lipophilic than ethanol.
        assert (
            features.compute_descriptors("CCCCCC")["logp"]
            > features.compute_descriptors("CCO")["logp"]
        )

    def test_canonicalisation_invariance(self):
        """Equivalent SMILES must give the same features.

        Not *bit*-identical, though. RDKit sums per-atom contributions in atom
        order, so ``CCO`` and ``OCC`` differ in LogP at around 1e-16 purely from
        floating-point accumulation order. That is harmless here, but it is the
        reason the pipeline canonicalises at the data-preparation stage rather
        than trusting incoming SMILES: identical molecules must become one row,
        and exact string or float equality cannot be relied on to detect that.
        """
        a = features.compute_descriptors("CCO")
        b = features.compute_descriptors("OCC")
        assert set(a) == set(b)
        for name in a:
            assert a[name] == pytest.approx(b[name], abs=1e-9), name

    def test_unparseable_smiles_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            features.compute_descriptors("not-a-molecule")


class TestBuildFeatureFrame:
    def test_shape_index_and_column_order(self):
        frame = pd.DataFrame({"canonical_smiles": ["CCO", "c1ccccc1", "CCN"]}, index=[5, 6, 7])
        result = features.build_feature_frame(frame)

        assert result.shape == (3, len(features.FEATURE_NAMES))
        assert list(result.index) == [5, 6, 7]
        # Stable column order matters: feature arrays are consumed positionally.
        assert list(result.columns) == list(features.FEATURE_NAMES)

    def test_column_order_is_stable_across_calls(self):
        frame = pd.DataFrame({"canonical_smiles": ["CCO"]})
        assert list(features.build_feature_frame(frame).columns) == list(
            features.build_feature_frame(frame).columns
        )


class TestValidateFeatures:
    def test_clean_matrix_reports_no_problems(self):
        frame = pd.DataFrame({"canonical_smiles": ["CCO", "c1ccccc1", "CCCCCC"]})
        report = features.validate_features(features.build_feature_frame(frame))
        assert report["non_finite"] == []

    def test_non_finite_values_raise(self):
        bad = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]})
        with pytest.raises(ValueError, match="non-finite"):
            features.validate_features(bad)

    def test_infinity_also_raises(self):
        bad = pd.DataFrame({"a": [1.0, np.inf]})
        with pytest.raises(ValueError, match="non-finite"):
            features.validate_features(bad)

    def test_constant_columns_are_reported_not_raised(self):
        frame = pd.DataFrame({"varies": [1.0, 2.0], "constant": [7.0, 7.0]})
        report = features.validate_features(frame)
        assert report["constant"] == ["constant"]


class TestDropConstantFeatures:
    def test_drops_and_reports(self):
        frame = pd.DataFrame({"varies": [1.0, 2.0], "constant": [7.0, 7.0]})
        reduced, dropped = features.drop_constant_features(frame)
        assert dropped == ["constant"]
        assert list(reduced.columns) == ["varies"]

    def test_no_op_when_nothing_is_constant(self):
        frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        reduced, dropped = features.drop_constant_features(frame)
        assert dropped == []
        assert reduced.equals(frame)
