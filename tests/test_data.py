"""Tests for loading, validation, canonicalisation, and duplicate handling."""

from __future__ import annotations

import pandas as pd
import pytest

from molecular_al import data


def _prepare(frame, **kwargs):
    return data.prepare(frame, source_url="test://", source_sha256="deadbeef", **kwargs)


class TestCanonicalisation:
    def test_equivalent_smiles_canonicalise_identically(self):
        assert data.canonicalise_smiles("CCO") == data.canonicalise_smiles("OCC")

    def test_unparseable_returns_none(self):
        assert data.canonicalise_smiles("this-is-not-smiles") is None

    @pytest.mark.parametrize("value", ["", "   ", None, 3.14])
    def test_empty_and_non_string_return_none(self, value):
        assert data.canonicalise_smiles(value) is None

    def test_aromatic_and_kekule_forms_agree(self):
        assert data.canonicalise_smiles("c1ccccc1") == data.canonicalise_smiles("C1=CC=CC=C1")


class TestPrepare:
    def test_counts_every_exclusion(self, raw_like_frame):
        frame, provenance = _prepare(raw_like_frame)

        assert provenance.n_raw == 6
        assert provenance.n_missing_target == 1       # no-target
        assert provenance.n_unparseable_smiles == 1   # broken
        assert provenance.n_duplicate_structures_collapsed == 1  # ethanol a/b merged
        assert provenance.n_final == 3                # benzene, ethanol, toluene
        assert provenance.n_final == len(frame)

    def test_drops_the_leaky_prediction_column(self, raw_like_frame):
        frame, provenance = _prepare(raw_like_frame)
        assert data.LEAKY_COLUMNS[0] in provenance.dropped_columns
        assert data.LEAKY_COLUMNS[0] not in frame.columns
        # Nothing resembling the original model's output survives.
        assert not any("predicted" in column.lower() for column in frame.columns)

    def test_drops_precomputed_descriptors(self, raw_like_frame):
        frame, _ = _prepare(raw_like_frame)
        assert "Molecular Weight" not in frame.columns

    def test_output_schema_and_index(self, raw_like_frame):
        frame, _ = _prepare(raw_like_frame)
        assert list(frame.columns) == ["compound_id", "canonical_smiles", "target"]
        assert list(frame.index) == list(range(len(frame)))
        assert frame["target"].notna().all()

    def test_no_duplicate_structures_remain(self, raw_like_frame):
        frame, _ = _prepare(raw_like_frame)
        assert frame["canonical_smiles"].is_unique

    def test_records_the_unparseable_smiles_verbatim(self, raw_like_frame):
        _, provenance = _prepare(raw_like_frame)
        assert provenance.unparseable_smiles == ["this-is-not-smiles"]


class TestDuplicatePolicy:
    def test_mean_averages_the_duplicate_group(self, raw_like_frame):
        frame, _ = _prepare(raw_like_frame, duplicate_policy="mean")
        ethanol = frame.loc[frame["canonical_smiles"] == data.canonicalise_smiles("CCO")]
        assert len(ethanol) == 1
        assert ethanol["target"].iloc[0] == pytest.approx((-0.77 + -0.57) / 2)

    def test_first_keeps_the_earlier_record(self, raw_like_frame):
        frame, _ = _prepare(raw_like_frame, duplicate_policy="first")
        ethanol = frame.loc[frame["canonical_smiles"] == data.canonicalise_smiles("CCO")]
        assert ethanol["target"].iloc[0] == pytest.approx(-0.77)

    def test_drop_removes_the_whole_group(self, raw_like_frame):
        frame, _ = _prepare(raw_like_frame, duplicate_policy="drop")
        assert data.canonicalise_smiles("CCO") not in set(frame["canonical_smiles"])
        assert len(frame) == 2

    def test_unknown_policy_is_rejected(self, raw_like_frame):
        with pytest.raises(ValueError, match="duplicate_policy"):
            _prepare(raw_like_frame, duplicate_policy="whatever")


class TestLoadRaw:
    def test_missing_required_column_is_an_error(self, tmp_path):
        path = tmp_path / "bad.csv"
        pd.DataFrame({"smiles": ["CCO"]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="missing required column"):
            data.load_raw(path)

    def test_round_trips_a_valid_file(self, tmp_path, raw_like_frame):
        path = tmp_path / "ok.csv"
        raw_like_frame.to_csv(path, index=False)
        assert len(data.load_raw(path)) == len(raw_like_frame)


class TestChecksum:
    def test_is_stable_and_content_dependent(self, tmp_path):
        first, second = tmp_path / "a.txt", tmp_path / "b.txt"
        first.write_text("same", encoding="utf-8")
        second.write_text("different", encoding="utf-8")
        assert data.sha256_of_file(first) == data.sha256_of_file(first)
        assert data.sha256_of_file(first) != data.sha256_of_file(second)


def test_empty_result_is_an_error():
    frame = pd.DataFrame(
        {
            "Compound ID": ["x"],
            "smiles": ["not-a-molecule"],
            "measured log solubility in mols per litre": [1.0],
        }
    )
    with pytest.raises(ValueError, match="removed every record"):
        _prepare(frame)
