"""Acquisition, validation, and canonicalisation of the ESOL dataset.

The functions here are deliberately explicit about *what was thrown away and
why*. Every filtering decision is recorded in a :class:`DatasetProvenance`
record that is written alongside the prepared data, so a reader of the report
can reconstruct how the raw download became the modelling table.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

LOGGER = logging.getLogger(__name__)

#: Public mirror of the Delaney (ESOL) aqueous solubility benchmark.
ESOL_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
)

SMILES_COLUMN = "smiles"
TARGET_COLUMN = "measured log solubility in mols per litre"
ID_COLUMN = "Compound ID"

#: The raw CSV ships the *predictions* of the original ESOL model. Those are the
#: output of a linear model that was fitted on this very dataset, so using them
#: as a feature would leak the target. They are dropped unconditionally.
LEAKY_COLUMNS = ("ESOL predicted log solubility in mols per litre",)

#: The raw CSV also ships a handful of precomputed descriptors. We recompute our
#: own from SMILES in :mod:`molecular_al.features`, so these are dropped to keep
#: a single, auditable feature path.
PRECOMPUTED_DESCRIPTOR_COLUMNS = (
    "Minimum Degree",
    "Molecular Weight",
    "Number of H-Bond Donors",
    "Number of Rings",
    "Number of Rotatable Bonds",
    "Polar Surface Area",
)

TARGET_UNITS = "log10(mol/L)"


@dataclass
class DatasetProvenance:
    """A record of how the raw download became the modelling table."""

    source_url: str
    source_sha256: str
    target_column: str
    target_units: str
    duplicate_policy: str
    n_raw: int = 0
    n_missing_target: int = 0
    n_unparseable_smiles: int = 0
    n_duplicate_structures_collapsed: int = 0
    n_final: int = 0
    dropped_columns: list[str] = field(default_factory=list)
    unparseable_smiles: list[str] = field(default_factory=list)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        LOGGER.info("Wrote provenance record to %s", path)


def sha256_of_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_esol(dest: Path, url: str = ESOL_URL, overwrite: bool = False) -> Path:
    """Download the raw ESOL CSV to ``dest`` unless it is already present."""
    dest = Path(dest)
    if dest.exists() and not overwrite:
        LOGGER.info("Raw data already present at %s; skipping download", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        payload = response.read()
    dest.write_bytes(payload)
    LOGGER.info("Downloaded %d bytes", len(payload))
    return dest


def load_raw(path: Path) -> pd.DataFrame:
    """Load the raw CSV and assert that the columns we depend on are present."""
    frame = pd.read_csv(path)
    missing = {SMILES_COLUMN, TARGET_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(
            f"Raw data at {path} is missing required column(s): {sorted(missing)}. "
            f"Found columns: {sorted(frame.columns)}"
        )
    return frame


def canonicalise_smiles(smiles: str) -> str | None:
    """Return the canonical SMILES for ``smiles``, or ``None`` if unparseable."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True)


def prepare(
    raw: pd.DataFrame,
    source_url: str,
    source_sha256: str,
    duplicate_policy: str = "mean",
    quiet_rdkit: bool = True,
) -> tuple[pd.DataFrame, DatasetProvenance]:
    """Validate, canonicalise, and de-duplicate the raw ESOL table.

    Parameters
    ----------
    duplicate_policy:
        ``"mean"`` averages the target across records that share a canonical
        structure; ``"first"`` keeps the first occurrence; ``"drop"`` removes
        every member of a duplicated group. The choice is recorded in the
        returned provenance.

    Returns
    -------
    A ``(frame, provenance)`` pair. The frame carries ``canonical_smiles``,
    ``target``, and ``compound_id`` columns and a fresh ``RangeIndex``.
    """
    if duplicate_policy not in {"mean", "first", "drop"}:
        raise ValueError(
            f"Unknown duplicate_policy {duplicate_policy!r}; "
            "expected one of 'mean', 'first', 'drop'"
        )

    if quiet_rdkit:
        # RDKit logs one line per unparseable SMILES straight to stderr, which
        # drowns the progress output. We count them ourselves instead.
        RDLogger.DisableLog("rdApp.*")

    provenance = DatasetProvenance(
        source_url=source_url,
        source_sha256=source_sha256,
        target_column=TARGET_COLUMN,
        target_units=TARGET_UNITS,
        duplicate_policy=duplicate_policy,
    )

    frame = raw.copy()
    provenance.n_raw = len(frame)

    dropped = [
        column
        for column in (*LEAKY_COLUMNS, *PRECOMPUTED_DESCRIPTOR_COLUMNS)
        if column in frame.columns
    ]
    frame = frame.drop(columns=dropped)
    provenance.dropped_columns = dropped
    if LEAKY_COLUMNS[0] in dropped:
        LOGGER.info(
            "Dropped the original paper's prediction column (target leakage): %s",
            LEAKY_COLUMNS[0],
        )

    # 1. Missing targets.
    has_target = frame[TARGET_COLUMN].notna()
    provenance.n_missing_target = int((~has_target).sum())
    frame = frame.loc[has_target]

    # 2. Parse and canonicalise structures.
    canonical = frame[SMILES_COLUMN].map(canonicalise_smiles)
    parseable = canonical.notna()
    provenance.n_unparseable_smiles = int((~parseable).sum())
    provenance.unparseable_smiles = (
        frame.loc[~parseable, SMILES_COLUMN].astype(str).tolist()
    )
    if provenance.n_unparseable_smiles:
        LOGGER.warning(
            "Excluded %d molecule(s) whose SMILES RDKit could not parse",
            provenance.n_unparseable_smiles,
        )

    frame = frame.loc[parseable].assign(canonical_smiles=canonical.loc[parseable])
    frame = frame.rename(columns={TARGET_COLUMN: "target"})
    if ID_COLUMN in frame.columns:
        frame = frame.rename(columns={ID_COLUMN: "compound_id"})
    else:
        frame["compound_id"] = [f"mol_{i}" for i in range(len(frame))]

    keep = ["compound_id", "canonical_smiles", "target"]
    frame = frame[keep]

    # 3. Duplicate structures.
    n_before = len(frame)
    group_sizes = frame.groupby("canonical_smiles")["target"].transform("size")
    n_in_duplicate_groups = int((group_sizes > 1).sum())

    if duplicate_policy == "mean":
        frame = (
            frame.groupby("canonical_smiles", as_index=False)
            .agg(target=("target", "mean"), compound_id=("compound_id", "first"))
            .loc[:, keep]
        )
    elif duplicate_policy == "first":
        frame = frame.drop_duplicates(subset="canonical_smiles", keep="first")
    else:  # "drop"
        frame = frame.loc[group_sizes == 1]

    provenance.n_duplicate_structures_collapsed = n_before - len(frame)
    if n_in_duplicate_groups:
        LOGGER.info(
            "%d record(s) shared a canonical structure with another record; "
            "policy %r reduced the table by %d row(s)",
            n_in_duplicate_groups,
            duplicate_policy,
            provenance.n_duplicate_structures_collapsed,
        )

    frame = frame.reset_index(drop=True)
    provenance.n_final = len(frame)

    if frame.empty:
        raise ValueError("Preparation removed every record; nothing left to model.")
    if not frame["target"].notna().all():
        raise AssertionError("Prepared frame still contains missing targets.")

    LOGGER.info(
        "Prepared dataset: %d raw -> %d final records", provenance.n_raw, provenance.n_final
    )
    return frame, provenance
