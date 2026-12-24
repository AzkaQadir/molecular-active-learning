"""Shared fixtures. Also puts ``src`` on the path so tests run from a clone."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def raw_like_frame() -> pd.DataFrame:
    """A miniature stand-in for the raw ESOL CSV, with every defect we handle.

    Contains: a valid pair, a duplicate structure written two different ways
    (ethanol as ``CCO`` and ``OCC``), an unparseable SMILES, a missing target,
    and the leaky prediction column from the original paper.
    """
    return pd.DataFrame(
        {
            "Compound ID": ["benzene", "ethanol-a", "ethanol-b", "broken", "no-target", "toluene"],
            "smiles": ["c1ccccc1", "CCO", "OCC", "this-is-not-smiles", "CCN", "Cc1ccccc1"],
            "measured log solubility in mols per litre": [-1.64, -0.77, -0.57, -2.0, None, -2.21],
            "ESOL predicted log solubility in mols per litre": [-1.5, -0.3, -0.3, -2.1, -0.2, -2.3],
            "Molecular Weight": [78.11, 46.07, 46.07, 0.0, 45.08, 92.14],
        }
    )
