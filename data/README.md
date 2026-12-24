# Data

This directory is populated by `scripts/prepare_data.py`. Nothing here is
committed except this file and the prepared table's provenance record.

```
data/
├── raw/                      # gitignored: re-downloadable
│   └── delaney-processed.csv
└── prepared/
    ├── esol_prepared.csv     # canonical SMILES + target + descriptors
    └── provenance.json       # what was excluded, and why
```

## Source

The ESOL (Delaney) aqueous solubility benchmark, via the public DeepChem
mirror. The exact URL and the raw file's SHA-256 are recorded in
`prepared/provenance.json` for every run.

**Target:** `measured log solubility in mols per litre`, i.e. log10(mol/L).

## Two columns are dropped on purpose

1. `ESOL predicted log solubility in mols per litre` — these are the
   *predictions* of the original paper's linear model, fitted on this very
   dataset. Using them as a feature would leak the target and produce a
   spectacular, meaningless R².
2. The precomputed descriptor columns (`Molecular Weight`, `Polar Surface
   Area`, …) — we recompute equivalents from SMILES in `features.py`, so these
   are dropped to keep a single auditable feature path.

## Reproducing

```bash
python scripts/prepare_data.py
```

Re-running is safe: the raw download is skipped if the file already exists.
Pass `--force-download` to refresh it.
