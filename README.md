# Uncertainty-Aware Molecular Property Prediction with Simulated Active Learning

> **Project status:** Complete. Implemented, run, and reported.  
> **Focus:** Molecular property prediction, predictive uncertainty, and data-efficient model selection  
> **Primary dataset:** ESOL (Delaney) aqueous solubility benchmark

## 0. Quick start

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash); use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt

python scripts/prepare_data.py       # download, validate, canonicalise, featurise
python scripts/train_baselines.py    # mean / random forest / GPR + uncertainty diagnostics
python scripts/run_active_learning.py  # the acquisition-strategy comparison

pytest                               # 147 tests
```

`python scripts/run_all.py` runs all three stages in order; add `--quick` for a
fast smoke test (fewer seeds and rounds, **not** reportable).

CPU only, no GPU. The dataset is ~1,100 molecules and the whole study runs on a
laptop in about six minutes. The slowest stage is the GPR active-learning sweep.

Outputs land in `reports/` (metrics as CSV/JSON) and `reports/figures/` (PNG).
Every metrics file is written alongside the package versions, platform, and git
commit that produced it.

## 1. Results at a glance

Full results are in **[reports/RESULTS.md](reports/RESULTS.md)**. The headline
findings, on a scaffold split with zero train/test scaffold overlap:

- The random forest reaches test RMSE **1.059** (R² 0.737); the Gaussian
  process reaches **1.149** (R² 0.690). The GPR is used for active learning
  despite the worse point accuracy, because its uncertainty is the usable one.
- GPR interval coverage is **0.692** at nominal 68% and **0.929** at nominal
  95%, with test RMSE rising monotonically across all five uncertainty
  quintiles. The random forest's ensemble spread is overconfident
  (0.576 / 0.848) and non-monotonic.
- Uncertainty sampling beats random acquisition at every round from 75 labels
  onward, by roughly one baseline standard deviation. It reaches RMSE **0.942
  with 175 labels**; random never drops below 1.090 even with 450.
- Seed-to-seed variance is around **six times tighter** under uncertainty
  sampling (SD 0.034 against 0.196 at 175 labels).
- Uncertainty sampling **degrades after ~175 labels** (0.942 → 1.033 at 450),
  consistent with the known outlier-enrichment failure mode.

The effects are modest, and the degradation in the last point is of similar
magnitude to the improvement in the third. Both are described as such in the
results rather than rounded into a cleaner story.

## 2. Overview

This project investigates how machine-learning models can predict a molecular
property while expressing how uncertain they are about each prediction, and
then uses those uncertainty estimates to drive a simulated active-learning
workflow: instead of selecting examples at random, the model identifies which
unlabelled molecules would be most useful to label next.

The study uses the ESOL molecular solubility dataset as a manageable, public
starting point. Molecular structures are represented using descriptors
calculated from SMILES strings with RDKit. Classical regression models provide
baselines, and a Gaussian Process supplies predictive uncertainty.

The active-learning experiment simulates the acquisition of labels from the
existing dataset. It does **not** run new laboratory experiments or generate new
assay measurements.

### The questions, and what was found

| Question | Answer |
|---|---|
| 1. How well can molecular descriptors predict aqueous solubility on a held-out test set? | Reasonably: RMSE 1.06, R² 0.74 under a scaffold split. Both learning models overfit (train RMSE ~0.27). |
| 2. How do simple baselines compare with more expressive models? | The mean predictor has a *negative* R² (−0.228) under a scaffold split; the random forest beats it decisively and also edges out the GPR. |
| 3. Do uncertainty estimates identify unreliable predictions? | For the GPR, yes — error rises monotonically across all five uncertainty quintiles (0.80 → 1.77). For the random forest, largely no. |
| 4. Under the same budget, does uncertainty-based selection beat random? | Yes, consistently but modestly — about one baseline SD per round, sustained across 16 rounds. |
| 5. How sensitive are results to split, initial set, and seed? | Very. Random acquisition's seed-to-seed SD reaches 0.196; this is why every figure carries a ±1 SD band. |

## 3. Why this project

Scientific machine learning often has to work with limited labelled data. In an
experimental setting, obtaining a new label can require time, money, and
laboratory resources. A useful model should therefore do more than produce a
prediction: it should also help identify where additional measurements may be
most informative.

This project is a small, reproducible study of that problem. It connects three
practical components:

- **Molecular representation:** converting molecular structures into numerical features.
- **Predictive modelling:** training and comparing regression models.
- **Uncertainty-guided data selection:** choosing examples for simulated labelling and measuring how quickly model performance improves.

The project is a foundation for learning and demonstrating relevant methods. It
does not establish expertise in cryopreservation formulations, vitrification, or
experimental assay design.

## 4. Dataset

### ESOL

The ESOL dataset, also known as the Delaney solubility dataset, contains
molecular structures and experimentally reported aqueous solubility values. It
is commonly used as a benchmark for molecular property prediction.

- Dataset reference: [MoleculeNet](https://moleculenet.org/); retrieved from the public DeepChem mirror
- Target: `measured log solubility in mols per litre`, i.e. log10(mol/L)
- Target range: −11.60 to 1.58
- Input structure: SMILES
- Task: supervised regression

The source URL and the raw file's SHA-256 are recorded in
`data/prepared/provenance.json` on every run.

### Data validation and preparation

The data-preparation stage loads the source data and records its provenance,
checks required columns and missing targets, parses each SMILES with RDKit,
reports and excludes invalid structures, canonicalises the valid ones, applies a
documented duplicate policy, computes descriptors with a non-finite check, and
saves a reproducible record of the final modelling dataset.

What it found:

| | |
|---|---|
| Raw records | 1,128 |
| Missing target | 0 |
| Unparseable SMILES | 0 |
| Duplicate structures collapsed | 11 |
| **Final records** | **1,117** |

Every SMILES in ESOL parsed cleanly. The 11 collapsed records are 22 rows that
shared a canonical structure written two different ways; their targets were
averaged (`duplicate_policy: mean`, configurable).

**Two columns are dropped deliberately.** The raw CSV ships the original paper's
own prediction column — the output of a model fitted on this very dataset, so
using it as a feature would leak the target — and a set of precomputed
descriptors, which are recomputed from SMILES instead to keep a single auditable
feature path.

No test-set information is used to fit feature transformations or make
modelling decisions.

## 5. Molecular features

RDKit computes nine conventional descriptors from each valid structure:

| Descriptor | Descriptor |
|---|---|
| Molecular weight | Rotatable bond count |
| Hydrogen-bond donors | Ring count |
| Hydrogen-bond acceptors | Heavy atom count |
| Topological polar surface area | Fraction of sp3-hybridised carbons |
| LogP | |

None were constant across the dataset, so none were dropped. The list is an
explicit ordered mapping in `features.py` rather than a slice of RDKit's
`descList`, so feature order is stable across runs and RDKit versions.

These descriptors are a compact baseline representation. They do not capture
every aspect of molecular structure and should not be treated as a complete
chemical representation — the substantial train/test gap in section 7 is partly
a consequence of this.

## 6. Experimental design and data splitting

A reliable evaluation requires separating model development from final testing.
The protocol:

- Training, validation, and test partitions come from a **Bemis-Murcko scaffold split**.
- The test partition is fixed and untouched during model selection and active-learning development.
- Only the training partition is the source of initially labelled and simulated unlabelled examples.
- Preprocessing is fitted on the relevant training data only — in the active-learning loop, on the *currently labelled subset*, never the pool or the test set.
- Split seeds and dataset identifiers are recorded so results can be reproduced.

The resulting split, over **269 distinct scaffolds**:

| Partition | Molecules |
|---|---|
| Train | 781 |
| Validation | 112 |
| Test | 224 |

**Scaffolds shared between train and test: 0.** This is asserted at runtime —
the run aborts if the split leaks — rather than assumed.

A scaffold split is a more challenging test of generalisation across molecular
structures than a random split, and the gap is visible: the mean predictor's R²
is negative on this split, because the test molecules are structurally unlike
the training set.

Three split strategies are implemented: `scaffold` (deterministic,
largest-group-first), `random_scaffold` (scaffold groups shuffled by seed, for
reporting seed variation), and `random` (a plain row shuffle, for contrast).

## 7. Models and baselines

All models share a `fit` / `predict` / `predict_with_std` interface, which is
what lets the active-learning loop swap models and strategies without special
cases.

### Baseline models

1. **Mean predictor** — predicts the training mean. Its `std` is the constant
   training residual spread, which gives the calibration metrics a floor to beat.

2. **Random Forest Regressor** (300 trees) — a tree ensemble over the
   descriptors.

3. **Gradient boosting** — listed as optional in the original plan. **Not
   implemented.** It would not have changed the uncertainty question, which is
   the point of the study.

### Uncertainty-aware model

4. **Gaussian Process Regression** — `sklearn.gaussian_process.GaussianProcessRegressor`
   with a `Constant × Matérn(ν=2.5) + White` kernel, features standardised,
   `normalize_y=True`, two optimiser restarts. The length scale is isotropic: a
   scalar keeps the hyperparameter count at three, which is the right call for a
   few hundred labelled points. ARD is a documented extension, not a default.

### Test-set results

| Model | MAE | RMSE | R² | Train RMSE |
|---|---|---|---|---|
| Mean predictor | 1.724 | 2.289 | −0.228 | 2.064 |
| Random forest | **0.814** | **1.059** | **0.737** | 0.266 |
| Gaussian process | 0.863 | 1.149 | 0.690 | 0.278 |

The random forest wins on accuracy. The GPR is nonetheless the model used for
active learning, for the reason set out in section 9: it is the one whose
uncertainty can be trusted.

Both learning models overfit substantially — train RMSE 0.27 against test
1.06–1.15. Nine descriptors on 781 molecules leaves ample room to memorise.

A predicted standard deviation is not automatically a well-calibrated measure of
real-world uncertainty. This project measures uncertainty quality rather than
assuming it.

## 8. Simulated active-learning workflow

The experiment uses labels already present in ESOL to simulate an iterative
measurement process. "Acquiring" a label means revealing a value the loop was
pretending not to know.

### Workflow

1. Divide the training partition into an initial labelled set and an unlabelled pool.
2. Train the model on the current labelled set.
3. Predict target values, and where applicable predictive uncertainty, for the pool.
4. Select a batch according to the acquisition strategy.
5. Reveal the selected examples' labels, simulating the arrival of new measurements.
6. Move them from the pool into the labelled set.
7. Refit the model from scratch.
8. Repeat until the labelling budget is reached, evaluating each round on the same held-out test set.

Configuration used: GPR, 50 initial labels, batches of 25, 16 rounds (budget 450
of 781 training molecules), 5 seeds.

### Acquisition strategies

Four are implemented and unit-tested:

- **`random`** — uniform selection from the pool. The control condition.
- **`uncertainty`** — highest predicted standard deviation, with random tie-breaking so that identical uncertainties do not systematically favour whichever molecules sit first in the pool.
- **`ucb`** — `mean + β·std`. Included as a contrast, not a contender: UCB is an *optimisation* criterion, and the objective here is accurate prediction everywhere rather than discovery of the most soluble molecule.
- **`diverse_uncertainty`** — uncertainty sampling with a redundancy penalty, addressing the batch failure mode where the top-k most uncertain molecules are near-duplicates of each other.

The headline comparison is `random` against `uncertainty`. The other two were
not run at scale.

### Fair comparison

- For a given seed, **every strategy starts from an identical labelled set.** The initial set is drawn once, keyed on the seed alone, and handed to each strategy. This is unit-tested and confirmed empirically: round 0 is 1.299 ± 0.171 for both strategies.
- Both strategies receive the same number of labels at every round.
- The test set is never visible to acquisition and never used to fit preprocessing.
- The model is refitted from scratch each round, so no strategy benefits from warm-start effects the others do not get.
- Results report variation across 5 seeds, not only the best run.

Acquisition randomness is keyed on `(seed, crc32(strategy))` — deliberately not
Python's builtin `hash()`, which is randomised per process and would break
reproducibility across invocations.

Because the dataset already contains all labels, this is an offline simulation.
It is not a prospective laboratory loop.

## 9. Evaluation

### Predictive performance

MAE, RMSE, and R² on the held-out test set, reported both at full training size
(section 7) and as a function of labelled-data budget (section 1).

### Uncertainty evaluation

Three separate tests, because a predicted standard deviation is a claim:

| | Random forest | Gaussian process |
|---|---|---|
| Uncertainty source | ensemble spread | posterior variance |
| **Ranking** — Spearman(\|error\|, σ) | +0.149 (p = 2.6e−2) | **+0.327 (p = 5.8e−7)** |
| **Coverage** — nominal 68% | 0.576 | **0.692** |
| **Coverage** — nominal 95% | 0.848 | **0.929** |
| Mean interval width (68% / 95%) | 1.58 / 3.11 | 2.17 / 4.28 |

Coverage and width must be read together: very wide intervals achieve high
coverage while providing little information. Here the GPR's wider intervals are
earned — its ranking correlation is more than twice the forest's.

**Error by uncertainty quintile** is the most directly interpretable check, since
it answers "if I discard the model's least confident predictions, does the error
on the rest actually drop?":

| Quintile | Mean σ | RMSE (GPR) | RMSE (RF) |
|---|---|---|---|
| 1 (most confident) | 0.59 | 0.802 | 0.807 |
| 2 | 0.74 | 0.792 | 0.909 |
| 3 | 0.93 | 0.930 | 1.198 |
| 4 | 1.22 | 1.179 | 1.049 |
| 5 (least confident) | 1.99 | **1.767** | 1.267 |

The GPR's error rises monotonically, by a factor of 2.2 across the range. The
forest's does not (bin 3 exceeds bin 4). **This is why the GPR drives the active
learning despite its worse point accuracy.**

### Active-learning evaluation

A learning curve of test performance against number of labelled molecules,
comparing random and uncertainty acquisition under an identical model and
protocol, with a ±1 seed-SD band on every figure. A gap that sits inside the
bands is not a result, and the figures are drawn so that this is impossible to
overlook.

The outcome — consistent but modest improvement, a large variance reduction, and
a late-stage degradation — is reported in full in
[reports/RESULTS.md](reports/RESULTS.md), including the inconclusive parts.

## 10. Reproducibility and implementation

- Fixed and recorded random seeds throughout; no module reads global random state.
- Clear separation of data preparation, feature generation, training, acquisition, and evaluation.
- Experiment settings in `configs/default.yaml`, overridable from the command line.
- Every metrics file written alongside package versions, platform, and git commit.
- **147 tests** covering data validation, descriptor correctness, scaffold-split leakage, acquisition indexing and tie-breaking, the model interface, calibration diagnostics, and the paired-start guarantee.
- Command-line entry points for each stage, plus `run_all.py`.

### Tools and versions

| Area | Tool | Version |
|---|---|---|
| Language | Python | 3.10.7 |
| Data handling | NumPy / Pandas | 2.2.6 / 2.3.3 |
| Scientific computing | SciPy | 1.15.3 |
| Molecular parsing and descriptors | RDKit | 2026.9.2 |
| Machine learning | scikit-learn | 1.7.2 |
| Visualisation | Matplotlib | 3.10.9 |
| Testing | pytest | 9.2.0 |
| Development assistance | Claude Code | — |

Claude Code was used during implementation, but experiment design, code review,
validation, and interpretation of results remain the responsibility of the
project author.

## 11. Repository structure

```text
molecular-active-learning/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   └── default.yaml
├── data/
│   ├── README.md
│   └── prepared/              # prepared table + provenance record
├── reports/
│   ├── RESULTS.md             # the full write-up
│   ├── *.csv, *.json          # metrics and run metadata
│   └── figures/               # learning curves, parity, calibration
├── src/
│   └── molecular_al/
│       ├── data.py            # load, validate, canonicalise, de-duplicate
│       ├── features.py        # RDKit descriptors + matrix validation
│       ├── splits.py          # scaffold / random splits, leakage check
│       ├── models.py          # common fit/predict/predict_with_std interface
│       ├── uncertainty.py     # ranking, coverage, sharpness, binned error
│       ├── acquisition.py     # random, uncertainty, UCB, diverse
│       ├── active_learning.py # the loop and its fairness guarantees
│       ├── evaluation.py      # metrics and learning-curve aggregation
│       └── plots.py           # figures
├── scripts/
│   ├── _common.py             # config loading, env metadata
│   ├── prepare_data.py
│   ├── train_baselines.py
│   ├── run_active_learning.py
│   └── run_all.py
└── tests/                     # 8 modules, 147 tests
```

## 12. Limitations and scope

This project has important limitations:

1. **Different scientific domain:** ESOL concerns aqueous molecular solubility. It is not a cryopreservation or vitrification dataset.
2. **No experimental loop:** labels are revealed from an existing public dataset. No new laboratory measurements or high-throughput assays were performed.
3. **Limited property coverage:** the project does not predict vitrification concentration (Cv), viscosity, toxicity, mixture behaviour, or cryopreservation performance.
4. **Representation limits:** nine descriptors omit structural information relevant to the target. The train/test RMSE gap of roughly 0.8 log units is evidence of this.
5. **Uncertainty limitations:** GPR uncertainty depends on the model, kernel, data, and Gaussian assumptions. Measured coverage at nominal 95% was 0.929 — close, not exact, and still mildly overconfident in the tails.
6. **Benchmark limits:** results on one public dataset, one target, and one descriptor set do not establish performance on another domain or on proprietary experimental data.
7. **Modest effect sizes:** the active-learning improvement is about one baseline standard deviation per round, and the late-stage degradation is of comparable magnitude. Neither should be presented as a decisive result.
8. **Unexplored strategies:** UCB and diversity-penalised uncertainty are implemented and tested but were not run at scale, so no claim is made about them.

## 13. Relevance to experimental machine learning

The methods used here transfer in principle to settings where labels are
expensive:

- Establishing simple, transparent baselines.
- Maintaining strict train/validation/test separation, and asserting it rather than assuming it.
- Tracking data quality and feature-generation failures.
- Measuring whether uncertainty estimates are calibrated instead of trusting them.
- Selecting candidate measurements under a fixed data budget.
- Evaluating whether a selection strategy beats random sampling, against seed variance.
- Reporting limitations and negative results clearly.

Transfer to experimental formulation work would require relevant domain data,
suitable molecular and mixture representations, and validation with the actual
experimental workflow.

## 14. References and resources

- [MoleculeNet](https://moleculenet.org/) — benchmark collection and resources for molecular machine learning.
- [RDKit documentation](https://www.rdkit.org/docs/) — cheminformatics and molecular descriptor generation.
- [Scikit-learn Gaussian Process documentation](https://scikit-learn.org/stable/modules/gaussian_process.html) — Gaussian Process regression and predictive uncertainty.
- [Scikit-learn model evaluation documentation](https://scikit-learn.org/stable/modules/model_evaluation.html) — regression evaluation metrics.
