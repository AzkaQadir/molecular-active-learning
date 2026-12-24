# Uncertainty-Aware Molecular Property Prediction with Simulated Active Learning

> **Project status:** Implemented; baseline and active-learning results produced  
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
laptop. The slowest stage is the GPR active-learning sweep.

Outputs land in `reports/` (metrics as CSV/JSON) and `reports/figures/` (PNG).
Every metrics file is written alongside the package versions, platform, and git
commit that produced it.

## 1. Overview

This project will investigate how machine-learning models can predict a molecular property while expressing how uncertain they are about each prediction. It will then use those uncertainty estimates to simulate an active-learning workflow: instead of selecting examples at random, the model will identify which unlabelled molecules would be most useful to label next.

The project uses the ESOL molecular solubility dataset as a manageable, public starting point. Molecular structures will be represented using descriptors calculated from SMILES strings with RDKit. Classical regression models will provide baselines, and a Gaussian Process model will be explored as a method that can produce predictive uncertainty estimates.

The active-learning experiment will simulate the acquisition of labels from the existing dataset. It will **not** run new laboratory experiments or generate new assay measurements.

### Main questions

1. How well can molecular descriptors predict aqueous solubility on a held-out test set?
2. How do simple baselines compare with more expressive regression models?
3. Do model uncertainty estimates help identify examples on which predictions are likely to be less reliable?
4. Under the same labelling budget, can uncertainty-based selection improve learning compared with random selection?
5. How sensitive are the results to the data split, initial labelled set, and random seed?

## 2. Why this project

Scientific machine learning often has to work with limited labelled data. In an experimental setting, obtaining a new label can require time, money, and laboratory resources. A useful model should therefore do more than produce a prediction: it should also help identify where additional measurements may be most informative.

This project is a small, reproducible study of that problem. It connects three practical components:

- **Molecular representation:** converting molecular structures into numerical features.
- **Predictive modelling:** training and comparing regression models.
- **Uncertainty-guided data selection:** choosing examples for simulated labelling and measuring how quickly model performance improves.

The project is intended as a foundation for learning and demonstrating relevant methods. It does not establish expertise in cryopreservation formulations, vitrification, or experimental assay design.

## 3. Dataset

### ESOL

The ESOL dataset, also known as the Delaney solubility dataset, contains molecular structures and experimentally reported aqueous solubility values. It is commonly used as a benchmark for molecular property prediction.

- Dataset reference: [MoleculeNet](https://moleculenet.org/)
- Target: aqueous solubility
- Input structure: SMILES
- Task: supervised regression

The exact dataset version, target units, preprocessing decisions, and number of retained records will be documented in the experiment report after data acquisition and validation.

### Data validation and preparation

The data-preparation stage will:

1. Load the source data and record its provenance.
2. Check required columns and missing target values.
3. Parse each SMILES string with RDKit.
4. Identify invalid structures and report how many are excluded.
5. Canonicalise valid SMILES for consistent structure handling.
6. Check for duplicate structures and document the duplicate-handling policy.
7. Calculate molecular descriptors and check for missing or non-finite feature values.
8. Save a reproducible record of the final modelling dataset.

No test-set information will be used to fit feature transformations or make modelling decisions.

## 4. Molecular features

RDKit will be used to calculate a set of conventional molecular descriptors from each valid molecular structure. Candidate descriptors may include:

- Molecular weight
- Number of hydrogen-bond donors
- Number of hydrogen-bond acceptors
- Topological polar surface area
- LogP
- Rotatable bond count
- Ring count
- Heavy atom count
- Fraction of sp3-hybridised carbons

The final descriptor list and any excluded or constant features will be recorded in the code and experiment report.

These descriptors are a compact baseline representation. They do not capture every aspect of molecular structure and should not be treated as a complete chemical representation.

## 5. Experimental design and data splitting

A reliable evaluation requires separating model development from final testing.

The planned protocol is:

- Create training, validation, and test partitions using a documented molecular scaffold-based split where feasible.
- Keep the test partition fixed and untouched during model selection and active-learning development.
- Use only the training partition as the source of initially labelled and simulated unlabelled examples.
- Use validation data for model and hyperparameter decisions where required.
- Fit preprocessing steps on the relevant training data only, then apply the fitted transformations to validation and test data.
- Record split seeds and dataset identifiers so that results can be reproduced.

A scaffold split is intended to provide a more challenging test of generalisation across molecular structures than a purely random split. The exact split implementation and any limitations will be documented.

## 6. Models and baselines

The project will begin with simple baselines before adding uncertainty-aware methods.

### Baseline models

1. **Mean predictor**  
   Predicts the mean target value from the training data. This provides a simple reference point.

2. **Random Forest Regressor**  
   A tree-ensemble baseline that can model non-linear relationships between molecular descriptors and solubility.

3. **Optional gradient-boosting baseline**  
   XGBoost or another gradient-boosting implementation may be added if the environment and project scope allow. It will be included only if it can be evaluated consistently and documented.

### Uncertainty-aware model

4. **Gaussian Process Regression (GPR)**  
   A Gaussian Process model will be explored because it provides both a predictive mean and a predictive standard deviation under its modelling assumptions.

   The implementation will start with `sklearn.gaussian_process.GaussianProcessRegressor`. Kernel choice, feature scaling, computational constraints, and any approximation decisions will be documented.

A predicted standard deviation is not automatically a well-calibrated measure of real-world uncertainty. The project will evaluate uncertainty quality rather than assuming that the model's uncertainty estimates are reliable.

## 7. Simulated active-learning workflow

The active-learning experiment will use labels already present in the ESOL dataset to simulate an iterative measurement process.

### Workflow

1. Divide the training partition into an initial labelled set and an unlabelled pool.
2. Train the selected model using the current labelled set.
3. Predict target values for the unlabelled pool.
4. For uncertainty-based acquisition, calculate the model's predictive uncertainty for pool examples.
5. Select a batch of examples according to the acquisition strategy.
6. Reveal the selected examples' existing dataset labels, simulating the arrival of new measurements.
7. Add those examples to the labelled set and remove them from the pool.
8. Retrain or update the model.
9. Repeat until the labelling budget is reached.
10. Evaluate the model at each round on the same held-out test set.

### Acquisition strategies

The main comparison will be:

- **Random sampling:** select the next batch randomly from the unlabelled pool.
- **Uncertainty sampling:** select examples with the highest predictive uncertainty.

If time and implementation quality permit, an additional acquisition strategy such as an upper-confidence-bound-style criterion may be explored. Any additional strategy will be described precisely rather than grouped under a generic “active learning” label.

### Fair comparison

To make the comparison meaningful:

- Random and uncertainty-based strategies will use the same initial labelled set for each seed.
- Both strategies will receive the same number of labels at each acquisition round.
- The test set will remain unchanged and will not be used for acquisition.
- Experiments will be repeated across multiple seeds where practical.
- Results will report variation across runs, not only the best run.

Because the dataset already contains all labels, this is an offline simulation of active learning. It is not a prospective laboratory loop.

## 8. Evaluation

### Predictive performance

The primary regression metrics will be:

- **MAE:** mean absolute error.
- **RMSE:** root mean squared error.
- **R²:** coefficient of determination.

Metrics will be reported on the held-out test set. The report will also show performance as the labelled-data budget increases.

### Uncertainty evaluation

Where predictive intervals or standard deviations are available, the project will investigate:

- Whether larger predicted uncertainty is associated with larger absolute prediction errors.
- Empirical coverage of predictive intervals at selected nominal levels.
- Average interval width, considered together with coverage.
- Whether uncertainty estimates are useful for ranking examples by likely prediction difficulty.

Coverage and interval width must be interpreted together: very wide intervals can achieve high coverage while providing little useful information.

### Active-learning evaluation

The central comparison will be a learning curve showing test-set performance against the number of labelled training examples.

The analysis will compare:

- Random acquisition
- Uncertainty-based acquisition
- The same model and evaluation protocol under both strategies

The report will state whether uncertainty-based selection improves performance consistently, provides no clear benefit, or performs worse. Negative or inconclusive results will be reported honestly.

## 9. Reproducibility and implementation

The implementation will aim to be straightforward to run and inspect.

Planned practices:

- Fixed and recorded random seeds.
- Clear separation of data preparation, feature generation, training, acquisition, and evaluation.
- Configuration of key experiment settings.
- Saved metrics and experiment metadata.
- Unit tests for important data and acquisition functions.
- A command-line entry point for running the main experiment.
- Documentation of software versions and hardware constraints.

### Planned tools

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Molecular parsing and descriptors | RDKit |
| Machine learning | Scikit-learn |
| Modelling | Random Forest, Gaussian Process Regression |
| Visualisation | Matplotlib |
| Testing | pytest |
| Development assistance | Claude Code |

Claude Code may be used during implementation, but experiment design, code review, validation, and interpretation of results remain the responsibility of the project author.

## 10. Proposed repository structure

The structure may change as implementation develops.

```text
molecular-active-learning/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── reports/
│   └── figures/
├── src/
│   └── molecular_al/
│       ├── data.py
│       ├── features.py
│       ├── splits.py
│       ├── models.py
│       ├── uncertainty.py
│       ├── acquisition.py
│       ├── active_learning.py
│       └── evaluation.py
├── scripts/
│   ├── prepare_data.py
│   ├── train_baselines.py
│   └── run_active_learning.py
└── tests/
    ├── test_data.py
    ├── test_features.py
    └── test_acquisition.py
```

## 11. Planned milestones

- [x] Download and inspect the ESOL dataset; document its source and target definition.
- [x] Implement SMILES validation, canonicalisation, and duplicate checks.
- [x] Generate RDKit descriptors and validate the feature matrix.
- [x] Implement and document the train/validation/test split.
- [x] Establish the mean and Random Forest baselines.
- [x] Implement Gaussian Process Regression and inspect predictive uncertainty.
- [x] Implement random and uncertainty-based acquisition strategies.
- [x] Run repeated active-learning simulations with matched label budgets.
- [x] Evaluate predictive performance and uncertainty quality.
- [x] Add tests, experiment configurations, and reproducibility instructions.
- [x] Write a results report, including limitations and inconclusive findings.

Until these steps have been completed, this README describes the planned work rather than completed results.

## 12. Limitations and scope

This project has important limitations:

1. **Different scientific domain:** ESOL concerns aqueous molecular solubility. It is not a cryopreservation or vitrification dataset.
2. **No experimental loop:** labels are revealed from an existing public dataset. No new laboratory measurements or high-throughput assays are performed.
3. **Limited property coverage:** the project does not predict vitrification concentration (Cv), viscosity, toxicity, mixture behaviour, or cryopreservation performance.
4. **Representation limits:** a compact descriptor set may omit structural information relevant to the target.
5. **Uncertainty limitations:** Gaussian Process uncertainty depends on the model, kernel, data, and assumptions; calibration must be checked empirically.
6. **Benchmark limits:** results on one public dataset do not establish performance on another scientific domain or on proprietary experimental data.

## 13. Relevance to experimental machine learning

The methods explored here are transferable in principle to settings where labels are expensive:

- Establishing simple, transparent baselines.
- Maintaining strict train/validation/test separation.
- Tracking data quality and feature-generation failures.
- Comparing model predictions with uncertainty estimates.
- Selecting candidate measurements under a fixed data budget.
- Evaluating whether a selection strategy improves learning over random sampling.
- Reporting limitations and negative results clearly.

However, transfer to experimental formulation work would require relevant domain data, suitable molecular and mixture representations, and validation with the actual experimental workflow.

## 14. References and resources

- [MoleculeNet](https://moleculenet.org/) — benchmark collection and resources for molecular machine learning.
- [RDKit documentation](https://www.rdkit.org/docs/) — cheminformatics and molecular descriptor generation.
- [Scikit-learn Gaussian Process documentation](https://scikit-learn.org/stable/modules/gaussian_process.html) — Gaussian Process regression and predictive uncertainty.
- [Scikit-learn model evaluation documentation](https://scikit-learn.org/stable/modules/model_evaluation.html) — regression evaluation metrics.

---

## Status note

The implementation is complete and has been run. Full results, including split
sizes, metrics, learning curves, the uncertainty analysis, and the limitations,
are in [reports/RESULTS.md](reports/RESULTS.md).

Headline findings, on a scaffold split with zero train/test scaffold overlap:

- Random forest reaches test RMSE 1.059 (R² 0.737); the Gaussian process
  reaches 1.149 (R² 0.690). The GPR is used for active learning despite the
  worse point accuracy, because its uncertainty is the usable one.
- GPR interval coverage is 0.692 at nominal 68% and 0.929 at nominal 95%, with
  test RMSE rising monotonically across all five uncertainty quintiles. The
  random forest's ensemble spread is overconfident (0.576 / 0.848) and
  non-monotonic.
- Uncertainty sampling beats random acquisition at every round from 75 labels
  onward, by roughly one baseline standard deviation. It reaches RMSE 0.942 with
  175 labels; random never drops below 1.090 even with 450.
- Seed-to-seed variance is around six times tighter under uncertainty sampling.
- Uncertainty sampling degrades after ~175 labels (0.942 → 1.033 at 450),
  consistent with the known outlier-enrichment failure mode. Reported as found.

The effects are modest, and the degradation in the last point is of similar
magnitude to the improvement in the third. Both are described as such in the
results rather than rounded into a cleaner story.
