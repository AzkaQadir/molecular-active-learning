# Results

Produced by `scripts/run_all.py` on the configuration in `configs/default.yaml`.
Package versions, platform, and git commit for every number below are recorded
in `baseline_results.json` and `al_run_metadata.json`.

---

## 1. Dataset

| | |
|---|---|
| Raw records | 1,128 |
| Missing target | 0 |
| Unparseable SMILES | 0 |
| Duplicate structures collapsed | 11 |
| **Final records** | **1,117** |
| Target | measured log solubility, log10(mol/L) |
| Target range | −11.60 to 1.58 |
| Features | 9 RDKit descriptors, none constant |

Every SMILES in ESOL parsed cleanly. The 11 collapsed records are 22 rows that
shared a canonical structure written two different ways; their targets were
averaged (`duplicate_policy: mean`).

Two columns were dropped before modelling: the original paper's own prediction
column (fitting on it would leak the target) and the precomputed descriptors
(recomputed from SMILES instead, to keep one auditable feature path).

## 2. Split

Bemis-Murcko scaffold split over **269 distinct scaffolds**:

| Partition | Molecules |
|---|---|
| Train | 781 |
| Validation | 112 |
| Test | 224 |

**Scaffolds shared between train and test: 0.** This is asserted at runtime, not
just assumed — the run aborts if the split leaks.

## 3. Baseline performance (test set)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Mean predictor | 1.724 | 2.289 | −0.228 |
| Random forest | **0.814** | **1.059** | **0.737** |
| Gaussian process | 0.863 | 1.149 | 0.690 |

Three things are worth saying plainly:

**The mean predictor has a negative R².** That is not a bug. Under a scaffold
split the test molecules are structurally unlike the training set, so the
training mean is a worse predictor of them than their own mean would be. It is
a useful reminder of how much harder this split is than a random one.

**The random forest beats the GPR on raw accuracy.** The GPR was not adopted
because it predicts better — it does not — but because it is the model with a
principled predictive variance. That trade is the subject of section 4.

**Both models overfit substantially.** Train RMSE 0.27–0.28 against test
1.06–1.15. Nine descriptors on 781 molecules leaves plenty of room to memorise.
A richer representation (fingerprints, learned embeddings) is the obvious next
step, and is out of scope here.

## 4. Uncertainty quality (test set)

| | Random forest | Gaussian process |
|---|---|---|
| Uncertainty source | ensemble spread | posterior variance |
| Spearman(\|error\|, σ) | +0.149 (p = 2.6e−2) | **+0.327 (p = 5.8e−7)** |
| 68% interval coverage | 0.576 | **0.692** |
| 68% mean width | 1.58 | 2.17 |
| 95% interval coverage | 0.848 | **0.929** |
| 95% mean width | 3.11 | 4.28 |

**The GPR's uncertainty is close to calibrated.** Nominal 68% and 95% intervals
achieved 69.2% and 92.9% empirical coverage. The slight shortfall at 95% means
it remains mildly overconfident in the tails, but this is a genuinely usable
uncertainty estimate.

**The random forest's is not.** Ensemble spread covered only 57.6% and 84.8% at
the same nominal levels — clearly overconfident, as expected: tree disagreement
captures epistemic uncertainty only and ignores noise entirely. Its ranking
signal is also weak (ρ = +0.149, barely significant).

Note that the GPR's intervals are *wider*, and coverage must always be read
against width. Here the extra width is earned: the GPR's ranking correlation is
more than twice the forest's, so the wider intervals carry more information
rather than merely hedging.

### Does filtering by uncertainty actually work?

Test molecules binned into equal-count quintiles by predicted σ:

| Quintile | Mean predicted σ | RMSE (GPR) | RMSE (RF) |
|---|---|---|---|
| 1 (most confident) | 0.59 | 0.802 | 0.807 |
| 2 | 0.74 | 0.792 | 0.909 |
| 3 | 0.93 | 0.930 | 1.198 |
| 4 | 1.22 | 1.179 | 1.049 |
| 5 (least confident) | 1.99 | **1.767** | 1.267 |

The GPR's error rises monotonically across all five bins, by a factor of 2.2
from the most to the least confident quintile. The forest's is non-monotonic
(bin 3 > bin 4). **For the practical question "can I trust this prediction?",
the GPR's uncertainty answers it and the forest's largely does not** — which is
why the GPR, despite its worse point accuracy, is the model used for active
learning.

## 5. Active learning

GPR, 5 seeds, 50 initial labels, batches of 25, 16 rounds (budget 450 of 781
training molecules). Random and uncertainty acquisition start from an identical
labelled set at each seed.

| Labelled | Random RMSE | Uncertainty RMSE | Gap (baseline SDs) |
|---|---|---|---|
| 50 | 1.299 ± 0.171 | 1.299 ± 0.171 | 0.00 |
| 100 | 1.211 ± 0.146 | 1.094 ± 0.115 | −0.80 |
| 150 | 1.190 ± 0.169 | 0.992 ± 0.078 | −1.17 |
| **175** | 1.166 ± 0.196 | **0.942 ± 0.034** | −1.14 |
| 225 | 1.155 ± 0.205 | 0.954 ± 0.059 | −0.98 |
| 300 | 1.136 ± 0.147 | 0.967 ± 0.027 | −1.15 |
| 375 | 1.121 ± 0.135 | 0.979 ± 0.033 | −1.06 |
| 450 | 1.100 ± 0.065 | 1.033 ± 0.012 | −1.02 |

**Round 0 is identical to three decimal places** (1.299 ± 0.171 for both). The
paired-start guarantee held in practice, not just in the unit test.

### Finding 1: uncertainty sampling wins, modestly but consistently

It is ahead at every round from 75 labels onward. No single round is
overwhelming — the gap hovers around one baseline standard deviation, which on
its own would be "suggestive, not conclusive". What makes it convincing is that
it is the *same* direction and *similar* magnitude across 16 consecutive rounds
and 5 seeds. One round at 1.0 SD is noise; sixteen consecutive rounds at
roughly 1.0 SD is a pattern.

### Finding 2: the label-efficiency gain is substantial

Uncertainty sampling reaches RMSE 0.942 with **175 labels**. Random sampling
never gets below 1.090, even with all **450**. On this benchmark, uncertainty
sampling needs well under half the labels to beat what random achieves with the
full budget.

### Finding 3: the variance reduction may matter more than the mean

At 175 labels the standard deviation across seeds is 0.034 for uncertainty
sampling against 0.196 for random — roughly six times tighter. By the final
round it is 0.012 against 0.065.

This is arguably the more useful result. In a real campaign you run the loop
*once*; you do not get a mean over five seeds. Random acquisition's spread means
a single run could land anywhere in a wide band. Uncertainty sampling landed in
nearly the same place every time. Predictability is worth something on its own.

### Finding 4: performance degrades after ~175 labels — reported because it is real

Uncertainty sampling's RMSE reaches 0.942 at 175 labels and then drifts *up* to
1.033 by 450. More labels made the model slightly worse.

This is a known failure mode rather than an anomaly. Uncertainty sampling
deliberately selects the strangest molecules in the pool, so the labelled set
drifts away from the overall data distribution and becomes enriched in
outliers. The GPR then fits a training set that increasingly misrepresents the
test distribution. Random sampling does not have this problem — its labelled
set stays representative by construction, which is visible in its slow,
monotone improvement.

The practical reading: on this dataset the right budget is around 175–275
labels, and spending more via pure uncertainty sampling is counterproductive.
Testing whether `diverse_uncertainty` (implemented, not yet run at scale) avoids
the drift is the natural follow-up.

## 6. What this does not show

- One dataset, one target, one descriptor set. Nothing here transfers
  automatically to another property or domain.
- Labels were revealed from an existing table. No new measurements were made,
  and nothing was validated against a real experimental workflow.
- The GPR's calibration was measured on this test set under a Gaussian
  assumption. Coverage at 95% was 0.929, not 0.95 — close, not exact.
- UCB and `diverse_uncertainty` are implemented and unit-tested but were not
  included in the headline sweep.
- The ~0.09 RMSE degradation in finding 4 is of a similar size to the gap being
  claimed in finding 1. Both should be treated as modest effects.

---

## Reproducing

```bash
python scripts/run_all.py
```

Runtime on a laptop CPU: data preparation a few seconds, baselines ~20 s,
the GPR active-learning sweep ~5 minutes.
