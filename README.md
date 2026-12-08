# Nonparametric Competing Risks with a Missing Cause of Death: EM, Genome-Wide Screening and Machine Learning in TCGA

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))

**Compute:** CU Boulder Alpine (RMACC), NVIDIA A100 GPU slice and 64-core CPU nodes · **Languages:** Python (NumPy, JAX) and R 4.4 · **Seed:** 100

---

## Contents

1. [Summary](#summary)
2. [Why this study](#why-this-study)
3. [Research questions](#research-questions)
4. [Main findings](#main-findings)
5. [Data](#data)
6. [Methods](#methods)
7. [Results: TCGA](#results-tcga)
8. [Results: simulation study](#results-simulation-study)
9. [Results: machine learning](#results-machine-learning)
10. [Computation: GPU versus CPU](#computation-gpu-versus-cpu)
11. [Interpretation](#interpretation)
12. [Limitations](#limitations)
13. [Reproducing the study](#reproducing-the-study)
14. [Repository layout](#repository-layout)
15. [How to cite](#how-to-cite)
16. [References](#references)
17. [Data use](#data-use)

---

## Summary

Cancer survival studies record whether each patient died, but often not **what they died of**. In The Cancer Genome Atlas (TCGA), the cause is unknown for 12–24% of deaths in the three cancers studied here. Patients with these cancers are also older and often smokers or heavy drinkers, so many die of something other than the cancer. The usual shortcuts treat unknown-cause deaths as censored, drop those patients, or count every death as a cancer death. Each one biases the answer.

This project develops and tests a **strictly nonparametric** method for this problem:

- **Cancer death rate:** estimated freely over time, with no assumed shape and no proportional-hazards model.
- **Deaths from other causes:** anchored to the US population life table for each patient's age, sex and calendar year. A time-varying multiplier ρ(t), also estimated freely, measures how far these patients' other-cause mortality sits above or below the general population.
- **Unknown causes:** a self-consistency EM algorithm shares each unknown-cause death between "cancer" and "other". The share depends on the cancer death rate at that time compared with the patient's own expected mortality from other causes.
- **Genes:** a stage-stratified rank score screen tests all ~17,000 expressed genes. Its p-values come from the exact permutation distribution, so the false discovery rate is controlled whichever way unknown causes are handled. The EM changes only how much real signal the screen can find.
- **Prediction:** competing-risks random survival forests are trained on causes filled in by EM multiple imputation.

The method was tested in a **27,000-dataset simulation study** run on a GPU, then applied to lung squamous cell carcinoma (LUSC), lung adenocarcinoma (LUAD) and head and neck squamous cell carcinoma (HNSC).

**Censoring unknown causes understates the risk of dying from the cancer, in simulation and in all three cancers; the EM removes the bias. These patients die of other causes 2 to 3.5 times as often as the general population of the same age. The EM finds up to three times as many prognostic genes as censoring, at the same false discovery rate.**

![Cumulative incidence of cancer death under four ways of handling unknown causes](results/figures/fig1_cif_curves.png)

---

## Why this study

- **Unknown causes of death are common.** Death certificates and follow-up records often lack a cause. In TCGA the cancer-specific endpoint (disease-specific survival) is missing for 0–37% of deaths depending on the cancer type (`results/summary_by_cancer.txt`).
- **The shortcuts are biased in predictable directions.** Censoring unknown-cause deaths removes real cancer deaths, so cancer mortality is understated. Counting them all as cancer deaths overstates it. Dropping the patients removes the sickest, who died earliest.
- **Not every death in a cancer cohort is from the cancer.** Deaths from old age, heart disease or lung disease have nothing to do with the tumour's genes. A gene analysis that mixes them in loses power, and a risk estimate that ignores them is wrong.
- **Existing methods for missing causes mostly assume proportional hazards** (Goetghebeur & Ryan, 1995; Lu & Tsiatis, 2001). A nonparametric approach avoids that assumption, which matters when hazards change shape after diagnosis.
- **High-dimensional screening needs validity that does not hinge on the missing-data model.** With ~17,000 genes and ~500 patients, a test whose error control depends on a correct model for the missing causes would be hard to trust.

---

## Research questions

1. Can a nonparametric EM, anchored to population life tables, recover the cancer-specific cumulative incidence when causes of death are partly missing?
2. How much do the usual shortcuts (censor, drop, count as cancer) bias the risk of dying from the cancer, and do their confidence intervals still cover the truth?
3. How much higher is other-cause mortality in these patients than in the general population, and how does it change after diagnosis?
4. Does the EM improve the power of a genome-wide screen for genes linked to cancer death, while keeping the false discovery rate at its target?
5. How sensitive are the results to causes that are missing *not* at random?
6. Do random survival forests trained on EM-imputed causes predict cancer death better, and are they better calibrated, than forests trained with the shortcuts?
7. How much faster is the GPU implementation than a fully used CPU node?

---

## Main findings

1. **The EM is unbiased; censoring is not.** Across 27,000 simulated datasets with causes missing at random, the EM's bias in the 5-year cancer death risk was at most 0.002, and its 95% intervals covered the truth 93–95% of the time. Censoring unknown causes was biased by −0.03 to −0.16, and with ~40% of causes unknown its intervals almost never covered the truth.
2. **The same pattern appears in TCGA.** Censoring understates the 5-year risk of cancer death by 6.1 percentage points in LUSC (30.4% vs 24.3%), 5.6 in LUAD and 3.3 in HNSC. The gap grows with the share of unknown causes.
3. **Other-cause mortality is far above the general population.** In the first two years after diagnosis, LUSC patients die of non-cancer causes 3.5 times as often as people of the same age, sex and year; HNSC 3.1 times; LUAD 1.9 times. In LUSC the life table predicts 38 natural deaths; the EM estimates 91 deaths from other causes.
4. **The false discovery rate is controlled for every method**, including when causes are missing not at random (0.081–0.098 against a 0.10 target), because the gene test is a permutation test.
5. **The EM finds far more real genes.** In simulation it recovered 88–97% of the power available with true causes; censoring recovered as little as 30%. In LUAD the EM found 616 genes at a 10% false discovery rate against 183 with censoring, led by a coherent cell-division signature (PLK1, CCNA2, ANLN, PRC1, KIF14, ECT2).
6. **Missing not at random:** if cancer deaths are twice as likely as other deaths to lack a cause, the plain EM is biased by −0.048 (censoring: −0.218). The sensitivity analysis set to the right value removes the bias. In TCGA the 5-year risk moves by 4–8 points across the sensitivity range, so this assumption should always be reported.
7. **Prediction:** in simulation, forests trained on EM-imputed causes kept most of the accuracy available with true causes (IPA 0.046–0.052 against 0.056–0.057) and were well calibrated. Forests trained with censored causes underpredicted cancer death by 15–47%. In TCGA no forest beat a constant average-risk prediction at 3 or 5 years (an honest null), but the calibration pattern was the same: censoring underpredicted by 11–31%, the EM by 2–9%.
8. **GPU:** the full simulation study took about 15 minutes on one A100 slice, against 6.5 hours on a fully used 64-core CPU node and 93 hours on one core (15–30× and 220–450× faster).

---

## Data

All data are open access from the NCI Genomic Data Commons; see [`data/README.md`](data/README.md) for file ids, checksums and derived variables.

| Source | Use |
|---|---|
| TCGA Pan-Cancer Clinical Data Resource (Liu et al., 2018) | survival time, death, cause of death (`DSS`), age, sex, year of diagnosis, stage |
| PanCanAtlas batch-corrected RNA-seq | 20,531 genes, primary tumours |
| PanCanAtlas sample quality annotations | removal of flagged aliquots |
| US population life table (`survival::survexp.us`) | expected death rate by age, sex and calendar year |

**Choice of cancers.** Of 32 TCGA cancer types, LUSC has the largest share of deaths with an unknown cause (24%) and the largest share of known deaths from other causes among the larger cancers (47%), with a median age of 68. LUAD and HNSC serve as replications. Cancers with very few deaths (THCA, PRAD, READ) or almost no other-cause deaths (OV, GBM, LGG) were set aside because there is little to separate.

| Cancer | Patients analysed | Deaths | Cancer | Other cause | Unknown cause | Median age | Expressed genes |
|---|---|---|---|---|---|---|---|
| LUSC | 474 | 203 | 82 | 72 | 49 (24%) | 68 | 17,096 |
| LUAD | 487 | 177 | 107 | 35 | 35 (20%) | 66 | 16,911 |
| HNSC | 513 | 216 | 128 | 63 | 25 (12%) | 61 | 16,760 |

Median follow-up is 1.8 years in all three.

---

## Methods

### Model

Time since diagnosis is divided into half-year intervals up to 10 years, plus one interval beyond. Within each interval *k*:

- **Cancer death hazard** λ₁ₖ is unrestricted (one free value per interval). As the grid is refined this is the usual nonparametric hazard estimator.
- **Other-cause hazard** for patient *i* is ρₖ · h_pop,i(t), where h_pop,i(t) is the US life-table death rate for the patient's attained age, sex and calendar year at time *t*, and ρₖ is unrestricted. ρ = 1 means the patients die of other causes at the population rate.

This anchoring is what lets the method separate "dying of the cancer" from "dying of old age or other illness". It is the same population-mortality idea used in relative survival (Pohar Perme et al., 2012), here combined with an estimated multiplier, so the life table sets the shape of other-cause mortality by age but not its level.

### EM for unknown causes

Causes are assumed missing at random given time of death, age, sex and year (and stage, where used). For a death of unknown cause at time *Tᵢ*, the E-step computes the probability that it was a cancer death:

qᵢ = λ₁(Tᵢ) / [λ₁(Tᵢ) + ρ(Tᵢ) · h_pop,i(Tᵢ)].

The M-step updates each hazard as (known deaths + expected deaths from the unknowns) divided by person-time (cancer) or by expected population deaths (other causes). This is a self-consistency algorithm (Efron, 1967) and an EM algorithm (Dempster, Laird & Rubin, 1977), so the observed-data likelihood never decreases. It is the life-table-anchored analogue of the piecewise-constant EM of Craiu and Duchesne (2004) for masked causes of failure.

### Cumulative incidence and confidence intervals

The 5-year cancer-specific cumulative incidence is the Aalen–Johansen estimator (Aalen & Johansen, 1978) evaluated with the fitted piecewise-constant hazards. Intervals are percentile bootstrap intervals: 1,000 patient resamples in TCGA, and 200 Poisson-weight resamples per dataset and method in the simulation.

### Genome-wide screen

For each gene, the patients' expression values are ranked, centred and scaled to unit length. The score is

U_g = Σᵢ R_gi (oᵢ − eᵢ),

where oᵢ is the cancer event indicator (qᵢ for an unknown-cause death) and eᵢ is the expected number of cancer events under a **stage-stratified** fit (separate λ₁ for early and late stage). This is a rank (log-rank-type) score adjusted for stage.

**Validity.** The residuals oᵢ − eᵢ are computed without using the gene. If a gene's expression is unrelated to the outcome within stage, its ranks are exchangeable within stage, and the exact within-stage permutation mean and variance of U_g are known in closed form. The z-score uses those exact moments. This makes the test valid **whatever model is used for the missing causes**: censoring, dropping, the EM and so on are all valid tests. They differ only in power, and the simulation confirms this. P-values were checked against 200,000 Monte Carlo permutations for the top 100 genes in each cancer; the largest disagreement was a factor of 4 for p-values near the 5×10⁻⁶ resolution limit, and the median log10 ratio was −0.03 to 0.00. The Benjamini–Hochberg procedure (1995) gives the 10% false discovery rate threshold. It controls the FDR under independence or positive dependence among the test statistics.

### Sensitivity to missing not at random

Parameter δ multiplies the odds that an unknown-cause death was a cancer death: qᵢ = δλ₁ / (δλ₁ + ρh_pop). δ = 1 is missing at random; δ = 2 means cancer deaths are twice as likely as other deaths to lack a recorded cause. TCGA results are reported for δ = 0.25, 0.5, 1, 2 and 4.

### Machine learning

Competing-risks random survival forests (Ishwaran et al., 2014; `randomForestSRC`, 300 trees, node size 15, log-rank competing-risks splitting) predict each patient's 3- and 5-year risk of cancer death.

- **Inputs:** age, sex, stage and the top 50 genes from the rank screen. The screen is run **inside each training fold**, so test patients never influence gene choice.
- **Training causes:** handled six ways:
  - EM multiple imputation (proposed): 10 imputations, each drawn from an EM refitted on a bootstrap sample of the training data; one forest per imputation, predictions averaged;
  - unknown censored;
  - unknown dropped;
  - unknown counted as cancer;
  - true causes (simulation only);
  - clinical variables only, with EM imputation.
- **Validation:** TCGA uses 5-fold cross-validation repeated 5 times (25 splits per cancer). The simulation uses 20 datasets per scenario (n = 1,000, 70/30 split).
- **Metrics:**
  - the competing-risks C-index (Wolbers et al., 2009);
  - the Brier score with inverse-probability-of-censoring weights (Graf et al., 1999);
  - the index of prediction accuracy (IPA; Kattan & Gerds, 2018), where IPA > 0 means better than predicting the average risk for everyone;
  - calibration as observed/expected risk and calibration slope.

  In TCGA, test patients with an unknown cause are scored over 10 EM draws of their cause.

### Simulation design

Each dataset simulates patients with age ~ N(64, 10), half female, diagnosed 2000–2012 and 30% late stage. Each patient has 2,000 genes:

- 20 genes change the **cancer** hazard (×1.6 or ×1/1.6 when above 0);
- 20 change **only the other-cause** hazard;
- 1,960 have no effect.

The cancer hazard is 0.22/year for two years and 0.09/year after, ×2.2 for late stage. The other-cause hazard is ρ(t) × the US life table. Censoring is uniform over 1–10 years.

The full factorial design has 3 × 3 × 3 × 2 = **54 settings × 500 datasets**:

| Factor | Levels |
|---|---|
| Patients per dataset (n) | 300, 600, 1,000 |
| Share of deaths with unknown cause | ~10%, ~25%, ~40% (rising with time and age) |
| Missingness mechanism | missing at random; cancer deaths half as likely (δ = 0.5) or twice as likely (δ = 2) to lack a cause |
| Other-cause mortality | the life table (ρ = 1); 3× for two years then 1.5× |

The true 5-year incidence comes from 400,000 simulated patients without censoring.

All of it (simulation, six methods, 200 bootstrap refits each and the 2,000-gene screen) runs as one JAX program, vectorised over datasets, on the GPU.

---

## Results: TCGA

Full reports: `results/tcga/<CANCER>/report.txt`.

### Five-year risk of dying from the cancer

| Cancer | EM (proposed) | Unknown → censored | Unknown dropped | Unknown → cancer |
|---|---|---|---|---|
| LUSC | **0.304** (0.241, 0.368) | 0.243 (0.193, 0.297) | 0.269 (0.213, 0.331) | 0.353 (0.296, 0.414) |
| LUAD | **0.443** (0.376, 0.515) | 0.387 (0.321, 0.459) | 0.412 (0.342, 0.488) | 0.471 (0.405, 0.545) |
| HNSC | **0.369** (0.315, 0.430) | 0.336 (0.283, 0.396) | 0.346 (0.291, 0.407) | 0.383 (0.329, 0.444) |

95% bootstrap intervals, 1,000 resamples. On average the EM attributed 61% (LUSC), 72% (LUAD) and 66% (HNSC) of unknown-cause deaths to the cancer, with individual shares ranging from 0.00–0.11 up to 0.97–1.00.

### Deaths from other causes relative to the US population (ρ)

| Cancer | Years 0–2 | Years 2–5 | Years 5+ | Life-table expected deaths | Estimated other-cause deaths |
|---|---|---|---|---|---|
| LUSC | **3.47** (2.51, 4.49) | 1.48 (0.85, 2.35) | 1.60 (0.76, 3.06) | 37.9 | 91.1 |
| LUAD | **1.94** (1.22, 2.75) | 1.85 (0.92, 2.89) | 0.46 (0.00, 1.79) | 26.8 | 44.9 |
| HNSC | **3.12** (2.25, 4.16) | 2.11 (1.09, 3.34) | 3.62 (1.99, 6.31) | 24.7 | 71.6 |

![Other-cause mortality relative to the life table, by year after diagnosis](results/figures/fig2_rho.png)

The yearly estimates in the figure have wide intervals. The pattern is clearer than any single bar: excess non-cancer mortality is largest early after diagnosis in LUSC, and stays high throughout in HNSC.

### Genome-wide screen (10% false discovery rate)

| Cancer | Genes | EM (proposed) | Unknown → censored | Unknown dropped | Unknown → cancer |
|---|---|---|---|---|---|
| LUSC | 17,096 | 0 | 11 | 10 | 0 |
| LUAD | 16,911 | **616** | 183 (176 shared with EM) | 260 (252 shared) | 409 (394 shared) |
| HNSC | 16,760 | **1,010** | 1,002 (806 shared) | 1,188 (909 shared) | 740 (711 shared) |

![LUAD gene screen: EM versus censored z-scores](results/figures/fig4_luad_screen.png)

- **LUAD.** The EM finds 3.4 times as many genes as censoring, and 176 of censoring's 183 are among them. The top genes are cell-division and mitosis genes (PLK1, CCNA2, ANLN, PRC1, KIF14, ECT2, OIP5), with higher expression linked to more cancer deaths, plus DKK1 (Wnt pathway). This is a well-known poor-prognosis signal in lung adenocarcinoma.
- **HNSC.** All methods find about 1,000 genes; with only 12% unknown causes, the EM matters less. The top genes include B-cell markers (CD19, MS4A1, BLK, FCRL1), with higher expression linked to fewer cancer deaths. This is consistent with the better outcomes of immune-rich tumours, many of them HPV-positive.
- **LUSC.** No gene passes with the EM; the best p-value is 7×10⁻⁵, while about 6×10⁻⁶ would be needed. Censoring and dropping report 10–11 genes. Because every version is a valid permutation test, these are not necessarily false, but the evidence for them disappears once unknown deaths are counted. LUSC has the fewest known cancer deaths (82) and a known weak expression signal.

Top genes with permutation p-values: `results/tcga/<CANCER>/top_genes_EM.csv`; all genes: `genes_EM.csv`, `genes_CENSOR.csv`.

### Sensitivity to causes missing not at random

| δ | LUSC 5-yr risk | LUAD 5-yr risk | LUAD genes (shared with δ = 1) | HNSC 5-yr risk | HNSC genes (shared) |
|---|---|---|---|---|---|
| 0.25 | 0.254 | 0.406 | 557 (481) | 0.353 | 1,007 (914) |
| 0.5 | 0.277 | 0.427 | 783 (582) | 0.362 | 941 (909) |
| **1 (MAR)** | **0.304** | **0.443** | **616** | **0.369** | **1,010** |
| 2 | 0.324 | 0.455 | 578 (565) | 0.374 | 1,023 (959) |
| 4 | 0.337 | 0.462 | 427 (422) | 0.378 | 1,000 (904) |

The risk estimates move by 2.5–8 percentage points across a 16-fold range of δ. In every case the censored estimate (0.243, 0.387, 0.336) lies below even the δ = 0.25 value. The core of the gene lists is stable: 12–20 of the top 20 genes are shared with the MAR analysis.

---

## Results: simulation study

54 settings × 500 datasets. Full table: `results/simulation/sim_summary.csv`; per-dataset results: `results/simulation/settings/`.

![Simulation study: bias, coverage, power and false discovery rate](results/figures/fig3_simulation.png)

### Bias of the 5-year risk (missing at random)

| Unknown share | True causes | EM | Censored | Dropped | Counted as cancer |
|---|---|---|---|---|---|
| ~10% | 0.000–0.001 | 0.000–0.001 | −0.029 | −0.013 | +0.015 |
| ~25% | 0.000–0.001 | 0.000–0.001 | −0.079 | −0.039 | +0.033 |
| ~40% | 0.000–0.001 | 0.000–0.002 | −0.160 | −0.089 | +0.057 |

Ranges are across n = 300, 600 and 1,000. The bias of the shortcuts does not shrink with sample size.

### Coverage of 95% confidence intervals (n = 1,000, missing at random)

| Unknown share | True causes | EM | Censored | Dropped | Counted as cancer |
|---|---|---|---|---|---|
| ~10% | 0.938 | 0.936 | 0.603 | 0.883 | 0.832 |
| ~25% | 0.933 | 0.947 | 0.014 | 0.424 | 0.495 |
| ~40% | 0.948 | 0.929 | 0.000 | 0.024 | 0.155 |

### Power of the gene screen (share of the 20 cancer genes found, n = 1,000, missing at random)

| Unknown share | True causes | EM | Censored | Dropped | Counted as cancer |
|---|---|---|---|---|---|
| ~10% | 0.512 | 0.495 | 0.436 | 0.463 | 0.488 |
| ~25% | 0.516 | 0.481 | 0.312 | 0.389 | 0.465 |
| ~40% | 0.509 | 0.448 | 0.155 | 0.263 | 0.429 |

At n = 300 no method has useful power for effects of this size (≤ 0.02).

### False discovery rate (target 0.10)

| Mechanism | Other-cause mortality | True causes | EM | Censored | Dropped | Counted as cancer |
|---|---|---|---|---|---|---|
| MAR | life table | 0.098 | 0.094 | 0.093 | 0.092 | 0.096 |
| MAR | 3× then 1.5× | 0.091 | 0.095 | 0.093 | 0.092 | 0.093 |
| MNAR δ = 0.5 | life table | 0.089 | 0.087 | 0.090 | 0.089 | 0.088 |
| MNAR δ = 0.5 | 3× then 1.5× | 0.092 | 0.093 | 0.097 | 0.093 | 0.092 |
| MNAR δ = 2 | life table | 0.093 | 0.095 | 0.088 | 0.086 | 0.094 |
| MNAR δ = 2 | 3× then 1.5× | 0.092 | 0.090 | 0.090 | 0.081 | 0.087 |

### When causes are missing not at random (averaged over n, unknown share and ρ)

| Mechanism | Method | Bias | RMSE | Coverage | Power |
|---|---|---|---|---|---|
| δ = 0.5 | True causes | 0.002 | 0.023 | 0.938 | 0.227 |
| | EM (assumes MAR) | 0.017 | 0.030 | 0.847 | 0.209 |
| | EM with true δ | 0.002 | 0.024 | 0.941 | 0.211 |
| | Censored | −0.035 | 0.044 | 0.631 | 0.175 |
| | Dropped | −0.007 | 0.027 | 0.907 | 0.190 |
| δ = 2 | True causes | 0.001 | 0.023 | 0.941 | 0.226 |
| | EM (assumes MAR) | −0.048 | 0.058 | 0.580 | 0.196 |
| | EM with true δ | 0.002 | 0.025 | 0.938 | 0.202 |
| | Censored | −0.218 | 0.220 | 0.080 | 0.068 |
| | Dropped | −0.160 | 0.165 | 0.218 | 0.099 |

When δ = 0.5, dropping unknown-cause patients happens to be nearly unbiased. That follows from this particular design, not from a general property. In the harshest setting (δ = 2 with high missingness), about 75% of causes are unknown, more than in any TCGA cancer, and the plain EM's bias reaches −0.11.

**A negative check.** The 20 genes that affect only other-cause death were almost never flagged by any method (0.003–0.009 per dataset). The design meant to catch methods that confuse the two causes did not separate them, so it is reported as a null result.

---

## Results: machine learning

Full tables: `results/ml/sim/ml_summary.txt`, `results/ml/tcga/ml_summary.txt`.

![Random survival forests: accuracy in simulation and calibration in TCGA](results/figures/fig5_ml.png)

### Simulation (true causes known; 20 datasets per scenario)

| Scenario | Metric (5 years) | True causes | EM imputation | Censored | Dropped | As cancer | Clinical only |
|---|---|---|---|---|---|---|---|
| ~25% unknown, MAR | C-index | 0.635 | 0.634 | 0.617 | 0.626 | 0.627 | 0.555 |
| | IPA | 0.056 | 0.052 | 0.024 | 0.046 | 0.040 | −0.009 |
| | Observed/expected | 0.99 | 0.99 | 1.15 | 1.05 | 0.91 | 1.00 |
| ~40% unknown, MAR | C-index | 0.636 | 0.628 | 0.589 | 0.611 | 0.618 | 0.554 |
| | IPA | 0.056 | 0.048 | −0.054 | 0.021 | 0.018 | −0.012 |
| | Observed/expected | 0.99 | 1.00 | 1.37 | 1.15 | 0.87 | 0.99 |
| ~25% unknown, MNAR δ = 2 | C-index | 0.639 | 0.634 | 0.583 | 0.605 | 0.634 | 0.553 |
| | IPA | 0.057 | 0.046 | −0.085 | −0.001 | 0.042 | −0.020 |
| | Observed/expected | 0.98 | 1.07 | 1.47 | 1.23 | 0.91 | 1.07 |

Of the 50 genes each forest selected, 13.4–14.3 were among the 20 true cancer genes for the EM version, against 14.35–14.5 with true causes and 9.5–12.6 with censoring.

The calibration slope was above 1 for every method trained on genes (2.2–2.4 with true causes, 1.3–2.6 overall): the forests' risk predictions are too timid. This is a property of random forests, not of how unknown causes are handled.

### TCGA (5-fold cross-validation repeated 5 times)

| Cancer | Metric (3 years) | EM imputation | Censored | Dropped | As cancer | Clinical only |
|---|---|---|---|---|---|---|
| LUSC | C-index | 0.569 | 0.592 | 0.581 | 0.568 | 0.586 |
| | IPA | −0.019 | −0.018 | −0.026 | −0.040 | −0.016 |
| | Observed/expected | **1.04** | 1.17 | 1.08 | 0.90 | 1.03 |
| LUAD | C-index | 0.627 | 0.620 | 0.617 | 0.617 | 0.600 |
| | IPA | −0.013 | −0.016 | −0.020 | −0.019 | −0.006 |
| | Observed/expected | **1.06** | 1.19 | 1.11 | 1.00 | 1.03 |
| HNSC | C-index | 0.612 | 0.620 | 0.619 | 0.613 | 0.521 |
| | IPA | 0.006 | 0.008 | 0.007 | −0.001 | −0.050 |
| | Observed/expected | **1.02** | 1.11 | 1.09 | 0.97 | 1.02 |

Standard errors are about 0.01–0.02 for the C-index and IPA, and 0.04–0.07 for observed/expected. At 5 years, censoring underpredicts by 13–31% and the EM by 5–9%.

- **Honest null.** No forest predicts cancer death better than the average risk (IPA ≈ 0), and the ranking ability of the methods cannot be told apart. Median follow-up is 1.8 years and the expression signal for survival in TCGA is weak.
- **Calibration does separate the methods.** Training with censored causes makes the forests underpredict cancer death in every cancer. EM imputation largely removes this, as in the simulation.
- **Genes help only in HNSC** (C-index 0.61 against 0.52 with clinical variables alone).

---

## Computation: GPU versus CPU

The same JAX program was timed three ways (compile time excluded). One "replicate" is a simulated dataset analysed by all six methods, with 200 bootstrap refits each and the 2,000-gene screen.

| Patients per replicate | 1 CPU core | 64-core node (64 workers) | A100 GPU slice | GPU vs 1 core | GPU vs full node |
|---|---|---|---|---|---|
| 300 | 4.61 s | 0.305 s | 0.021 s | 223× | 15× |
| 600 | 11.05 s | 0.878 s | 0.031 s | 363× | 29× |
| 1,000 | 21.56 s | 1.421 s | 0.048 s | 451× | 30× |

**Whole simulation study (27,000 replicates):** 15 minutes on the GPU, 6.5 hours on the full node, 93 hours on one core.

![Seconds per simulation replicate](results/figures/fig6_benchmark.png)

The full-node figure uses 64 independent single-core workers, pinned one per core. That is the best layout for this embarrassingly parallel workload; a single multithreaded JAX process ran no faster than one core. The 64 workers reached about 15× the speed of one core rather than 64×, consistent with competition for memory bandwidth and cache. The GPU comparison uses that measured node throughput. Raw timings: `results/benchmark/`.

---

## Interpretation

- **The main methodological message:** when the cause of death is partly missing, censoring the unknowns is not a neutral choice. It biases cancer-specific risk downward, by more as missingness grows, and its confidence intervals fail. An EM anchored to population mortality removes the bias with no parametric assumptions about the hazards.
- **Life-table anchoring does two jobs.** It identifies how likely an unknown-cause death was to be a cancer death; an 85-year-old has a much higher chance of dying of other causes than a 50-year-old. And it yields a substantive quantity of its own, ρ(t): excess non-cancer mortality. In LUSC and HNSC, tobacco- and alcohol-related cancers, that excess is 3–3.5× in the first two years, which is clinically meaningful.
- **For gene screening, the design separates validity from power.** Because the test is a permutation test on residuals that do not use the gene, the false discovery rate holds whatever the missing-cause model. The EM only adds power. This is why the simulation shows the FDR at target for every method while power differs up to threefold.
- **This study is not causal.** The cumulative incidence and ρ are descriptive population quantities. The gene results are associations: expression is not randomised, and confounding is likely (for example, HPV status and immune infiltration in HNSC). No result here says that changing a gene's expression would change survival.

---

## Limitations

- **Missing at random is an assumption.** It cannot be checked from the data. The δ sensitivity analysis shows how far results move; in TCGA the 5-year risk moves by up to 8 points across δ = 0.25–4.
- **The life table describes the general US population.** Cancer patients differ (smoking, comorbidity), which is why ρ(t) is estimated rather than fixed at 1. The anchor still fixes the *shape* of other-cause mortality by age, sex and year.
- **Stage is the only tumour adjustment in the screen.** Other confounders (HPV status, smoking, treatment) are not adjusted for.
- **Follow-up is short** (median 1.8 years), so 5-year estimates rest on few patients still observed at 5 years, and the prediction results are limited by it.
- **Benjamini–Hochberg assumes independence or positive dependence among genes.** Under arbitrary dependence the Benjamini–Yekutieli procedure would be the guaranteed choice, at a cost in power.
- **The simulation uses step-function gene effects and one censoring pattern.** Other designs may change the size of the differences, though not the direction of the shortcuts' biases.
- **The random forests are under-dispersed** (calibration slope > 1 in simulation, < 1 in TCGA), as is common for forests on small samples.
- **The speed comparison is one cluster's hardware** (an A100 MIG slice against one 64-core node).

---

## Reproducing the study

Everything runs from the job scripts in `slurm/`, written for CU Boulder Alpine. On another cluster, change the `#SBATCH` account, partition, QoS and GPU lines.

1. **Clone into your home folder** (the scripts expect `~/tcga_cr`):
   ```
   git clone https://github.com/SelormBuaka/tcga-cr-missing-cause.git ~/tcga_cr
   ```
2. **Create the Python environment:** `conda env create -f ~/tcga_cr/environment.yml`. R 4.4 comes from the cluster module; the scripts install `survival`, `data.table`, `readxl` and `randomForestSRC` into your user library. Exact versions used: `results/software_versions.txt`.
3. **Run the stages in order.** Outputs go to `/projects/$USER/tcga_cr`.

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `sbatch tcga_cr/slurm/01_data_alpine.sh` | download GDC files, build patient and expression files | ~30 min |
| 2 | `sbatch tcga_cr/slurm/04_apply_alpine.sh` | EM, incidence, ρ, gene screen, sensitivity for LUSC, LUAD, HNSC | ~20 min |
| 3 | `sbatch tcga_cr/slurm/05_sim_gpu_alpine.sh` | 54 × 500 simulation on the GPU (resubmits itself if needed) | ~20 min |
| 4 | `sbatch tcga_cr/slurm/07_ml_alpine.sh` | random survival forests, simulation and TCGA | ~2 h |
| 5 | `sbatch tcga_cr/slurm/10_bench_gpu_alpine.sh`, then `10_bench_cpu_alpine.sh` | GPU and 1-core timings | ~1 h |
| 6 | `sbatch tcga_cr/slurm/11_bench_parallel_figures_alpine.sh` | 64-worker CPU timing, all figures | ~1 h |
| 7 | `bash tcga_cr/slurm/13_collect_results.sh` | package aggregate results, versions, checksums | 1 min |

`slurm/12_figures_alpine.sh` reruns step 2 and redraws the figures. The seed is fixed (100) throughout, and reruns reproduce the TCGA results exactly.

---

## Repository layout

| Path | Contents |
|---|---|
| `R/01_data.R` | download (size-checked, resumable), clinical endpoints, cause of death, life-table rates, expression matrices |
| `R/02_export.R` | export patient and expression files for Python |
| `R/08_ml_rsf.R` | competing-risks random survival forests (3- and 5-year predictions) |
| `py/npem.py` | **the method:** life-table design, EM, cumulative incidence, rank scores, exact permutation moments, BH |
| `py/03_sim_check.py` | first small simulation check (20 replicates) |
| `py/04_apply.py` | TCGA analysis for one cancer type |
| `py/05_sim_gpu.py` | full simulation study in JAX (GPU) |
| `py/06_sim_summary.py` | simulation summary tables |
| `py/07_ml_prep.py`, `py/09_ml_eval.py` | ML training/test files (genes selected inside folds); evaluation (C-index, IPCW Brier, IPA, calibration) |
| `py/10_benchmark.py`, `py/11_bench_parallel.py` | GPU, 1-core and 64-worker timings |
| `py/12_figures.py` | all figures (PNG, PDF, and the plotted numbers as CSV) |
| `slurm/` | job scripts, environment helper, results collector |
| `data/` | US life table; data description |
| `results/summary_by_cancer.*` | deaths by cause for all 32 TCGA cancer types |
| `results/tcga/<CANCER>/` | report, sensitivity, top genes with permutation p-values, all gene statistics, top-gene risk differences |
| `results/simulation/` | summary, true values, per-dataset results for all 54 settings |
| `results/ml/` | per-split metrics, summaries, calibration by decile, gene-selection accuracy |
| `results/benchmark/` | timings |
| `results/figures/` | figures 1–6 |
| `results/software_versions.txt`, `results/gdc_files.sha256` | software versions; checksums of the downloaded data |

---

## How to cite

Citation metadata are in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

> Buaka, S. (2026). *Nonparametric competing risks with a missing cause of death: EM, genome-wide screening and machine learning in TCGA* [Computer software]. https://github.com/SelormBuaka/tcga-cr-missing-cause

---

## References

1. Aalen, O. O., & Johansen, S. (1978). An empirical transition matrix for non-homogeneous Markov chains based on censored observations. *Scandinavian Journal of Statistics*, 5(3), 141–150.
2. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
3. Craiu, R. V., & Duchesne, T. (2004). Inference based on the EM algorithm for the competing risks model with masked causes of failure. *Biometrika*, 91(3), 543–558. https://doi.org/10.1093/biomet/91.3.543
4. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1), 1–38.
5. Efron, B. (1967). The two sample problem with censored data. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 4, 831–853.
6. Goetghebeur, E., & Ryan, L. (1995). Analysis of competing risks survival data when some failure types are missing. *Biometrika*, 82(4), 821–833. https://doi.org/10.1093/biomet/82.4.821
7. Graf, E., Schmoor, C., Sauerbrei, W., & Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*, 18(17–18), 2529–2545.
8. Ishwaran, H., Gerds, T. A., Kogalur, U. B., Moore, R. D., Gange, S. J., & Lau, B. M. (2014). Random survival forests for competing risks. *Biostatistics*, 15(4), 757–773. https://doi.org/10.1093/biostatistics/kxu010
9. Kattan, M. W., & Gerds, T. A. (2018). The index of prediction accuracy: an intuitive measure useful for evaluating risk prediction models. *Diagnostic and Prognostic Research*, 2, 7. https://doi.org/10.1186/s41512-018-0029-2
10. Liu, J., Lichtenberg, T., Hoadley, K. A., et al. (2018). An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics. *Cell*, 173(2), 400–416.e11. https://doi.org/10.1016/j.cell.2018.02.052
11. Lu, K., & Tsiatis, A. A. (2001). Multiple imputation methods for estimating regression coefficients in the competing risks model with missing cause of failure. *Biometrics*, 57(4), 1191–1197. https://doi.org/10.1111/j.0006-341X.2001.01191.x
12. Pohar Perme, M., Stare, J., & Estève, J. (2012). On estimation in relative survival. *Biometrics*, 68(1), 113–120. https://doi.org/10.1111/j.1541-0420.2011.01640.x
13. Wolbers, M., Koller, M. T., Witteman, J. C. M., & Steyerberg, E. W. (2009). Prognostic models with competing risks: methods and application to coronary risk prediction. *Epidemiology*, 20(4), 555–561. https://doi.org/10.1097/EDE.0b013e3181a39056

Software: JAX (Bradbury et al., https://github.com/jax-ml/jax); R packages `survival` (Therneau), `randomForestSRC` (Ishwaran & Kogalur), `data.table`, `readxl`.

---

## Data use

TCGA data are open access through the NCI Genomic Data Commons. This repository redistributes only aggregate results (risk estimates, gene-level statistics, model metrics and timings), not patient-level records. The life table is the public `survexp.us` table from the R `survival` package.
