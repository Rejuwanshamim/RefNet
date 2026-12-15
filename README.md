# RefNet: A Reference-Interval-Informed Neural Network for Interpretable Classification of Laboratory Data

Code, data pipeline and results for the manuscript

> **RefNet: A Reference-Interval-Informed Neural Network for Interpretable Classification of Laboratory Data**

This is a methodological research prototype. It is **not** intended for diagnosis or clinical decisions.

Every laboratory result is reported next to a *reference interval*, yet most ML models throw this knowledge away.
**RefNet** turns reference intervals into a differentiable, learnable network layer:

* **Differentiable reference-range encoder (DRRE).** Each analyte is mapped to a unit-free, range-relative
  coordinate (log scale for log-normal analytes, sex-specific limits supported). It is then expanded into a 6-d
  *clinical state*: fuzzy low/normal/high memberships, log-excess beyond each limit, and position inside the interval.
* **Prior-anchored learnable boundaries.** Interval centre and width are learned under a Gaussian prior centred on
  the clinical interval. The learned values are classifier decision boundaries, not reference intervals or clinical decision limits.
* **Additive clinical-state head + optional attention interaction branch.** Every prediction decomposes into
  per-analyte contributions in clinical language plus one interaction term. **RefNet-A** = fully additive,
  **RefNet-I** = with Transformer interaction branch, **RefNet** = per-fold choice by inner-validation log-loss.

```
analyte x_j ──► t(x) ──► z = (t(x) − c̃)/w̃ ──► φ = [μlow, μnorm, μhigh, log-excess lo/hi, position]
                    ▲ clinical interval [l, u] (+ learned, anchored shift)
φ_j ─► additive term f_j(φ_j) ─────────────────────────────┐
φ_j ─► token ─► [CLS]+Transformer ─► interaction r(x) ─────┴─► logit
```

## Main results (5-fold CV x 3 repeats, AUROC)

| Model | CKD | ILPD | HCV | Pima | Thyroid | Mean dataset-level rank |
|---|---|---|---|---|---|---|
| RefNet | 0.999 | 0.719 | 0.995 | 0.837 | 0.995 | 4.8 |
| LightGBM | 1.000 | 0.729 | 0.998 | 0.822 | 0.998 | 4.5 |
| EBM | 1.000 | 0.734 | 0.990 | 0.834 | 0.994 | 5.0 |
| CatBoost | 0.999 | 0.728 | 0.998 | 0.829 | 0.998 | 5.8 |
| FT-Transformer | 0.998 | 0.711 | 0.977 | 0.794 | 0.981 | 12.4 |

* RefNet's discrimination is comparable with gradient boosting (no Holm-significant differences). No superiority is claimed.
* Results depend on specific variables: Pima falls from 0.837 to 0.742 without OGTT glucose and insulin, thyroid from
  0.995 to 0.879 without T3, HCV from 0.995 to 0.983 without ALP, CKD from 0.999 to 0.996 without kidney-defining markers.
* The Pima task is prediction of diabetes onset 1-5 years later, not diagnosis.
* Transfer between the HCV and ILPD cohorts is exploratory: the two define cases and controls differently.

## Repository layout

```
refnet/            model.py (RefNet), ranges.py (reference intervals + sources), datasets.py, baselines.py, metrics.py
experiments/       run_benchmark.py, run_transfer.py, run_robustness.py, run_sensitivity.py, boundary_stability.py,
                   explain_refnet.py, export_splits.py, analyze*.py
data/download.py   downloads the 5 public datasets and verifies SHA-256 checksums
results/           all per-fold predictions (results/preds, results/sensitivity), split assignments
                   (results/splits.csv.gz), additional analyses (results/revision) and summary CSVs
figures/           all figures (PDF + PNG); see the figure map below
run_all.sh         reproduces everything from scratch
```

## Figure map

| Manuscript figure | File in `figures/` |
|---|---|
| Fig. 1 AUROC differences vs comparators | `fig_forest` |
| Fig. 2 Cross-cohort transfer | `fig_transfer` |
| Fig. 3 Robustness to missing values | `fig_missing` |
| Fig. 4 RefNet-A response curves (Pima) | `fig_shape_pima` |
| Fig. 5 Patient-level explanation (HCV) | `fig_case_hcv` |
| Supplementary Fig. S1 ROC curves | `fig_roc` |
| Supplementary Figs S2–S5 response curves (CKD, ILPD, HCV, thyroid) | `fig_shape_ckd`, `fig_shape_ilpd`, `fig_shape_hcv`, `fig_shape_thyroid` |
| Supplementary Fig. S6 AUROC summary | `fig_auroc_bars` |
| Supplementary Fig. S7 Reliability diagrams | `fig_calibration` |
| Supplementary Fig. S8 Data-efficiency curves | `fig_lcurve` |


## Supplementary tables map

| Supplementary table | Source in `results/` |
|---|---|
| S1 reference intervals | `refnet/ranges.py` |
| S2 baseline settings | `experiments/run_benchmark.py`, `refnet/baselines.py` |
| S3–S7 AUPRC, MCC, balanced accuracy, Brier, ECE | `table_AUPRC.csv`, `table_MCC.csv`, `table_BalAcc.csv`, `table_Brier.csv`, `table_ECE.csv` |
| S8 proxy-exclusion analyses | `revision/sensitivity.csv`, `sensitivity/` |
| S9 missingness by class | `revision/missingness_by_class.csv` |
| S10 dataset-level comparison | `revision/dataset_level_ranks.csv`, `revision/across_datasets.csv` |
| S11 calibration intervals | `revision/calibration_ci.csv` |
| S12 operating characteristics | `revision/operating_characteristics.csv` |
| S13 subgroups | `revision/subgroups.csv` |
| S14 boundary stability | `revision/boundary_bootstrap_*.csv` |
| S15 reproducibility | `requirements.txt`, `data/download.py`, `results/splits.csv.gz` |
| S17 paired AUROC differences | `revision/paired_ci.csv`, `stats_corrected_ttest.csv` |
| S18 missing-value stress test | `table_missing.csv` |
| S19 data efficiency | `table_lcurve.csv` |
| S20 learned boundaries | `learned_ranges.csv` (RefNet-A), `learned_ranges_full.csv` (RefNet-I) |

The manuscript's aggregate comparison uses the dataset as the unit (n = 5; `results/revision/dataset_level_ranks.csv`).
`results/friedman.txt` is a descriptive Friedman test pooled over 75 dataset-fold blocks and is not used for inference in the paper.

## Quick start

```bash
pip install -r requirements.txt
python data/download.py                      # 5 datasets, checksums verified
python experiments/run_benchmark.py --dataset hcv --methods RefNet RefNet-Additive XGBoost
python experiments/analyze.py                # main tables, corrected t-tests, figures
python experiments/analyze_revision.py       # intervals, sensitivity, calibration, subgroups, forest plot
```

Using RefNet on your own data:

```python
from refnet.datasets import TabularDataset
from refnet.ranges import REFERENCE_RANGES
from refnet.model import RefNetClassifier

REFERENCE_RANGES["mylab"] = {"ALT": {"range": {"M": (9, 59), "F": (8, 41)}, "log": True, "unit": "U/L", "src": "local"}}
ds = TabularDataset("mylab", "my disease", X, y, lab_cols=["ALT"], other_cols=["age"], sex=sex_array)
model = RefNetClassifier(interaction=False).fit(ds.subset(train_idx), ds.subset(val_idx))   # RefNet-A
proba = model.predict_proba(ds.subset(test_idx))[:, 1]
contributions, interaction, bias = model.explain(ds.subset(test_idx))
prior_lo, prior_hi, learned_lo, learned_hi = model.learned_ranges(ds)
```

## Data

| Cohort | n | Positives | Source |
|---|---|---|---|
| CKD | 400 | 250 | UCI Chronic Kidney Disease (id 336) |
| ILPD | 579 | 414 | UCI Indian Liver Patient Dataset (id 225) |
| HCV | 608 | 75 | UCI HCV data (id 571) |
| Pima | 768 | 268 | Pima Indians Diabetes (NIDDK / UCI) |
| Thyroid | 3,772 | 231 | Garavan thyroid data (UCI), via CRAN `MLDataR` |

Please cite the original dataset creators (see `data/download.py`, which fetches copies from public GitHub mirrors).
The UCI CKD, ILPD and HCV datasets are CC BY 4.0; MLDataR is MIT-licensed.

## Notes

* All experiments ran on CPU (2 cores). `run_all.sh` reruns the experiments; allow roughly a day on this hardware including the additional analyses.
* Thyroid ablations used the first CV repeat (5 folds) because of compute limits. Deltas are always computed on
  identical folds.
* `results/additive_share_full.csv` gives, for RefNet-I, the share of logit variance carried by the additive part and its correlation with the full logit. `explain_refnet.py --full` also writes other RefNet-I outputs (`*_full.csv`); these were not needed for the paper and are not included.

## License

MIT (code). The datasets keep their original licences.
