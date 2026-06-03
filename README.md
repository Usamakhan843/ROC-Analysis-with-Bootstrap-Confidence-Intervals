# ROC Analysis with Bootstrap Confidence Intervals

A small, reusable Python tool for reporting binary classifier performance the way medical AI publications and regulatory submissions require: not as a single AUC number, but with a bootstrap confidence interval that shows how stable the result actually is. Includes a paired bootstrap test for statistically comparing two classifiers on the same test set.

---

## Why This Exists

A model that reports `AUC = 0.85` tells you nothing about whether that number would hold on a different group of patients. It could be `0.85 ± 0.02` (stable, trustworthy) or `0.85 ± 0.15` (could swing either way).

Bootstrap confidence intervals answer this by resampling the test set with replacement many times, recomputing the AUC on each resample, and reporting the percentile range of the resulting distribution. Every credible medical AI paper reports performance this way.

This project provides:

- ROC curve, AUC, and 95% bootstrap confidence interval for any binary classifier
- A publication-style plot with a shaded uncertainty band
- A paired bootstrap test for statistically comparing two classifiers on the same patients

---

## Structure

```
roc_bootstrap.py     Core tool: ROC, AUC, bootstrap CI, plotting
roc_wisconsin.py     Real-data demonstration on Wisconsin Breast Cancer
README.md
requirements.txt
```


## Demonstration on Wisconsin Breast Cancer

The same tool is then applied to the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, a real clinical dataset of 569 patients with 30 features computed from fine needle aspirate (FNA) biopsy images, labelled malignant or benign.

Two classifiers are trained on the same train/test split and evaluated on the same held-out test set of 171 patients (64 malignant, 107 benign):

| Model | AUC | 95% CI |
|---|---|---|
| Logistic Regression | 0.998 | [0.993, 1.000] |
| Random Forest | 0.996 | [0.989, 1.000] |

**Paired bootstrap comparison:**

```
Observed AUC difference : +0.0017
95% CI of difference    : [-0.0022, +0.0070]
Two-sided p-value       : 0.50
Verdict                 : NOT significantly different
```

The CI of the difference includes zero, so the two models perform equivalently on this dataset. Reporting this *as* "no significant difference" is far more credible than ranking them by raw AUC.

```bash
python roc_wisconsin.py
```

---

## Why Paired Bootstrap

When two models are evaluated on the same patients, their errors are correlated; a hard patient is hard for both. A simple comparison of independent CIs ignores that correlation and overestimates uncertainty.

The paired bootstrap test resamples the test set once per iteration and applies the same resampled indices to both models, then records the AUC difference. The 95% CI of those differences is the test. This is the standard approach and is more robust than DeLong in small or skewed samples.

---

## Installation

```bash
git clone https://github.com/Usamakhan843/roc-bootstrap-ci.git
cd roc-bootstrap-ci
pip install -r requirements.txt
```

Requirements: `numpy`, `scikit-learn`, `matplotlib`, `scipy`.

---

## Using the Tool on Your Own Predictions

Import directly into any project:

```python
from roc_bootstrap import bootstrap_auc_ci, plot_roc_with_ci
from sklearn.metrics import roc_auc_score

auc        = roc_auc_score(y_true, y_scores)
ci_result  = bootstrap_auc_ci(y_true, y_scores, n_boot=1000)
plot_roc_with_ci(y_true, y_scores, auc, ci_result, "./roc.png")
```

For paired comparison of two models:

```python
from roc_wisconsin import paired_bootstrap_test

comp = paired_bootstrap_test(y_true, scores_model_a, scores_model_b)
print(comp["obs_diff"], comp["lower"], comp["upper"], comp["p_value"])
```

---

## Implementation Notes

**Bootstrap resampling.** The test set is resampled with replacement at its original size. Resamples that happen to contain only one class are skipped, since AUC is undefined in that case.

**Confidence band on the plot.** Each bootstrap ROC has its own threshold points, so the curves do not align directly. Each curve is interpolated onto a common false-positive-rate grid, and the 2.5th and 97.5th percentiles are taken at each x-axis point to form the shaded band.

**Reproducibility.** All randomness is seeded so the same inputs produce the same plot and CI on every run.

---

## What This Project Demonstrates

- Implementation of a small validated statistical tool, not just usage of a library function
- Validation against known ground truth before application to real data
- Understanding of why paired bootstrap is required when comparing models on the same test set
- Production-quality output: clean plots, reproducible runs, importable API

---

## Possible Extensions

- Optimal threshold selection via Youden's J statistic
- Calibration plots alongside the ROC
- Multi-class ROC via one-vs-rest averaging
- DeLong test as an alternative comparison method

---

## Author

**Usama Khan**, PhD in Industrial and Information Engineering
Research focus: medical image analysis, breast ultrasound radiomics, deep learning pipelines, PyTorch

---

## License

MIT License.
