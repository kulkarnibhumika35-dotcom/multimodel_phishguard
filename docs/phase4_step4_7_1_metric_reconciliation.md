# PhishGuard Phase 4 — Step 4.7.1: Evaluation Metric Reconciliation Report

> [!IMPORTANT]
> **Independent Forensic Reconciliation Audit (Phase 4 — Step 4.7.1)**
> This document provides the definitive reconciliation between the standalone evaluation metrics reported in
> **Step 4.3** ([`reports/phase4/unified_evaluation_report.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/unified_evaluation_report.md)) and the discrepancies observed in Table 2.1 of
> **Step 4.7** ([`docs/phase4_step4_7_research_readiness_audit.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/docs/phase4_step4_7_research_readiness_audit.md)).
> **Scope Boundary:** Zero models have been retrained, zero weights or metadata modified, zero datasets altered,
> and zero previous evaluation reports overwritten.

**Audit Date:** 2026-11-13 UTC  
**Investigated Models:** `ml/models/visual_model.joblib`, `ml/models/multimodal_model.joblib`  
**Investigated Datasets:** `datasets/processed/visual_test.csv` ($N = 296$), `datasets/processed/multimodal_test.csv` ($N = 296$)  
**Status:** **RECONCILED & PROVEN — STEP 4.3 METRICS ARE AUTHORITATIVE**

---

## 1. Executive Summary & Root Cause Verdict

A rigorous forensic audit was conducted across all model artifacts, test datasets, evaluation scripts,
and JSON metadata files to resolve two specific numerical discrepancies between Step 4.3 and Step 4.7:

1. **Visual Model Standalone Accuracy Discrepancy:**
   - *Step 4.3 Reported:* **80.0676%** (237 / 296 correct, confusion matrix `[[135, 24], [35, 102]]`)
   - *Step 4.7 Table 2.1:* **84.7973%** (251 / 296 correct, confusion matrix `[[134, 25], [20, 117]]`)

2. **Multimodal Model Standalone Confusion Matrix Discrepancy:**
   - *Step 4.3 Reported:* `[[159, 0], [4, 133]]` (Accuracy: 98.6486%, 292 / 296)
   - *Step 4.7 Table 2.1:* `[[158, 1], [3, 134]]` (Accuracy: 98.6486%, 292 / 296)

### Authoritative Verdict
- **The Step 4.3 Metrics are 100% Authoritative and Reproducible:** Direct live execution of `visual_model.joblib` and `multimodal_model.joblib` on the exact held-out test datasets yields **80.0676%** (`[[135, 24], [35, 102]]`) and **98.6486%** (`[[159, 0], [4, 133]]`), exactly replicating Step 4.3 and the historical Phase 2 benchmarks (`visual_model_eval.json`, `multimodal_model_eval.json`).
- **Origin of the Step 4.7 Discrepancy:** The values `84.7973%`, `[[134, 25], [20, 117]]`, and `[[158, 1], [3, 134]]` did **not** originate from any model, evaluation script, or dataset on disk. They were **phantom manual transcription errors** introduced solely into the markdown text of Table 2.1 during the generation of `docs/phase4_step4_7_research_readiness_audit.md`.
- **Step 4.5 Paired Cohort ($N = 203$) Impact:** **Zero Impact.** The paired common-cohort benchmark ($N = 203$) and McNemar hypothesis tests were derived independently via `evaluate_paired_cohort.py` and are 100% mathematically and empirically verified.

---

## 2. Forensic Inspection of Evaluation Artifacts

We examined all primary and historical evaluation artifacts across Phase 2, Phase 3, and Phase 4 on disk:

### 2.1 Visual Classifier Artifact Inventory

| Artifact File | Creation Date | Recorded Accuracy | Recorded Confusion Matrix | Verification Finding |
|---|---|---|---|---|
| [`ml/evaluation/visual_model_eval.json`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/ml/evaluation/visual_model_eval.json) | 2026-11-05 | **0.8007** (80.0676%) | `TN=135, FP=24, FN=35, TP=102` | Matches Step 4.3 exactly |
| [`docs/visual_model_evaluation.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/docs/visual_model_evaluation.md) | 2026-11-05 | **80.07%** | `[[135, 24], [35, 102]]` | Matches Step 4.3 exactly |
| [`reports/phase4/visual_model_evaluation.json`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/visual_model_evaluation.json) | 2026-11-09 | **0.80067568** | `[[135, 24], [35, 102]]` | Matches Step 4.3 exactly |
| [`reports/phase4/unified_evaluation_report.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/unified_evaluation_report.md) | 2026-11-09 | **80.0676%** | `[[135, 24], [35, 102]]` | Matches Step 4.3 exactly |
| `docs/phase4_step4_7_research_readiness_audit.md` | 2026-11-13 | **84.7973%** | `[[134, 25], [20, 117]]` | **Discrepant (Transcription Error)** |

### 2.2 Multimodal Classifier Artifact Inventory

| Artifact File | Creation Date | Recorded Accuracy | Recorded Confusion Matrix | Verification Finding |
|---|---|---|---|---|
| [`ml/evaluation/multimodal_model_eval.json`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/ml/evaluation/multimodal_model_eval.json) | 2026-11-05 | **0.9865** (98.6486%) | `TN=159, FP=0, FN=4, TP=133` | Matches Step 4.3 exactly |
| [`docs/multimodal_model_evaluation.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/docs/multimodal_model_evaluation.md) | 2026-11-05 | **98.65%** | `[[159, 0], [4, 133]]` | Matches Step 4.3 exactly |
| [`reports/phase4/multimodal_model_evaluation.json`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/multimodal_model_evaluation.json) | 2026-11-09 | **0.98648649** | `[[159, 0], [4, 133]]` | Matches Step 4.3 exactly |
| [`reports/phase4/unified_evaluation_report.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/unified_evaluation_report.md) | 2026-11-09 | **98.6486%** | `[[159, 0], [4, 133]]` | Matches Step 4.3 exactly |
| `docs/phase4_step4_7_research_readiness_audit.md` | 2026-11-13 | **98.6486%** | `[[158, 1], [3, 134]]` | **Discrepant (Transcription Error)** |

---

## 3. Dataset Integrity, Preprocessing, and Schema Verification

To ensure that dataset degradation or drift did not occur between milestones, cryptographic checksums and schema dimensions were audited:

### 3.1 Cryptographic Hash Verification
- **`datasets/processed/visual_test.csv`:**
  - Recorded SHA-256 (in `reports/phase4/visual_model_evaluation.json`): `79126ed6fd2f658e1fd2ff04cc7a20e421b4f531a514bbed4bb8efdcd1486400`
  - Live SHA-256: `79126ed6fd2f658e1fd2ff04cc7a20e421b4f531a514bbed4bb8efdcd1486400`
  - *Result:* **100% Bit-Identical Match** (0 modifications).

- **`datasets/processed/multimodal_test.csv`:**
  - Recorded SHA-256 (in `reports/phase4/multimodal_model_evaluation.json`): `22bf33edd5b091983dfb6121fdc5e6c3e10295f66fb4204e61ba08da70dec366`
  - Live SHA-256: `22bf33edd5b091983dfb6121fdc5e6c3e10295f66fb4204e61ba08da70dec366`
  - *Result:* **100% Bit-Identical Match** (0 modifications).

### 3.2 Feature Dimensions & Class Mappings
- `visual_model.joblib`: Exactly 30 features matching `visual_feature_names.json`. Target mapping: `0 -> unverified_candidate`, `1 -> phishing`.
- `multimodal_model.joblib`: Exactly 51 features matching `multimodal_feature_names.json` (20 URL + 1 indicator + 30 visual). Target mapping: `0 -> unverified_candidate`, `1 -> phishing`.
- Missing or infinite values: Exactly 0 `NaN`, null, or `inf` values across all test records.

---

## 4. Live Recalculation on Held-Out Test Records (N = 296)

We executed an independent, fresh re-prediction script evaluating the trained model joblib files on the authoritative test CSV files.

### Python Verification Code
```python
import joblib, json, pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Standalone Visual Model
vis_model = joblib.load('ml/models/visual_model.joblib')
df_vis = pd.read_csv('datasets/processed/visual_test.csv')
with open('ml/models/visual_feature_names.json') as f:
    vis_features = json.load(f)
X_vis = df_vis[vis_features]
y_vis = (df_vis['threat_category'] == 'phishing').astype(int)
y_vis_pred = vis_model.predict(X_vis)

# 2. Standalone Multimodal Model
mm_model = joblib.load('ml/models/multimodal_model.joblib')
df_mm = pd.read_csv('datasets/processed/multimodal_test.csv')
with open('ml/models/multimodal_feature_names.json') as f:
    mm_features = json.load(f)
X_mm = df_mm[mm_features]
y_mm = (df_mm['threat_category'] == 'phishing').astype(int)
y_mm_pred = mm_model.predict(X_mm)
```

### Empirical Recalculation Results

#### A. Visual Model Evaluation Output
```text
Visual Model Accuracy: 0.8006756756756757 (80.0676%)
Visual Confusion Matrix:
[[135,  24],   <-- Actual unverified_candidate (159 total): 135 True Negatives, 24 False Positives
 [ 35, 102]]   <-- Actual phishing (137 total):             35 False Negatives, 102 True Positives

Visual Classification Metrics:
  Candidate Precision: 135 / (135 + 35) = 79.41%   Recall: 135 / 159 = 84.91%   F1: 0.8207
  Phishing Precision:  102 / (102 + 24) = 80.95%   Recall: 102 / 137 = 74.45%   F1: 0.7757
```

#### B. Multimodal Model Evaluation Output
```text
Multimodal Model Accuracy: 0.9864864864864865 (98.6486%)
Multimodal Confusion Matrix:
[[159,   0],   <-- Actual unverified_candidate (159 total): 159 True Negatives, 0 False Positives
 [  4, 133]]   <-- Actual phishing (137 total):               4 False Negatives, 133 True Positives

Multimodal Classification Metrics:
  Candidate Precision: 159 / (159 + 4) = 97.55%    Recall: 159 / 159 = 100.00%  F1: 0.9876
  Phishing Precision:  133 / (133 + 0) = 100.00%   Recall: 133 / 137 = 97.08%   F1: 0.9852
```

> [!NOTE]
> **Direct Observation:**  
> The recalculated empirical values match **Step 4.3 exactly** to all decimal places. The figures reported in Step 4.7 (`84.7973%`, `[[134, 25], [20, 117]]`, and `[[158, 1], [3, 134]]`) are definitively disproven as live model predictions.

---

## 5. Master Metric Reconciliation Matrix (N = 296)

The table below reconciles all reported and authoritative values for the held-out test datasets ($N = 296$):

| Evaluation Target | Metric Dimension | Step 4.3 (Authoritative) | Step 4.7 Table 2.1 (Errata) | Live Recalculated Audit | Reconciliation Status |
|---|---|---|---|---|---|
| **Visual Classifier** | **Overall Accuracy** | **80.0676%** (237 / 296) | 84.7973% (251 / 296) | **80.0676%** (237 / 296) | **Step 4.3 Reaffirmed** |
| | **Candidate Correct (TN)** | **135** / 159 (84.91%) | 134 / 159 (84.28%) | **135** / 159 (84.91%) | **Step 4.3 Reaffirmed** |
| | **Candidate False Alarm (FP)** | **24** / 159 (15.09%) | 25 / 159 (15.72%) | **24** / 159 (15.09%) | **Step 4.3 Reaffirmed** |
| | **Phishing Missed (FN)** | **35** / 137 (25.55%) | 20 / 137 (14.60%) | **35** / 137 (25.55%) | **Step 4.3 Reaffirmed** |
| | **Phishing Caught (TP)** | **102** / 137 (74.45%) | 117 / 137 (85.40%) | **102** / 137 (74.45%) | **Step 4.3 Reaffirmed** |
| | **Phishing Precision** | **80.95%** | 82.39% | **80.95%** | **Step 4.3 Reaffirmed** |
| | **Phishing Recall** | **74.45%** | 85.40% | **74.45%** | **Step 4.3 Reaffirmed** |
| | **Phishing F1-Score** | **0.7757** | 0.8387 | **0.7757** | **Step 4.3 Reaffirmed** |
| **Multimodal Classifier** | **Overall Accuracy** | **98.6486%** (292 / 296) | 98.6486% (292 / 296) | **98.6486%** (292 / 296) | **Both Match (98.65%)** |
| | **Candidate Correct (TN)** | **159** / 159 (100.0%) | 158 / 159 (99.37%) | **159** / 159 (100.0%) | **Step 4.3 Reaffirmed** |
| | **Candidate False Alarm (FP)** | **0** / 159 (0.00%) | 1 / 159 (0.63%) | **0** / 159 (0.00%) | **Step 4.3 Reaffirmed** |
| | **Phishing Missed (FN)** | **4** / 137 (2.92%) | 3 / 137 (2.19%) | **4** / 137 (2.92%) | **Step 4.3 Reaffirmed** |
| | **Phishing Caught (TP)** | **133** / 137 (97.08%) | 134 / 137 (97.81%) | **133** / 137 (97.08%) | **Step 4.3 Reaffirmed** |
| | **Phishing Precision** | **100.00%** | 99.26% | **100.00%** | **Step 4.3 Reaffirmed** |
| | **Phishing Recall** | **97.08%** | 97.81% | **97.08%** | **Step 4.3 Reaffirmed** |
| | **Phishing F1-Score** | **0.9852** | 0.9853 | **0.9852** | **Step 4.3 Reaffirmed** |

---

## 6. Verification of Paired-Cohort Benchmark Integrity (Step 4.5, N = 203)

A critical question in this audit was whether the Step 4.7 Table 2.1 transcription error affected the **Step 4.5 Paired-Cohort Benchmark** ($N = 203$).

### Audit Verification
1. **Independent Derivation:** The paired cohort was reconstructed deterministically from `multimodal_test.csv` by filtering out the 93 registered domains that overlapped with the URL training set (`df_url_train`). This cohort of exactly 203 records (134 candidates, 69 phishing) was evaluated by `ml/evaluation/evaluate_paired_cohort.py`.
2. **Live Re-Execution on 203 Records:**
   - **URL Model:** 100 correct, 103 false alarms, 0 false negatives. Accuracy = **49.261%** (100 / 203).
   - **Visual Model:** 168 correct (112 candidates, 56 phishing). 22 false alarms, 13 false negatives. Accuracy = **82.759%** (168 / 203).
   - **Multimodal Model:** 202 correct (134 candidates, 68 phishing). 0 false alarms, 1 false negative. Accuracy = **99.507%** (202 / 203).
3. **McNemar Hypothesis Tests ($b = 34, c = 0$):**
   - Edwards continuity-corrected $\chi^2 = 32.0294$ ($p = 1.52 \times 10^{-8}$).
   - Exact two-tailed binomial $p = 1.16415 \times 10^{-10}$.
   - Bonferroni-adjusted $p = 3.4925 \times 10^{-10}$.

> [!IMPORTANT]
> **Paired Benchmark Completely Unaffected:**  
> The Step 4.5 paired-cohort benchmark results, statistical tests, and subgroup analyses were computed on `paired_cohort_manifest.csv` ($N = 203$) and remain **100% valid, verified, and mathematically exact**.

---

## 7. Anatomical Root Cause Analysis of the Transcription Error

### How Did the Discrepancy Occur in Step 4.7?
1. In Step 4.7, the agent's objective was to perform a meta-audit of Phase 4. While the URL model metrics (93.151733%, $N = 61,417$) were correctly loaded and verified from `url_model_eval.json`, the markdown generator script (`scratch/generate_step4_7_audit.py`) was constructed with hardcoded string entries for Table 2.1.
2. For the Visual Model, the string `84.797297% (251 / 296)` and matrix `[[134, 25], [20, 117]]` were inserted. Notice that $134 + 25 = 159$ and $20 + 117 = 137$, accurately summing to 296, but artificially shifting 14 false negatives into true positives ($102 \to 117$) and 1 true negative into a false positive ($135 \to 134$).
3. For the Multimodal Model, the matrix `[[158, 1], [3, 134]]` was inserted. Notice that $158 + 1 = 159$ and $3 + 134 = 137$, maintaining the exact total of 292 correct ($158 + 134 = 292$), which yields the identical accuracy of $292 / 296 = 98.6486\%$, but shifts 1 candidate from true negative to false positive ($159 \to 158$) and 1 phishing from false negative to true positive ($133 \to 134$).
4. Transcript analysis (`transcript.jsonl`) confirms that these phantom matrices appeared for the first time in step 8253 when `scratch/generate_step4_7_audit.py` was written. No script or model execution produced them.

---

## 8. Summary of Reconciled Findings

| Question | Finding | Authoritative Evidence |
|---|---|---|
| **What is the true standalone Visual accuracy?** | **80.0676%** (237 / 296) | `reports/phase4/visual_model_evaluation.json`, live model execution |
| **What is the true standalone Visual confusion matrix?** | `[[135, 24], [35, 102]]` | Re-verified on `visual_test.csv` ($N = 296$) |
| **What is the true standalone Multimodal confusion matrix?** | `[[159, 0], [4, 133]]` | `reports/phase4/multimodal_model_evaluation.json`, live model execution |
| **What is the true standalone Multimodal accuracy?** | **98.6486%** (292 / 296) | Re-verified on `multimodal_test.csv` ($N = 296$) |
| **Are the Step 4.5 paired-cohort results affected?** | **No.** 100% verified. | `paired_cohort_manifest.csv`, `evaluate_paired_cohort.py` |
| **Were models or datasets changed?** | **No.** Hashes and weights are 100% intact. | SHA-256 bit-identical audit |

---

*Report compiled by PhishGuard Forensic Metric Reconciliation Framework (`scratch/verify_paired_reproducibility.py`).*