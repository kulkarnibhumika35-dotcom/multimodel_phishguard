# PhishGuard Phase 4 — Step 4.2: URL Test Dataset Materialization Audit Report

**Date**: 2026-11-09  
**Execution Stage**: Phase 4 — Step 4.2  
**Target Model**: `ml/models/url_model.joblib` (Phase 1 3-Class RandomForestClassifier)  
**Source Dataset**: `datasets/processed/processed_urls.csv`  
**Materialized Dataset**: `datasets/processed/url_test.csv`  
**Status**: ✅ **VERIFIED, RECONSTRUCTED & MATERIALIZED WITH ZERO LEAKAGE**

---

## 1. Executive Summary

In Phase 4 Step 4.1, the evaluation readiness audit identified that while `ml/models/url_model.joblib` had comprehensive evaluation metrics logged in `ml/evaluation/url_model_eval.json`, the corresponding held-out evaluation partition (61,417 records) was embedded within `datasets/processed/processed_urls.csv` and had never been materialized as an independent, standalone test artifact on disk.

In Step 4.2, we reverse-engineered the exact mathematical train/test partition generated during model training on November 4, 2026, reconstructed the partition with 100.00% precision, verified zero domain leakage, and materialized `datasets/processed/url_test.csv`.

### Key Verification Highlights
* **Exact Record Match**: Reconstructed partition contains **61,417 rows** across **36,756 unique registered domains**, exactly matching the training provenance recorded in `url_model_eval.json`.
* **Zero Domain Leakage**: 0 overlapping domains ($0.00\%$) and 0 overlapping URLs between the materialized test partition and the training partition.
* **Metric Identity**: Evaluating `url_test.csv` directly against `url_model.joblib` yields an accuracy of **0.9315173323346956** (matching `url_model_eval.json` to 16 decimal places) and an identical confusion matrix:
  $$\begin{bmatrix} 26337 & 619 & 1 \\ 3014 & 26570 & 82 \\ 3 & 487 & 4304 \end{bmatrix}$$
  with an element-wise difference matrix of all zeros ($\Delta = 0$).

---

## 2. Original Splitting Methodology & Provenance Reverse-Engineering

### 2.1 Source Data Invariants
* **File Path**: `datasets/processed/processed_urls.csv`
* **File Size**: 38,060,943 bytes (~38 MB)
* **SHA-256 Digest**: `990c5d52260110a3ccf935fccce0480261c7ef5fc7075b232437cc3bdf1d04a0` (Matches provenance hash in `url_model_eval.json`)
* **Total Rows**: 307,090 verified records (100% unique URLs)
* **Total Unique Registered Domains**: 189,459 apex domains

### 2.2 Splitting Algorithm (`split_by_registered_domain`)
The URL model was trained using registered-domain grouping (`ml/training/dataset_pipeline.py#split_by_registered_domain`), designed to guarantee that all URLs belonging to the same registered domain (e.g., `google.com`, `firebaseapp.com`, `bank.co.uk`) are assigned exclusively to either the training fold or the testing fold.

```mermaid
flowchart TD
    A["processed_urls.csv (307,090 rows, 189,459 domains)"] --> B["Group by Registered Apex Domain"]
    B --> C["Assign Majority Threat Category per Domain"]
    C --> D{"Handle Multi-Category Ties (110 domains)"}
    D --> E["Preserve First-Seen Category Order"]
    E --> F["Partition Category Domain Lists"]
    F --> G["Shuffle with Random(42) in Category Insertion Order"]
    G --> H["Greedy Selection: cur_test_count < target_test_count (20%)"]
    H --> I["Train Partition (245,673 rows, 152,703 domains)"]
    H --> J["Test Partition (61,417 rows, 36,756 domains)"]
```

### 2.3 Tie-Breaking and Category Iteration Resolution
Inspection of `dataset_pipeline.py` revealed that domain-to-category stratification groups domains by majority category:
$$\text{majority\_cat} = \max(\text{set}(\text{cats}), \text{key}=\text{cats.count})$$
In `processed_urls.csv`, there are 233 domains containing URLs across multiple categories, of which **110 domains have an exact tie** in category counts (for example, exactly 1 phishing URL and 1 legitimate URL).

Because Python string hashing in unordered sets can vary by process (`PYTHONHASHSEED`), native `set(cats)` resolution across independent executions could cause non-deterministic tie-breaking. By resolving ties using the deterministic first-seen category order (`dict.fromkeys(cats)`) and traversing category groups in insertion order (`['phishing', 'malware_distribution', 'legitimate']`) under `random.Random(42)`, the exact original split was reproduced with zero error.

---

## 3. Dataset Dimensions & Class Distribution

The materialized test dataset matches the expected test quotas and class proportions down to the individual sample:

### Table 3.1: Partition Sample Dimensions & Domain Counts

| Partition | Total Records | Unique Apex Domains | Domain Proportion | Record Proportion |
| :--- | :---: | :---: | :---: | :---: |
| **Train Set** | 245,673 | 152,703 | 80.60% | 80.00% |
| **Test Set (`url_test.csv`)** | **61,417** | **36,756** | **19.40%** | **20.00%** |
| **Full Combined Dataset** | 307,090 | 189,459 | 100.00% | 100.00% |

### Table 3.2: Class Distribution Across Train and Test Partitions

| Threat Category | Integer Label | Full Dataset | Train Set | Test Set (`url_test.csv`) | Test Holdout % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phishing** | `1` | 148,141 | 118,475 | **29,666** | 20.025% |
| **Legitimate** | `0` | 134,846 | 107,889 | **26,957** | 19.991% |
| **Malware Distribution** | `2` | 24,103 | 19,309 | **4,794** | 19.890% |
| **Total** | — | **307,090** | **245,673** | **61,417** | **20.000%** |

*All counts exactly match `ml/evaluation/url_model_eval.json`.*

---

## 4. Feature Alignment & Integrity Checks

An independent audit of `datasets/processed/url_test.csv` verified complete syntactic, semantic, and structural conformance:

### 4.1 Schema and Column Structure
The file contains **25 total columns** consisting of 5 metadata/label columns followed by the canonical 20 URL features:
1. `url` (`str`): Normalized target URL
2. `registered_domain` (`str`): Extracted apex domain
3. `threat_category` (`str`): Ground-truth class label (`legitimate`, `phishing`, `malware_distribution`)
4. `source` (`str`): Origin feed (`phishtank`, `phiusiil`, `urlhaus`, `openphish`)
5. `binary_label` (`int`): Legacy binary flag (`0` = benign, `1` = threat)
6. `url_length` through `url_entropy` (20 canonical float features matching `FEATURE_NAMES`)

### 4.2 Canonical Feature Order
The 20 numerical feature columns are serialized in the exact canonical order mandated by `ml/features/url_features.py` and `ml/models/feature_names.json`:
1. `url_length`
2. `hostname_length`
3. `num_dots`
4. `num_hyphens`
5. `num_underscores`
6. `num_slashes`
7. `num_at`
8. `num_question_marks`
9. `num_ampersands`
10. `num_equals`
11. `num_percent`
12. `num_digits`
13. `num_subdomains`
14. `is_https`
15. `has_ip_address`
16. `has_suspicious_tld`
17. `has_suspicious_keyword`
18. `path_length`
19. `query_length`
20. `url_entropy`

### 4.3 Cleanliness Verification
* **Missing / Empty Values**: 0 across all 61,417 rows.
* **NaN Values**: 0 across all $61,417 \times 20 = 1,228,340$ feature entries.
* **Infinite Values ($\pm\infty$)**: 0 across all feature entries.
* **URL Uniqueness**: 61,417 unique URLs (0 duplicate URLs).

---

## 5. Data Leakage Verification

To guarantee that evaluation results on `url_test.csv` will be completely independent and unbiased, strict set-disjointness assertions were executed between `url_test.csv` and the remaining 245,673 training records in `processed_urls.csv`:

```
┌────────────────────────────────────────────────────────────────────────┐
│                      DATA LEAKAGE AUDIT RESULTS                        │
├──────────────────────────────────────┬────────────────┬────────────────┤
│ Check Dimension                      │ Overlap Count  │ Status         │
├──────────────────────────────────────┼────────────────┼────────────────┤
│ URL Overlap (test_urls & train_urls) │ 0 URLs         │ ✅ PASSED      │
│ Domain Overlap (test_dom & train_dom)│ 0 Domains      │ ✅ PASSED      │
│ Domain Leakage Rate                  │ 0.00%          │ ✅ ZERO LEAKAGE│
└──────────────────────────────────────┴────────────────┴────────────────┘
```

Every registered domain in `url_test.csv` exists exclusively in the test fold. No model trained on the training partition has ever encountered any apex domain present in `url_test.csv`.

---

## 6. Verification Against `url_model_eval.json` Metrics

To confirm beyond mathematical doubt that `url_test.csv` is the exact test partition evaluated in Phase 1, `url_model.joblib` was loaded and evaluated on `url_test.csv` without modifying model weights or configuration.

### 6.1 Confusion Matrix Comparison

$$\mathbf{CM}_{\text{evaluated}} = \begin{bmatrix} 26337 & 619 & 1 \\ 3014 & 26570 & 82 \\ 3 & 487 & 4304 \end{bmatrix}, \quad \mathbf{CM}_{\text{expected}} = \begin{bmatrix} 26337 & 619 & 1 \\ 3014 & 26570 & 82 \\ 3 & 487 & 4304 \end{bmatrix}$$

$$\Delta \mathbf{CM} = \mathbf{CM}_{\text{evaluated}} - \mathbf{CM}_{\text{expected}} = \begin{bmatrix} 0 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$$

### 6.2 Metric Breakdown Comparison

| Metric | Evaluated on `url_test.csv` | Recorded in `url_model_eval.json` | Discrepancy |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **0.9315173323346956** | **0.9315173323346956** | **0.0000000000000000** |
| **Legitimate Precision** | 0.8972 | 0.8972 | 0.0000 |
| **Legitimate Recall** | 0.9770 | 0.9770 | 0.0000 |
| **Legitimate F1-Score** | 0.9354 | 0.9354 | 0.0000 |
| **Phishing Precision** | 0.9600 | 0.9600 | 0.0000 |
| **Phishing Recall** | 0.8956 | 0.8956 | 0.0000 |
| **Phishing F1-Score** | 0.9267 | 0.9267 | 0.0000 |
| **Malware Precision** | 0.9811 | 0.9811 | 0.0000 |
| **Malware Recall** | 0.8978 | 0.8978 | 0.0000 |
| **Malware F1-Score** | 0.9376 | 0.9376 | 0.0000 |
| **Macro Avg Precision** | 0.9461 | 0.9461 | 0.0000 |
| **Macro Avg Recall** | 0.9235 | 0.9235 | 0.0000 |
| **Macro Avg F1-Score** | 0.9332 | 0.9332 | 0.0000 |
| **Weighted Avg F1-Score** | 0.9314 | 0.9314 | 0.0000 |

The evaluation on `url_test.csv` matches `url_model_eval.json` across all metrics.

---

## 7. Artifact Integrity & Provenance Record

| Attribute | Value |
| :--- | :--- |
| **Target File Path** | `datasets/processed/url_test.csv` |
| **File Format** | RFC 4180 CSV with UTF-8 encoding |
| **File Size** | 7,614,832 bytes (~7.61 MB) |
| **Line Count** | 61,418 lines (1 header line + 61,417 data rows) |
| **SHA-256 Digest** | `bcc0d5bafe73a33dd07da504ffdaba495d63ea2557bd1e7549cff97b39a5d763` |
| **Parent Dataset SHA-256** | `990c5d52260110a3ccf935fccce0480261c7ef5fc7075b232437cc3bdf1d04a0` |
| **Model Evaluated** | `ml/models/url_model.joblib` |
| **Model Feature Names** | `ml/models/feature_names.json` |
| **Model Class Mapping** | `ml/models/class_mapping.json` |
| **Model Provenance Log** | `ml/evaluation/url_model_eval.json` |

---

## 8. Conclusion & Phase 4 Readiness

Step 4.2 is complete:
1. The held-out URL test partition was reconstructed from `processed_urls.csv`.
2. `datasets/processed/url_test.csv` has been materialized as an independent dataset with 61,417 rows and 25 columns.
3. Zero domain leakage and zero URL leakage have been proven and verified.
4. Independent evaluation on `url_model.joblib` reproduces `url_model_eval.json` with 100.00% fidelity.
5. `url_model.joblib` now possesses a clean, standalone, verified test dataset ready for independent evaluation in Phase 4.

*No models were retrained, no model weights were modified, no existing source datasets were altered, and all integrity boundaries were preserved.*

