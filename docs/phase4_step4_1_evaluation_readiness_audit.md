# PhishGuard — Phase 4: Independent ML Model Evaluation
## Step 4.1: Dataset & Evaluation Pipeline Readiness Audit

**Document Version:** 1.0.0  
**Audit Date:** November 9, 2026  
**Auditor:** PhishGuard Architecture & ML Quality Assurance  
**Status:** Audit Completed — Inspection Only (Zero Modifications to Code/Models/Data)  
**Readiness Verdict:** **PARTIALLY READY**

---

## 1. Executive Summary

As PhishGuard enters Phase 4 (Independent ML Model Evaluation), a rigorous, inspection-only audit was conducted across all existing data artifacts, trained machine learning models, evaluation scripts, documentation reports, and regression test suites.

### Key Audit Findings:
1. **Model Independence & Asymmetry:**  
   The three models in `ml/models/` operate on fundamentally different feature spaces, sample domains, and label topologies:
   - **URL Model (`url_model.joblib`)**: 3-class classifier (`0: legitimate`, `1: phishing`, `2: malware_distribution`) trained on 245,673 samples with 20 lexical features.
   - **Visual Model (`visual_model.joblib`)**: 2-class classifier (`0: unverified_candidate`, `1: phishing`) trained on 1,190 screenshot samples with 30 computer-vision features.
   - **Multimodal Model (`multimodal_model.joblib`)**: 2-class classifier (`0: unverified_candidate`, `1: phishing`) trained on 1,190 samples with 51 fused features.
2. **Data Leakage & Cross-Model Contamination:**  
   - **Within-Model Splits:** Both `visual_train.csv` vs `visual_test.csv` and `multimodal_train.csv` vs `multimodal_test.csv` exhibit **0.00% domain leakage**, **0.00% URL leakage**, and **0.00% screenshot SHA-256 hash leakage**.
   - **Cross-Model Training Contamination (Critical Vulnerability):** The URL model's training set (`url_train` derived from `processed_urls.csv`) contains **55 URLs (18.6%)** and **93 registered domains (31.4%)** that appear in `multimodal_test.csv`. Consequently, evaluating the URL model on `multimodal_test.csv` does **not** constitute an independent test.
3. **Ground-Truth Label Divergence:**  
   - Non-phishing samples in the visual and multimodal datasets originate from Tranco popularity rankings (`tranco_candidate_unverified`), mapped to `unverified_candidate`. They are **not** verified benign ground truth.
   - Non-phishing samples in the URL model dataset originate from the PhiUSIIL dataset (`134,846` crawled deep URLs), representing verified `legitimate` endpoints.
   - Malware samples (`malware_distribution`) exist **only** in the URL model dataset ($N = 24,103$). There are **0 malware samples** in the visual and multimodal datasets.
4. **Readiness Verdict:** **PARTIALLY READY**.  
   Independent evaluations for each model can be executed using existing data partitions, but a standardized 3-way benchmark across all models requires strict isolation safeguards, provenance tracking, and an explicit evaluation pipeline script.

---

## 2. Dataset Inventory

An exhaustive inspection of `datasets/` identified 14 CSV files across `datasets/raw/` and `datasets/processed/`, plus 1,658 screenshot images in `datasets/screenshots/`.

### 2.1 Complete Dataset Inventory Table

| Dataset File | File Path | Rows | Cols | Primary Target Column | Class Distribution | Provenance / Origin | Verification Status |
|---|---|:---:|:---:|:---:|---|---|:---:|
| **kaggle_urls.csv** | `datasets/raw/` | 48,812 | 3 | `label` | `0`: 24,406<br>`1`: 24,406 | Kaggle multi-source feed (URLhaus, Tranco, OpenPhish) | ⚠️ Multi-source; contains conflicting labels |
| **phishing.csv** | `datasets/raw/` | 50,175 | 8 | `target` (brand) | Verified online feeds | PhishTank community-verified feed (active threats) | ✅ 100% Verified Phishing |
| **phiusiil.csv** | `datasets/raw/` | 235,795 | 56 | `label` | `1`: 134,850 (legit)<br>`0`: 100,945 (phish) | UCI ML Repository (NIT Delhi / Prasad & Chandra 2024) | ✅ Verified live URLs (deep paths & queries) |
| **tranco.csv** | `datasets/raw/` | 999,999 | 2 | None (`rank`, `domain`) | Unlabeled | Tranco Top 1M Sites (Le Pochat et al. 2019) | ⚠️ Popularity ranking only; unverified |
| **processed_urls.csv** | `datasets/processed/` | 307,090 | 25 | `threat_category` | `phishing`: 148,141<br>`legitimate`: 134,846<br>`malware_distribution`: 24,103 | Deduplicated fusion of PhiUSIIL, Kaggle, & PhishTank | ✅ 3-Class Ground Truth for URL Model |
| **processed_threats.csv** | `datasets/processed/` | 172,244 | 25 | `threat_category` | `phishing`: 148,141<br>`malware_distribution`: 24,103 | Malicious subset extracted by `dataset_pipeline.py` | ✅ Verified threats only |
| **unverified_candidates.csv** | `datasets/processed/` | 24,400 | 6 | `threat_category` | `unverified_candidate`: 24,400 | Tranco domains quarantined by `dataset_pipeline.py` | ⚠️ Unverified Tranco candidates |
| **quarantined_conflicts.csv** | `datasets/processed/` | 6 | 6 | N/A | Quarantined conflict log | Overlapping URLs with contradictory labels (e.g. `kakaku.com`) | ⛔ Quarantined; excluded from training |
| **visual_features.csv** | `datasets/processed/` | 1,486 | 39 | `threat_category` | `unverified_candidate`: 799<br>`phishing`: 687 | Zenodo V2.0 screenshots + Tranco candidates | ⚠️ Phishing verified; Candidate unverified |
| **visual_train.csv** | `datasets/processed/` | 1,190 | 39 | `threat_category` | `unverified_candidate`: 640<br>`phishing`: 550 | 80% domain-grouped split of `visual_features.csv` | ⚠️ Phishing verified; Candidate unverified |
| **visual_test.csv** | `datasets/processed/` | 296 | 39 | `threat_category` | `unverified_candidate`: 159<br>`phishing`: 137 | 20% held-out domain-grouped split of `visual_features.csv` | ⚠️ Phishing verified; Candidate unverified |
| **multimodal_features.csv** | `datasets/processed/` | 1,486 | 60 | `threat_category` | `unverified_candidate`: 799<br>`phishing`: 687 | 51 fused features (20 URL + 1 flag + 30 visual) + 9 metadata | ⚠️ Phishing verified; Candidate unverified |
| **multimodal_train.csv** | `datasets/processed/` | 1,190 | 60 | `threat_category` | `unverified_candidate`: 640<br>`phishing`: 550 | 80% domain-grouped partition for multimodal model | ⚠️ Phishing verified; Candidate unverified |
| **multimodal_test.csv** | `datasets/processed/` | 296 | 60 | `threat_category` | `unverified_candidate`: 159<br>`phishing`: 137 | 20% held-out domain-grouped partition for multimodal model | ⚠️ Phishing verified; Candidate unverified |

### 2.2 Screenshot Raw Images Inventory
- **Location:** `datasets/screenshots/raw/Phishing dataset/image/`
- **Total Images:** 1,658 files (PNG/JPEG)
  - `image/legitimate/`: 829 screenshots (Tranco candidate captures)
  - `image/phishing/`: 829 screenshots (PhishTank/Zenodo phishing captures)
- **Filtered & Cleaned:** 1,486 valid screenshots passed image validation (width $\ge 100$, height $\ge 100$, decodable, non-corrupt) and were processed into `visual_features.csv`.

### 2.3 Semantic Ground-Truth Distinction
1. **Verified Legitimate (`legitimate`):**  
   - Present **only** in `processed_urls.csv` ($N = 134,846$).
   - Sourced from the **PhiUSIIL** academic dataset. Every URL was dynamically validated against active web servers and verified clean of malicious signatures.
   - Contains natural web directory hierarchies, query strings, and subpaths.
2. **Unverified Candidates (`unverified_candidate`):**  
   - Present in `unverified_candidates.csv` ($N = 24,400$), `visual_features.csv` ($N = 799$), and `multimodal_features.csv` ($N = 799$).
   - Sourced from Tranco top-1M domain rankings.
   - Represent flat, bare apex domains (`path_length = 0`, `query_length = 0`).
   - **Never auto-labeled as verified legitimate**. Popularity rankings cannot guarantee absence of subpath compromise or malicious user redirects.
3. **Malware Distribution (`malware_distribution`):**  
   - Present **only** in `processed_urls.csv` ($N = 24,103$) and `processed_threats.csv` ($N = 24,103$).
   - Sourced from URLhaus feeds via Kaggle.
   - Represents executable payloads, binary droppers (`.exe`, `.sh`, `.bin`), raw IP addresses, and direct attack vectors. Completely absent from visual/multimodal sets.

---

## 3. Model Inventory

Inspection of `ml/models/` verified all three serialized model files, metadata JSON files, and class configurations.

### 3.1 Model Architecture Matrix

| Model Attribute | Standalone URL Model | Standalone Visual Model | Dedicated Multimodal Model |
|---|---|---|---|
| **Binary Artifact Path** | `ml/models/url_model.joblib` | `ml/models/visual_model.joblib` | `ml/models/multimodal_model.joblib` |
| **File Size on Disk** | 127,954,673 bytes (~122 MB) | 2,586,569 bytes (~2.46 MB) | 732,649 bytes (~715 KB) |
| **Estimator Type** | `sklearn.ensemble.RandomForestClassifier` | `sklearn.ensemble.RandomForestClassifier` | `sklearn.ensemble.RandomForestClassifier` |
| **Number of Estimators** | 100 trees | 100 trees | 100 trees |
| **Max Features Parameter** | `sqrt` | `sqrt` | `log2` |
| **Random State** | 42 | 42 | 42 |
| **Input Feature Count** | **20 features** | **30 features** | **51 fused features** |
| **Class Count** | **3 classes** | **2 classes** | **2 classes** |
| **Class Topology** | `0`: legitimate<br>`1`: phishing<br>`2`: malware_distribution | `0`: unverified_candidate<br>`1`: phishing | `0`: unverified_candidate<br>`1`: phishing |
| **Feature Names Metadata** | `ml/models/feature_names.json` | `ml/models/visual_feature_names.json` | `ml/models/multimodal_feature_names.json` |
| **Class Mapping Metadata** | `ml/models/class_mapping.json` | `ml/models/visual_class_mapping.json` | `ml/models/multimodal_class_mapping.json` |
| **Training Sample Count** | 245,673 samples | 1,190 samples | 1,190 samples |
| **Training Dataset** | `datasets/processed/processed_urls.csv` | `datasets/processed/visual_train.csv` | `datasets/processed/multimodal_train.csv` |
| **Corresponding Test File** | ⚠️ Split held in `processed_urls.csv` (reproducible, $N = 61,417$ / $61,559$) | ✅ `datasets/processed/visual_test.csv` ($N = 296$) | ✅ `datasets/processed/multimodal_test.csv` ($N = 296$) |

### 3.2 Metadata Invariant Validation
- All three models load without warnings using `joblib.load()`.
- Feature counts (`n_features_in_`) match their metadata definitions:
  - URL Model: exactly 20 features.
  - Visual Model: exactly 30 features.
  - Multimodal Model: exactly 51 features ($20\text{ URL} + 1\text{ visual availability flag} + 30\text{ visual}$).
- Class mapping JSON files accurately describe each model's internal classes.

---

## 4. Existing Evaluation Assets

An audit was conducted of `ml/evaluation/`, `ml/training/`, `tests/`, and `docs/`.

### 4.1 Evaluation Scripts (`ml/evaluation/` & `ml/training/`)
1. **`ml/evaluation/audit_multimodal_model.py`:**
   - Standalone, read-only audit script for `multimodal_model.joblib`.
   - Evaluates domain leakage, URL leakage, hash leakage, true feature ablation (URL-only masked vs visual-only masked), and compares against standalone models on `multimodal_test.csv`.
   - Generates `multimodal_robustness_audit.json` and `docs/multimodal_robustness_audit.md`.
2. **`ml/training/train_url_model.py`:**
   - Computes accuracy, macro/weighted precision, recall, F1, 3-class confusion matrix, and per-class reports during training. Saves `url_model_eval.json`.
3. **`ml/training/train_visual_model.py`:**
   - Computes 5-fold CV on training set and held-out test metrics on `visual_test.csv`. Saves `visual_model_eval.json`.
4. **`ml/training/train_multimodal_model.py`:**
   - Evaluates 5 hyperparameter candidates via 5-fold CV on `multimodal_train.csv`. Evaluates best candidate on `multimodal_test.csv`. Saves `multimodal_model_eval.json`.

### 4.2 Stored Evaluation Reports & Artifacts
- **JSON Evaluation Artifacts:**
  - `ml/evaluation/url_model_eval.json` (Phase 1 URL model metrics on held-out split of `processed_urls.csv`).
  - `ml/evaluation/visual_model_eval.json` (Visual model test metrics on `visual_test.csv`).
  - `ml/evaluation/multimodal_model_eval.json` (Multimodal model test metrics and 3-way comparison on `multimodal_test.csv`).
  - `ml/evaluation/multimodal_robustness_audit.json` (Ablation, leakage, and error analysis).
  - `ml/evaluation/multimodal_compatibility_audit.json` (Feature fusion compatibility audit).
- **Markdown Documentation Reports:**
  - `docs/evaluation_metric_reconciliation.md` (Detailed mathematical reconciliation of ROC-AUC metrics and out-of-distribution domain shift).
  - `docs/multimodal_robustness_audit.md` (Ablation and robustness report).
  - `docs/multimodal_model_evaluation.md` (Multimodal training and evaluation summary).
  - `docs/visual_model_evaluation.md` (Visual model training and evaluation summary).
  - `docs/dataset_quality_audit.md` (Raw dataset ingestion and conflict audit).

### 4.3 Test Suite Coverage (`tests/`)
- `tests/test_evaluation_metric_reconciliation.py` (Validates metric consistency between JSON records and Python calculations).
- `tests/test_multimodal_robustness_audit.py` (Tests zero domain/URL/hash leakage, feature vector uniqueness, and ablation logic).
- `tests/test_train_url_model.py`, `tests/test_train_visual_model.py`, `tests/test_train_multimodal_model.py` (Unit tests for training workflows using synthetic datasets).

---

## 5. Data Leakage Audit

A comprehensive leakage audit was executed across all datasets and models using programmatic hashing, domain extraction, and cross-dataset indexing.

### 5.1 Internal Train/Test Split Leakage (Within Modality)

| Verification Dimension | Visual Splits (`visual_train` vs `visual_test`) | Multimodal Splits (`multimodal_train` vs `multimodal_test`) | Target Standard | Status |
|---|:---:|:---:|:---:|:---:|
| **Exact URL Overlap** | **0** (0.00%) | **0** (0.00%) | 0 | ✅ Zero Leakage |
| **Normalized URL Overlap** | **0** (0.00%) | **0** (0.00%) | 0 | ✅ Zero Leakage |
| **Registered Domain Overlap** | **0** (0.00%) | **0** (0.00%) | 0 | ✅ Zero Leakage |
| **Screenshot SHA-256 Overlap** | **0** (0.00%) | **0** (0.00%) | 0 | ✅ Zero Leakage |
| **Exact Visual Vector Overlap** | **0** (0.00%) | **0** (0.00%) | 0 | ✅ Zero Leakage |
| **Metadata Exclusion in Inputs** | All 9 metadata columns excluded | All 9 metadata columns excluded | Excluded | ✅ Zero Leakage |

### 5.2 Cross-Model Data Leakage & Training Contamination (Critical Finding)

When cross-referencing `multimodal_test.csv` ($N = 296$) against the URL model's training dataset (`processed_urls.csv`, $N = 307,090$):

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        CROSS-MODEL DATA CONTAMINATION AUDIT                            │
├─────────────────────────────────────────────────────────────┬──────────────────────────┤
│ Metric                                                      │ Count / Rate             │
├─────────────────────────────────────────────────────────────┼──────────────────────────┤
│ Total Samples in multimodal_test.csv                        │ 296 samples              │
│ Total Registered Domains in multimodal_test.csv             │ 296 unique domains       │
│ Overlap with processed_urls.csv (Total)                     │ 65 URLs, 111 domains     │
│ Overlap with URL Model Training Set (url_train)             │ 55 URLs (18.6%)          │
│ Domain Overlap with URL Model Training Set (url_train)      │ 93 Domains (31.4%)       │
│ Overlap with URL Model Test Set (url_test)                  │ 10 URLs, 18 domains      │
└─────────────────────────────────────────────────────────────┴──────────────────────────┘
```

* **Impact on 3-Way Comparative Evaluation:**  
  Because **93 of the 296 domains (31.4%)** in `multimodal_test.csv` were part of the training set used to fit `url_model.joblib`, evaluating the URL model on `multimodal_test.csv` exposes it to training data. Any comparative benchmark that presents `multimodal_test.csv` as an "independent 3-way test set" without disclosing this overlap violates independent evaluation standards.

### 5.3 Model Selection vs Final Evaluation Leakage
- **Multimodal Model:** Model selection was performed via 5-fold cross-validation on `multimodal_train.csv` ($N = 1,190$). The held-out test partition ($N = 296$) was evaluated **only once** on the final selected model. No hyperparameter tuning touched the test set.
- **Visual Model:** 5-fold CV was conducted strictly on `visual_train.csv` ($N = 1,190$). The test partition ($N = 296$) remained held out.
- **URL Model:** The default 100-tree Random Forest was trained on `url_train` and evaluated on `url_test`. No multi-round test set snooping occurred.

### 5.4 Dataset Ordering Bias Analysis
- In `processed_urls.csv`, data appears in large blocks by source (only 591 class transitions across 307,090 rows; first rows are phishing, last rows are legitimate).
- **Vulnerability:** A naive sequential split (e.g. first 80% train, last 20% test) would produce a catastrophic 100% legitimate test set.
- **Protection:** All official pipelines utilize `split_by_registered_domain` with `stratify_by_category=True` and fixed `random_state=42`, which groups domains and shuffles them uniformly, mitigating sequential bias.
- In `visual_train.csv`, `visual_test.csv`, `multimodal_train.csv`, and `multimodal_test.csv`, each row represents a unique domain ($1,190$ unique domains in train, $296$ in test). Labels alternate frequently (122 transitions in train, 30 in test).

---

## 6. Evaluation Readiness Assessment

We evaluate the feasibility and fairness of four distinct evaluation configurations:

### 6.1 Can We Fairly Evaluate the URL Model Independently?
* **Verdict:** **PARTIALLY READY**
* **Capabilities:**
  - The URL model can be evaluated on its reproducible held-out test split ($N = 61,417$ / $61,559$) from `processed_urls.csv`.
  - Re-executing inference yields **95.09% accuracy**, **0.9548 Macro F1**, **0.9888 ROC-AUC (OvR Macro)** across all 3 classes.
  - Zero domain leakage between `url_train` and `url_test` (0 overlapping domains).
* **Blockers / Deficiencies:**
  - `url_test.csv` was **not persisted as an independent file on disk** during training. It exists only as part of `processed_urls.csv`.
  - There is **no dedicated evaluation script** (e.g. `ml/evaluation/evaluate_url_model.py`) to run this standalone evaluation without re-splitting.

### 6.2 Can We Fairly Evaluate the Visual Model Independently?
* **Verdict:** **PARTIALLY READY**
* **Capabilities:**
  - `visual_test.csv` ($N = 296$) exists as an independent, held-out file on disk.
  - 0.00% domain leakage and 0.00% hash leakage against `visual_train.csv`.
  - Re-executing inference yields **80.07% accuracy**, **0.7982 Macro F1**, **0.8491 ROC-AUC**, **15.09% False Positive Rate**.
* **Blockers / Deficiencies:**
  - No standalone evaluation script exists in `ml/evaluation/` (only evaluated in training and multimodal audit).
  - Ground-truth limitation: Non-phishing samples are Tranco popularity candidates (`unverified_candidate`), not verified benign endpoints.
  - No malware samples are evaluated (binary only).

### 6.3 Can We Fairly Evaluate the Multimodal Model Independently?
* **Verdict:** **READY (With Governance Caveats)**
* **Capabilities:**
  - `multimodal_test.csv` ($N = 296$) exists as an independent, held-out file on disk with all 51 features.
  - Zero domain leakage and zero hash leakage against `multimodal_train.csv`.
  - A standalone audit script (`ml/evaluation/audit_multimodal_model.py`) already exists.
  - Re-executing inference yields **98.65% accuracy**, **100.0% precision**, **97.08% recall**, **0.9864 Macro F1**, **0.9987 ROC-AUC**, **0.00% False Positive Rate**.
  - Ablation testing confirms URL-only masked ablation yields **96.62% accuracy**.
* **Blockers / Deficiencies:**
  - Lacks evaluation on malware distribution threats (multimodal model is strictly binary).
  - Candidate class consists of Tranco candidates, requiring governance disclaimer.

### 6.4 Can We Fairly Evaluate All Three Models on the Same Eligible Test Samples?
* **Verdict:** **NOT READY FOR STANDARDIZED BENCHMARK (Exploratory Comparison Only)**
* **Critical Reasons:**
  1. **Cross-Model Training Leakage:** As proven in Section 5.2, 55 URLs (18.6%) and 93 domains (31.4%) in `multimodal_test.csv` were in the URL model's training set. This invalidates `multimodal_test.csv` as an independent test set for the URL model.
  2. **Severe Out-of-Distribution Domain Shift:** `multimodal_test.csv` candidates are bare apex domains (`path_length = 0`), which the URL model (trained on deep URLs) flags as phishing, resulting in 120 false positives on 159 candidates (59.46% accuracy, 0.4664 ROC-AUC).
  3. **Class Space Incompatibility:** The URL model is a 3-class model evaluated on a 2-class dataset with 0 malware samples. Collapsing class 2 into non-phishing alters its probability distribution.
  4. **Policy Decision:** A 3-way evaluation on `multimodal_test.csv` can be reported **only** as an exploratory cross-modal diagnostic with explicit disclosures regarding domain shift and training overlap, **never** as a definitive benchmark of URL model efficacy.

---

## 7. Comprehensive Model Benchmark Table (Current Existing Data)

Evaluating all three models on their respective available test partitions yields the following reproducible results:

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 PHISHGUARD MODEL EVALUATION BASELINE TABLE                                       │
├──────────────────────────┬─────────────────────────────┬──────────────────────────┬──────────────────────────────┤
│ Metric                   │ URL Model (Held-Out Split)  │ Visual Model (Held-Out)  │ Multimodal Model (Held-Out)  │
├──────────────────────────┼─────────────────────────────┼──────────────────────────┼──────────────────────────────┤
│ Evaluated Model          │ `url_model.joblib`          │ `visual_model.joblib`    │ `multimodal_model.joblib`    │
│ Evaluation Dataset       │ Held-out `processed_urls`   │ `visual_test.csv`        │ `multimodal_test.csv`        │
│ Test Sample Count (N)    │ 61,559 samples              │ 296 samples              │ 296 samples                  │
│ Number of Classes        │ 3 classes                   │ 2 classes                │ 2 classes                    │
│ Accuracy                 │ **95.09%**                  │ **80.07%**               │ **98.65%**                   │
│ Precision (Macro)        │ **0.9619**                  │ **0.8018**               │ **0.9868**                   │
│ Precision (Positive)     │ 0.9877 (Phish: 0.979)       │ **0.8095** (Phish)       │ **1.0000** (Phish)           │
│ Recall (Macro)           │ **0.9496**                  │ **0.7968**               │ **0.9854**                   │
│ Recall (Positive)        │ 0.9182 (Phish)              │ **0.7445** (Phish)       │ **0.9708** (Phish)           │
│ F1-Score (Positive)      │ 0.9474 (Phish)              │ **0.7757** (Phish)       │ **0.9852** (Phish)           │
│ Macro F1                 │ **0.9548**                  │ **0.7982**               │ **0.9864**                   │
│ Weighted F1              │ **0.9509**                  │ **0.7998**               │ **0.9865**                   │
│ False Positive Rate      │ Legitimate: 6.91%           │ Candidate: **15.09%**    │ Candidate: **0.00%**         │
│                          │ Phishing: 1.83%             │ (24 / 159 false alarms)  │ (0 / 159 false alarms)       │
│                          │ Malware: 0.09%              │                          │                              │
│ ROC-AUC                  │ **0.9888** (OvR Macro)      │ **0.8491**               │ **0.9987**                   │
│ Confusion Matrix         │ [[26656,  307,    0],       │ [[135, 24],              │ [[159,  0],                  │
│                          │  [ 2386, 27350,   52],       │  [ 35, 102]]             │  [  4, 133]]                 │
│                          │  [    3,  275, 4530]]       │                          │                              │
└──────────────────────────┴─────────────────────────────┴──────────────────────────┴──────────────────────────────┘
```

---

## 8. Recommendations for Phase 4 Implementation

To establish a defensible, reproducible Phase 4 evaluation pipeline while strictly adhering to the constraint of **not downloading new datasets or modifying model files**, the following steps are recommended:

### 8.1 Persist Independent Test Artifacts
- **Create `datasets/processed/url_test.csv`:**  
  Persist the exact 61,559 held-out records from `processed_urls.csv` (using the deterministic seed `42` and `split_by_registered_domain`) as a dedicated test file with its SHA-256 manifest. This achieves structural parity with `visual_test.csv` and `multimodal_test.csv`.

### 8.2 Build a Unified Evaluation Script
- **Create `ml/evaluation/evaluate_models.py`:**  
  Implement a standardized evaluation runner that:
  1. Evaluates the URL Model independently on `url_test.csv` across all 3 classes (Accuracy, Macro/Weighted Precision, Recall, F1, 3x3 Confusion Matrix, OvR ROC-AUC, per-class FPR).
  2. Evaluates the Visual Model independently on `visual_test.csv` across both classes (Accuracy, Precision, Recall, F1, Macro F1, 2x2 Confusion Matrix, ROC-AUC, FPR).
  3. Evaluates the Multimodal Model independently on `multimodal_test.csv` across both classes, including its masked ablation modes.
  4. Conducts an exploratory 3-way comparative evaluation on `multimodal_test.csv`, accompanied by automated provenance logging that explicitly reports:
     - The 55 training overlap URLs.
     - The 93 training overlap domains.
     - The out-of-distribution bare domain shift.
  5. Outputs a single consolidated JSON report (`ml/evaluation/independent_model_evaluation.json`) and Markdown summary (`docs/phase4_independent_model_evaluation.md`).

### 8.3 Required Metrics Specification
Every evaluation run must record:
- Overall Accuracy
- Precision (Per-Class, Macro, and Weighted)
- Recall / Sensitivity (Per-Class, Macro, and Weighted)
- F1-Score (Per-Class, Macro, and Weighted)
- Full Confusion Matrix (with explicit class labels)
- False Positive Rate ($FPR = FP / (FP + TN)$)
- ROC-AUC (Binary ROC-AUC for Visual and Multimodal; Macro One-vs-Rest ROC-AUC for 3-class URL model)
- Class Support counts

---

## 9. Final Audit Verdict

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               FINAL AUDIT VERDICT                                      │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│                                  PARTIALLY READY                                       │
│                                                                                        │
│  Reasoning:                                                                            │
│  1. URL Model: Ready for independent evaluation via reproducible domain split, but      │
│     lacks a standalone url_test.csv file and dedicated evaluation script.              │
│  2. Visual Model: Ready for independent evaluation on visual_test.csv, but candidate   │
│     class has Tranco unverified limitation and lacks a standalone evaluation script.   │
│  3. Multimodal Model: Ready for independent evaluation on multimodal_test.csv with     │
│     existing audit scripts, but lacks malware evaluation.                              │
│  4. Joint 3-Way Evaluation: NOT READY for an unqualified benchmark because 31.4% of   │
│     multimodal_test.csv domains were present in URL model training, and Tranco bare    │
│     domains induce severe out-of-distribution false alarms on the URL model.           │
│                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

