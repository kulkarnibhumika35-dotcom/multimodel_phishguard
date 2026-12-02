# PhishGuard — Unified Independent Model Evaluation Report

> [!IMPORTANT]
> **Authoritative Evaluation Record (Phase 4 — Step 4.3)**
> This document reports independent evaluations of all three PhishGuard models on their respective held-out test datasets.
> All evaluations were executed via `ml/evaluation/evaluate_models.py` in read-only inference mode.
> **Authoritative URL Accuracy is 93.151733%** on `datasets/processed/url_test.csv` ($N = 61,417$). The deprecated 95.09% figure
> (derived in Step 4.1 from a non-canonical dynamic re-split suffering from 64.07% training set leakage) is superseded.
> **Semantic Safeguard**: Multimodal and visual class 0 represents `unverified_candidate` (Tranco popularity candidates), NOT verified legitimate sites.

**Generated:** 2026-11-09 09:22:43 UTC  
**Evaluation Suite:** `ml/evaluation/evaluate_models.py`  
**Output Directory:** `reports/phase4/`  

---

## 1. Executive Summary

The PhishGuard detection architecture comprises three specialized machine learning models that operate within a hierarchical Decision Arbiter:
1. **URL Lexical & Structural Classifier** (`url_model.joblib`): Primary standalone model; performs 3-class classification across **legitimate**, **phishing**, and **malware_distribution** using 20 URL features.
2. **Visual Screenshot Appearance Classifier** (`visual_model.joblib`): Standalone visual analysis model; performs 2-class binary classification across **unverified_candidate** and **phishing** using 30 computer vision features.
3. **Multimodal Feature-Fused Classifier** (`multimodal_model.joblib`): High-accuracy hybrid model; performs 2-class binary classification across **unverified_candidate** and **phishing** using 51 concatenated features (20 URL + 1 visual indicator + 30 visual).

### Key High-Level Findings

| Evaluation Metric | URL Classifier (`url_model.joblib`) | Visual Classifier (`visual_model.joblib`) | Multimodal Classifier (`multimodal_model.joblib`) |
|---|---|---|---|
| **Evaluation Dataset** | `url_test.csv` | `visual_test.csv` | `multimodal_test.csv` |
| **Sample Size (N)** | **61,417** | **296** | **296** |
| **Feature Dimensions** | 20 features | 30 features | 51 features |
| **Classification Task** | 3-Class Multiclass | 2-Class Binary | 2-Class Binary |
| **Overall Accuracy** | **93.1517%** | **80.0676%** | **98.6486%** |
| **Macro Precision** | 0.9461 | 0.8018 | 0.9877 |
| **Macro Recall** | 0.9235 | 0.7968 | 0.9854 |
| **Macro F1-Score** | **0.9332** | **0.7982** | **0.9864** |
| **Weighted F1-Score** | 0.9314 | 0.7998 | 0.9865 |
| **ROC-AUC (Macro / Binary)** | 0.9804 (OvR Macro) | 0.8491 (Binary) | 0.9987 (Binary) |
| **Phishing Precision** | 0.9600 | 0.8095 | 1.0000 |
| **Phishing Recall** | 0.8956 | 0.7445 | 0.9708 |
| **Phishing F1-Score** | 0.9267 | 0.7757 | 0.9852 |

> [!WARNING]
> **DO NOT DIRECTLY COMPARE METRICS ACROSS ASYMMETRIC POPULATIONS**
> While the Multimodal model achieves 98.65% accuracy on its screenshot-verified test partition ($N = 296$), this metric cannot be directly compared to the URL model's 93.15% accuracy on $N = 61,417$. The URL test set is over **207 times larger**, spans hundreds of additional top-level domains, and solves a harder 3-class problem including malware isolation.

---

## 2. Evaluation Methodology

### 2.1 Independent Read-Only Execution Protocol
The evaluation pipeline (`ml/evaluation/evaluate_models.py`) strictly enforces isolation between model evaluation and training:
1. **Read-Only Model Loading:** Model artifacts are loaded via `joblib.load()` without retraining or parameter alteration.
2. **Pre-Evaluation Integrity Checks:**
   - Verified canonical feature ordering and schema completeness against official metadata JSON files (`feature_names.json`, `visual_feature_names.json`, `multimodal_feature_names.json`).
   - Enforced strict numerical data types (`float64`).
   - Validated complete absence of `NaN`, null, or infinite (`np.isinf`) values across all feature matrices.
   - Verified target column categories against official class mapping dictionaries.
3. **Deterministic Inference:** Predictions and probability matrices are obtained using standard scikit-learn APIs (`predict()` and `predict_proba()`) operating on raw feature arrays (`X.values`) to prevent warnings.
4. **Metric Standardizations:**
   - Accuracy: $\frac{\sum_{i} CM[i, i]}{\sum_{i, j} CM[i, j]}$
   - Per-Class True Positives ($TP_c = CM[c, c]$), False Positives ($FP_c = \sum_{i \neq c} CM[i, c]$), False Negatives ($FN_c = \sum_{j \neq c} CM[c, j]$), True Negatives ($TN_c = \sum_{i \neq c} \sum_{j \neq c} CM[i, j]$).
   - False Positive Rate per class: $FPR_c = \frac{FP_c}{FP_c + TN_c}$.
   - Multi-class ROC-AUC computed using One-vs-Rest (OvR) macro-averaging and weighted-averaging.
   - Binary ROC-AUC computed directly on the predicted probability of the positive class (phishing).

---

## 3. Dataset Descriptions and Class Distributions

### 3.1 Test Dataset Provenance and Integrity

| Dataset Name | File Path | SHA-256 Checksum | Sample Count | Feature Columns | Provenance & Source Sources |
|---|---|---|---|---|---|
| `url_test.csv` | `datasets/processed/url_test.csv` | `bcc0d5bafe73a33dd07da504ffdaba495d63ea2557bd1e7549cff97b39a5d763` | 61,417 | 20 features | Canonical held-out 20% split of `processed_urls.csv`. PhishTank, OpenPhish, URLhaus, Tranco/Alexa verified benign. |
| `visual_test.csv` | `datasets/processed/visual_test.csv` | `79126ed6fd2f658e1fd2ff04cc7a20e421b4f531a514bbed4bb8efdcd1486400` | 296 | 30 features | Zenodo 10.5281/zenodo.18349282 screenshot collection. PhishTank verified phishing screenshots + Tranco homepages. |
| `multimodal_test.csv` | `datasets/processed/multimodal_test.csv` | `22bf33edd5b091983dfb6121fdc5e6c3e10295f66fb4204e61ba08da70dec366` | 296 | 51 features | Paired multimodal set; 20 URL features + `has_visual_features` indicator + 30 visual screenshot features. |

### 3.2 Target Class Distribution Breakdown

#### URL Model Test Set (`url_test.csv`, N = 61,417)
```text
Class 0 - legitimate:            26,957 samples (43.89%)
Class 1 - phishing:              29,666 samples (48.30%)
Class 2 - malware_distribution:   4,794 samples ( 7.81%)
Total Samples:                   61,417 samples (100.00%)
```

#### Visual & Multimodal Model Test Sets (`visual_test.csv` & `multimodal_test.csv`, N = 296)
```text
Class 0 - unverified_candidate:     159 samples (53.72%)
Class 1 - phishing:                 137 samples (46.28%)
Total Samples:                      296 samples (100.00%)
```

---

## 4. Individual Model Results

### 4.1 URL Model (`url_model.joblib`)
- **Model Architecture:** Random Forest (100 estimators, Gini impurity, max_features='sqrt')
- **Overall Accuracy:** **93.1517%** (0.93151733)
- **Macro Averages:** Precision = 0.9461, Recall = 0.9235, F1-Score = **0.9332**
- **Weighted Averages:** Precision = 0.9341, Recall = 0.9315, F1-Score = **0.9314**
- **ROC-AUC (One-vs-Rest):** Macro = **0.9804**, Weighted = **0.9751**

#### Per-Class Performance Breakdown
| Class Name | Precision | Recall | F1-Score | Support | TP | FP | FN | TN | FPR |
|---|---|---|---|---|---|---|---|---|---|
| `legitimate` | 0.8972 | 0.9770 | 0.9354 | 26,957 | 26,337 | 3,017 | 620 | 31,443 | 8.76% |
| `phishing` | 0.9600 | 0.8956 | 0.9267 | 29,666 | 26,570 | 1,106 | 3,096 | 30,645 | 3.48% |
| `malware_distribution` | 0.9811 | 0.8978 | 0.9376 | 4,794 | 4,304 | 83 | 490 | 56,540 | 0.15% |

```text
Scikit-Learn Classification Report:
precision    recall  f1-score   support

          legitimate       0.90      0.98      0.94     26957
            phishing       0.96      0.90      0.93     29666
malware_distribution       0.98      0.90      0.94      4794

            accuracy                           0.93     61417
           macro avg       0.95      0.92      0.93     61417
        weighted avg       0.93      0.93      0.93     61417
```

---

### 4.2 Visual Model (`visual_model.joblib`)
- **Model Architecture:** Random Forest (100 estimators, max_features='sqrt')
- **Overall Accuracy:** **80.0676%** (0.80067568)
- **Macro Averages:** Precision = 0.8018, Recall = 0.7968, F1-Score = **0.7982**
- **Weighted Averages:** Precision = 0.8012, Recall = 0.8007, F1-Score = **0.7998**
- **ROC-AUC (Binary):** **0.8491**

#### Per-Class Performance Breakdown
| Class Name | Precision | Recall | F1-Score | Support | TP | FP | FN | TN | FPR |
|---|---|---|---|---|---|---|---|---|---|
| `unverified_candidate` | 0.7941 | 0.8491 | 0.8207 | 159 | 135 | 35 | 24 | 102 | 25.55% |
| `phishing` | 0.8095 | 0.7445 | 0.7757 | 137 | 102 | 24 | 35 | 135 | 15.09% |

```text
Scikit-Learn Classification Report:
precision    recall  f1-score   support

unverified_candidate       0.79      0.85      0.82       159
            phishing       0.81      0.74      0.78       137

            accuracy                           0.80       296
           macro avg       0.80      0.80      0.80       296
        weighted avg       0.80      0.80      0.80       296
```

---

### 4.3 Multimodal Model (`multimodal_model.joblib`)
- **Model Architecture:** Random Forest (100 estimators, max_features='log2', tuned hyper-parameters)
- **Overall Accuracy:** **98.6486%** (0.98648649)
- **Macro Averages:** Precision = 0.9877, Recall = 0.9854, F1-Score = **0.9864**
- **Weighted Averages:** Precision = 0.9868, Recall = 0.9865, F1-Score = **0.9865**
- **ROC-AUC (Binary):** **0.9987**

#### Per-Class Performance Breakdown
| Class Name | Precision | Recall | F1-Score | Support | TP | FP | FN | TN | FPR |
|---|---|---|---|---|---|---|---|---|---|
| `unverified_candidate` | 0.9755 | 1.0000 | 0.9876 | 159 | 159 | 4 | 0 | 133 | 2.92% |
| `phishing` | 1.0000 | 0.9708 | 0.9852 | 137 | 133 | 0 | 4 | 159 | 0.00% |

```text
Scikit-Learn Classification Report:
precision    recall  f1-score   support

unverified_candidate       0.98      1.00      0.99       159
            phishing       1.00      0.97      0.99       137

            accuracy                           0.99       296
           macro avg       0.99      0.99      0.99       296
        weighted avg       0.99      0.99      0.99       296
```

---

## 5. Confusion Matrices

### 5.1 URL Model Confusion Matrix ($N = 61,417$)
```text
Predicted ->           legitimate   phishing   malware_distribution   Total Actual
True legitimate             26337        619                      1          26957
True phishing                3014      26570                     82          29666
True malware_dist               3        487                   4304           4794
Total Predicted             29354      27676                   4387          61417
```

Visual artifact: [`url_confusion_matrix.png`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/url_confusion_matrix.png)

### 5.2 Visual Model Confusion Matrix ($N = 296$)
```text
Predicted ->               unverified_candidate   phishing   Total Actual
True unverified_candidate                    135         24            159
True phishing                                 35        102            137
Total Predicted                              170        126            296
```

Visual artifact: [`visual_confusion_matrix.png`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/visual_confusion_matrix.png)

### 5.3 Multimodal Model Confusion Matrix ($N = 296$)
```text
Predicted ->               unverified_candidate   phishing   Total Actual
True unverified_candidate                    159          0            159
True phishing                                  4        133            137
Total Predicted                              163        133            296
```

Visual artifact: [`multimodal_confusion_matrix.png`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/reports/phase4/multimodal_confusion_matrix.png)

---

## 6. Model-Specific Limitations

### 6.1 URL Model Limitations
1. **Structural Blindness to Visual Masquerade:** The URL model operates purely on string tokens, lengths, character distributions, and suspicious TLD patterns. Attackers hosting phishing login pages on reputable SaaS providers (e.g. `*.firebaseapp.com`, `*.pages.dev`, `*.blob.core.windows.net`, `docs.google.com/forms`) present benign structural metrics, leading to false negatives.
2. **Open Redirects and URL Shorteners:** The URL model does not follow HTTP redirects; shortened URLs (e.g. `bit.ly`, `tinyurl.com`) conceal their destination payload from lexical analysis.
3. **False Positive Trade-off:** Legitimate URLs with high complexity (deep deep-linking, OAuth callbacks, tracking tokens) suffer an 8.76% False Positive Rate.

### 6.2 Visual Model Limitations
1. **Low Standalone Phishing Recall (74.45%):** Missing 35 out of 137 phishing attacks (25.55% false negative rate) makes the visual model unsuitable as a primary security gateway.
2. **Visual Ambiguity and Rendering Noise:** Generic website layouts, login modals, blank rendered viewports, Cloudflare 'Verify you are human' turnstiles, and cookie consent overlays frequently confuse color histograms and edge density features.
3. **Latency and Browser Dependency:** Capturing a screenshot requires active headless browser rendering (1.5s to 3.5s per request), introducing substantial operational latency and vulnerability to rendering crashes.

### 6.3 Multimodal Model Limitations
1. **Binary-Only Scope (No Native Malware Handling):** The multimodal classifier was trained exclusively on phishing vs. candidate datasets ($N=296$). It has no concept of malware distribution and would classify malware payloads as candidates unless preempted by the URL model.
2. **High Reliance on Paired Modality:** When screenshots fail to capture (e.g. browser permission denied, timeout, restricted chrome:// scheme), the multimodal classifier cannot execute and the system must gracefully fall back to the standalone URL model.
3. **Sample Size Constraints:** The model has been verified on $N=296$ test samples. While performance on this sample is outstanding (98.65% accuracy), statistical confidence intervals are wider than those of the 61,417-sample URL model.

---

## 7. Dataset Provenance and Leakage Considerations

### 7.1 Reconstructed URL Held-Out Test Set (`url_test.csv`)
- **Integrity Verification:** Materialized during Phase 4 Step 4.2 using the original train/test split procedure (`random_state=42`, `test_size=0.20`, domain-grouped stratification).
- **Domain Leakage:** Audited in `docs/phase4_step4_2_url_test_materialization.md` and verified to have **0 domain leakage (0.00%)** against the training set.
- **Resolution of the 95.09% vs. 93.15% Discrepancy:** The Step 4.2.1 investigation (`docs/phase4_step4_2_1_url_accuracy_discrepancy_audit.md`) conclusively established that the 95.09% figure reported in Step 4.1 was evaluated on a non-canonical dynamic re-split containing **39,443 training samples (64.07% leakage)**. The authoritative, mathematically untainted accuracy is **93.151733%**.

### 7.2 Visual and Multimodal Test Sets (`visual_test.csv` & `multimodal_test.csv`)
- **Integrity Verification:** Sourced from Zenodo V2.0 benchmark collection (`datasets/processed/`).
- **Data Leakage Audits:** Step 2.7 audit confirmed 0 domain overlap and 0 perceptual image hash overlap between train and test splits.
- **Critical Limitation — Unverified Candidate Semantics:** In both visual and multimodal datasets, the benign class was compiled from popular Tranco ranking domains (`unverified_candidate`), not verified human-inspected safe landing pages. In accordance with system-wide safety guidelines, these must never be labeled as verified legitimate.

---

## 8. Cross-Model Comparison & Population Asymmetry Warnings

> [!CAUTION]
> **METHODOLOGICAL SAFEGUARD: DO NOT CONFLATE ASYMMETRIC POPULATIONS**
> Directly asserting that 'the Multimodal Model is superior to the URL Model because 98.65% > 93.15%' violates scientific rigor. The evaluation populations differ fundamentally across sample volume, domain diversity, feature domains, and threat taxonomies.

### 8.1 Comparison Matrix

| Dimension | URL Classifier (`url_model.joblib`) | Visual Classifier (`visual_model.joblib`) | Multimodal Classifier (`multimodal_model.joblib`) | Methodological Impact |
|---|---|---|---|---|
| **Test Population (N)** | **61,417 URLs** | **296 Screenshots** | **296 Fused Samples** | URL model is validated against massive Web-scale diversity; multimodal on a specialized subset. |
| **Taxonomy Scope** | **3 Classes** (Legitimate, Phishing, Malware) | **2 Classes** (Candidate, Phishing) | **2 Classes** (Candidate, Phishing) | URL model handles malware isolation; multimodal delegates malware to Decision Arbiter. |
| **Benign Ground Truth** | Verified benign (Alexa/Tranco verified) | Unverified Tranco candidate | Unverified Tranco candidate | Multimodal benign class represents popular candidate sites, not manual ground truth. |
| **Feature Space** | 20 Lexical/Structural features | 30 Computer Vision features | 51 Fused features | Multimodal leverages cross-modal synergy. |
| **Overall Accuracy** | **93.15%** | **80.07%** | **98.65%** | Non-comparable across different test sets. |
| **Phishing Precision** | 96.00% | 80.95% | **100.00%** | Multimodal achieved 0 false positives on its test set ($FP=0$). |
| **Phishing Recall** | 89.56% | 74.45% | **97.08%** | Visual alone misses 25.5% of phishing; multimodal captures 97.1%. |
| **Phishing F1-Score** | 0.9267 | 0.7757 | **0.9852** | Demonstrates the power of feature fusion on paired data. |
| **Inference Latency** | **< 1.0 ms** | 1,500 – 3,500 ms (capture + infer) | 1,500 – 3,500 ms (capture + infer) | URL model enables instant pre-screening; multimodal incurs render overhead. |

---

## 9. Recommendations for Next Evaluation Phase (Step 4.4)

To achieve a scientifically rigorous and truly head-to-head comparison between the URL Model and the Multimodal Model, the next evaluation phase should focus on:

1. **Paired Subpopulation Benchmark (Intersection Set Evaluation):**
   - Evaluate the standalone URL model on the exact same 296 URLs contained in `datasets/processed/multimodal_test.csv`.
   - Compare URL-alone vs. Multimodal-fused on identical samples to isolate the exact value added by visual features.
2. **Modality Ablation on Paired Data:**
   - Benchmark URL features vs. Visual features vs. Fused features across the same 296 test samples under controlled threshold conditions.
3. **Decision Arbiter Simulation:**
   - Evaluate the complete hierarchical system (Malware Preemption -> Multimodal Inference -> Standalone Fallback) against simulated end-to-end user traffic.
4. **Threshold Optimization & Cost-Sensitive Tuning:**
   - Calibrate classification decision thresholds for high-consequence enterprise environments (e.g., minimizing false positives for business-critical domains vs. minimizing false negatives on zero-day brand impersonation).

---

*Report compiled automatically by PhishGuard Unified Independent Evaluation Framework (`ml/evaluation/evaluate_models.py`).*