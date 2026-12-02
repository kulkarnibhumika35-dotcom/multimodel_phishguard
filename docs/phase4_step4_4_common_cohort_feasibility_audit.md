# PhishGuard — Phase 4, Step 4.4: Common-Cohort Cross-Model Evaluation Feasibility Audit

> [!IMPORTANT]
> **Audit Status:** Complete & Verified  
> **Investigation Scope:** Feasibility of evaluating URL, Visual, and Multimodal models on a common, leakage-free independent test cohort.  
> **Key Finding:** A strictly leakage-free common cohort of **$N = 203$ samples** can be established from `multimodal_test.csv` by filtering out the **93 samples (31.42%)** that overlap with the URL model's training set. However, significant methodological caveats (zero malware representation, out-of-distribution apex domain shift, and modest statistical power) govern any paired comparison.  
> **Authoritative URL ROC-AUC Verification:** The authoritative URL model ROC-AUC on `url_test.csv` ($N = 61,417$) is **0.980365 (0.9804)**. The deprecated 0.9888 figure was empirically proven to be an artifact of the 64.07% training set leakage in the Step 4.1 non-canonical re-split.

---

## 1. Executive Summary

This feasibility audit investigated whether the three PhishGuard models—**URL Lexical & Structural Classifier** (`url_model.joblib`), **Visual Screenshot Appearance Classifier** (`visual_model.joblib`), and **Multimodal Feature-Fused Classifier** (`multimodal_model.joblib`)—can be fairly evaluated on a unified, common test cohort.

### Summary of Primary Audit Outcomes

| Investigation Area | Audit Finding | Methodological Implication |
|---|---|---|
| **Sample Identity (Visual vs. Multimodal)** | **100% Exact Row-for-Row Match** ($N = 296$) | `visual_test.csv` and `multimodal_test.csv` are identical in order, URLs, screenshot SHA-256 hashes, and visual feature values. |
| **URL Model Feature Compatibility** | **100% Compatible** (20 Canonical Features) | `multimodal_test.csv` contains all 20 URL features extracted by the canonical URL feature pipeline (`ml/features/url_features.py`). |
| **Leakage against URL Model Training Set** | **31.42% Domain Leakage** (93 / 296 samples)  <br> **19.93% Exact URL Leakage** (59 / 296 samples) | Evaluating `url_model.joblib` directly on raw `multimodal_test.csv` violates independence because the URL model was trained on 93 of those domains. |
| **Leakage against Visual/Multimodal Training Set** | **0.00% Leakage** (0 URLs, 0 Domains, 0 Perceptual Hashes) | Both `visual_test.csv` and `multimodal_test.csv` are strictly held out from `visual_model.joblib` and `multimodal_model.joblib`. |
| **Strict Leakage-Free Common Cohort** | **$N = 203$ Samples** (134 candidates, 69 phishing) | Obtained by excluding the 93 URL-training domain overlap samples. Zero leakage against all three models' training sets. |
| **Direct Intersection with `url_test.csv`** | **Only 10 Exact URLs** (9 phishing, 1 candidate) | Precludes using the literal intersection of `url_test.csv` and `multimodal_test.csv` as a viable evaluation cohort. |
| **Class Space Asymmetry** | **Zero Malware Samples** ($N_{malware} = 0$) | The common cohort only contains `unverified_candidate` and `phishing`. The URL model's malware preemption capacity cannot be evaluated. |
| **URL Model Domain Shift** | **Bare Apex Domains** (`path_length = 0`, `num_dots = 1`) | Tranco candidates in the multimodal dataset are root homepages without paths or `www.` prefixes, inducing a high false positive rate (103/134) in the URL model. |
| **URL ROC-AUC Verification** | **0.9804 Authoritative** vs. **0.9888 Deprecated** | 0.9804 is calculated on the authoritative 61,417-sample partition. 0.9888 was an artifact of the leaked Step 4.1 re-split. |

---

## 2. Common-Cohort Matching Methodology

### 2.1 Verification of Visual and Multimodal Test Parity
A row-by-row structural and numerical audit was conducted between `datasets/processed/visual_test.csv` ($N = 296$, 39 columns) and `datasets/processed/multimodal_test.csv` ($N = 296$, 60 columns).

```text
Row Count Parity:               296 == 296 (100.00% match)
original_url Matching:          296 / 296 identical
normalized_url Matching:        296 / 296 identical
registered_domain Matching:     296 / 296 identical
screenshot_sha256 Matching:     296 / 296 identical
threat_category Matching:       296 / 296 identical
Visual Features (30 features):  0 mismatches across all 8,880 float64 cells (np.allclose = True)
```

**Conclusion:** `visual_test.csv` and `multimodal_test.csv` represent the exact same underlying physical websites, screenshots, and visual feature vectors in identical row order.

### 2.2 URL Feature Availability in Multimodal Dataset
`multimodal_test.csv` was constructed during Phase 2 Step 2.5 by fusing:
- 20 lexical and structural URL features (columns 1 to 20).
- 1 visual availability indicator (`has_visual_features = 1.0`).
- 30 visual screenshot appearance features (columns 22 to 51).

Every sample in `multimodal_test.csv` contains the canonical 20-feature input vector required by `url_model.joblib`:
`['url_length', 'hostname_length', 'num_dots', 'num_hyphens', 'num_underscores', 'num_slashes', 'num_at', 'num_question_marks', 'num_ampersands', 'num_equals', 'num_percent', 'num_digits', 'num_subdomains', 'is_https', 'has_ip_address', 'has_suspicious_tld', 'has_suspicious_keyword', 'path_length', 'query_length', 'url_entropy']`.

These features were verified to have zero missing values, zero null strings, and zero infinite values.

---

## 3. Training Leakage Analysis

### 3.1 Provenance of Model Training Partitions
To audit cross-model leakage, the training partitions of all three models were reconstructed:
1. **URL Model Training Partition:**
   - Source: `datasets/processed/processed_urls.csv` ($N_{total} = 307,090$).
   - Authoritative Test Split: `datasets/processed/url_test.csv` ($N_{test} = 61,417$).
   - Complement Training Partition ($N_{train} = 245,673$):
     - Unique training URLs: 245,673
     - Unique training registered domains: 152,703
     - Domain leakage between URL train and URL test: **0 (0.00%)**.
2. **Visual & Multimodal Model Training Partition:**
   - Source: `datasets/processed/visual_train.csv` / `multimodal_train.csv` ($N_{train} = 1,190$).
   - Test Split: `datasets/processed/visual_test.csv` / `multimodal_test.csv` ($N_{test} = 296$).
   - Domain leakage between MM train and MM test: **0 (0.00%)**.
   - Perceptual image hash leakage: **0 (0.00%)**.

### 3.2 Cross-Model Overlap: Multimodal Test vs. URL Training Set
Evaluating whether samples in `multimodal_test.csv` ($N = 296$) appeared in `df_url_train` ($N = 245,673$) revealed severe cross-model contamination:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                      CROSS-MODEL TRAINING OVERLAP (MULTIMODAL TEST vs. URL TRAIN)                      │
├───────────────────────────────────┬──────────────────────────┬──────────────────────────┬──────────────┤
│ Cohort Subset                     │ Total Multimodal Test    │ Overlap with URL Train   │ Leakage Rate │
├───────────────────────────────────┼──────────────────────────┼──────────────────────────┼──────────────┤
│ All Samples (N)                   │ 296 samples              │ 93 domains / 59 exact URLs│ 31.42% / 19.93%│
│ Phishing Samples                  │ 137 samples              │ 68 domains / 52 exact URLs│ 49.64% / 37.96%│
│ Unverified Candidate Samples      │ 159 samples              │ 25 domains / 7 exact URLs │ 15.72% / 4.40% │
└───────────────────────────────────┴──────────────────────────┴──────────────────────────┴──────────────┘
```

#### Detailed Breakdown by Threat Category
1. **Phishing Class ($N = 137$):**
   - **52 samples (37.96%)** have their **exact normalized URL** in the URL model's training set.
   - **68 samples (49.64%)** belong to **registered domains** present in the URL model's training set.
   - *Impact:* Because nearly half of the phishing URLs were memorized during `url_model.joblib` training, evaluating the URL model on the raw 296-sample dataset creates an artificially inflated phishing recall.
2. **Unverified Candidate Class ($N = 159$):**
   - **7 samples (4.40%)** have their exact URL in the URL model's training set.
   - **25 samples (15.72%)** belong to registered domains in the URL model's training set (popular high-traffic domains such as `google.com`, `apple.com`, `github.com`).

---

## 4. Available Sample Counts and Candidate Cohorts

Three candidate cohorts were analyzed for feasibility:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   CANDIDATE COMMON EVALUATION COHORTS                                  │
├──────────────────────────┬─────────────────┬─────────────────┬───────────────────┬─────────────────────┤
│ Cohort Definition        │ Total Samples   │ Candidates (0)  │ Phishing (1)      │ Leakage Status      │
├──────────────────────────┼─────────────────┼─────────────────┼───────────────────┼─────────────────────┤
│ Cohort A: Raw MM Test    │ 296 samples     │ 159 (53.72%)    │ 137 (46.28%)      │ 31.42% Domain Leak  │
│ Cohort B: URL-Filtered   │ 237 samples     │ 152 (64.14%)    │ 85 (35.86%)       │ 14.35% Domain Leak  │
│ Cohort C: Strict Leakage │ **203 samples** │ **134 (66.01%)**│ **69 (33.99%)**   │ **0.00% Leakage**   │
│ Cohort D: URL Test Match │ 10 samples      │ 1 (10.00%)      │ 9 (90.00%)        │ Insufficient sample │
└──────────────────────────┴─────────────────┴─────────────────┴───────────────────┴─────────────────────┘
```

### Analysis of Cohort Viability

1. **Cohort A (Raw `multimodal_test.csv`, $N = 296$):**
   - **Status: REJECTED for Unqualified Benchmark.**
   - Contains 31.42% domain leakage against `url_model.joblib`. Can only be reported as an exploratory cross-modal diagnostic with explicit leakage disclosures.
2. **Cohort B (Exclude Exact URL Overlap, $N = 237$):**
   - **Status: REJECTED.**
   - Excludes the 59 exact URLs, but retains 34 samples that share registered domains with the URL model's training set. Because the URL model was trained with domain-grouped stratification, domain-level sharing still constitutes data contamination.
3. **Cohort C (Strict Domain-Independent Generalization, $N = 203$):**
   - **Status: FEASIBLE with Documented Methodological Caveats.**
   - Excludes all 93 samples whose registered domains appeared anywhere in `df_url_train`.
   - **Leakage Status:**
     - 0 domain overlap with URL training set (0.00%).
     - 0 URL overlap with URL training set (0.00%).
     - 0 domain overlap with visual/multimodal training set (0.00%).
     - 0 perceptual hash overlap with visual/multimodal training set (0.00%).
   - **Retained Composition:** 203 samples (134 `unverified_candidate`, 69 `phishing`).
4. **Cohort D (Direct Intersection with `url_test.csv`, $N = 10$):**
   - **Status: REJECTED.**
   - Only 10 exact URLs and 18 domains from `multimodal_test.csv` exist in `url_test.csv`. With only 1 candidate sample and 9 phishing samples, statistical evaluation is impossible.

---

## 5. ROC-AUC Discrepancy Verification

### 5.1 Investigation of the 0.9804 vs. 0.9888 Values
The prompt required verifying whether the authoritative URL model ROC-AUC of **0.9804** is calculated on the authoritative 61,417-sample partition, and determining the exact provenance of the older **0.9888** figure.

### 5.2 Empirical Reproduction Results
Both figures were empirically audited across the codebase and task logs:

```text
1. Task Log task-6825.log (Step 4.1 Audit):
   Script: scratch/calc_all_metrics.py
   Procedure: Dynamic call to split_by_registered_domain(records, test_size=0.20, random_state=42)
   Resulting Partition: N = 61,559 samples
   Contamination: 39,443 training samples leaked (64.07% leakage rate)
   Reported Metrics:
     - Accuracy:           0.9509 (95.09%)
     - Macro F1:           0.9548
     - ROC-AUC OvR Macro:  0.9888 (0.98877)  <-- SOURCE OF THE 0.9888 FIGURE

2. Authoritative url_test.csv Partition (Step 4.2 / Step 4.3):
   Dataset: datasets/processed/url_test.csv (SHA-256: bcc0d5bafe73a33dd07da504ffdaba495d63ea2557bd1e7549cff97b39a5d763)
   Resulting Partition: N = 61,417 samples
   Contamination: 0 training samples leaked (0.00% domain leakage)
   Reported Metrics:
     - Accuracy:           0.93151733 (93.1517%)
     - Macro F1:           0.93324038 (0.9332)
     - ROC-AUC OvR Macro:  0.98036465 (0.9804)  <-- AUTHORITATIVE VALUE
     - ROC-AUC OvR Weight: 0.97508079 (0.9751)
```

### 5.3 Detailed Per-Class ROC-AUC Comparison
```
┌───────────────────────────────────────┬──────────────────────────┬─────────────────────────────┐
│ ROC-AUC Metric                        │ Authoritative (N=61,417) │ Leaked Split (N=61,559)     │
├───────────────────────────────────────┼──────────────────────────┼─────────────────────────────┤
│ OvR Macro Average                     │ **0.9804** (0.980365)    │ **0.9888** (0.988770)       │
│ OvR Weighted Average                  │ **0.9751** (0.975081)    │ **0.9911** (0.991113)       │
│ Class 0: legitimate                   │ 0.9764                   │ 0.9908                      │
│ Class 1: phishing                     │ 0.9709                   │ 0.9900                      │
│ Class 2: malware_distribution         │ 0.9938                   │ 0.9995                      │
└───────────────────────────────────────┴──────────────────────────┴─────────────────────────────┘
```

**Definitive Finding:**  
The older 0.9888 figure is an artifact of the 64.07% training set contamination identified in Step 4.2.1. When evaluated on the clean, held-out test partition `url_test.csv` ($N = 61,417$), the true, unpolluted URL model ROC-AUC is **0.9804 (0.980365)**.

---

## 6. Classification Semantics and Task Mapping

### 6.1 Preserving Native Taxonomies
The three models solve inherently different tasks:
- **URL Model (`url_model.joblib`):** 3-class (`0: legitimate`, `1: phishing`, `2: malware_distribution`).
- **Visual Model (`visual_model.joblib`):** 2-class (`0: unverified_candidate`, `1: phishing`).
- **Multimodal Model (`multimodal_model.joblib`):** 2-class (`0: unverified_candidate`, `1: phishing`).

Under no circumstances should `unverified_candidate` be conflated with or mapped to verified `legitimate`.

### 6.2 Handling Malware Distribution Outcomes
In the common cohort ($N = 203$ or $N = 296$), **there are zero malware samples** ($N_{malware} = 0$). All malicious samples are verified phishing attacks from PhishTank.

If the URL model is evaluated on this cohort:
- Does it ever predict `malware_distribution` on these samples?  
  *Empirical test result:* The URL model predicted **0 samples as malware** across all tested cohorts.
- If a future URL model were to predict malware on a candidate or phishing sample:
  - It must **NOT** be silently collapsed into non-phishing or safe.
  - It must be recorded as an explicit ternary outcome: `Preempted as Malware`.
  - In a binary phishing diagnostic, the standard formulation is:
    $$\text{Target Class} = \begin{cases} 1 & \text{if } \text{prediction} == \text{phishing} \\ 0 & \text{if } \text{prediction} \in \{\text{legitimate}, \text{unverified\_candidate}\} \\ \text{Preempted} & \text{if } \text{prediction} == \text{malware\_distribution} \end{cases}$$

---

## 7. Statistical Considerations and Out-of-Distribution Domain Shift

### 7.1 Simulated Model Performance on the Strict Cohort ($N = 203$)
Simulating inference of all three models on the strict leakage-free cohort yielded:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              PERFORMANCE ON STRICT COMMON COHORT (N = 203)                             │
├──────────────────────────┬──────────────────────────┬──────────────────────────┬───────────────────────┤
│ Metric                   │ URL Model (3-Class)      │ Visual Model (2-Class)   │ Multimodal Model      │
├──────────────────────────┼──────────────────────────┼──────────────────────────┼───────────────────────┤
│ Accuracy                 │ 49.26% (100 / 203)       │ 82.76% (168 / 203)       │ **99.51%** (202 / 203)│
│ Phishing Precision       │ 40.12% (69 / 172)        │ 71.79% (56 / 78)         │ **100.00%** (68 / 68) │
│ Phishing Recall          │ **100.00%** (69 / 69)    │ 81.16% (56 / 69)         │ **98.55%** (68 / 69)  │
│ Phishing F1-Score        │ 0.5726                   │ 0.7619                   │ **0.9927**            │
│ Candidate False Alarms   │ **103 / 134 (76.87%)**   │ 22 / 134 (16.42%)        │ **0 / 134 (0.00%)**   │
│ Phishing False Negatives │ **0 / 69 (0.00%)**       │ 13 / 69 (18.84%)         │ **1 / 69 (1.45%)**    │
└──────────────────────────┴──────────────────────────┴──────────────────────────┴───────────────────────┘
```

### 7.2 Root Cause Analysis of URL Model Performance Degradation
The URL model's accuracy drops from 93.15% (on `url_test.csv`) to **49.26%** on the strict cohort. This is caused by severe **Out-of-Distribution (OOD) Domain Shift**:
1. **Apex Domain Structure:**  
   The 134 candidates in the strict cohort are root landing pages (e.g. `https://bluehost.in`, `https://corsair.com`, `https://osnews.com`).
   - `path_length = 0`
   - `num_slashes = 2`
   - `num_dots = 1` (no `www.` prefix)
2. **Feature Bias in URL Model Training:**  
   In `processed_urls.csv`, legitimate URLs were collected with `www.` prefixes (`num_dots >= 2`). Short apex domains with `num_dots = 1` and `path_length = 0` were overwhelmingly correlated with newly registered phishing redirectors.
3. **Decision Tree Impact:**  
   Random Forest trees overwhelmingly vote phishing when encountering bare apex domains without `www.` or trailing slashes, producing **103 false alarms on 134 legitimate candidates**.

### 7.3 Statistical Power and Test Applicability
- **Sample Size ($N = 203$):**
  - **Paired Accuracy Comparison:** Mathematically feasible, but substantively confounded by domain shift.
  - **McNemar's Test:**  
    Comparing Multimodal vs. Visual yields $b = 35$ (Multimodal correct, Visual incorrect) and $c = 1$ (Visual correct, Multimodal incorrect).
    $$\chi^2 = \frac{(|35 - 1| - 1)^2}{35 + 1} = \frac{33^2}{36} = 30.25 \quad (p = 3.79 \times 10^{-8})$$
    McNemar's test confirms a statistically significant superiority of Multimodal over Visual on this paired population.
  - **Confidence Intervals (Wilson Score Interval, 95% Confidence):**
    - Multimodal Accuracy: $99.51\% \implies [97.28\%, 99.92\%]$ (margin $\approx \pm 1.3\%$).
    - Multimodal Phishing Recall: $68/69 = 98.55\% \implies [92.19\%, 99.74\%]$ (margin $\approx \pm 3.8\%$).
    - Visual Phishing Recall: $56/69 = 81.16\% \implies [70.33\%, 88.80\%]$ (margin $\approx \pm 9.2\%$).
  - **Power Limitation:** The small sample size ($N_{phish} = 69$) results in wide confidence intervals for individual class metrics.

---

## 8. Risks and Limitations

1. **Risk of Misleading Conclusions Regarding URL Model Efficacy:**  
   Reporting an unqualified comparison table showing `URL: 49.26% vs. Multimodal: 99.51%` would mislead stakeholders into believing the URL model is ineffective. In reality, the URL model operates at **93.15% accuracy** on 61,417 representative Web URLs, but degrades when tested on bare apex homepages without path context.
2. **Absence of Malware Class ($N_{malware} = 0$):**  
   In production, the URL model's critical role is **malware isolation preemption** (preventing dangerous executable downloads before headless browsers can execute). Because `multimodal_test.csv` contains zero malware samples, this core capability cannot be evaluated.
3. **Tranco Popularity vs. Verified Ground Truth:**  
   The 134 candidate domains are popular Tranco ranking domains (`unverified_candidate`), not human-audited landing pages.
4. **Latency Disconnect:**  
   The URL model executes in **< 1 ms**, while the Multimodal model requires **1,500 – 3,500 ms** to render a headless browser and capture visual features.

---

## 9. Recommendations

### Primary Recommendation: PROCEED WITH A PAIRED SUBPOPULATION BENCHMARK UNDER STRICT METHODOLOGICAL CONTROLS

Evaluating models on a common cohort is valuable, but **only if conducted under strict scientific constraints**:

1. **Use the Strict Leakage-Free Cohort ($N = 203$):**  
   Do not evaluate the URL model on the contaminated 296-sample dataset (which has 31.42% domain leakage). Evaluate on the **203-sample leakage-free subset** where zero training overlap exists.
2. **Report as a Paired Subpopulation Benchmark, Not a Global Ranking:**  
   The benchmark must be clearly titled:  
   `"Paired Subpopulation Benchmark on Screenshot-Verified Apex Domains (N = 203)"`
3. **Explicitly Disclose the Out-of-Distribution Domain Shift:**  
   The evaluation report must document that candidate URLs in this cohort are bare apex domains (`num_dots = 1`, `path_length = 0`), which penalizes lexical models trained on canonical URL structures.
4. **Maintain Explicit Taxonomy Distinctions:**  
   Keep `unverified_candidate` distinct from verified `legitimate`. Retain the `Preempted as Malware` classification slot.
5. **Pair-Wise Visual vs. Multimodal Ablation:**  
   Use the cohort primarily to demonstrate the value of **multimodal fusion over standalone visual classification** ($99.51\%$ vs. $82.76\%$, $p < 10^{-7}$), where test conditions are identical and domain shift does not apply.

---

## 10. Repository and Artifact Impact

### Files Created:
- [`docs/phase4_step4_4_common_cohort_feasibility_audit.md`](file:///C:/Users/kulka/OneDrive/Desktop/fishGuard/docs/phase4_step4_4_common_cohort_feasibility_audit.md) — This formal feasibility audit report.

### Files Modified:
- **None.** No models were retrained, no datasets were modified, no application code was altered, and no evaluation benchmarks were overwritten.

