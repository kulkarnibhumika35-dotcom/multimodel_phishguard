# PhishGuard Phase 3 — Candidate v3 Models & Evaluation Artifacts

> **Status:** Candidate models saved separately under `ml/models_v3_candidate/`. Existing production models in `ml/models/` remain completely untouched and active pending explicit approval.

---

## 1. Dataset Composition (Domain-Disjoint v3 Partitions)

| Dataset / Cohort | Train | Validation | Test | Total | Class Distribution |
|---|---:|---:|---:|---:|---|
| **URL v3 Dataset** | 57,039 | 12,223 | 12,224 | **81,486** | `phishing`: 33,683; `legitimate`: 24,437; `malware_distribution`: 23,366 |
| **Visual v3 Dataset** | 412 | 91 | 90 | **593** | `legitimate`: 317; `phishing`: 276 |
| **Multimodal v3 Dataset** | 412 | 91 | 90 | **593** | `legitimate`: 317; `phishing`: 276 |
| **Independent Eval Cohort** | 0 | 0 | 136 | **136** | `legitimate`: 55; `phishing`: 51; `malware_distribution`: 30 |

### Documented Dataset Limitations
1. **Multimodal / Visual Sample Size:** Only 593 paired samples (412 train, 91 validation, 90 test) were acquired before halting acquisition per deadline constraints; no malware-class visual pairs were collected, preserving binary visual/multimodal (`legitimate` vs. `phishing`) semantics.
2. **Provisional / Residual Benign Labels:** Verified benign pages include synthetic or automated crawl sources whose visual simplicity (sparse whitespace, low `edge_density` / `image_entropy`) still overlaps with minimal phishing landing pages.
3. **Class Separation Boundaries:** Static URL heuristics cannot confirm live credential-harvesting intent for short bare-apex domains without lexical phishing cues (e.g., `tbcpl.lol`).

---

## 2. Candidate v3 Model Configurations & Validation/Test Performance

All candidate models reuse Phase 1/v1 Random Forest architectures (`random_state=42`, `n_estimators=100`; multimodal tuned over the existing 5-candidate 5-fold CV grid). Post-fit `n_jobs=1` was applied to eliminate Windows joblib worker-pool overhead (`np.allclose` verified identical `predict_proba`).

| Model | Features | Train Time (s) | Split (N) | Accuracy | Precision (Macro/Bin) | Recall (Macro/Bin) | F1-Score / F1-Macro | Legit / Bin FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **URL v3** | 20 (`v3`) | 0.74 | Val (12,223) | 0.9212 | 0.9241 | 0.9248 | 0.9243 | 0.0998 | 0.9812 |
| **URL v3** | 20 (`v3`) | 0.74 | **Test (12,224)** | **0.8879** | **0.8943** | **0.8959** | **0.8935** | **0.0985** | **0.9686** |
| **Visual v3** | 30 | 0.32 (CV5 F1: 0.7580) | Val (91) | 0.7253 | 0.7179 | 0.6667 | 0.6914 (F1-M: 0.7219) | 0.2245 | 0.8093 |
| **Visual v3** | 30 | 0.32 | **Test (90)** | **0.7222** | **0.6809** | **0.7619** | **0.7191** (F1-M: 0.7222) | **0.3125** | **0.8061** |
| **Multimodal v3** | 51 (`v3` + vis) | 0.35 (CV5 F1: 0.8343) | Val (91) | 0.7802 | 0.7619 | 0.7619 | 0.7619 (F1-M: 0.7789) | 0.2041 | 0.8664 |
| **Multimodal v3** | 51 (`v3` + vis) | 0.35 | **Test (90)** | **0.7556** | **0.7381** | **0.7381** | **0.7381** (F1-M: 0.7545) | **0.2292** | **0.8557** |

### Per-Class URL v3 Test Metrics (N = 12,224)
| Class | Support | Precision | Recall | F1-Score | FPR | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|---:|
| `legitimate` | 3,666 | 0.7952 | 0.9015 | 0.8451 | 0.0994 | 0.9572 |
| `phishing` | 5,052 | 0.8943 | 0.8323 | 0.8622 | 0.0693 | 0.9528 |
| `malware_distribution` | 3,506 | 0.9935 | 0.9538 | 0.9732 | 0.0025 | 0.9959 |

Confusion matrices on Test splits:
- **URL v3 (12,224):** `[[3305, 354, 7], [832, 4205, 15], [19, 143, 3344]]`
- **Visual v3 (90):** `[[33, 15], [10, 32]]` (`TN=33, FP=15, FN=10, TP=32`)
- **Multimodal v3 (90):** `[[37, 11], [11, 31]]` (`TN=37, FP=11, FN=11, TP=31`)

---

## 3. Common Uncontaminated Comparison (Legacy v1 vs. Candidate v3)

| Evaluation Cohort (Uncontaminated Overlap Removed) | N | Model Version | Accuracy | F1-Macro / Bin-F1 | Legitimate FPR | ROC-AUC |
|---|---:|---|---:|---:|---:|---:|
| **Independent Eval Unseen Both** (34 legit, 7 phish, 4 mal) | 45 | URL v1 Legacy | 0.6000 | 0.6925 | 0.5294 (18/34) | 0.8377 |
| **Independent Eval Unseen Both** (34 legit, 7 phish, 4 mal) | 45 | **URL v3 Candidate** | **0.8667** | **0.8576** | **0.1471 (5/34)** | **0.9752** |
| **v3 URL Test Unseen by v1** (1,669 legit, 2,438 phish, 520 mal) | 4,627 | URL v1 Legacy | 0.6056 | 0.6719 | 0.6591 (1096/1669) | 0.7283 |
| **v3 URL Test Unseen by v1** (1,669 legit, 2,438 phish, 520 mal) | 4,627 | **URL v3 Candidate** | **0.8355** | **0.8687** | **0.1270** | **0.9424** |
| **Multimodal v3 Test Unseen Both** (48 legit, 5 phish) | 53 | Visual v1 Legacy | 0.8491 | 0.3333 (F1-M: 0.6241) | 0.1042 (5/48) | 0.6229 |
| **Multimodal v3 Test Unseen Both** (48 legit, 5 phish) | 53 | Visual v3 Candidate | 0.6981 | 0.3333 (F1-M: 0.5691) | 0.3125 (15/48) | 0.7438 |
| **Multimodal v3 Test Unseen Both** (48 legit, 5 phish) | 53 | Multimodal v1 Legacy | 0.3585 | 0.1905 (F1-M: 0.3296) | 0.6875 (33/48) | 0.6708 |
| **Multimodal v3 Test Unseen Both** (48 legit, 5 phish) | 53 | **Multimodal v3 Candidate** | **0.7736** | **0.4000** (F1-M: 0.6302) | **0.2292 (11/48)** | **0.7625** |

---

## 4. Inference Latency Comparison

| Model | Version | First Call (ms) | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) |
|---|---|---:|---:|---:|---:|---:|
| URL (20 feats) | v1_legacy | 31.141 | 36.949 | 33.236 | 60.023 | 108.999 |
| URL (20 feats) | **v3_candidate** | **7.900** | **6.304** | **6.015** | **8.903** | **10.135** |
| Visual (30 feats) | v1_legacy | 34.947 | 34.724 | 33.504 | 46.435 | 48.284 |
| Visual (30 feats) | **v3_candidate** | **8.452** | **5.860** | **5.798** | **6.741** | **7.693** |
| Multimodal (51 feats) | v1_legacy | 31.451 | 37.813 | 33.208 | 55.340 | 77.403 |
| Multimodal (51 feats) | **v3_candidate** | **9.193** | **10.916** | **10.217** | **15.787** | **16.907** |

---

## 5. Safe Holdout & Stored-DB Evaluations

*(Evaluated without active visits to any malicious site; stored multimodal rows use archived screenshots from `data/phishguard.db`.)*

| URL (Expected) | URL-Only v1 → Prediction (Phish Risk) | URL-Only v3 → Prediction (Phish Risk) | Stored DB Multimodal (ID) | v1 MM Risk → v3 MM Risk (Visual P) |
|---|---|---|---|---|
| `https://www.google.com/` (`legitimate`) | `legitimate` (0.0000) | `legitimate` (0.0530) | — | — |
| `https://claude.ai/` (`legitimate`) | `phishing` (**1.0000** FP) | **`legitimate` (0.1256)** | ID 37 | v1: `unverified_candidate` (0.0800) → **v3: `phishing` (0.7395, vis 0.96)** |
| `https://github.com/` (`legitimate`) | `phishing` (**1.0000** FP) | **`legitimate` (0.0000)** | — | — |
| `https://www.wikipedia.org/` (`legitimate`) | `legitimate` (0.0511) | `legitimate` (0.1432) | ID 38 | v1: `unverified_candidate` (0.0100) → **v3: `phishing` (0.6316, vis 0.85)** |
| `https://www.microsoft.com/` (`legitimate`) | `legitimate` (0.0400) | `legitimate` (0.1050) | — | — |
| `https://tbcpl.lol/` (`phishing`) | `phishing` (1.0000, bare-apex artifact) | `legitimate` (0.4814 borderline) | ID 34 | v1: `unverified_candidate` (0.0300) → v3: `unverified_candidate` (0.2815, vis 0.33) |

---

## 6. Global & Local TreeSHAP Explainability Summary

### Global Mean `|SHAP|` Top Features
- **URL v3:** `num_digits` (0.28496), `is_https` (0.25740), `has_ip_address` (0.25067), `hostname_length` (0.14111), `path_length` (0.10966)
- **Visual v3 (`p_phishing`):** `edge_density` (0.07918), `image_entropy` (0.06545), `dominant_color_3_proportion` (0.04250), `dominant_color_g` (0.01674), `dominant_color_2_b` (0.01428)
- **Multimodal v3 (`p_phishing`):** `edge_density` (0.07959), `num_digits` (0.07318), `image_entropy` (0.04594), `dominant_color_3_proportion` (0.03456), `url_entropy` (0.02456)

### Representative Local SHAP Explanations
- **`https://claude.ai/` (URL v3 → `legitimate`, 0.8744):** `is_https=1` (+0.1463), `num_digits=0` (+0.1285), `hostname_length=9` (+0.1171), `url_length=17` (+0.0950), `url_entropy=3.7345` (+0.0779). *(v1 previously false-positived at 1.0000 due to `num_subdomains=0` +0.3240 and `num_dots=1` +0.3171.)*
- **`https://tbcpl.lol/` (URL v3 → `legitimate`, 0.5186 / phish 0.4814):** `is_https=1` (+0.1303 legit), balanced against `num_dots=1` (-0.1103) and `num_subdomains=0` (-0.1017).
- **`https://www.abs.gov.au` (Visual v3 → `legitimate`, `p_phishing=0.13`; Multimodal v3 → `legitimate`, `p_phishing=0.0569`):** Driven by Visual `image_entropy=5.1431` (0.08801), `edge_density=0.0449` (0.07506) and Multimodal `edge_density=0.0449` (0.07952), `image_entropy=5.1431` (0.05509), `num_digits=0` (0.05402).
- **`https://acessarliberarpontos.digital/2xd.php?2dasw=2x5&amp;true=ok` (Visual v3 → `phishing`, `p_phishing=0.91`; Multimodal v3 → `phishing`, `p_phishing=0.9074`):** Driven by low `edge_density=0.0141` (Visual 0.07650 / MM 0.07646), `num_digits=4` (MM 0.07359), `image_entropy=1.6277` (Visual 0.04999 / MM 0.03843).

---

## 7. Paper Figures & Artifact Index
- Confusion Matrices: [cm_url_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/cm_url_v3.png), [cm_visual_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/cm_visual_v3.png), [cm_multimodal_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/cm_multimodal_v3.png)
- ROC & Latency Charts: [roc_curves_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/roc_curves_v3.png), [latency_comparison.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/latency_comparison.png)
- Global TreeSHAP Plots: [shap_url_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/shap_url_v3.png), [shap_visual_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/shap_visual_v3.png), [shap_multimodal_v3.png](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/shap_multimodal_v3.png)
- Raw Tables & JSONs: [dataset_composition_table.csv](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/dataset_composition_table.csv), [model_performance_comparison.csv](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/model_performance_comparison.csv), [latency_comparison.csv](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/latency_comparison.csv), [shap_individual_explanations.json](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/shap_individual_explanations.json), [phase3_evaluation_summary.json](file:///c:/Users/kulka/OneDrive/Desktop/fishGuard/docs/paper_artifacts/phase3_evaluation_summary.json)

