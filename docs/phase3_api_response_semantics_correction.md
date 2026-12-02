# PhishGuard — Phase 3: API Response Semantics & Explainer Isolation Correction

**Document Version:** 1.0.0  
**Status:** Completed & Fully Verified  
**Date:** November 6, 2026  
**Audience:** PhishGuard Architecture, Backend Engineering, Chrome Extension & UI Teams

---

## 1. Executive Summary

During live multimodal testing and validation of PhishGuard Phase 3, two critical semantic discrepancies were detected in the `/analyze` API responses:

1. **Probability Distribution Conflation (Issue 1):**  
   In multimodal analyses (`multimodal_full`), the top-level `class_probabilities` dictionary duplicated the probability of `unverified_candidate` into the `legitimate` key (e.g., `{"unverified_candidate": 0.99, "legitimate": 0.99, "phishing": 0.01, "malware_distribution": 0.00}`). Because `unverified_candidate` (unverified visual-lexical candidate) and `legitimate` (URL-lexical benign baseline) are distinct semantic categories, this duplication produced a sum of probabilities exceeding 1.0 (2.0) and erroneously implied that multimodal candidates had been verified as legitimate.

2. **Explainer Target Mismatch & Multimodal SHAP Non-Claim (Issue 2):**  
   When the top-level governing prediction was `unverified_candidate`, the `explanation` object contained `target_class_name: "legitimate"` and returned TreeSHAP contributions from the standalone 20-feature URL model without explicitly indicating that these explanations only pertained to the URL model's lexical sub-verdict. Furthermore, multimodal visual-lexical SHAP is not implemented, yet the response lacked clear provenance attribution.

3. **Multimodal Malware Scored Status (Additional Requirement):**  
   Because the multimodal classifier is binary (`unverified_candidate` vs `phishing`) and was never trained on malware, malware risk is displayed in multimodal outputs as **"Not scored by the multimodal model"**, while retaining the URL model's actual 3-class malware probability in multi-model diagnostic telemetry.

This document details the architectural corrections implemented across the backend arbiter, analysis service, API schemas, Chrome extension, Streamlit dashboard, and automated test suites. All 562 pytest tests and 20 Node.js extension tests pass with zero failures.

---

## 2. Root Cause Analysis

### 2.1 Issue 1: Additive Probability Alias in Decision Arbiter
In `backend/services/decision_arbiter.py`, `_arbitrate_multimodal_full` previously constructed `class_probs` with an "additive alias":
```python
# PREVIOUS DEFECTIVE IMPLEMENTATION:
class_probs = {
    "unverified_candidate": float(p_cand),
    "legitimate": float(p_cand),          # Defect: duplicated candidate into legitimate
    "phishing": float(p_phish),
    "malware_distribution": 0.0,           # Defect: zero-injected malware
}
```
* **Root Cause:** A well-intentioned attempt at backwards compatibility injected both `"legitimate"` and `"malware_distribution"` into a 2-class multimodal output. This broke semantic isolation, inflated total probability mass to `1.0 + p_cand`, and created conflicting signals between `threat_category` ("unverified_candidate") and `class_probabilities["legitimate"]`.

### 2.2 Issue 2: Misattributed TreeSHAP Target Class
In `backend/services/analyzer.py`, when `analyze_url()` executed the explainer:
```python
# PREVIOUS DEFECTIVE IMPLEMENTATION:
explanation_target_class = 0 if arb_result.threat_category == "unverified_candidate" else arb_result.prediction
explanation = explainer.explain(url_features, target_class=explanation_target_class)
# In explainer: target_class=0 -> URL_CLASS_NAMES[0] -> "legitimate"
```
* **Root Cause:** Passing `target_class=0` directly to the URL model's `TreeExplainer` caused it to report `target_class_name: "legitimate"`. For the user or UI consuming `explanation`, this claimed that the multimodal candidate decision was explained as "legitimate", conflating the URL model's lexical analysis with the multimodal arbiter's final verdict.

---

## 3. Implemented Corrections

### 3.1 Backend: Decision Arbiter (`backend/services/decision_arbiter.py`)
- **Strict 2-Class Multimodal Probabilities:** For `model_routing == "multimodal_full"`, `class_probabilities` is strictly:
  $$\text{class\_probabilities} = \{\text{"unverified\_candidate"}: p_{\text{cand}}, \text{"phishing"}: p_{\text{phish}}\}$$
  where $p_{\text{cand}} + p_{\text{phish}} = 1.00$. The keys `"legitimate"` and `"malware_distribution"` are completely omitted.
- **URL Model 3-Class Isolation:** For `url_model_fallback` and `url_malware_preempted`, `class_probabilities` contains strictly the URL model's native 3-class distribution (`legitimate`, `phishing`, `malware_distribution`).
- **Telemetry Malware Status:** In `multimodal_model_result`, explicit diagnostic fields were added:
  - `"malware_status": "not_scored"`
  - `"malware_note": "Not scored by the multimodal model"`
- **Diagnostic Telemetry Integrity:** The standalone URL model's full 3-class probabilities (including `malware_distribution`) are preserved unmodified in `multi_model_telemetry["url_model_result"]["probabilities"]`.

### 3.2 Backend: Analysis Service (`backend/services/analyzer.py`)
- **Explainer Provenance & Scope:**
  - When `model_routing == "multimodal_full"`:
    - Explains only the URL model's lexical sub-verdict (`explains: "url_model_sub_verdict"`).
    - `explainer_model: "url_model"`.
    - `governing_model: "multimodal_model"`.
    - `governing_threat_category: arb_result.threat_category`.
    - `target_class: None`, `target_class_name: None` (never `"legitimate"` for multimodal candidates).
    - `multimodal_explanation: None`.
    - `multimodal_explanation_note: "Multimodal visual-lexical SHAP explanations are not implemented. Contained top features reflect standalone URL model lexical attributions only."`
  - When `model_routing in ("url_model_fallback", "url_malware_preempted")`:
    - `explains: "governing_prediction"`.
    - `explainer_model: "url_model"`.
    - `target_class_name`: Reflects the actual URL model class name (`"legitimate"`, `"phishing"`, or `"malware_distribution"`).

### 3.3 Backend: Schemas (`backend/schemas/analysis.py`)
- Updated docstrings and field descriptions for `class_probabilities`, `explanation`, and `top_features` in `AnalysisResponse` and `AnalysisRecordResponse` to document the semantic isolation rules across routing paths.

### 3.4 Chrome Extension (`extension/popup.js`)
- **Malware Not-Scored Display:** In `renderProbabilities()`, when `data.threat_category === "unverified_candidate"` or `data.model_routing === "multimodal_full"`, the Malware row displays:
  - Text: `"Not scored by the multimodal model"`
  - Bar Width: `0%`
- **Explainer Provenance Notice:** In `renderFeatures()`, when `routing === "multimodal_full"`, the section title is formatted as:
  - Title: `"Top Contributing Indicators (URL Model Lexical SHAP)"`
  - Sub-notice: `"ℹ️ Indicators reflect standalone URL model lexical attributions. Multimodal SHAP is not implemented."`
- **Candidate Probability Labeling:** The first probability row displays `"Candidate"` (not `"Legitimate"`) with the candidate probability.

### 3.5 Streamlit Dashboard (`dashboard/app.py`)
- **Malware Not-Scored Metric:** In `display_latest_analysis()`, for multimodal candidate records, the 4th probability card renders:
  - Metric: `"Not scored"`
  - Caption: `"Not scored by the multimodal model. (URL model pre-screening negative)"`
- **Candidate Isolation:** Displays `"🔍 Unverified Candidate"` and `"🚨 Phishing"` metrics corresponding to the 2-class multimodal distribution.
- **SHAP Section Provenance:** SHAP feature table headers in both the live analysis and historical inspection views display:
  - Header: `"##### 🧬 Top Contributing Indicators (URL Model Lexical SHAP)"`
  - Explanatory caption clarifying that attributions derive from the standalone URL classifier and multimodal SHAP is not implemented.

---

## 4. Probability Distributions Across Routing Paths

| Routing Path (`model_routing`) | Governing Classifier | Top-Level `class_probabilities` | Sum | Malware Status |
|---|---|---|:---:|---|
| `multimodal_full` | Multimodal (51 feat) | `{"unverified_candidate": p, "phishing": 1-p}` | 1.00 | **"Not scored by the multimodal model"** (URL screen negative in telemetry) |
| `url_model_fallback` | Standalone URL (20 feat) | `{"legitimate": p_l, "phishing": p_p, "malware_distribution": p_m}` | 1.00 | Evaluated ($p_m < 0.50$) |
| `url_malware_preempted` | Standalone URL (20 feat) | `{"legitimate": p_l, "phishing": p_p, "malware_distribution": p_m}` | 1.00 | Evaluated ($p_m \ge 0.50$, preempts multimodal) |

---

## 5. Verification and Test Results

### 5.1 Targeted Regression Test Suites
1. **`tests/test_classification_semantics.py`:**
   - 14 tests verifying 4-class semantic distinctions, multimodal candidate vs URL legitimate, malware preemption, strict 2-class multimodal probability isolation, and explainer provenance labeling.
   - **Result:** 14 passed in 9.54s.
2. **`tests/test_decision_arbiter.py`:**
   - 14 tests verifying model loading, metadata validation, malware preemption threshold (0.50), screenshot routing, and degradation.
   - **Result:** 14 passed in 9.44s.
3. **`tests/test_end_to_end_validation.py`:**
   - 27 tests covering all 10 end-to-end scenarios, shadow mode security, database parity, and performance latencies.
   - **Result:** 27 passed in 17.47s.
4. **`tests/test_dashboard.py`:**
   - 81 tests verifying four-class dashboard KPIs, filters, visual charts, and backwards compatibility.
   - **Result:** 81 passed in 1.86s.
5. **`tests/test_extension_script.js`:**
   - 20 unit tests executing `popup.js` in Node.js verifying DOM rendering across legitimate, phishing, candidate, malware preemption, and fallback states.
   - **Result:** 20 passed.

### 5.2 Full Repository Pytest Suite Run
- **Total Test Cases Executed:** 562
- **Passed:** 562
- **Failed:** 0
- **Execution Time:** 70.48s

---

## 6. Architecture Constraints & Invariants Preserved

- [x] **No Model Retraining:** All trained model weights (`ml/models/*.joblib`) were strictly untouched.
- [x] **No Active Browser Blocking:** Manifest permissions and extension code remain purely advisory (shadow-mode).
- [x] **Historical Database Non-Destruction:** SQLite schema and existing historical records were preserved without destructive migration.
- [x] **Strict Probability Normalization:** Top-level probability dictionaries now sum to exactly 1.0 across all routing paths without cross-class duplication.

