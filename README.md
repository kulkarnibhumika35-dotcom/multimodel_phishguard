# PhishGuard

**PhishGuard** is a reliability-aware, shadow-mode AI website threat detection system combining a **Chrome Extension (Manifest V3)**, a **FastAPI** inference service, **SQLite** telemetry storage, a **Streamlit** security analytics dashboard, **Random Forest** URL/visual/multimodal models (`v3`), and **TreeSHAP** explainability.

> **Shadow-Mode Safety:** PhishGuard performs informational risk inspection without blocking, canceling, or redirecting browser navigation. Model-predicted legitimacy reflects low predicted risk and is **not** independent verification of website safety.

---

## Architecture Overview

1. **Chrome Extension (`extension/`):**
   - Validates `http://` / `https://` tabs, captures the active tab screenshot via `chrome.tabs.captureVisibleTab` (displaying an immediate local **Page Screenshot Preview** before backend inference finishes), and posts `{ url, screenshot_base64 }` to `POST /analyze`.
   - Falls back automatically to URL-only analysis if screenshot capture fails or is unavailable.
2. **FastAPI Backend & Decision Arbiter (`backend/`):**
   - Normalizes URLs (`canonical_normalize_url`) and verifies feature-version compatibility (`3.0-public-suffix-brand-aware`) before feature extraction (`ml/features/url_features.py`, `public_suffix.py`).
   - Validates and decodes screenshots (`cv2.imdecode` via `opencv-python`), extracts 30 visual features (`ml/features/visual_features.py`), and builds the 51-feature vector (`ml/features/feature_fusion.py`).
   - Runs the **Validation-Calibrated URL-First Decision Arbiter (`backend/services/decision_arbiter.py`)**:
     - **Malware Preemption (Unchanged):** URL `malware_distribution` (`prediction == 2` or $P_{\text{url}}(\text{malware}) \ge 0.50$) immediately locks the decision to `malware_distribution` (`url_malware_preempted`).
     - **Primary Classification (URL Model):** The 20-feature `v3` URL Random Forest serves as the primary classifier (`0=legitimate`, `1=phishing`, `2=malware_distribution`).
     - **Supporting Evidence (Visual & Multimodal):** Both the 30-feature visual and 51-feature multimodal Random Forests execute whenever a valid screenshot is provided. Weak single-channel visual noise never unconditionally overrides clear URL predictions; strong cross-model conflicts escalate to `suspicious_model_disagreement` (`multimodal_disagreement_review`, `prediction=null`, `ambiguity_flag=True`).
     - **Borderline Uncertainty Guard:** Low-confidence URL predictions ($P_{\text{url}}(\text{legit}) < 0.65$ and $P_{\text{url}}(\text{phish}) < 0.70$) never pass as confident legitimate; unless corroborated by strong dual visual+multimodal phishing evidence ($P_{\text{mm}} \ge 0.75$ and $P_{\text{vis}} \ge 0.50$), they resolve as `unverified_candidate` (`prediction=null`, `ambiguity_flag=True`).
     - **URL-Only Fallback:** Applies the same malware preemption ($0.50$), clear legitimate ($0.65$), high phishing ($0.70$), and borderline uncertainty rules when screenshots are missing or invalid (`url_model_fallback`).
3. **TreeSHAP Explainability (`ml/explainability/explainer.py`, `backend/services/analyzer.py`):**
   - Computes runtime **TreeSHAP** attributions strictly for the primary 20-feature URL model and explicitly tags payloads with `explainer_model="url_model"`, `governing_model="url_model"`, and `multimodal_shap_supported=False` (`multimodal_explanation=null`).
   - Global and local SHAP plots/explanations for visual and multimodal `v3` models are preserved offline in `docs/paper_artifacts/`.
4. **Persistence & Dashboard (`backend/database/`, `dashboard/app.py`):**
   - Stores predictions, sub-model telemetry, extracted visual features, and SHAP outputs in runtime SQLite (`data/phishguard.db`, gitignored) and visualizes operational history and agreement analytics in Streamlit.

---

## Project Structure

- `backend/` — FastAPI app, Decision Arbiter, ModelManager, Pydantic schemas, SQLAlchemy CRUD/session
- `extension/` — Chrome Manifest V3 popup UI, screenshot capture/preview, diagnostic tri-model view
- `dashboard/` — Streamlit security analytics dashboard (`dashboard/app.py`)
- `ml/` — `v3` feature extractors + Mozilla PSL data (`ml/features/`), training scripts (`ml/training/`), TreeSHAP explainer (`ml/explainability/`), active `v3` model bundle (`ml/models/`), evaluation scripts (`ml/evaluation/`), legacy rollback script (`ml/models_legacy_v1_backup/`)
- `datasets/` — Acquisition/preparation scripts (`datasets/scripts/`) and public domain-partition metadata (`datasets/v3/*.json`)
- `docs/` — Audits, Phase 3 paper tables (`docs/paper_artifacts/phase3_paper_tables.md`), and evaluation figures
- `tests/` — Python (`pytest`) and Chrome extension (`node`) unit/integration regression suites

---

## Installation & Setup

### Prerequisites
- **Python 3.11+** (verified on Python 3.14; includes `opencv-python>=4.9.0`)
- **Git LFS** (required to download the `70.9 MB` active URL Random Forest binary `ml/models/url_model.joblib`)
- **Node.js 18+** (for Chrome extension JavaScript regression tests)
- **Google Chrome** (for loading the Manifest V3 unpacked extension)

### Setup Steps
```bash
git lfs install
git clone https://github.com/kulkarnibhumika35-dotcom/multimodel_phishguard.git
cd multimodel_phishguard
git lfs pull

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** Runtime OpenCV screenshot decoding (`cv2.imdecode`) uses standard `opencv-python>=4.9.0`. Do not install conflicting `opencv-contrib-python` / `opencv-python-headless` packages into the same environment or remove `cv2` partially without reinstalling `opencv-python`.

---

## Running PhishGuard

1. **Start the FastAPI Backend** (from the repository root):
   ```bash
   python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
   ```
   API docs are available at `http://127.0.0.1:8000/docs`. SQLite database tables are initialized automatically on startup in `data/phishguard.db`.

2. **Start the Streamlit Dashboard** (in a second terminal):
   ```bash
   python -m streamlit run dashboard/app.py
   ```
   Opens at `http://localhost:8501`.

3. **Load the Chrome Extension:**
   - Open `chrome://extensions` in Chrome.
   - Enable **Developer mode**.
   - Click **Load unpacked** and select the `extension/` folder.
   - Navigate to any `http://` or `https://` website, open PhishGuard, and click **Analyze Website**.

4. **Run Automated Tests:**
   ```bash
   node tests/test_extension_script.js
   python -m pytest -q
   ```

---

## Model Performance & Policy Evaluation

### Raw v3 Candidate Models (Domain-Disjoint Partitions)
| Model | Features | Train / Val / Test N | Test Accuracy | Test Macro/Bin F1 | Test FPR | Test ROC-AUC | Mean Latency |
|---|---:|---|---:|---:|---:|---:|---:|
| **URL v3 (`RandomForestClassifier`)** | 20 (`v3`) | 57,039 / 12,223 / 12,224 | 0.8879 | 0.8935 (Macro) | 0.0985 | 0.9686 | 6.30 ms |
| **Visual v3 (`RandomForestClassifier`)** | 30 | 412 / 91 / 90 | 0.7222 | 0.7191 (Bin) | 0.3125 | 0.8061 | 5.86 ms |
| **Multimodal v3 (`RandomForestClassifier`)** | 51 (`v3`+vis) | 412 / 91 / 90 | 0.7556 | 0.7381 (Bin) | 0.2292 | 0.8557 | 10.92 ms |

*(Thresholds for the URL-first Decision Arbiter were calibrated exclusively on `url_v3_val.csv` [N=12,223] and `multimodal_v3_val.csv` [N=91]; test splits and independent cohorts below are non-independent follow-up evaluations documented in `ml/evaluation/final_v3_policy_report.json`.)*

| Cohort | N | Hard Threat FPR (Legit -> Phish/Mal) | Phishing Strict Recall | Non-Legit Phishing Coverage (Flagged or Review) | Malware Recall | Uncertain Review Rate |
|---|---:|---:|---:|---:|---:|---:|
| `url_v3_val` (Validation Calibration) | 12,223 | 4.86% | 83.57% | 93.17% | 97.55% | 7.73% |
| `multimodal_v3_val` (Validation Calibration) | 91 | 10.20% | 64.29% | 88.10% | — | 25.27% |
| `url_v3_test` (Non-Independent Follow-Up) | 12,224 | 4.61% | 75.67% | 87.93% | 95.38% | 9.22% |
| `multimodal_v3_test` (Non-Independent Follow-Up) | 90 | 8.33% | 61.90% | 88.10% | — | 25.56% |
| `independent_eval_cohort` (Non-Independent Follow-Up) | 136 | 3.64% | 76.47% | 88.24% | 96.67% | 11.76% |

Full paper tables, confusion matrices, ROC plots, and TreeSHAP visualizations are in `docs/paper_artifacts/` (`docs/paper_artifacts/phase3_paper_tables.md`).

---

## Excluded Files, Git LFS & Dataset Licenses

Large datasets, third-party screenshots, runtime SQLite databases, and >100 MB legacy backup binaries are excluded via `.gitignore`:

| Excluded Path / Pattern | Reason for Exclusion | How to Obtain / Reproduce |
|---|---|---|
| `ml/models/url_model.joblib` (`70.9 MB`) | Tracked via **Git LFS** (above GitHub 50 MB soft warning) | `git lfs pull`, or retrain locally via `python ml/training/train_v3_candidates.py` |
| `ml/models_legacy_v1_backup/*.joblib` (`122 MB`) & `ml/models_v3_candidate/url_model.joblib` (`70.9 MB`) | Legacy URL binary exceeds GitHub 100 MB limit; candidate URL binary duplicates active `ml/models/url_model.joblib` | Rollback metadata/scripts are preserved locally; duplicate candidate binary can be copied from `ml/models/url_model.joblib` or regenerated via `train_v3_candidates.py` |
| `datasets/raw/` (`phiusiil.csv`, `tranco.csv`, `phishing.csv`, `kaggle_urls.csv`) | Large upstream CSVs and third-party license restrictions | Download directly from upstream sources respecting their licenses (see below), then run scripts in `datasets/scripts/` |
| `datasets/processed/`, `datasets/v3/*.csv`, `datasets/v3/*.jsonl`, `datasets/v3_phase2b_checkpoint/`, `datasets/v3/screenshots/`, `datasets/screenshots/` | Derived CSV splits, live webpage captures, copyright/content & threat artifact safety | Reconstruct via `datasets/scripts/acquire_v3_benign_urls.py`, `acquire_v3_screenshots.py`, and `prepare_v3_full_datasets.py` |
| `data/`, `*.db`, `.env`, `__pycache__/`, `.pytest_cache/` | Runtime SQLite telemetry, private local state, environment caches | Created automatically at runtime |

### Upstream Dataset Provenance & Licenses
- **PhiUSIIL Phishing URL Dataset** (Prasad & Chandra, *Computers & Security*, UCI Dataset ID 967): **CC BY 4.0** — https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **Tranco Top 1M List**: **CC BY 4.0** — https://tranco-list.eu/
- **PhishTank Verified Phishing Feed**: **PhishTank Developer License (Cisco/OpenDNS)** — https://phishtank.org/
- **URLhaus & OpenPhish Community Feeds**: **URLhaus CC0 / OpenPhish Community Terms**

---

## Rollback & Checkpoint Tags
- Checkpoint tags preserved in Git history: `pre-phase1-remediation`, `pre-phase2-full-acquisition`, `pre-phase2c-scaling`, `pre-final-v3-integration`.
- If legacy `v1` artifacts are present locally in `ml/models_legacy_v1_backup/`, run:
  ```bash
  python ml/models_legacy_v1_backup/rollback_to_legacy.py
  ```

---

## Known Limitations
1. **Multimodal & Visual Sample Size:** Visual and multimodal `v3` models were trained on 412 paired samples (593 total pairs) with binary labels (`legitimate` vs. `phishing`, no `malware_distribution` screenshots), yielding a 22.9%–31.3% standalone test false-positive rate on visually minimalist benign pages (`edge_density` / `image_entropy` sensitivity). The URL-first arbiter mitigates this at runtime.
2. **Un-cued Bare-Apex Domains:** Static lexical features cannot confirm live malicious content for short bare-apex URLs lacking phishing structure or keywords (for example, `tbcpl.lol` scores 0.4814 phishing risk and is held as `unverified_candidate` rather than cleared safe).
3. **Runtime Multimodal SHAP:** Runtime TreeSHAP explains only the primary 20-feature URL model; visual and multimodal SHAP explanations remain offline analysis artifacts.
4. **No Independent Safety Verification:** `threat_category="legitimate"` indicates low statistical risk under trained features and is never an authoritative guarantee against compromised or newly launched benign-looking domains.
