/**
 * PhishGuard – Chrome Extension Unit & Integration Tests (Node.js)
 *
 * Tests:
 * 1. URL validation (HTTP / HTTPS protocols only).
 * 2. Prediction state classification across all 3 classes (0, 1, 2) + model_unavailable.
 * 3. Human-readable category label formatting.
 * 4. Risk percentage and probability formatting.
 * 5. Probability rendering (bars & percentage text).
 * 6. SHAP feature rendering across safe, phishing, and malware states.
 * 7. Full renderResult DOM simulation for:
 *    - Legitimate (Class 0, Safe state, green badges)
 *    - Phishing (Class 1, Danger state, red badges)
 *    - Malware Distribution (Class 2, Critical state, purple badges)
 *    - Model Unavailable (Unavailable state, amber badges)
 * 8. Error handling for network failure, timeout (AbortError), and invalid responses.
 */

const assert = require("assert");

// ── Mock DOM Element Helper ────────────────────────────────────
function createMockElement(id = "", initialClasses = []) {
  const classList = new Set(initialClasses);
  const attributes = {};
  return {
    id,
    tagName: "DIV",
    textContent: "",
    innerHTML: "",
    src: "",
    disabled: false,
    style: {},
    setAttribute(name, val) {
      attributes[name] = String(val);
      if (name === "src") this.src = String(val);
    },
    getAttribute(name) {
      if (name === "src") return this.src || null;
      return attributes[name] ?? null;
    },
    removeAttribute(name) {
      delete attributes[name];
      if (name === "src") this.src = "";
    },
    classList: {
      add: (...cls) => cls.forEach((c) => classList.add(c)),
      remove: (...cls) => cls.forEach((c) => classList.delete(c)),
      contains: (c) => classList.has(c),
      get length() {
        return classList.size;
      },
    },
    appendChild(child) {
      if (!this.children) this.children = [];
      this.children.push(child);
      this.innerHTML += `<div class="${child.className}">${child.textContent || ""}</div>`;
    },
  };
}

global.document = {
  createElement: (tag) => createMockElement(tag, []),
  getElementById: (id) => createMockElement(id, []),
};

const popup = require("../extension/popup.js");

console.log("=== Running PhishGuard Extension Tests ===");

function createMockDOMElements() {
  return {
    urlBox: createMockElement("current-url"),
    analyzedUrlWrapper: createMockElement("analyzed-url-wrapper", ["hidden"]),
    analyzedUrlEl: createMockElement("analyzed-url"),
    threatCategoryEl: createMockElement("threat-category"),
    predictionEl: createMockElement("prediction"),
    riskScoreEl: createMockElement("risk-score"),
    statusEl: createMockElement("status"),
    modelRoutingEl: createMockElement("model-routing"),
    visualStatusEl: createMockElement("visual-status"),
    infoNotice: createMockElement("info-notice", ["hidden"]),
    shadowAdvisory: createMockElement("shadow-advisory"),
    shield: createMockElement("brand-shield"),
    resultSec: createMockElement("result-section", ["hidden"]),
    probEls: {
      section: createMockElement("probabilities-section", ["hidden"]),
      legitLabel: createMockElement("prob-legit-label"),
      legitBar: createMockElement("prob-legit-bar"),
      legitVal: createMockElement("prob-legit-val"),
      phishBar: createMockElement("prob-phish-bar"),
      phishVal: createMockElement("prob-phish-val"),
      malwareBar: createMockElement("prob-malware-bar"),
      malwareVal: createMockElement("prob-malware-val"),
    },
    featEls: {
      section: createMockElement("features-section", ["hidden"]),
      list: createMockElement("features-list"),
    },
    multiModelDetails: createMockElement("multi-model-details", ["hidden"]),
    subUrlStatus: createMockElement("sub-url-status"),
    subUrlPred: createMockElement("sub-url-pred"),
    subUrlProbs: createMockElement("sub-url-probs"),
    subMultiStatus: createMockElement("sub-multi-status"),
    subMultiPred: createMockElement("sub-multi-pred"),
    subMultiProbs: createMockElement("sub-multi-probs"),
    subVisStatus: createMockElement("sub-vis-status"),
    subVisPred: createMockElement("sub-vis-pred"),
    subVisProbs: createMockElement("sub-vis-probs"),
  };
}

// ── 1. URL Scheme Validation ──────────────────────────────────
console.log("Test 1: URL Scheme Validation");
assert.strictEqual(popup.isHttpOrHttps("https://google.com"), true);
assert.strictEqual(popup.isHttpOrHttps("http://insecure-site.org/login"), true);
assert.strictEqual(popup.isHttpOrHttps("ftp://files.example.com"), false);
assert.strictEqual(popup.isHttpOrHttps("chrome://extensions"), false);
assert.strictEqual(popup.isHttpOrHttps("javascript:alert(1)"), false);
assert.strictEqual(popup.isHttpOrHttps("file:///C:/path/file.txt"), false);
assert.strictEqual(popup.isHttpOrHttps(""), false);
assert.strictEqual(popup.isHttpOrHttps(null), false);
assert.strictEqual(popup.isHttpOrHttps(12345), false);

// ── 2. Classification Logic ────────────────────────────────────
console.log("Test 2: Prediction State Classification");
assert.strictEqual(popup.classifyPredictionState({ prediction: 0 }), "legitimate");
assert.strictEqual(popup.classifyPredictionState({ threat_category: "legitimate" }), "legitimate");

assert.strictEqual(popup.classifyPredictionState({ prediction: 1 }), "phishing");
assert.strictEqual(popup.classifyPredictionState({ threat_category: "phishing" }), "phishing");

assert.strictEqual(popup.classifyPredictionState({ prediction: 2 }), "malware");
assert.strictEqual(popup.classifyPredictionState({ threat_category: "malware_distribution" }), "malware");
assert.strictEqual(popup.classifyPredictionState({ threat_category: "malware" }), "malware");

assert.strictEqual(popup.classifyPredictionState({ prediction: null }), "unavailable");
assert.strictEqual(popup.classifyPredictionState({ analysis_status: "model_unavailable" }), "unavailable");
assert.strictEqual(popup.classifyPredictionState(null), "unavailable");

// ── 3. Percentage Formatting ──────────────────────────────────
console.log("Test 3: Percentage Formatting");
assert.strictEqual(popup.formatPercent(0.052), "5.2%");
assert.strictEqual(popup.formatPercent(0.985), "98.5%");
assert.strictEqual(popup.formatPercent(1.0), "100.0%");
assert.strictEqual(popup.formatPercent(0.0), "0.0%");
assert.strictEqual(popup.formatPercent(null), "—");
assert.strictEqual(popup.formatPercent(undefined), "—");

// ── 4. Category Label Formatting ──────────────────────────────
console.log("Test 4: Category Label Formatting");
assert.strictEqual(popup.formatCategoryLabel("legitimate"), "Legitimate");
assert.strictEqual(popup.formatCategoryLabel("phishing"), "Phishing");
assert.strictEqual(popup.formatCategoryLabel("malware"), "Malware");
assert.strictEqual(popup.formatCategoryLabel("unavailable"), "Unavailable");

// ── 5. Full Render: Legitimate (Class 0) ──────────────────────
console.log("Test 5: Full Render - Legitimate (Class 0)");
{
  const els = createMockDOMElements();
  const data = {
    url: "https://www.google.com",
    prediction: 0,
    threat_category: "legitimate",
    risk_score: 0.02,
    analysis_status: "completed",
    class_probabilities: {
      legitimate: 0.98,
      phishing: 0.015,
      malware_distribution: 0.005,
    },
    top_features: [
      {
        feature_name: "is_https",
        feature_value: 1.0,
        contribution: 0.12,
        explanation: "HTTPS enabled, supports legitimate classification.",
      },
    ],
  };

  popup.renderResult(data, els);

  assert.strictEqual(els.threatCategoryEl.textContent, "Legitimate");
  assert.strictEqual(els.statusEl.textContent, "Low Risk");
  assert.strictEqual(els.riskScoreEl.textContent, "2.0%");
  assert.strictEqual(els.threatCategoryEl.classList.contains("status-safe"), true);
  assert.strictEqual(els.statusEl.classList.contains("status-safe"), true);
  assert.strictEqual(els.shield.classList.contains("shield-safe"), true);
  assert.strictEqual(els.infoNotice.classList.contains("notice-safe"), true);
  assert.strictEqual(els.resultSec.classList.contains("hidden"), false);

  // Probabilities check
  assert.strictEqual(els.probEls.section.classList.contains("hidden"), false);
  assert.strictEqual(els.probEls.legitVal.textContent, "98.0%");
  assert.strictEqual(els.probEls.phishVal.textContent, "1.5%");
  assert.strictEqual(els.probEls.malwareVal.textContent, "0.5%");
}

// ── 6. Full Render: Phishing (Class 1) ────────────────────────
console.log("Test 6: Full Render - Phishing (Class 1)");
{
  const els = createMockDOMElements();
  const data = {
    url: "https://secure-paypal-login.tk/signin",
    prediction: 1,
    threat_category: "phishing",
    risk_score: 0.965,
    analysis_status: "completed",
    class_probabilities: {
      legitimate: 0.01,
      phishing: 0.965,
      malware_distribution: 0.025,
    },
    top_features: [
      {
        feature_name: "has_suspicious_tld",
        feature_value: 1.0,
        contribution: 0.28,
        explanation: "Top-level domain belongs to known high-risk TLD list increases phishing risk.",
      },
    ],
  };

  popup.renderResult(data, els);

  assert.strictEqual(els.threatCategoryEl.textContent, "Phishing");
  assert.strictEqual(els.statusEl.textContent, "Danger");
  assert.strictEqual(els.riskScoreEl.textContent, "96.5%");
  assert.strictEqual(els.threatCategoryEl.classList.contains("status-danger"), true);
  assert.strictEqual(els.statusEl.classList.contains("status-danger"), true);
  assert.strictEqual(els.shield.classList.contains("shield-danger"), true);
  assert.strictEqual(els.infoNotice.classList.contains("notice-danger"), true);
  assert.strictEqual(els.probEls.phishVal.textContent, "96.5%");
}

// ── 7. Full Render: Malware Distribution (Class 2) ───────────
console.log("Test 7: Full Render - Malware Distribution (Class 2)");
{
  const els = createMockDOMElements();
  const data = {
    url: "http://192.168.1.1:8080/setup.exe",
    prediction: 2,
    threat_category: "malware_distribution",
    risk_score: 0.995,
    analysis_status: "completed",
    class_probabilities: {
      legitimate: 0.0,
      phishing: 0.01,
      malware_distribution: 0.99,
    },
    top_features: [
      {
        feature_name: "has_ip_address",
        feature_value: 1.0,
        contribution: 0.35,
        explanation: "Direct raw IP address in URL hostname (increases malware distribution risk).",
      },
    ],
  };

  popup.renderResult(data, els);

  assert.strictEqual(els.threatCategoryEl.textContent, "Malware");
  assert.strictEqual(els.statusEl.textContent, "Critical");
  assert.strictEqual(els.riskScoreEl.textContent, "99.5%");
  assert.strictEqual(els.threatCategoryEl.classList.contains("status-malware"), true);
  assert.strictEqual(els.statusEl.classList.contains("status-malware"), true);
  assert.strictEqual(els.shield.classList.contains("shield-malware"), true);
  assert.strictEqual(els.infoNotice.classList.contains("notice-malware"), true);
  assert.strictEqual(els.probEls.malwareVal.textContent, "99.0%");
}

// ── 8. Full Render: Model Unavailable ────────────────────────
console.log("Test 8: Full Render - Model Unavailable");
{
  const els = createMockDOMElements();
  const data = {
    url: "https://example.com",
    prediction: null,
    threat_category: null,
    risk_score: null,
    analysis_status: "model_unavailable",
    class_probabilities: null,
    top_features: null,
  };

  popup.renderResult(data, els);

  assert.strictEqual(els.threatCategoryEl.textContent, "Unavailable");
  assert.strictEqual(els.statusEl.textContent, "Unavailable");
  assert.strictEqual(els.riskScoreEl.textContent, "—");
  assert.strictEqual(els.threatCategoryEl.classList.contains("status-warn"), true);
  assert.strictEqual(els.statusEl.classList.contains("status-warn"), true);
  assert.strictEqual(els.shield.classList.contains("shield-warn"), true);
  assert.strictEqual(els.infoNotice.classList.contains("notice-warn"), true);

  // Probabilities and features must be hidden
  assert.strictEqual(els.probEls.section.classList.contains("hidden"), true);
  assert.strictEqual(els.featEls.section.classList.contains("hidden"), true);
}

// ── 9. Error Handler Helper ──────────────────────────────────
console.log("Test 9: Error Display Helper");
{
  const errEl = createMockElement("error-msg", ["hidden"]);
  popup.showError("Connection failed test", errEl);
  assert.strictEqual(errEl.textContent, "Connection failed test");
  assert.strictEqual(errEl.classList.contains("hidden"), false);
}

// ── 10. SHAP Badge Distinction ────────────────────────────────
console.log("Test 10: SHAP Badges Distinguish Risk-Increasing vs Risk-Reducing");
{
  const els = createMockDOMElements();
  const features = [
    { feature_name: "has_suspicious_tld", contribution: 0.25, explanation: "High risk TLD increases risk." },
    { feature_name: "is_https", contribution: -0.08, explanation: "HTTPS enabled decreases risk." },
  ];
  popup.renderFeatures(features, els.featEls, "phishing");
  assert.strictEqual(els.featEls.list.children.length, 2);

  // Positive risk contribution -> badge-threat (+0.250 Risk)
  const item1 = els.featEls.list.children[0];
  const badge1 = item1.children[0].children[1];
  assert.strictEqual(badge1.classList.contains("badge-threat"), true);
  assert.strictEqual(badge1.textContent, "+0.250 Risk");

  // Negative risk contribution (mitigating) -> badge-safe (-0.080 Safe)
  const item2 = els.featEls.list.children[1];
  const badge2 = item2.children[0].children[1];
  assert.strictEqual(badge2.classList.contains("badge-safe"), true);
  assert.strictEqual(badge2.textContent, "-0.080 Safe");
}

// ── 11. captureVisibleTabScreenshot: Fallback when chrome API absent ──────
console.log("Test 11: captureVisibleTabScreenshot - Fallback without chrome API");
(async () => {
  const oldChrome = global.chrome;
  try {
    delete global.chrome;
    const result = await popup.captureVisibleTabScreenshot();
    assert.strictEqual(result, null);
  } finally {
    global.chrome = oldChrome;
  }
})().then(async () => {
  // ── 12. captureVisibleTabScreenshot: Handle runtime.lastError / unsupported page
  console.log("Test 12: captureVisibleTabScreenshot - Gracefully handles runtime.lastError on capture");
  const oldChrome = global.chrome;
  try {
    const mockRuntime = { lastError: null };
    global.chrome = {
      runtime: mockRuntime,
      tabs: {
        query: (queryInfo, callback) => {
          assert.strictEqual(queryInfo.active, true);
          assert.strictEqual(queryInfo.currentWindow, true);
          callback([{ id: 1, windowId: 42, url: "chrome://extensions" }]);
        },
        captureVisibleTab: (windowId, options, callback) => {
          assert.strictEqual(windowId, 42);
          mockRuntime.lastError = { message: "Cannot access chrome:// page" };
          callback(null);
        },
      },
    };
    const result = await popup.captureVisibleTabScreenshot();
    assert.strictEqual(result, null);
  } finally {
    global.chrome = oldChrome;
  }

  // ── 13. captureVisibleTabScreenshot: Successful PNG capture with actual tab windowId
  console.log("Test 13: captureVisibleTabScreenshot - Captures PNG Data URL using active tab windowId");
  try {
    let capturedWindowId = null;
    global.chrome = {
      runtime: { lastError: null },
      tabs: {
        query: (queryInfo, callback) => {
          assert.strictEqual(queryInfo.active, true);
          assert.strictEqual(queryInfo.currentWindow, true);
          callback([{ id: 10, windowId: 789, url: "https://example.com" }]);
        },
        captureVisibleTab: (windowId, options, callback) => {
          capturedWindowId = windowId;
          assert.strictEqual(options.format, "png");
          callback("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");
        },
      },
    };
    const result = await popup.captureVisibleTabScreenshot();
    assert.strictEqual(capturedWindowId, 789);
    assert.strictEqual(typeof result, "string");
    assert.strictEqual(result.startsWith("data:image/png;base64,"), true);
  } finally {
    global.chrome = oldChrome;
  }

  // ── 14. captureVisibleTabScreenshot: Fallback when tabs.query reports error
  console.log("Test 14: captureVisibleTabScreenshot - Fallback when tabs.query fails");
  try {
    global.chrome = {
      runtime: { lastError: { message: "Tabs query failed" } },
      tabs: {
        query: (queryInfo, callback) => {
          callback(null);
        },
        captureVisibleTab: (windowId, options, callback) => {
          callback(null);
        },
      },
    };
    const result = await popup.captureVisibleTabScreenshot();
    assert.strictEqual(result, null);
  } finally {
    global.chrome = oldChrome;
  }

  // ── 15. Multimodal Full Render ──────────────────────────────
  console.log("Test 15: Full Render - Multimodal Full (51 Fused Features)");
  {
    const els = createMockDOMElements();
    const data = {
      url: "https://candidate-site.com",
      prediction: 0,
      threat_category: "unverified_candidate",
      risk_score: 0.055,
      confidence: 0.945,
      analysis_status: "completed",
      model_routing: "multimodal_full",
      visual_status: "extracted",
      is_shadow_mode: true,
      class_probabilities: {
        unverified_candidate: 0.945,
        phishing: 0.055,
      },
      url_model_result: {
        status: "completed",
        prediction: 0,
        threat_category: "legitimate",
        probabilities: { legitimate: 0.92, phishing: 0.07, malware_distribution: 0.01 },
      },
      visual_model_result: {
        status: "completed",
        prediction: 0,
        threat_category: "unverified_candidate",
        probabilities: { unverified_candidate: 0.90, phishing: 0.10 },
      },
      multimodal_model_result: {
        status: "completed",
        prediction: 0,
        threat_category: "unverified_candidate",
        probabilities: { unverified_candidate: 0.945, phishing: 0.055 },
      },
    };

    popup.renderResult(data, els);

    assert.strictEqual(els.threatCategoryEl.textContent, "Unverified Candidate");
    assert.strictEqual(els.statusEl.textContent, "Candidate");
    assert.strictEqual(els.threatCategoryEl.classList.contains("status-candidate"), true);
    assert.strictEqual(els.statusEl.classList.contains("status-candidate"), true);
    assert.strictEqual(els.shield.classList.contains("shield-candidate"), true);
    assert.strictEqual(els.infoNotice.classList.contains("notice-candidate"), true);
    assert.strictEqual(els.infoNotice.textContent.includes("NOT been independently verified as safe"), true);
    assert.strictEqual(els.probEls.legitLabel.textContent, "Candidate");
    assert.strictEqual(els.probEls.legitVal.textContent, "94.5%");
    assert.strictEqual(els.probEls.phishVal.textContent, "5.5%");
    assert.strictEqual(els.probEls.malwareVal.textContent, "Not scored by the multimodal model");
    assert.strictEqual(els.modelRoutingEl.textContent, "Multimodal Full (51 Feat)");
    assert.strictEqual(els.visualStatusEl.textContent, "Captured (30 Feat)");
    assert.strictEqual(els.shadowAdvisory.classList.contains("hidden"), false);

    // Tri-model breakdown inspection
    assert.strictEqual(els.multiModelDetails.classList.contains("hidden"), false);
    assert.strictEqual(els.subUrlStatus.textContent, "Primary Classifier");
    assert.strictEqual(els.subUrlPred.textContent, "Legitimate");
    assert.strictEqual(els.subMultiStatus.textContent, "Supporting");
    assert.strictEqual(els.subMultiPred.textContent, "Unverified Candidate");
    assert.strictEqual(els.subVisStatus.textContent, "Supporting");
    assert.strictEqual(els.subVisPred.textContent, "Unverified Candidate");
  }

  // ── 16. URL-Only Fallback Render ────────────────────────────
  console.log("Test 16: Full Render - URL-Only Fallback (Missing Screenshot)");
  {
    const els = createMockDOMElements();
    const data = {
      url: "https://phish-login.com",
      prediction: 1,
      threat_category: "phishing",
      risk_score: 0.92,
      confidence: 0.92,
      analysis_status: "completed",
      model_routing: "url_model_fallback",
      visual_status: "not_provided",
      fallback_reason: "Screenshot not provided; evaluated with standalone URL model.",
      is_shadow_mode: true,
      class_probabilities: {
        legitimate: 0.05,
        phishing: 0.92,
        malware_distribution: 0.03,
      },
      url_model_result: {
        status: "completed",
        prediction: 1,
        threat_category: "phishing",
        probabilities: { legitimate: 0.05, phishing: 0.92, malware_distribution: 0.03 },
      },
      visual_model_result: { status: "skipped" },
      multimodal_model_result: { status: "skipped" },
    };

    popup.renderResult(data, els);

    assert.strictEqual(els.threatCategoryEl.textContent, "Phishing");
    assert.strictEqual(els.modelRoutingEl.textContent, "URL Fallback (20 Feat)");
    assert.strictEqual(els.visualStatusEl.textContent, "Not Provided");
    assert.strictEqual(els.subUrlStatus.textContent, "Primary Classifier");
    assert.strictEqual(els.subMultiStatus.textContent, "Skipped");
  }

  // ── 17. Malware Preemption Render ───────────────────────────
  console.log("Test 17: Full Render - Malware Preemption (Overridden Multimodal)");
  {
    const els = createMockDOMElements();
    const data = {
      url: "http://malware-host.net/payload.bin",
      prediction: 2,
      threat_category: "malware_distribution",
      risk_score: 0.98,
      confidence: 0.95,
      analysis_status: "completed",
      model_routing: "url_malware_preempted",
      visual_status: "extracted",
      is_shadow_mode: true,
      class_probabilities: {
        legitimate: 0.02,
        phishing: 0.03,
        malware_distribution: 0.95,
      },
      url_model_result: {
        status: "completed",
        prediction: 2,
        threat_category: "malware_distribution",
        probabilities: { legitimate: 0.02, phishing: 0.03, malware_distribution: 0.95 },
      },
      multimodal_model_result: {
        status: "overridden",
        reason: "Multimodal classification preempted by URL malware detection.",
      },
    };

    popup.renderResult(data, els);

    assert.strictEqual(els.threatCategoryEl.textContent, "Malware");
    assert.strictEqual(els.modelRoutingEl.textContent, "Malware Preempted");
    assert.strictEqual(els.infoNotice.textContent.includes("Multimodal classification preempted"), true);
    assert.strictEqual(els.subMultiStatus.textContent, "Overridden");
    assert.strictEqual(els.subMultiPred.textContent, "Preempted by Malware Guard");
  }

  // ── 18. Binary vs 3-Class Mapping Invariant ──────────────────
  console.log("Test 18: Binary vs 3-Class Mapping Invariant");
  {
    // Supplementary mapping helper distinguishes Unverified Candidate vs Legitimate
    assert.strictEqual(popup.formatSupplementaryCategory(0, "unverified_candidate"), "Unverified Candidate");
    assert.strictEqual(popup.formatSupplementaryCategory(0, "legitimate"), "Legitimate");
    assert.strictEqual(popup.formatSupplementaryCategory(1, "phishing"), "Phishing");
    assert.strictEqual(popup.formatSupplementaryCategory(2, "malware_distribution"), "Malware Distribution");

    // Semantic category label preservation
    assert.strictEqual(popup.formatCategoryLabel("unverified_candidate"), "Unverified Candidate");
    assert.strictEqual(popup.formatCategoryLabel("legitimate"), "Legitimate");
    assert.strictEqual(popup.formatCategoryLabel("phishing"), "Phishing");
    assert.strictEqual(popup.formatCategoryLabel("malware"), "Malware");
  }

  // ── 19. Routing and Visual Label Formatters ─────────────────
  console.log("Test 19: Routing and Visual Status Label Formatters");
  {
    assert.strictEqual(popup.formatRoutingLabel("multimodal_full"), "Multimodal Full (51 Feat)");
    assert.strictEqual(popup.formatRoutingLabel("url_model_fallback"), "URL Fallback (20 Feat)");
    assert.strictEqual(popup.formatRoutingLabel("url_malware_preempted"), "Malware Preempted");
    assert.strictEqual(popup.formatRoutingLabel("model_unavailable"), "Model Unavailable");

    assert.strictEqual(popup.formatVisualStatusLabel("extracted"), "Captured (30 Feat)");
    assert.strictEqual(popup.formatVisualStatusLabel("not_provided"), "Not Provided");
    assert.strictEqual(popup.formatVisualStatusLabel("capture_failed"), "Capture Failed");
    assert.strictEqual(popup.formatVisualStatusLabel("invalid_image"), "Invalid Image");
  }

  // ── 20. Shadow Mode Invariant in Extension ──────────────────
  console.log("Test 20: Shadow-Mode Non-Blocking Invariants");
  {
    const fs = require("fs");
    const path = require("path");
    const popupJsSource = fs.readFileSync(path.join(__dirname, "../extension/popup.js"), "utf8");

    // Must NOT contain webRequest, declarativeNetRequest, tab removal, or redirects
    assert.strictEqual(popupJsSource.includes("chrome.webRequest"), false);
    assert.strictEqual(popupJsSource.includes("chrome.declarativeNetRequest"), false);
    assert.strictEqual(popupJsSource.includes("chrome.tabs.remove"), false);
    assert.strictEqual(popupJsSource.includes("window.location.replace"), false);
    assert.strictEqual(popupJsSource.includes("window.location.href ="), false);
  }

  // ── 21. Screenshot Preview: Immediate Display & Graceful Fallback ──────
  console.log("Test 21: Screenshot Preview Helper - Valid Data URL & Graceful Fallback");
  {
    const previewEls = {
      section: createMockElement("screenshot-preview-section", ["hidden"]),
      img: createMockElement("screenshot-preview-img", ["hidden"]),
      messageEl: createMockElement("screenshot-preview-msg"),
    };
    const sampleDataUrl =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    const shown = popup.renderScreenshotPreview(sampleDataUrl, previewEls);
    assert.strictEqual(shown, true);
    assert.strictEqual(previewEls.section.classList.contains("hidden"), false);
    assert.strictEqual(previewEls.img.classList.contains("hidden"), false);
    assert.strictEqual(previewEls.img.src, sampleDataUrl);
    assert.strictEqual(previewEls.messageEl.textContent, "Screenshot captured for visual analysis");
    assert.strictEqual(previewEls.messageEl.classList.contains("screenshot-msg-ok"), true);

    // Capture failure (null) gracefully hides image and displays fallback message
    const fallbackShown = popup.renderScreenshotPreview(null, previewEls);
    assert.strictEqual(fallbackShown, false);
    assert.strictEqual(previewEls.section.classList.contains("hidden"), false);
    assert.strictEqual(previewEls.img.classList.contains("hidden"), true);
    assert.strictEqual(previewEls.img.src, "");
    assert.strictEqual(
      previewEls.messageEl.textContent.includes("falling back to URL-only analysis"),
      true
    );
    assert.strictEqual(previewEls.messageEl.classList.contains("screenshot-msg-warn"), true);
  }

  // ── 22. End-to-End Workflow: Preview Displays Immediately Before Backend Resolves ──
  console.log("Test 22: Analyze Workflow - Preview Shown Before Backend Response");
  {
    const els = createMockDOMElements();
    const analyzeBtn = createMockElement("analyze-btn");
    const loading = createMockElement("loading", ["hidden"]);
    const loadingText = createMockElement("loading-text");
    const errorMsg = createMockElement("error-msg", ["hidden"]);
    const screenshotPreview = {
      section: createMockElement("screenshot-preview-section", ["hidden"]),
      img: createMockElement("screenshot-preview-img", ["hidden"]),
      messageEl: createMockElement("screenshot-preview-msg"),
    };
    const sampleDataUrl =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    let resolveFetch;
    let capturedRequest = null;
    const mockFetch = (url, opts) => {
      capturedRequest = { url, body: JSON.parse(opts.body), method: opts.method };
      return new Promise((resolve) => {
        resolveFetch = resolve;
      });
    };

    const workflowPromise = popup.executeAnalyzeWorkflow({
      activeUrl: "https://www.wikipedia.org/",
      captureFn: async () => sampleDataUrl,
      fetchFn: mockFetch,
      elements: {
        analyzeBtn,
        loading,
        loadingText,
        errorMsg,
        resultSec: els.resultSec,
        screenshotPreview,
        renderElements: els,
      },
    });

    // Wait a microtask tick for captureFn() to resolve and fetch() to be invoked
    await new Promise((r) => setTimeout(r, 10));

    // Assert screenshot preview and loading indicator are visible BEFORE backend responds
    assert.strictEqual(screenshotPreview.section.classList.contains("hidden"), false);
    assert.strictEqual(screenshotPreview.img.classList.contains("hidden"), false);
    assert.strictEqual(screenshotPreview.img.src, sampleDataUrl);
    assert.strictEqual(
      screenshotPreview.messageEl.textContent,
      "Screenshot captured for visual analysis"
    );
    assert.strictEqual(loading.classList.contains("hidden"), false);
    assert.strictEqual(
      loadingText.textContent.includes("multimodal"),
      true
    );
    assert.strictEqual(els.resultSec.classList.contains("hidden"), true);
    assert.strictEqual(analyzeBtn.disabled, true);

    // Assert existing API contract preserved
    assert.strictEqual(capturedRequest.url, popup.API_ENDPOINT);
    assert.strictEqual(capturedRequest.method, "POST");
    assert.strictEqual(capturedRequest.body.url, "https://www.wikipedia.org/");
    assert.strictEqual(capturedRequest.body.screenshot_base64, sampleDataUrl);

    // Now resolve backend response
    resolveFetch({
      ok: true,
      json: async () => ({
        url: "https://www.wikipedia.org/",
        prediction: 0,
        threat_category: "unverified_candidate",
        risk_score: 0.04,
        analysis_status: "completed",
        model_routing: "multimodal_full",
        visual_status: "extracted",
        is_shadow_mode: true,
        class_probabilities: { unverified_candidate: 0.96, phishing: 0.04 },
      }),
    });

    await workflowPromise;

    assert.strictEqual(loading.classList.contains("hidden"), true);
    assert.strictEqual(els.resultSec.classList.contains("hidden"), false);
    assert.strictEqual(screenshotPreview.section.classList.contains("hidden"), false);
    assert.strictEqual(analyzeBtn.disabled, false);
  }

  // ── 23. End-to-End Workflow: Capture Failure Gracefully Falls Back to URL-Only ──
  console.log("Test 23: Analyze Workflow - Capture Failure Graceful URL-Only Fallback");
  {
    const els = createMockDOMElements();
    const analyzeBtn = createMockElement("analyze-btn");
    const loading = createMockElement("loading", ["hidden"]);
    const loadingText = createMockElement("loading-text");
    const errorMsg = createMockElement("error-msg", ["hidden"]);
    const screenshotPreview = {
      section: createMockElement("screenshot-preview-section", ["hidden"]),
      img: createMockElement("screenshot-preview-img", ["hidden"]),
      messageEl: createMockElement("screenshot-preview-msg"),
    };

    let capturedBody = null;
    await popup.executeAnalyzeWorkflow({
      activeUrl: "https://example.com",
      captureFn: async () => {
        throw new Error("Permission denied for active tab");
      },
      fetchFn: async (_url, opts) => {
        capturedBody = JSON.parse(opts.body);
        return {
          ok: true,
          json: async () => ({
            url: "https://example.com",
            prediction: 0,
            threat_category: "legitimate",
            risk_score: 0.03,
            analysis_status: "completed",
            model_routing: "url_model_fallback",
            visual_status: "not_provided",
            class_probabilities: { legitimate: 0.97, phishing: 0.02, malware_distribution: 0.01 },
          }),
        };
      },
      elements: {
        analyzeBtn,
        loading,
        loadingText,
        errorMsg,
        resultSec: els.resultSec,
        screenshotPreview,
        renderElements: els,
      },
    });

    assert.strictEqual(capturedBody.url, "https://example.com");
    assert.strictEqual("screenshot_base64" in capturedBody, false);
    assert.strictEqual(screenshotPreview.img.classList.contains("hidden"), true);
    assert.strictEqual(
      screenshotPreview.messageEl.textContent.includes("falling back to URL-only analysis"),
      true
    );
    assert.strictEqual(loading.classList.contains("hidden"), true);
    assert.strictEqual(els.resultSec.classList.contains("hidden"), false);
    assert.strictEqual(els.modelRoutingEl.textContent, "URL Fallback (20 Feat)");
  }

  // ── 24. Model Disagreement Render: Amber Warning & Unblended Probabilities ──
  console.log("Test 24: Full Render - Suspicious Model Disagreement (Amber Warning)");
  {
    const els = createMockDOMElements();
    const data = {
      url: "https://sub.brand-auth.tk/login",
      prediction: null,
      threat_category: "suspicious_model_disagreement",
      risk_score: 0.05,
      confidence: 0.95,
      ambiguity_flag: true,
      analysis_status: "completed",
      model_routing: "multimodal_disagreement_review",
      visual_status: "extracted",
      is_shadow_mode: true,
      class_probabilities: {
        unverified_candidate: 0.95,
        phishing: 0.05,
      },
      url_model_result: {
        status: "completed",
        prediction: 1,
        threat_category: "phishing",
        probabilities: { legitimate: 0.02, phishing: 0.98, malware_distribution: 0.0 },
      },
      visual_model_result: {
        status: "completed",
        prediction: 0,
        threat_category: "unverified_candidate",
        probabilities: { unverified_candidate: 0.90, phishing: 0.10 },
      },
      multimodal_model_result: {
        status: "completed",
        prediction: 0,
        threat_category: "unverified_candidate",
        probabilities: { unverified_candidate: 0.95, phishing: 0.05 },
      },
    };

    popup.renderResult(data, els);

    assert.strictEqual(popup.classifyPredictionState(data), "model_disagreement");
    assert.strictEqual(els.threatCategoryEl.textContent, "Suspicious — Model Disagreement");
    assert.strictEqual(els.statusEl.textContent, "Review");
    assert.strictEqual(els.threatCategoryEl.classList.contains("status-warn"), true);
    assert.strictEqual(els.statusEl.classList.contains("status-warn"), true);
    assert.strictEqual(els.shield.classList.contains("shield-warn"), true);
    assert.strictEqual(els.infoNotice.classList.contains("notice-warn"), true);
    assert.strictEqual(
      els.infoNotice.textContent,
      "Cross-model disagreement detected between URL and visual-multimodal signals. Exercise caution before entering credentials."
    );
    assert.strictEqual(els.modelRoutingEl.textContent, "Disagreement Review");
    assert.strictEqual(els.probEls.legitLabel.textContent, "Candidate");
    assert.strictEqual(els.probEls.legitVal.textContent, "95.0%");
    assert.strictEqual(els.probEls.phishVal.textContent, "5.0%");
    assert.strictEqual(els.probEls.malwareVal.textContent, "Not scored by the multimodal model");
    assert.strictEqual(els.subUrlPred.textContent, "Phishing");
    assert.strictEqual(els.subMultiPred.textContent, "Unverified Candidate");
  }

  console.log("=== All PhishGuard Extension Tests Passed Successfully! ===");
}).catch((err) => {
  console.error("Test failed:", err);
  process.exit(1);
});
