---
language:
- en
- vi
license: mit
library_name: onnx
tags:
- adblock
- adblocker
- privacy
- tracker-detection
- onnx
- on-device
- mobile
pipeline_tag: text-classification
---

# 🛡️ BlockAds On-Device AI Domain Classifier (`v11.0.0-ai`)

A lightweight, ultra-fast **On-Device Machine Learning model** (**275.9 KB** BTRE v1 / **998.5 KB** ONNX) designed for mobile adblockers, DNS VPNs, and firewall applications. It evaluates domain names across **24 calibrated features** to detect advertisements, telemetry, tracking, phishing, and DGA infrastructure in **< 0.02 ms** without cloud dependency.

## 🚀 Key Specifications

- **Version:** `v11_banking_and_zero_fp` (`v11.0.0-ai`)
- **Architecture:** `HistGradientBoostingClassifier` (220 trees, 27,500 nodes, 24 features)
- **Formats:**
  - `adblock_trees.bin` (**275.9 KB**) — zero-dependency BTRE v1 binary for Go / Kotlin / Swift / Rust (`max_abs_diff = 1.68e-10` vs scikit-learn)
  - `adblock_model.onnx` (**998.5 KB**) — standard ONNX `TreeEnsembleClassifier`
  - `adblock_domain_classifier.joblib` (**1.56 MB**) — scikit-learn model
  - `model_meta.json` — dynamic OTA keyword lists & threshold config
- **Inference Speed:** > 45,000 domains / second on CPU (Single Thread)
- **Trained Samples:** 119,964 decontaminated balanced domains (Tranco Top 1M, Cisco Umbrella Top 1M, AdGuard `HttpsExclusions`, StevenBlack, EasyPrivacy, Hagezi Light, URLhaus, Phishing Army, NoCoin)
- **Recommended Threshold:** `0.75` (75%)

---

## 📊 Benchmark Results (`v11.0.0-ai` @ `threshold = 0.75`)

| Benchmark Dataset | Size | Threshold | Result | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Legitimate Websites & VN Banking Baseline** | 60 | 0.75 | **100.00% PASS (0.00% FP)** | Zero false positives |
| **AdGuard `HttpsExclusions` (Global Banks & Sensitive)** | 4,385 | 0.75 | **98.72% PASS (1.28% FP)** | 13.6x fewer banking FPs vs v10 |
| **Mobile Ad SDKs & Telemetry (Adjust, AppsFlyer, AppLovin, Crashlytics, DoubleClick)** | Tested | 0.75 | **100.00% BLOCK** | 98.8%–99.97% confidence |
| **Phishing, Typosquatting & Free-Hosting Abuse** | Tested | 0.75 | **100.00% BLOCK** | Clean `*.github.io` / `*.pages.dev` PASS |

> **Dual-Tier Architecture Note:** In production mobile applications, use static blocklists / allowlists (Tier 1) alongside this on-device model (Tier 2) to intercept novel zero-day ads, telemetry, and phishing domains before they appear in public filter lists.

---

## 💻 Quickstart (Python + ONNX Runtime)

```python
import numpy as np
import onnxruntime as ort
from scripts.train_ai_model import extract_features

# 1. Load Model
session = ort.InferenceSession("models/adblock_model.onnx")
input_name = session.get_inputs()[0].name

# 2. Predict (24 calibrated features)
domains = ["app.adjust.com", "vietcombank.com.vn", "ublockorigin.github.io", "paypal-security-login.xyz"]
X = np.array([extract_features(d) for d in domains], dtype=np.float32)
probs = session.run(None, {input_name: X})[1]
for d, p in zip(domains, probs):
    score = p.get(1, 0.0) if isinstance(p, dict) else float(p[1])
    print(f"{d}: {'BLOCK' if score >= 0.75 else 'PASS'} ({score*100:.1f}%)")
```

## 📱 Mobile Deployment
- **Android / Go (Recommended):** Use `adblock_trees.bin` (275.9 KB) + `model_meta.json` directly with zero native runtime dependencies (`AiDomainClassifier.kt` / `tunnel/internal/ai`).
- **iOS / Cross-platform:** Convert to CoreML via `coremltools` or use `onnxruntime`.
