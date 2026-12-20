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
- phishing-detection
- onnx
- on-device
- mobile
pipeline_tag: text-classification
---

# BlockAds On-Device AI Domain Classifier (`v12.0.0-ai`)

An ultra-fast, lightweight **two-stage Hybrid On-Device Machine Learning model** (**337.4 KB** combined `CNGR` v1 + `BTRE` v1 / **771.0 KB** ONNX) designed for mobile adblockers, DNS VPNs, and firewall applications. It detects advertisements, telemetry, tracking, phishing, and DGA infrastructure in **< 0.02 ms** without cloud dependency.

## Key Specifications

- **Version:** `v12_hybrid_char_ngram` (`v12.0.0-ai`)
- **Architecture:** Two-Stage Hybrid Classifier
  - **Stage 1 (`CNGR` v1):** 5-fold OOF Char 3/4/5-gram + TLD/SLD/SUB label & token hashing (`FNV-1a` 32-bit, 131,072 `int8` buckets, **128.0 KB**)
  - **Stage 2 (`BTRE` v1):** `HistGradientBoostingClassifier` (171 trees, 21,375 nodes, **25 features**, **209.4 KB**, `max_abs_diff = 6.99e-08` vs ONNX Runtime)
- **Formats:**
  - `adblock_trees.bin` (**209.4 KB**) + `adblock_char_ngram.bin` (**128.0 KB**) — zero-dependency binaries for pure Go / Kotlin / Swift / Rust
  - `adblock_model.onnx` (**771.0 KB**) — standard ONNX `TreeEnsembleClassifier`
  - `adblock_domain_classifier.joblib` (**1.19 MB**) — original scikit-learn model
  - `model_meta.json` (**5.6 KB**) — dynamic OTA keyword lists & threshold config
- **Inference Speed:** > 45,000 domains / second on CPU (single thread)
- **Trained Samples:** 119,958 decontaminated balanced domains (Tranco Top 1M, Cisco Umbrella Top 1M, AdGuard `HttpsExclusions`, StevenBlack, EasyPrivacy, HaGeZi Light, URLhaus, Phishing Army, NoCoin)
- **Validation Accuracy:** **89.50%** (Benign Recall `0.92`, Ad/Threat Precision `0.92`)
- **Recommended Threshold:** `0.75`

---

## Benchmark Results (`v12.0.0-ai` @ `threshold = 0.75`)

| Category | Sample / Dataset | Threshold | Result |
| :--- | :--- | :---: | :---: |
| **Hold-out Validation Set** | 23,992 balanced domains | 0.50 | **89.50% Accuracy** (0.92 Ad Precision / 0.92 Benign Recall) |
| **Mobile Ad SDKs** | `adservice.google.com`, `ms4.applvn.com`, `cfg.sonicsads.com`, `api.maxesads.com` | 0.75 | **99.9%–100.0% BLOCK** |
| **OS & App Telemetry** | `firebaselogging-pa.googleapis.com`, `mobile.events.data.microsoft.com`, `data.mistat.xiaomi.com`, `logservice.hicloud.com` | 0.75 | **99.6%–100.0% BLOCK** |
| **Phishing / DGA / Homograph** | `paypal-security-login.xyz`, `xn--pple-43d.com`, `bdd640f06671ad1.top` | 0.75 | **99.6%–100.0% BLOCK** |
| **Banking, AdBlockers & Core Infra** | `portal.vietcombank.com.vn` (0.7%), `adblock.turtlecute.org` (0.6%), `adguard.com` (4.0%), `hb.examplebank.com` (10.3%), `paypalobjects.com` (46.4%) | 0.75 | **100.0% PASS (0.0% FP)** |

> **Dual-Tier Architecture Note:** In production mobile apps, pair static blocklists/allowlists (Tier 1) with this on-device hybrid model (Tier 2) to intercept zero-day ads, telemetry, and phishing domains before they appear in public filter lists.

---

## Quickstart (Python + ONNX Runtime)

```python
import numpy as np
import onnxruntime as ort
from scripts.export_char_ngram import eval_cngr_single
from scripts.train_ai_model import extract_features

cngr_bytes = open("models/adblock_char_ngram.bin", "rb").read()
session = ort.InferenceSession("models/adblock_model.onnx")
input_name = session.get_inputs()[0].name

domains = ["ms4.applvn.com", "vietcombank.com.vn", "adblock.turtlecute.org", "paypal-security-login.xyz"]
X = np.array([extract_features(d) + [eval_cngr_single(cngr_bytes, d)] for d in domains], dtype=np.float32)
probs = session.run(None, {input_name: X})[1]

for d, p in zip(domains, probs):
    score = p.get(1, 0.0) if isinstance(p, dict) else float(p[1])
    print(f"{d}: {'BLOCK' if score >= 0.75 else 'PASS'} ({score * 100:.1f}%)")
```

## Mobile Deployment
- **Android / Go / Swift (Recommended):** Use `adblock_trees.bin` (209.4 KB) + `adblock_char_ngram.bin` (128.0 KB) + `model_meta.json` directly with zero native AI runtime dependencies. See [docs/V12_APP_MIGRATION.md](../docs/V12_APP_MIGRATION.md).
- **Web / Python:** Use `adblock_model.onnx` (771.0 KB) with ONNX Runtime / ONNX Runtime Web.
