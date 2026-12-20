# BlockAds AI

**Ultra-lightweight, zero-dependency, on-device Machine Learning classifier for real-time DNS ad, tracker, telemetry, phishing, and DGA detection.**

[![Latest Release](https://img.shields.io/github/v/release/pass-with-high-score/blockads-ai?label=release&color=blue)](https://github.com/pass-with-high-score/blockads-ai/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)
[![Footprint](https://img.shields.io/badge/on--device%20size-337.4%20KB-brightgreen)](#model-artifacts)
[![Accuracy](https://img.shields.io/badge/accuracy-89.50%25-orange)](#benchmarks--verification)
[![Live Demo](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/nqmgaming/blockads-onnx)

Built for [BlockAds Android](https://github.com/pass-with-high-score/blockads-android) and designed to drop into any DNS proxy, VPN tunnel, firewall, or browser extension — **100% local inference in `< 0.02 ms` per domain with zero cloud calls and no ONNX Runtime dependency**.

---

## Why BlockAds AI?

Traditional adblockers rely solely on static blocklists, which miss newly registered tracking domains, mobile ad SDK subdomains, and zero-day phishing/DGA infrastructure. BlockAds AI acts as **Tier 2 (AI Shield)** alongside static filter lists:

- **337.4 KB total on-device footprint** (`adblock_trees.bin` 209.4 KB + `adblock_char_ngram.bin` 128.0 KB) — eliminates the 15+ MB native ONNX Runtime library.
- **Zero-allocation binary inference** (`BTRE` v1 + `CNGR` v1) in pure Go, Kotlin, Swift, or Rust with numerical parity `< 1e-7` vs ONNX Runtime.
- **Two-stage Hybrid ML (`v12.0.0-ai`)** combining quantized character n-gram hashing with a 25-feature gradient boosted decision forest (**89.50%** validation accuracy).
- **Zero-FP safeguards** for global & Vietnamese banking, adblock test sites, cloud infrastructure, and legitimate free-hosting projects.

---

## Architecture (`v12.0.0-ai`)

```text
                        DNS Query (domain)
                                │
             ┌──────────────────┴──────────────────┐
             ▼                                     ▼
  ┌─────────────────────┐              ┌───────────────────────┐
  │   Stage 1: CNGR v1  │              │  24 Structured Features│
  │  Char 3/4/5-grams + │              │  • Lexical & Entropy  │
  │  Label/Token FNV-1a │              │  • Ad Intent Delta    │
  │  131,072 int8 bucks │              │  • Phishing/Homograph │
  │     (128.0 KB)      │              │  • Infra / DGA / TLD  │
  └──────────┬──────────┘              └───────────┬───────────┘
             │ char_ngram_prob (feat #24)          │ feats #0..23
             └──────────────────┬──────────────────┘
                                ▼
                   ┌─────────────────────────┐
                   │    Stage 2: BTRE v1     │
                   │  HistGradientBoosting   │
                   │ 171 trees · 21,375 nodes│
                   │       (209.4 KB)        │
                   └────────────┬────────────┘
                                │
                   prob >= 0.75 ? BLOCK : ALLOW
```

### 25 Calibrated Features

| Group | Index | Features |
| :--- | :---: | :--- |
| **Lexical & Structure** | `0–3` | `length`, `hyphens`, `digit_ratio`, `entropy` |
| **Ad Differential Intent** | `4–12` | `has_ad_token`, `has_sub_ad`, `has_sld_ad`, `ad_hits`, `sub_ad_hits`, `sld_ad_hits`, `sub_benign_hits`, `is_safe_service`, `ad_intent_delta` |
| **Topology** | `13–15` | `sld_length`, `is_suspicious_tld`, `vowel_ratio` |
| **Phishing & Homograph** | `16–19` | `is_idn_punycode`, `has_brand_combo`, `phish_hits`, `sub_phish_hits` |
| **Infrastructure & DGA** | `20–23` | `is_free_hosting`, `is_ddns_tunnel`, `has_crypto`, `sld_entropy` |
| **Hybrid Char N-gram** | `24` | `char_ngram_prob` (from `CNGR` v1 `int8` logistic model) |

---

## Model Artifacts

Download pre-built binaries from [GitHub Releases (`v12.0.0-ai`)](https://github.com/pass-with-high-score/blockads-ai/releases/latest):

| Artifact | Format | Size | Purpose |
| :--- | :---: | :---: | :--- |
| `adblock_trees.bin` | `BTRE` v1 | **209.4 KB** | Stage 2 tree ensemble (171 trees, 21,375 nodes, 25 features) for pure Go/Kotlin/Swift/Rust |
| `adblock_char_ngram.bin` | `CNGR` v1 | **128.0 KB** | Stage 1 quantized `int8` Char N-gram model (131,072 FNV-1a buckets) |
| `adblock_model.onnx` | ONNX | 771.0 KB | Standard ONNX `TreeEnsembleClassifier` for Python / WebAssembly / ONNX Runtime |
| `adblock_domain_classifier.joblib` | Joblib | 1.19 MB | Original scikit-learn `HistGradientBoostingClassifier` |
| `model_meta.json` | JSON | 5.6 KB | Dynamic OTA config (`decision_threshold`, `ad_roots`, `sub_ad_tokens`, `benign_ad_words`, etc.) |

---

## Benchmarks & Verification

Trained on **119,958** decontaminated balanced domains (**59,979 Benign** vs **59,979 Threats**):
- **Benign sources:** Tranco Top 1M (apex), Cisco Umbrella Top 1M (max 8 subdomains/apex), AdGuard `HttpsExclusions` (4,243 global banking & sensitive domains), Vietnamese essential portals, plus anti-FP synthetic benign sets.
- **Threat sources:** StevenBlack hosts, EasyPrivacy, HaGeZi Multi Light (**218,964** cumulative ad/tracker domains), URLhaus, Phishing Army, NoCoin, plus synthetic DGA, typosquatting, homograph, and free-hosting phishing domains.

### Validation Metrics (`v12.0.0-ai` · 23,992 hold-out samples)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Benign (Safe)** | 0.87 | **0.92** | 0.90 | 11,996 |
| **Ad / Threat** | **0.92** | 0.87 | 0.89 | 11,996 |
| **Overall Accuracy** | — | — | **89.50%** | 23,992 |

### Spot-Check Separation (`decision_threshold = 0.75`)

| Category | Sample Domains | Model Score | Decision |
| :--- | :--- | :---: | :---: |
| **Mobile Ad SDKs** | `adservice.google.com`, `ms4.applvn.com`, `cfg.sonicsads.com`, `api.maxesads.com` | **99.9%–100.0%** | `BLOCK` |
| **OS & App Telemetry** | `firebaselogging-pa.googleapis.com`, `mobile.events.data.microsoft.com`, `data.mistat.xiaomi.com`, `logservice.hicloud.com` | **99.6%–100.0%** | `BLOCK` |
| **Phishing / DGA / Homograph** | `paypal-security-login.xyz`, `xn--pple-43d.com`, `bdd640f06671ad1.top` | **99.6%–100.0%** | `BLOCK` |
| **Banking & Payment** | `portal.vietcombank.com.vn` (0.7%), `hb.examplebank.com` (10.3%), `trbinance.com` (21.8%), `paypalobjects.com` (46.4%) | **0.7%–46.4%** | `ALLOW` |
| **AdBlockers & Core Infra** | `adblock.turtlecute.org` (0.6%), `adguard.com` (4.0%), `github.com` (5.4%), `threads.net` (14.2%), `firebaseremoteconfig.googleapis.com` (35.3%) | **0.6%–35.3%** | `ALLOW` |

---

## Quickstart

### 1. Train & Export Locally

```bash
pip install scikit-learn numpy scipy joblib skl2onnx onnxruntime onnx

# Train Stage 1 (CNGR v1) + Stage 2 (25-feature GBDT) and export ONNX + metadata
python3 scripts/train_ai_model.py --samples 60000 --output-dir models

# Export Stage 2 model to compact BTRE v1 binary & verify parity vs ONNX Runtime
python3 scripts/export_trees.py models/adblock_model.onnx models/adblock_trees.bin
```

### 2. Run Inference in Python

```python
import numpy as np
import onnxruntime as ort
from scripts.export_char_ngram import eval_cngr_single
from scripts.train_ai_model import extract_features

cngr_bytes = open("models/adblock_char_ngram.bin", "rb").read()
session = ort.InferenceSession("models/adblock_model.onnx")
input_name = session.get_inputs()[0].name

domains = [
    "ms4.applvn.com",
    "firebaselogging-pa.googleapis.com",
    "portal.vietcombank.com.vn",
    "adblock.turtlecute.org",
]

X = np.array(
    [extract_features(d) + [eval_cngr_single(cngr_bytes, d)] for d in domains],
    dtype=np.float32,
)
probs = session.run(None, {input_name: X})[1]

for d, p in zip(domains, probs):
    score = p.get(1, 0.0) if isinstance(p, dict) else float(p[1])
    print(f"{d:36s} -> {'BLOCK' if score >= 0.75 else 'ALLOW'} ({score * 100:.1f}%)")
```

### 3. On-Device App Integration (Go / Kotlin / Swift)

See the full binary specification (`CNGR` v1 + `BTRE` v1), FNV-1a hashing algorithm, 25-feature layout, and upgrade checklist in:
- **[docs/V12_APP_MIGRATION.md](./docs/V12_APP_MIGRATION.md)**

---

## Repository Structure

```text
├── docs/
│   └── V12_APP_MIGRATION.md      # Go / Kotlin / Swift integration guide for v12 (CNGR v1 + BTRE v1)
├── models/
│   ├── README.md                 # Hugging Face model card & benchmarks
│   └── model_meta.json           # Dynamic OTA feature config, roots, benign words & threshold
├── scripts/
│   ├── train_ai_model.py         # v12 two-stage training pipeline (120K balanced domains)
│   ├── export_char_ngram.py      # FNV-1a Char N-gram hashing & CNGR v1 exporter/evaluator
│   ├── export_trees.py           # Joblib / ONNX -> BTRE v1 binary exporter & verifier
│   ├── test_model_coverage.py    # Coverage & false-positive benchmark suite
│   └── upload_to_huggingface.py  # Hugging Face Hub release uploader
├── notebooks/
│   └── train_adblock_ai.ipynb    # Google Colab training notebook
└── hf_space/                     # Static ONNX Runtime Web browser demo
```

---

## License

MIT — see [LICENSE](./LICENSE).
