# BlockAds AI — On-Device Domain Classifier

Open-source, lightweight **on-device Machine Learning classifier** for detecting advertising, telemetry, tracking, phishing, and DGA domains in **< 0.02 ms** without cloud dependency.

Built for [BlockAds Android](https://github.com/pass-with-high-score/blockads-android) and usable in any DNS filter, firewall, or browser extension.

## Key Specifications (`v11.0.0-ai`)

- **Model:** `HistGradientBoostingClassifier` (220 trees, 27,500 nodes, **24 calibrated lexical, ad/telemetry, phishing & infrastructure features**)
- **Training Dataset:** **119,964** decontaminated balanced domains (Tranco Top 1M, Cisco Umbrella Top 1M, AdGuard `HttpsExclusions` global banking/sensitive lists, StevenBlack, EasyPrivacy, Hagezi Light, URLhaus, Phishing Army, NoCoin, plus synthetic DGA/typosquatting/benign subdomains)
- **Formats (available in [Releases](https://github.com/pass-with-high-score/blockads-ai/releases)):**
  - `adblock_trees.bin` (**275.9 KB**) — compact zero-dependency `BTRE` v1 binary format for pure Go / Kotlin / Swift / Rust inference (`max_abs_diff = 1.68e-10` vs scikit-learn, **no 15+ MB ONNX Runtime native library required**)
  - `adblock_model.onnx` (**998.5 KB**) — standard ONNX `TreeEnsembleClassifier` for Python / WebAssembly / ONNX Runtime
  - `adblock_domain_classifier.joblib` (**1.56 MB**) — original scikit-learn model
  - `model_meta.json` — dynamic OTA configuration (feature names, `ad_roots`, `sub_ad_tokens`, `benign_ad_words`, `benign_sub_prefixes`, `suspicious_tlds`, `decision_threshold`)
- **Recommended Threshold:** `0.75`
  - **100% PASS (0% FP)** on 60-domain safe & Vietnamese banking baseline
  - **98.72% PASS (1.28% FP)** across 4,385 global banking & sensitive domains (`AdguardTeam/HttpsExclusions`)
  - **0% FP** on benign GitHub Pages / Cloudflare Pages / Vercel projects while blocking free-hosting phishing & typosquatting (`93.5%–99.9%`)
- **Live Browser Demo:** [Hugging Face Space (`nqmgaming/blockads-onnx`)](https://huggingface.co/nqmgaming/blockads-onnx)

## Repository Structure

```text
├── models/
│   ├── README.md            # Model card & benchmarks
│   └── model_meta.json      # Dynamic OTA feature config, roots, benign words & threshold
├── scripts/
│   ├── train_ai_model.py    # Training pipeline (v11, 24 features, 120K balanced domains)
│   ├── export_trees.py      # Joblib / ONNX -> BTRE v1 binary exporter & verifier
│   ├── test_model_coverage.py
│   └── upload_to_huggingface.py
├── notebooks/
│   └── train_adblock_ai.ipynb
└── hf_space/                # Static ONNX Runtime Web demo
```

## Training & Exporting to `BTRE` v1 Binary

```bash
# 1. Train model (outputs joblib, onnx, and model_meta.json)
python3 scripts/train_ai_model.py --samples 60000 --output-dir models

# 2. Export to compact BTRE v1 binary (accepts .joblib or .onnx)
python3 scripts/export_trees.py models/adblock_domain_classifier.joblib models/adblock_trees.bin
```

`BTRE` v1 is a flat little-endian binary layout (16-byte header + tree offsets + 10-byte nodes) designed for zero-allocation tree traversal in Go (`tunnel/internal/ai`) and Kotlin (`AiDomainClassifier`).

## License

MIT — see [LICENSE](./LICENSE).
