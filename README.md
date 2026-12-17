# BlockAds AI — On-Device Domain Classifier

Open-source, lightweight **on-device Machine Learning classifier** for detecting advertising, telemetry, and tracking domains in **< 0.02 ms** without cloud dependency.

Built for [BlockAds Android](https://github.com/pass-with-high-score/blockads-android) and usable in any DNS filter, firewall, or browser extension.

## Key Specifications

- **Model:** `HistGradientBoostingClassifier` (200 trees, 25,000 nodes, 16 calibrated lexical & topological features)
- **Formats (available in [Releases](https://github.com/pass-with-high-score/blockads-ai/releases)):**
  - `adblock_trees.bin` (**245 KB**) — compact zero-dependency `BTRE` v1 binary format for pure Go / Kotlin / Swift / Rust inference (max diff `< 1e-7` vs ONNX Runtime, **no 15+ MB ONNX Runtime native library required**)
  - `adblock_model.onnx` (**906 KB**) — standard ONNX `TreeEnsembleClassifier` for Python / WebAssembly / ONNX Runtime
  - `adblock_domain_classifier.joblib` — original scikit-learn model
- **Recommended Threshold:** `0.75` (0% false positives on benchmarked banking & news domains)
- **Live Browser Demo:** [Hugging Face Space (`nqmgaming/blockads-onnx`)](https://huggingface.co/nqmgaming/blockads-onnx)

## Repository Structure

```text
├── models/
│   ├── README.md            # Model card & benchmarks
│   └── model_meta.json      # Feature names, ad roots, benign prefixes, threshold
├── scripts/
│   ├── train_ai_model.py    # Training pipeline (1M balanced domains)
│   ├── export_trees.py      # ONNX -> BTRE v1 binary exporter & verifier
│   ├── test_model_coverage.py
│   └── upload_to_huggingface.py
├── notebooks/
│   └── train_adblock_ai.ipynb
└── hf_space/                # Static ONNX Runtime Web demo
```

## Exporting ONNX to `BTRE` v1 Binary

```bash
python3 scripts/export_trees.py adblock_model.onnx adblock_trees.bin
```

`BTRE` v1 is a flat little-endian binary layout (16-byte header + tree offsets + 10-byte nodes) designed for zero-allocation tree traversal in Go (`tunnel/internal/ai`) and Kotlin (`AiDomainClassifier`).

## License

MIT — see [LICENSE](./LICENSE).
