#!/usr/bin/env python3
"""
Char N-gram Hashing (FNV-1a 32-bit) & CNGR v1 binary format exporter/evaluator.

Binary format (little-endian, total 131,092 bytes for 131,072 buckets):
  Header (16 bytes):
    magic:      4 bytes  "CNGR"
    version:    uint16   1
    reserved:   uint16   0
    n_buckets:  uint32   number of int8 weight buckets (power of 2, e.g. 131072)
    scale:      float32  dequantization scale (w_float = w_int8 * scale)
  Bias (4 bytes):
    bias:       float32  logistic regression intercept
  Weights:
    n_buckets * int8     signed 8-bit weights [-127, 127]

Feature extraction (identical in Python / Go / Kotlin):
  1. Lowercase & trim domain; strip leading "www." if present.
  2. Hash char 3, 4, 5-grams over f"^{domain}$" with FNV-1a 32-bit (weight +1.0 / -1.0).
  3. Split labels by '.'; for each label at index pos:
     - tag = "TLD:" if last, "SLD:" if second-to-last, else "SUB:"
     - hash(tag + label) with weight +/-1.5
     - split label by regex [-_0-9]+; for each token with len >= 2:
       hash(tag + "TOK:" + token) with weight +/-1.0
  4. Bucket index = hash & (n_buckets - 1); sign = +1 if (hash & 0x80000000) == 0 else -1.
  5. Accumulate per-bucket sum, L2-normalize the sparse vector, dot with dequantized weights, add bias, apply sigmoid.
"""

import math
import re
import struct
import numpy as np
from scipy.sparse import csr_matrix

DEFAULT_BUCKETS = 131072  # 2^17 -> 128 KB int8
_TOK_SPLIT_RE = re.compile(r"[-_0-9]+")


def fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def domain_to_sparse_counts(domain: str, n_buckets: int = DEFAULT_BUCKETS) -> dict[int, float]:
    mask = n_buckets - 1
    d = domain.lower().strip()
    if d.startswith("www."):
        d = d[4:]
    padded = f"^{d}$"
    L = len(padded)
    counts: dict[int, float] = {}

    for n in (3, 4, 5):
        if L >= n:
            for i in range(L - n + 1):
                h = fnv1a_32(padded[i : i + n])
                idx = h & mask
                sign = 1.0 if (h & 0x80000000) == 0 else -1.0
                counts[idx] = counts.get(idx, 0.0) + sign

    labels = d.split(".")
    n_labels = len(labels)
    for pos, lbl in enumerate(labels):
        if pos == n_labels - 1:
            tag = "TLD:"
        elif pos == n_labels - 2:
            tag = "SLD:"
        else:
            tag = "SUB:"
        h = fnv1a_32(tag + lbl)
        idx = h & mask
        sign = 1.0 if (h & 0x80000000) == 0 else -1.0
        counts[idx] = counts.get(idx, 0.0) + 1.5 * sign

        for tok in _TOK_SPLIT_RE.split(lbl):
            if len(tok) >= 2:
                h2 = fnv1a_32(tag + "TOK:" + tok)
                idx2 = h2 & mask
                sign2 = 1.0 if (h2 & 0x80000000) == 0 else -1.0
                counts[idx2] = counts.get(idx2, 0.0) + sign2

    return counts


def build_char_ngram_matrix(domains: list[str], n_buckets: int = DEFAULT_BUCKETS) -> csr_matrix:
    indptr = [0]
    indices = []
    data = []
    for d in domains:
        counts = domain_to_sparse_counts(d, n_buckets)
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        inv_norm = 1.0 / norm
        for idx, val in counts.items():
            indices.append(idx)
            data.append(val * inv_norm)
        indptr.append(len(indices))
    return csr_matrix(
        (
            np.array(data, dtype=np.float32),
            np.array(indices, dtype=np.int32),
            np.array(indptr, dtype=np.int32),
        ),
        shape=(len(domains), n_buckets),
    )


def dampen_tld_weights(
    weights_fp32: np.ndarray,
    tlds: set[str],
    factor: float = 0.35,
    n_buckets: int = DEFAULT_BUCKETS,
) -> np.ndarray:
    """
    Dampens learned weights for TLD-tagged buckets (TLD:<tld> and TLD:TOK:<tld>)
    so legitimate domains on newer gTLDs (.trade, .site, .top, .app, .st) are not
    over-penalized solely by their TLD, while keeping CNGR v1 inference 100% unchanged
    on Android/Go clients.
    """
    w = weights_fp32.copy()
    mask = n_buckets - 1
    touched: set[int] = set()
    for tld in tlds:
        if not tld:
            continue
        for key in (f"TLD:{tld}", f"TLD:TOK:{tld}"):
            idx = fnv1a_32(key) & mask
            if idx not in touched:
                touched.add(idx)
                w[idx] *= factor
    return w


def save_cngr_v1(out_path: str, weights_fp32: np.ndarray, bias: float) -> tuple[np.ndarray, float]:
    n_buckets = int(weights_fp32.shape[0])
    assert n_buckets > 0 and (n_buckets & (n_buckets - 1)) == 0, "n_buckets must be power of 2"
    max_abs = float(np.max(np.abs(weights_fp32)))
    scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
    w_q = np.clip(np.round(weights_fp32 / scale), -127, 127).astype(np.int8)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sHHIf", b"CNGR", 1, 0, n_buckets, scale))
        f.write(struct.pack("<f", float(bias)))
        f.write(w_q.tobytes())

    size_bytes = 20 + n_buckets
    print(f"Exported CNGR v1 ({n_buckets} int8 buckets, scale={scale:.6f}, bias={bias:.4f}) -> {out_path} ({size_bytes} bytes)")
    return w_q, scale


def load_cngr_v1(data: bytes) -> tuple[int, float, float, np.ndarray]:
    magic, version, _, n_buckets, scale = struct.unpack_from("<4sHHIf", data, 0)
    assert magic == b"CNGR" and version == 1, f"Invalid CNGR header: {magic!r} v{version}"
    (bias,) = struct.unpack_from("<f", data, 16)
    weights = np.frombuffer(data, dtype=np.int8, count=n_buckets, offset=20)
    return n_buckets, scale, bias, weights


def eval_cngr_single(data: bytes, domain: str) -> float:
    n_buckets, scale, bias, weights = load_cngr_v1(data)
    counts = domain_to_sparse_counts(domain, n_buckets)
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    dot = 0.0
    for idx, val in counts.items():
        dot += (val / norm) * (float(weights[idx]) * scale)
    logit = dot + bias
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    ez = math.exp(logit)
    return ez / (1.0 + ez)


def eval_cngr_batch(data: bytes, domains: list[str]) -> np.ndarray:
    n_buckets, scale, bias, weights = load_cngr_v1(data)
    X = build_char_ngram_matrix(domains, n_buckets)
    w_deq = weights.astype(np.float32) * scale
    logits = X.dot(w_deq) + bias
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
