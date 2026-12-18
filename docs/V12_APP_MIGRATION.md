# BlockAds AI v12 — App Migration Guide (`v12_hybrid_char_ngram`)

Tài liệu hướng dẫn cập nhật app (**Go tunnel / Kotlin / Swift**) từ **v11 (24 features)** lên **v12 Hybrid Char N-gram (`CNGR` v1 + 25-feature `BTRE` v1)**.

---

## 1. Model Assets cần bundle / OTA download

v12 sử dụng **2 file nhị phân** đi theo cặp (~398 KB tổng cộng):

| File | Định dạng | Dung lượng | Vai trò |
| :--- | :---: | :---: | :--- |
| `adblock_trees.bin` | `BTRE` v1 | ~270 KB | GBDT classifier nhận **25 features** (`n_features = 25`) |
| `adblock_char_ngram.bin` *(mới)* | `CNGR` v1 | **131,092 bytes (~128 KB)** | Stage 1 Char N-gram linear model (`int8`) sinh `features[24]` (`char_ngram_prob`) |
| `model_meta.json` | JSON | ~5.8 KB | Metadata (`decision_threshold = 0.75`, `char_ngram_file`, `char_ngram_buckets = 131072`) |

### Lưu ý tương thích ngược (Backward Compatibility / OTA)
- Đọc trường `n_features` ở byte `6..7` (uint16 LE) trong header của `adblock_trees.bin`:
  - `n_features == 24`: chạy chế độ v11 cũ (không cần `adblock_char_ngram.bin`).
  - `n_features == 25`: **bắt buộc** có `adblock_char_ngram.bin` để tính `features[24]`.
- Khi tải OTA update từ GitHub Releases (`v12.0.0-ai`), cần tải và kích hoạt **nguyên tử cả 2 file** (`adblock_trees.bin` + `adblock_char_ngram.bin`). Nếu thiếu `adblock_char_ngram.bin`, giữ nguyên model v11 cũ thay vì nạp `adblock_trees.bin` 25-feature.

---

## 2. Cài đặt `CNGR` v1 (`adblock_char_ngram.bin`)

Tham chiếu gốc: `scripts/export_char_ngram.py`

### 2.1. Binary Layout (Little-Endian)

```text
Offset  Size        Type      Field
0       4 bytes     [4]byte   magic       = "CNGR"
4       2 bytes     uint16    version     = 1
6       2 bytes     uint16    reserved    = 0
8       4 bytes     uint32    n_buckets   = 131072 (luỹ thừa của 2)
12      4 bytes     float32   scale       (w_float = float32(w_int8) * scale)
16      4 bytes     float32   bias        (logistic regression intercept)
20      n_buckets   []int8    weights     (signed 8-bit [-127, 127])
```

Tổng kích thước file = `20 + n_buckets` bytes (`131,092` bytes với `131,072` buckets).

### 2.2. Thuật toán tính `char_ngram_prob(domain)`

Phải khớp chính xác từng bước với Python để sai số `< 1e-6`:

1. **Chuẩn hoá domain:**
   - `d = lowercase(trim(domain))`
   - Nếu `d` bắt đầu bằng `"www."`, cắt bỏ 4 ký tự đầu (`d = d[4:]`).
2. **Hàm băm FNV-1a 32-bit (trên UTF-8 bytes):**
   ```go
   func fnv1a32(s string) uint32 {
       var h uint32 = 2166136261
       for i := 0; i < len(s); i++ {
           h ^= uint32(s[i])
           h *= 16777619
       }
       return h
   }
   ```
   Ánh xạ vào bucket (`mask = n_buckets - 1`):
   - `idx = h & mask`
   - `sign = +1.0` nếu `(h & 0x80000000) == 0`, ngược lại `-1.0`
3. **Tích luỹ sparse vector `counts[idx]` (`map[uint32]float64`):**
   - **Char 3, 4, 5-grams** trên chuỗi `padded = "^" + d + "$"`:
     - Với `n` in `{3, 4, 5}`, duyệt mọi substring `padded[i : i+n]` (theo ký tự Unicode / rune giống Python):
       `counts[idx] += 1.0 * sign`
   - **Label & Token hashing:** tách `labels = split(d, ".")`, `n_labels = len(labels)`:
     - Với mỗi label ở vị trí `pos`:
       - `tag = "TLD:"` nếu `pos == n_labels - 1`
       - `tag = "SLD:"` nếu `pos == n_labels - 2`
       - `tag = "SUB:"` các vị trí còn lại
     - Hash `tag + label`: `counts[idx] += 1.5 * sign`
     - Tách `label` bằng regex `[-_0-9]+`; với mỗi token `tok` có `len(tok) >= 2`:
       - Hash `tag + "TOK:" + tok`: `counts[idx] += 1.0 * sign`
4. **Chuẩn hoá L2 & Sigmoid:**
   ```text
   norm = sqrt(sum(v * v for v in counts.values()))
   if norm == 0 { norm = 1.0 }

   dot = sum((v / norm) * (float64(weights[idx]) * float64(scale)) for idx, v in counts)
   logit = dot + float64(bias)
   char_ngram_prob = float32(1.0 / (1.0 + exp(-logit)))
   ```

---

## 3. Cập nhật Pipeline suy luận `BTRE` v1 (24 → 25 features)

1. Mở rộng vector đầu vào từ `[24]float32` lên **`[25]float32`**:
   - `features[0..23]`: giữ nguyên thứ tự 24 features của v11.
   - `features[24]`: `char_ngram_prob` từ `adblock_char_ngram.bin`.
2. Cho phép `n_features == 25` khi validate header `BTRE` v1.
3. Ngưỡng chặn khuyến nghị (`decision_threshold`): **`0.75`** (`prob >= 0.75` → BLOCK).

### Danh sách đầy đủ 25 features theo đúng thứ tự index

| Index | Tên feature | Nhóm |
| :---: | :--- | :--- |
| `0..3` | `length`, `hyphens`, `digit_ratio`, `entropy` | Lexical |
| `4..12` | `has_ad_token`, `has_sub_ad`, `has_sld_ad`, `ad_hits`, `sub_ad_hits`, `sld_ad_hits`, `sub_benign_hits`, `is_safe_service`, `ad_intent_delta` | Ad Differential Intent |
| `13..15` | `sld_length`, `is_suspicious_tld`, `vowel_ratio` | Topology |
| `16..19` | `is_idn_punycode`, `has_brand_combo`, `phish_hits`, `sub_phish_hits` | Phishing & Homograph |
| `20..23` | `is_free_hosting`, `is_ddns_tunnel`, `has_crypto`, `sld_entropy` | Infra & DGA |
| **`24`** | **`char_ngram_prob`** *(mới ở v12)* | **Hybrid Char N-gram** |

---

## 4. Đồng bộ Feature Extractor (diff v11 → v12)

Nếu app đã đồng bộ ở **v11**, chỉ cần cập nhật thêm 4 điểm sau (khớp `scripts/train_ai_model.py` và `models/model_meta.json`):

1. **`AD_ROOTS`:** đổi `"syndicat"` → `"syndication"`.
2. **`OFFICIAL_BRAND_SLDS`:** thêm `"paypalobjects"`, `"trbinance"`.
3. **`BENIGN_AD_WORDS`:** thêm `"adcb"`, `"advanzia"`.
4. **`check_typosquatting(sld)`:** bỏ qua so sánh typosquat giữa các ngân hàng tên ngắn kết thúc bằng `"bank"`:
   ```go
   // Tránh chặn nhầm bbank, vbank, vrbank, mmbank thành typosquat của mbbank/vpbank
   if strings.HasSuffix(brand, "bank") && strings.HasSuffix(sld, "bank") && len(brand) <= 6 {
       continue
   }
   ```

> Nếu app đang ở bản **cũ hơn v11** (ví dụ v8), cần đồng bộ toàn bộ các danh sách trong `models/model_meta.json`:
> - `SUB_AD_TOKENS`: bỏ `"hb"` (tránh FP Home Banking `hb.*`), thêm `"track"`, `"tracking"`, `"pixel"`.
> - `SUSPICIOUS_TLDS`: bỏ `".cn"`, `".asia"`.
> - `BENIGN_SUB_PREFIXES`: đồng bộ đủ 70 tiền tố.
> - `BENIGN_AD_WORDS`: đồng bộ đủ 32 từ (`adaway`, `adblock`, `adcb`, `adclear`, `adelaide`, `adelfi`, `adfree`, `adguard`, `adrules`, `adskip`, `adtidy`, `advanzia`, `advcash`, `adyen`, ...).

---

## 5. Checklist kiểm thử trên App

- [ ] **Unit test `CNGR` v1 parity:** so sánh `eval_cngr_single()` giữa app (Go/Kotlin) và Python (`scripts/export_char_ngram.py`) trên ít nhất 10 domain → `max_abs_diff < 1e-6`.
- [ ] **Unit test Hybrid `BTRE` v1 parity:** so sánh xác suất cuối cùng (25 features) giữa app và Python → `max_abs_diff < 1e-6`.
- [ ] **Zero-FP check (ngưỡng `0.75`):**
  - `portal.vietcombank.com.vn`, `adguard.com`, `paypalobjects.com`, `trbinance.com`, `firebaseremoteconfig.googleapis.com`, `hb.examplebank.com` → **ALLOW**.
- [ ] **Ad / Threat check (ngưỡng `0.75`):**
  - `adservice.google.com`, `ms4.applvn.com`, `firebaselogging-pa.googleapis.com`, `paypal-security-login.xyz`, `xn--pple-43d.com` → **BLOCK**.
- [ ] **Fallback test:** giả lập thiếu `adblock_char_ngram.bin` khi `adblock_trees.bin` có `n_features == 25` → app không crash và fallback an toàn.
