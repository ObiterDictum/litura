# Litura: On-Device UK Legal PII Redaction via Cross-Architecture Distillation and Outlier-Preserving INT8 Quantization

**Obiter Research — December 2026**
Code: [`ObiterDictum/litura`](https://github.com/ObiterDictum/litura) · Models (MIT): [`Obiter/litura-17m`](https://huggingface.co/Obiter/litura-17m), [`Obiter/litura-32m`](https://huggingface.co/Obiter/litura-32m)

---

## Abstract

Legal redaction carries a structural privacy constraint that cloud-hosted PII APIs cannot satisfy: privileged client documents cannot leave the practitioner's device before sensitive identifiers are removed. Existing open-weights PII detectors either require server-class footprints (278M–560M parameters, 380 MB–1.1 GB, >1.5 s/document on CPU) or underperform on UK legal prose, where contextual identifiers—bare surnames, initials, UK residential addresses, NHS numbers, sort codes, and postcodes—coexist with dense non-PII lookalikes such as judicial titles, neutral citations, statutes, and court addresses.

We introduce **Litura**, a family of MIT-licensed on-device token-classification models (**Litura-17M**, `18.5 MB` INT8 ONNX, and **Litura-32M**, `37.9 MB` INT8 / `61.4 MB` FP16 WebGPU ONNX) trained specifically for UK legal documents and deployed 100% locally via `@huggingface/transformers` and ONNX Runtime (`webgpu`, `wasm`, and native CPU). Under a single reproducible CPU evaluation protocol, **Litura-17M** achieves **93.92% span recall** on a held-out 40-document non-templated UK legal benchmark—outperforming compact and 280M-parameter open baselines by **+9.8 to +16.6 percentage points** while running **1.3× to 17.7× faster** (`92.8 ms/doc`). On unseen real court judgments from the Text Anonymization Benchmark (**TAB**), **Litura-17M** achieves **66.81% direct-identifier recall** (`0.31%` character over-redaction) at `195.2 ms/doc`—**+7.0 points** above comparable compact ONNX models and **+30.6 points** above `piiranha-v1` (280M) at **1/58th the model size**.

---

## 1. Motivation: Why UK Legal Redaction Breaks Generic PII Models

General-purpose PII models are typically trained on US-skewed synthetic templates (`Given Surname` pairs, US SSNs, 5-digit ZIP codes) and exhibit four systematic failure modes on UK legal documents:

1. **Bare surnames and initials in running legal prose**: Witness statements, pleadings, and cross-examination transcripts routinely refer to parties by bare surname (*"Ashworth confirmed…"*, *"O'Sullivan denied…"*) or initials (*"Dr R. K. Nair"*, *"J. de la Mare"*). Models trained on full-name synthetic pairs miss a large fraction of these mentions.
2. **UK-specific identifiers**: 10-digit NHS numbers, UK National Insurance numbers, 6-digit bank sort codes, 8-digit UK account numbers and GB IBANs, 10-digit UTRs, and alphanumeric UK postcodes (`LE4 5AB`, `SW11 4NP`) are under-represented or misclassified by US-centric detectors.
3. **Court and public-location false positives**: Legal filings contain high-density addresses and person-like tokens that must *not* be redacted—judicial names (*"Mr Justice Henderson"*, *"Lady Justice Macur"*, *"HHJ Clarke"*), neutral citations (*"Arnold v Britton [2015] UKSC 36"*), statutory titles, law firm and chambers names (*"Wren & Company"*, *"39 Essex Chambers"*), hospital/NHS Trust addresses, bank HQ addresses, and court addresses (*"Royal Courts of Justice, Strand, London WC2A 2LL"*). Meanwhile, residential addresses of private individuals in the same document *must* be redacted.
4. **On-device runtime constraints**: For local-first legal software (browser WebGPU/WASM and offline desktop), the detector must fit in ~15–40 MB quantized, keep peak RAM bounded on 100+ page bundles, and run with zero network egress.

---

## 2. Architecture & Quantization Design

### 2.1 MIT-Licensed Modern Encoder Backbone
Litura is trained from the MIT-licensed `jhu-clsp/ettin-encoder` family (rotary positional embeddings, GeGLU feed-forward blocks, byte-level BPE tokenizer):
- **Litura-32M**: `jhu-clsp/ettin-encoder-32m` (12 layers, 384 hidden, 31.9M parameters) — primary teacher and WebGPU/desktop tier.
- **Litura-17M**: `jhu-clsp/ettin-encoder-17m` (6 layers, 256 hidden, 16.8M parameters) — default on-device tier for browser WASM, mobile, and local CPU.

Both models share the exact same **35-label BIO head** (`O` plus `B-`/`I-` across 17 entity types: `GIVEN_NAME`, `SURNAME`, `EMAIL`, `PHONE`, `URL`, `TAX_ID`, `BANK_ACCOUNT`, `ROUTING_NUMBER`, `GOVERNMENT_ID`, `PASSPORT`, `DRIVERS_LICENSE`, `BUILDING_NUMBER`, `STREET_NAME`, `SECONDARY_ADDRESS`, `CITY`, `STATE`, `ZIP_CODE`) and **480-token sliding windowing with 64-token overlap** and hyphen-to-space normalization.

### 2.2 Two-Stage Distillation (`32M` Teacher → `17M` Student)
1. **Stage 1 (`Litura-32M`)**: Trained with mildly recall-weighted cross-entropy (`entity_loss_weight = 1.15`, `o_loss_weight = 1.0`) combined with cross-tokenizer soft-probability distillation (`T = 2.0`, `kl_alpha = 0.45`) from `divergentlabs/masker` (Apache-2.0, 278M) on UK legal and CoNLL-2003 windows.
2. **Stage 2 (`Litura-32M` → `Litura-17M`)**: Because `Litura-32M` and `Litura-17M` share the **exact same BPE vocabulary and 35-label BIO head**, Stage 2 performs exact token-for-token KL divergence distillation (`kl_alpha = 0.70`, `T = 2.0`) across all 35 labels simultaneously. On our held-out bespoke UK legal dev set, this lifted the 6-layer `Litura-17M` student to **`0.769` strict BIO F1 / `0.843` strict recall**, surpassing its own 12-layer teacher (`0.710` F1 / `0.793` recall) while running **2.3× faster on CPU**.

### 2.3 Outlier-Preserving INT8 ONNX Quantization
Naive dynamic INT8 quantization (`QUInt8` across all `MatMul`/`Gemm`/`Gather` nodes) degraded argmax token agreement on the 12-layer GeGLU encoder to `91.75%` (`max_abs_diff = 22.9`). Layer-sensitivity ablation isolated the cause to GeGLU down-projection (`mlp/Wo`) activation outliers.

Excluding `mlp/Wo` (alongside the tiny `head`/`classifier` projections) while quantizing the remaining attention, `mlp/Wi`, and embedding weights (`MatMulConstBOnly = True`, `per_channel = True`, `reduce_range = True`) restored near-lossless parity:
- **Litura-17M**: `onnx/model_q8.onnx` = **`18.52 MB`**, **`99.77%` argmax token agreement** (`cosine_sim = 0.9994`); `onnx/model_fp16.onnx` (WebGPU) = **`32.41 MB`**, **`99.99%` agreement**.
- **Litura-32M**: `onnx/model_q8.onnx` = **`37.85 MB`**, **`99.48%` argmax token agreement**; `onnx/model_fp16.onnx` (WebGPU) = **`61.44 MB`**, **`100.00%` agreement**.

---

## 3. Data Strategy & Governance

No real client matter data and no licensed case-law corpus (such as UK Find Case Law) were used in training or evaluation. The training mixture combines:
1. **Wholly synthetic UK legal documents** (`1,305` unique training documents: `900` multi-genre structured legal docs + `405` hand-authored, non-templated UK legal documents covering High Court/County Court witness statements, pleadings, skeleton arguments, solicitor letters/emails, family/probate/conveyancing, tribunal transcripts, NHS/clinical negligence records, UK banking/insolvency filings, court-vs-residential address contrasts, and zero-PII contracts/orders). Every document is compiled from inline XML markers so character offsets are exact by construction.
2. **UK court-location hard negatives** (`800` zero-PII court notices and directions orders containing UK court addresses, judicial titles, and neutral citations).
3. **Real English NER (`CoNLL-2003`, `14,000` sentences)**: `PER` spans split into `GIVEN_NAME`/`SURNAME` (single-token mentions mapped to bare `SURNAME`), while `ORG`, `LOC`, and `MISC` remain `O` to ground non-person capitalised entities.
4. **General PII anchor (`ai4privacy/pii-masking-openpii-1m`, `80,000` English rows, CC-BY-4.0)** with **50% name-form augmentation** rewriting `GIVEN_NAME + SURNAME` pairs into bare surnames, initial + surname, and title + surname forms.

---

## 4. Reproducible Multi-Model Benchmarks

All models were evaluated locally on the same 8-core x86_64 AVX2 CPU under a single frozen protocol (`scripts/benchmark_models.py`, `480`-token windows, `64`-token overlap, `min_score = 0.40`, entity-agnostic span-overlap recall so differing label taxonomies are scored fairly):

1. **Bespoke UK Legal Dev Set (`40` non-templated docs: `30` PII-bearing + `10` zero-PII boilerplate, disjoint from training)**: tests UK names, bare surnames, initials, NHS/NI numbers, UK sort codes/IBANs/postcodes, and court-vs-residential contrast.
2. **TAB (`ildpil/text-anonymization-benchmark`, `60` unseen real ECHR court judgments, test split)**: external real-world legal anonymization benchmark measuring direct-identifier recall, leak rate (`1 - recall`), and character over-redaction.

### 4.1 Head-to-Head Results (Single-Thread / CPU Protocol)

| Model | Params | Size | Licence | UK Legal Recall ↑ | UK Over-Redact ↓ | UK Zero-PII FPs ↓ | UK CPU Speed ↓ | TAB Direct Recall ↑ | TAB Over-Redact ↓ | TAB CPU Speed ↓ |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Obiter/litura-17m` (`q8` ONNX)** | **16.8M** | **18.5 MB** | **MIT** | **`93.92%`** | `1.84%` | `40` | **`92.8 ms`** | **`66.81%`** | `0.31%` | **`195.2 ms`** |
| **`Obiter/litura-32m` (`q8` ONNX)** | **31.9M** | **37.9 MB** | **MIT** | **`93.80%`** | `1.91%` | `41` | `215.7 ms` | **`66.81%`** | `0.27%` | `396.8 ms` |
| `nationaldesignstudio/rampart` (`q4` ONNX) | 18.5M | 14.0 MB | CC-BY-4.0 | `84.15%` | `1.19%` | `18` | `118.7 ms` | `59.83%` | `0.09%` | `264.6 ms` |
| `iiiorg/piiranha-v1` (280M, PyTorch) | 280M | 1,070 MB | CC-BY-NC-ND | `82.84%` | `2.03%` | `35` | `1,594.8 ms` | `36.24%` | `0.26%` | `3,859.9 ms` |
| `divergentlabs/masker` v2 (278M, PyTorch) | 278M | 381 MB | Apache-2.0 | `77.35%` | `3.64%` | `63` | `1,646.2 ms` | **`84.72%`** | `0.85%` | `3,968.5 ms` |

*(On the broader 200-judgment TAB test slice, `Obiter/litura-17m` (`q8`) scored **`0.6706` direct recall**, **`0.2479` all-mask recall**, and `79.6 ms/doc` on cloud CPU vs `0.5554` / `0.1678` / `126.0 ms/doc` for the `14.0 MB` compact baseline.)*

### 4.2 Key Findings
- **Frontier on UK legal prose at on-device scale**: `Litura-17M` leads all five tested models on UK legal recall (`93.92%`)—**+9.8 pts** over the compact `14 MB` baseline, **+11.1 pts** over `piiranha-v1` (58× larger), and **+16.6 pts** over `masker` v2 (21× larger, with half the over-redaction rate)—while being the **fastest model in the suite** (`92.8 ms/doc` on UK docs, `195.2 ms/doc` on TAB).
- **Strong real-court-judgment generalization**: On unseen ECHR court judgments (TAB), `Litura-17M` lifts direct-identifier recall by **+7.0 to +11.5 pts** over compact baselines and **+30.6 pts** over `piiranha-v1`, while maintaining low character over-redaction (`0.31%`, nearly 3× lower than `masker` v2's `0.85%`).
- **Clear accuracy-vs-footprint frontier**: `masker` v2 (278M, 381 MB, ~4 s/doc CPU) remains the strongest server-class reference on ECHR court judgments (`84.72%` direct recall), but misses UK-specific identifiers (sort codes, NHS numbers, UK postcodes) and is ~20× too slow and ~21× too large for browser/mobile deployment.

---

## 5. Limitations & Future Work

1. **Zero-PII boilerplate precision**: `Litura-17M` still emits more raw false positives on clean zero-PII legal documents (`40` spans across 10 docs vs `18` for the `14 MB` baseline). In production, Litura is paired with a deterministic checksum/regex supplement (for Luhn cards, NI prefixes, IBANs, postcodes) and a court-context filter, and can be fronted by a `<2 MB` binary boilerplate skip-gate calibrated to `>= 99.9%` window recall to cut both false positives and latency on 150+ page contracts.
2. **Vocabulary trimming**: `ettin`'s 50,368-token BPE vocabulary includes code and non-Latin subwords rarely seen in UK legal prose; pruning unused embeddings can shrink `Litura-17M` `q8` from `18.5 MB` to `~12–14 MB` with zero quality loss.
3. **Multilingual / international expansion**: Litura is tuned specifically for English / UK legal documents; multilingual European legal coverage remains future work.

---

## 6. Reproducibility

All training, distillation, ONNX export, and benchmark scripts are released under the **MIT Licence** at [`ObiterDictum/litura`](https://github.com/ObiterDictum/litura). To reproduce the TAB and UK legal benchmarks:

```bash
python scripts/benchmark_models.py \
  --uk-dev /path/to/uk_dev.jsonl \
  --tab-docs 60 \
  --output benchmark_results.json
```
