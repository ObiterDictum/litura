# Litura

**Litura** *(Latin: erasure, striking out on a manuscript)* is Obiter's family of 100% on-device UK legal PII redaction models, built on the MIT-licensed [`jhu-clsp/ettin-encoder`](https://huggingface.co/jhu-clsp/ettin-encoder-17m) architecture and exported to ONNX for **browser WebGPU (`fp16`)**, **WASM SIMD (`q8`)**, and **native CPU (`q8`)** via `@huggingface/transformers`.

## Model Family (Hugging Face: [`Obiter`](https://huggingface.co/Obiter))

| Model | Base Encoder (MIT) | Params | Target Runtime | Artifacts |
| --- | --- | ---: | --- | --- |
| **[`Obiter/litura-17m`](https://huggingface.co/Obiter/litura-17m)** | `jhu-clsp/ettin-encoder-17m` (6L × 256H, distilled from `litura-32m`) | 16.8M | Browser WASM, phones, local CPU | `onnx/model_q8.onnx` (`18.51 MB`, `99.71%` parity), `onnx/model_fp16.onnx` (`32.42 MB`, `99.98%` parity) |
| **[`Obiter/litura-32m`](https://huggingface.co/Obiter/litura-32m)** | `jhu-clsp/ettin-encoder-32m` (12L × 384H) | 31.9M | Browser WebGPU, desktop | `onnx/model_fp16.onnx` (`61.46 MB`, `100.0%` parity), `onnx/model_q8.onnx` (`37.75 MB`, `99.59%` parity) |

## Benchmarks (Legal PII Evaluation)

Evaluated on **240 held-out UK legal documents** (witness statements, pleadings, correspondence, clinical negligence, banking, and zero-PII legal boilerplate) and the full **555-document TAB test split** (unseen ECHR court judgments). Raw data: [`benchmarks/benchmark_full_995.csv`](benchmarks/benchmark_full_995.csv) / [`benchmarks/benchmark_full_995.json`](benchmarks/benchmark_full_995.json).

| Model | Params | Size | Runtime | UK Legal Recall (`240`) ↑ | UK Over-Redact ↓ | TAB Direct Recall (`555`) ↑ | TAB Over-Redact ↓ |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **`Obiter/litura-17m`** (`q8`, MIT) | **16.8M** | **18.5 MB** | CPU ONNX | **`93.75%`** | `0.91%` | `77.23%` | **`0.06%`** |
| **`Obiter/litura-32m`** (`q8`, MIT) | **31.9M** | **37.8 MB** | CPU ONNX | `93.55%` | `1.09%` | `81.39%` | **`0.06%`** |
| `nvidia/gliner-PII` | 570M | 1.1 GB | L40S GPU | `89.80%` | `1.75%` | `64.21%` | `1.81%` |
| `iiiorg/piiranha-v1` | 280M | 1.1 GB | L40S GPU | `82.15%` | `1.12%` | `48.45%` | `0.34%` |
| `divergentlabs/masker` v2 | 278M | 381 MB | L40S GPU | `80.81%` | `1.88%` | **`86.79%`** | `0.95%` |
| `openai/privacy-filter` | 1.5B | 3.0 GB | L40S GPU | `80.61%` | `1.07%` | `53.16%` | `0.47%` |
| `LiquidAI/LFM2.5-Encoder-350M-PII` | 350M | 700 MB | L40S GPU | `73.66%` | `1.49%` | `62.97%` | `0.85%` |
| `Microsoft Presidio` | ~12M+ | CPU | CPU | `57.37%` | `3.12%` | `62.47%` | `2.92%` |
| `gretelai/gretel-gliner-bi-large` | 350M | 700 MB | L40S GPU | `46.66%` | **`0.45%`** | `40.76%` | `0.10%` |

- **On-device CPU latency (`UK Legal` / `TAB`)**: `Obiter/litura-17m` runs at **`28.5 ms/doc`** / **`33.9 ms/doc`** on CPU ONNX; `Obiter/litura-32m` runs at `66.0 ms/doc` / `78.1 ms/doc`.

## Entity Taxonomy (35 BIO Labels)

Defined in `config/litura-labels.json` (`480`-token sliding windows, `64`-token overlap, hyphen-to-space normalization):
- **People**: Given names and surnames (`GIVEN_NAME`, `SURNAME` — including bare surnames, initials, and multicultural UK names)
- **UK & International Contact / Address**: Building numbers, street names, flat/secondary addresses, cities/towns, UK counties/regions, UK postcodes, phone numbers, emails, and URLs (`BUILDING_NUMBER`, `STREET_NAME`, `SECONDARY_ADDRESS`, `CITY`, `STATE` *(counties/regions)*, `ZIP_CODE` *(postcodes)*, `PHONE`, `EMAIL`, `URL`)
- **Financial & Government IDs**: UK 8-digit bank accounts & GB IBANs (`BANK_ACCOUNT`), UK 6-digit sort codes (`ROUTING_NUMBER`), UK UTR/PAYE tax references (`TAX_ID`), UK National Insurance numbers, 10-digit NHS/CHI numbers & court application/case codes (`GOVERNMENT_ID`), passports (`PASSPORT`), and driving licences (`DRIVERS_LICENSE`)
- **Hard negatives intentionally left untagged**: UK judges (`Mr Justice ...`, `HHJ ...`), neutral citations (`[2015] UKSC 36`), statutes, UK court addresses (`Royal Courts of Justice, Strand`), law firms, chambers, NHS Trust/hospital public addresses, and bank HQ addresses.

## Browser / Node Usage (`@huggingface/transformers`)

```ts
import { pipeline } from '@huggingface/transformers'

const detector = await pipeline('token-classification', 'Obiter/litura-17m', {
  device: 'webgpu', // or 'wasm' / 'cpu'
  dtype: 'fp16',    // or 'q8' for wasm/cpu
})
```

## Training & Export Pipeline

All corpus paths and outputs must live outside this repository (enforced by script path guards):

```bash
bash brev-bootstrap.sh
source /ephemeral/obiter-redact-train/.venv/bin/activate

python scripts/prepare_training_mix.py \
  --uk-train /external/private-corpus/training/documents.jsonl \
  --output /ephemeral/obiter-redact-train/data/mixed_train.jsonl \
  --openpii-rows 80000 --conll-rows 14000 --wikiann-rows 0 --cjeu-rows 0 --court-neg-rows 800

python scripts/train_distill_qat.py \
  --config config/litura-32m-v4.yaml \
  --train-data /ephemeral/obiter-redact-train/data/mixed_train.jsonl \
  --val-data /external/private-corpus/dev/documents.jsonl \
  --output-dir /ephemeral/obiter-redact-train/runs/litura-32m \
  --teacher-only-source uk_legal,conll2003 --skip-qat

python scripts/export_onnx.py \
  --checkpoint /ephemeral/obiter-redact-train/runs/litura-32m/student_fp32 \
  --output-dir /ephemeral/obiter-redact-train/exports/litura-32m-onnx \
  --calibration-jsonl /external/private-corpus/dev/documents.jsonl \
  --q8-mode dynamic --min-agreement 0.99

python scripts/eval_tab_benchmark.py \
  --model-dir /ephemeral/obiter-redact-train/exports/litura-32m-onnx \
  --dtype q8 --max-docs 200
```

## Licence

MIT — see [LICENSE](LICENSE). Third-party notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
