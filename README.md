# Litura

**Litura** *(Latin: erasure, striking out on a manuscript)* is Obiter's family of 100% on-device UK legal PII redaction models, built on MIT-licensed `jhu-clsp/ettin-encoder` (ModernBERT) backbones and exported to ONNX for **browser WebGPU (`fp16`)**, **WASM SIMD (`q8`)**, and **native CPU (`q8`)** via `@huggingface/transformers`.

## Model Family (Hugging Face: [`Obiter`](https://huggingface.co/Obiter))

| Model | Backbone (MIT) | Params | Target Runtime | Format |
| --- | --- | ---: | --- | --- |
| **`Obiter/litura-17m`** | `jhu-clsp/ettin-encoder-17m` (6L × 256H, distilled from `litura-32m`) | 16.8M | Browser WASM, phones, local CPU | `onnx/model_q8.onnx` (~17–20 MB), `onnx/model_fp16.onnx` (~32 MB) |
| **`Obiter/litura-32m`** | `jhu-clsp/ettin-encoder-32m` (12L × 384H) | 31.9M | Browser WebGPU, desktop | `onnx/model_fp16.onnx` (~61 MB, 100% parity), `onnx/model_q8.onnx` (~38 MB, 99.5% parity) |

## Entity Taxonomy (35 BIO Labels)

Matches the 35-label Rampart BIO contract (`config/rampart-labels.json`, `480`-token sliding windows with `64`-token overlap, hyphen-to-space normalization):
- **People**: `GIVEN_NAME`, `SURNAME` (including bare surnames, initials, multicultural UK names)
- **UK & International Contact / Address**: `BUILDING_NUMBER`, `STREET_NAME`, `SECONDARY_ADDRESS`, `CITY`, `STATE`, `ZIP_CODE` (UK postcodes), `PHONE`, `EMAIL`, `URL`
- **Financial & Government IDs**: `BANK_ACCOUNT` (UK 8-digit accounts & GB IBANs), `ROUTING_NUMBER` (UK 6-digit sort codes), `TAX_ID` (UK UTR/PAYE), `GOVERNMENT_ID` (UK NI numbers, 10-digit NHS numbers, CHI), `PASSPORT`, `DRIVERS_LICENSE`
- **Hard negatives intentionally left untagged**: UK judges (`Mr Justice ...`, `HHJ ...`), neutral citations (`[2015] UKSC 36`), statutes, UK court addresses (`Royal Courts of Justice, Strand`), law firms, chambers, NHS Trust/hospital public addresses, and bank HQ addresses.

## Browser / Node Usage (`@huggingface/transformers`)

```ts
import { pipeline } from '@huggingface/transformers'

const detector = await pipeline('token-classification', 'Obiter/litura-17m', {
  device: 'webgpu', // or 'wasm' / 'cpu'
  dtype: 'fp16',    // or 'q8' for wasm/cpu
})
```

## Training & Export Pipeline (Nvidia Brev)

All corpus paths and outputs must live outside this repository (enforced by script path guards):

```bash
bash brev-bootstrap.sh
source /ephemeral/obiter-redact-train/.venv/bin/activate

# 1. Build UK legal + CoNLL-2003 + augmented openpii-1m mix
python scripts/prepare_training_mix.py \
  --uk-train /external/private-corpus/training/documents.jsonl \
  --output /ephemeral/obiter-redact-train/data/mixed_train.jsonl \
  --openpii-rows 80000 --conll-rows 14000 --wikiann-rows 0 --cjeu-rows 0 --court-neg-rows 800

# 2. Train Litura-32M (or distill Litura-32M -> Litura-17M)
python scripts/train_distill_qat.py \
  --config config/litura-32m-v4.yaml \
  --train-data /ephemeral/obiter-redact-train/data/mixed_train.jsonl \
  --val-data /external/private-corpus/dev/documents.jsonl \
  --output-dir /ephemeral/obiter-redact-train/runs/litura-32m \
  --teacher-only-source uk_legal,conll2003 --skip-qat

# 3. Export FP32 + FP16 (WebGPU) + Q8 (WASM/CPU, excluding GeGLU mlp/Wo outliers)
python scripts/export_onnx.py \
  --checkpoint /ephemeral/obiter-redact-train/runs/litura-32m/student_fp32 \
  --output-dir /ephemeral/obiter-redact-train/exports/litura-32m-onnx \
  --calibration-jsonl /external/private-corpus/dev/documents.jsonl \
  --q8-mode dynamic --min-agreement 0.99

# 4. Evaluate on real ECHR court judgments (TAB, eval-only)
python scripts/eval_tab_benchmark.py \
  --model-dir /ephemeral/obiter-redact-train/exports/litura-32m-onnx \
  --dtype q8 --max-docs 200
```

## Licence

MIT — see [LICENSE](LICENSE).
