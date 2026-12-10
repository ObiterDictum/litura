#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoModelForTokenClassification, AutoTokenizer

GLINER_LABELS = [
    "person",
    "given name",
    "surname",
    "email",
    "phone number",
    "url",
    "street address",
    "city",
    "postcode",
    "zip code",
    "bank account",
    "sort code",
    "routing number",
    "tax id",
    "national insurance number",
    "nhs number",
    "government id",
    "passport number",
    "drivers license",
    "ssn",
    "credit card",
]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    kind: str
    params_m: float
    size_mb: float
    licence: str
    onnx_file: str | None = None
    revision: str | None = None
    tokenizer_override: str | None = None
    hyphen_to_space: bool = False
    min_score: float = 0.40


MODELS: list[ModelSpec] = [
    ModelSpec(
        name="Obiter/litura-17m (q8 ONNX)",
        repo_id="Obiter/litura-17m",
        kind="onnx",
        params_m=16.8,
        size_mb=18.52,
        licence="MIT",
        onnx_file="onnx/model_q8.onnx",
        hyphen_to_space=True,
    ),
    ModelSpec(
        name="Obiter/litura-32m (q8 ONNX)",
        repo_id="Obiter/litura-32m",
        kind="onnx",
        params_m=31.9,
        size_mb=37.85,
        licence="MIT",
        onnx_file="onnx/model_q8.onnx",
        hyphen_to_space=True,
    ),
    ModelSpec(
        name="nationaldesignstudio/rampart (q4 ONNX)",
        repo_id="qarlus/rampart",
        revision="c3221c5cd838eb69a249ab40f8b442483865f233",
        kind="onnx",
        params_m=18.5,
        size_mb=14.01,
        licence="CC-BY-4.0",
        onnx_file="onnx/model_q4.onnx",
        hyphen_to_space=True,
    ),
    ModelSpec(
        name="Microsoft Presidio (spaCy sm)",
        repo_id="presidio-analyzer",
        kind="presidio",
        params_m=12.0,
        size_mb=12.0,
        licence="MIT",
    ),
    ModelSpec(
        name="nvidia/gliner-PII (570M)",
        repo_id="nvidia/gliner-PII",
        kind="gliner",
        params_m=570.0,
        size_mb=1140.0,
        licence="NVIDIA Open Model",
    ),
    ModelSpec(
        name="gretelai/gretel-gliner-bi-large (350M)",
        repo_id="gretelai/gretel-gliner-bi-large-v1.0",
        kind="gliner",
        params_m=350.0,
        size_mb=700.0,
        licence="Apache-2.0",
    ),
    ModelSpec(
        name="openai/privacy-filter (1.5B)",
        repo_id="openai/privacy-filter",
        kind="pt",
        params_m=1500.0,
        size_mb=3000.0,
        licence="OpenAI",
    ),
    ModelSpec(
        name="LiquidAI/LFM2.5-Encoder-350M-PII",
        repo_id="LiquidAI/LFM2.5-Encoder-350M-PII-Detector",
        kind="pt",
        params_m=350.0,
        size_mb=700.0,
        licence="LFM Open",
    ),
    ModelSpec(
        name="iiiorg/piiranha-v1 (280M)",
        repo_id="iiiorg/piiranha-v1-detect-personal-information",
        kind="pt",
        params_m=280.0,
        size_mb=1070.0,
        licence="CC-BY-NC-ND-4.0",
    ),
    ModelSpec(
        name="divergentlabs/masker v2 (278M)",
        repo_id="divergentlabs/masker",
        kind="pt",
        params_m=278.0,
        size_mb=381.0,
        licence="Apache-2.0",
    ),
]


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def decode_token_logits(
    logits: np.ndarray,
    offsets: list[tuple[int, int]],
    id2label: dict[int, str],
    min_score: float,
) -> list[tuple[int, int]]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    pred_ids = probs.argmax(axis=-1)
    pred_scores = probs.max(axis=-1)

    spans: list[tuple[int, int]] = []
    cur_s = -1
    cur_e = -1
    for idx, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            if cur_s >= 0:
                spans.append((cur_s, cur_e))
                cur_s = -1
            continue
        lbl = id2label.get(int(pred_ids[idx]), "O")
        score = float(pred_scores[idx])
        if lbl == "O" or score < min_score:
            if cur_s >= 0:
                spans.append((cur_s, cur_e))
                cur_s = -1
            continue
        if cur_s >= 0 and cs <= cur_e + 1:
            cur_e = int(ce)
        else:
            if cur_s >= 0:
                spans.append((cur_s, cur_e))
            cur_s = int(cs)
            cur_e = int(ce)
    if cur_s >= 0:
        spans.append((cur_s, cur_e))
    return spans


class ModelRunner:
    def __init__(self, spec: ModelSpec, cache_dir: Path, device: torch.device) -> None:
        self.spec = spec
        self.device = device
        self.session = None
        self.pt_model = None
        self.gliner_model = None
        self.presidio = None
        self.tokenizer = None
        self.id2label: dict[int, str] = {}
        self.input_names: set[str] = set()

        if spec.kind == "presidio":
            from presidio_analyzer import AnalyzerEngine

            self.presidio = AnalyzerEngine()
            return

        if spec.kind == "gliner":
            from gliner import GLiNER

            self.gliner_model = GLiNER.from_pretrained(spec.repo_id)
            if device.type == "cuda":
                self.gliner_model = self.gliner_model.to(device)
            return

        tok_src = spec.tokenizer_override or spec.repo_id
        tok_rev = None if spec.tokenizer_override else spec.revision
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_src, revision=tok_rev, use_fast=True, trust_remote_code=True
        )

        if spec.kind == "onnx":
            local_dir = Path(
                snapshot_download(
                    spec.repo_id,
                    revision=spec.revision,
                    allow_patterns=[
                        "config.json",
                        "tokenizer*",
                        "special_tokens*",
                        spec.onnx_file or "onnx/*.onnx",
                    ],
                    local_dir=str(cache_dir / spec.repo_id.replace("/", "__")),
                )
            )
            cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
            self.id2label = {int(k): str(v) for k, v in cfg["id2label"].items()}
            onnx_path = local_dir / (spec.onnx_file or "onnx/model_q8.onnx")
            self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.input_names = {i.name for i in self.session.get_inputs()}
        else:
            dtype = (
                torch.bfloat16
                if device.type == "cuda" and torch.cuda.is_bf16_supported()
                else torch.float32
            )
            self.pt_model = AutoModelForTokenClassification.from_pretrained(
                spec.repo_id,
                revision=spec.revision,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(device)
            self.pt_model.eval()
            if hasattr(self.pt_model.config, "reference_compile"):
                self.pt_model.config.reference_compile = False
            self.id2label = {int(k): str(v) for k, v in self.pt_model.config.id2label.items()}

    def predict(self, text: str) -> list[tuple[int, int]]:
        if self.presidio is not None:
            results = self.presidio.analyze(text=text, language="en", score_threshold=self.spec.min_score)
            return [(int(r.start), int(r.end)) for r in results if r.end > r.start]

        if self.gliner_model is not None:
            spans: list[tuple[int, int]] = []
            step = 1500
            overlap = 150
            pos = 0
            while pos < len(text):
                chunk = text[pos : pos + step]
                ents = self.gliner_model.predict_entities(
                    chunk, GLINER_LABELS, threshold=self.spec.min_score
                )
                for e in ents:
                    s = pos + int(e["start"])
                    end = pos + int(e["end"])
                    if end > s:
                        spans.append((s, end))
                if pos + step >= len(text):
                    break
                pos += step - overlap
            return spans

        assert self.tokenizer is not None
        infer_text = text.replace("-", " ") if self.spec.hyphen_to_space else text
        enc = self.tokenizer(
            infer_text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=482,
            stride=64,
            return_overflowing_tokens=True,
            padding=False,
        )
        all_spans: list[tuple[int, int]] = []
        for w in range(len(enc["input_ids"])):
            ids = np.asarray([enc["input_ids"][w]], dtype=np.int64)
            mask = np.asarray([enc["attention_mask"][w]], dtype=np.int64)
            if self.session is not None:
                feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self.input_names:
                    feed["token_type_ids"] = np.zeros_like(ids)
                logits = self.session.run(["logits"], feed)[0][0]
            else:
                assert self.pt_model is not None
                with torch.no_grad():
                    logits = (
                        self.pt_model(
                            input_ids=torch.from_numpy(ids).to(self.device),
                            attention_mask=torch.from_numpy(mask).to(self.device),
                        )
                        .logits[0]
                        .float()
                        .cpu()
                        .numpy()
                    )
            all_spans.extend(
                decode_token_logits(logits, enc["offset_mapping"][w], self.id2label, self.spec.min_score)
            )
        return all_spans


def eval_span_dataset(
    runner: ModelRunner,
    docs: list[tuple[str, list[tuple[int, int]]]],
    prefix: str,
) -> dict[str, Any]:
    gold_total = hit_total = zero_fp = 0
    non_pii_chars = over_chars = 0
    t0 = time.perf_counter()
    for text, gold in docs:
        preds = runner.predict(text)
        if not gold:
            zero_fp += len(preds)
        else:
            gold_total += len(gold)
            for g in gold:
                if any(overlaps(g, p) for p in preds):
                    hit_total += 1
        g_mask = np.zeros(len(text), dtype=bool)
        for gs, ge in gold:
            g_mask[max(0, gs) : min(len(text), ge)] = True
        p_mask = np.zeros(len(text), dtype=bool)
        for ps, pe in preds:
            p_mask[max(0, ps) : min(len(text), pe)] = True
        non_pii = ~g_mask
        non_pii_chars += int(non_pii.sum())
        over_chars += int((p_mask & non_pii).sum())
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(docs))
    return {
        f"{prefix}_docs": len(docs),
        f"{prefix}_recall": round(hit_total / max(1, gold_total), 4),
        f"{prefix}_char_over_redaction": round(over_chars / max(1, non_pii_chars), 4),
        f"{prefix}_zero_pii_fp_spans": zero_fp,
        f"{prefix}_ms_per_doc": round(ms, 1),
    }


def extract_tab_mentions(row: dict[str, Any]) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    raw_ann = row.get("annotations") or row.get("entity_mentions") or {}
    if isinstance(raw_ann, dict):
        for ann in raw_ann.values():
            if isinstance(ann, dict):
                for m in ann.get("entity_mentions", []):
                    id_type = str(m.get("identifier_type", "NO_MASK")).upper()
                    if id_type in {"DIRECT", "QUASI"}:
                        mentions.append((int(m["start_offset"]), int(m["end_offset"]), id_type))
                break
    elif isinstance(raw_ann, list):
        for m in raw_ann:
            id_type = str(m.get("identifier_type", "NO_MASK")).upper()
            if id_type in {"DIRECT", "QUASI"}:
                mentions.append((int(m["start_offset"]), int(m["end_offset"]), id_type))
    return mentions


def eval_tab(runner: ModelRunner, tab_rows: list[dict[str, Any]]) -> dict[str, Any]:
    direct_total = direct_hit = all_total = all_hit = 0
    non_pii_chars = over_chars = 0
    t0 = time.perf_counter()
    for row in tab_rows:
        text = str(row.get("text") or "")
        gold = extract_tab_mentions(row)
        preds = runner.predict(text)
        for gs, ge, id_type in gold:
            hit = any(overlaps((gs, ge), p) for p in preds)
            all_total += 1
            if hit:
                all_hit += 1
            if id_type == "DIRECT":
                direct_total += 1
                if hit:
                    direct_hit += 1
        g_mask = np.zeros(len(text), dtype=bool)
        for gs, ge, _ in gold:
            g_mask[max(0, gs) : min(len(text), ge)] = True
        p_mask = np.zeros(len(text), dtype=bool)
        for ps, pe in preds:
            p_mask[max(0, ps) : min(len(text), pe)] = True
        non_pii = ~g_mask
        non_pii_chars += int(non_pii.sum())
        over_chars += int((p_mask & non_pii).sum())
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(tab_rows))
    dr = direct_hit / max(1, direct_total)
    return {
        "tab_docs": len(tab_rows),
        "tab_direct_recall": round(dr, 4),
        "tab_direct_leak_rate": round(1.0 - dr, 4),
        "tab_all_mask_recall": round(all_hit / max(1, all_total), 4),
        "tab_char_over_redaction": round(over_chars / max(1, non_pii_chars), 4),
        "tab_ms_per_doc": round(ms, 1),
    }


def load_redaction_bench() -> list[tuple[str, list[tuple[int, int]]]]:
    docs: list[tuple[str, list[tuple[int, int]]]] = []
    for ds_name in ("aibotjock/RedactionBench", "A10Networks/RedactionBench"):
        try:
            ds = load_dataset(ds_name, split="test")
        except Exception:
            try:
                ds = load_dataset(ds_name, split="train")
            except Exception:
                continue
        for row in ds:
            text = str(row.get("text") or row.get("document") or row.get("content") or "")
            if not text:
                continue
            raw_spans = row.get("spans") or row.get("annotations") or row.get("entities") or []
            if isinstance(raw_spans, str):
                try:
                    raw_spans = json.loads(raw_spans)
                except Exception:
                    raw_spans = []
            spans: list[tuple[int, int]] = []
            for s in raw_spans:
                if not isinstance(s, dict):
                    continue
                kind = str(s.get("tier") or s.get("priority") or s.get("type") or "mandatory").lower()
                if kind == "combinator":
                    continue
                st = s.get("start") if "start" in s else s.get("start_offset")
                en = s.get("end") if "end" in s else s.get("end_offset")
                if st is not None and en is not None and int(en) > int(st):
                    spans.append((int(st), int(en)))
            docs.append((text, spans))
        if docs:
            print(f"Loaded RedactionBench ({ds_name}): {len(docs)} docs", flush=True)
            return docs
    print("WARNING: RedactionBench could not be loaded", flush=True)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uk-dev", type=Path, nargs="+", required=True)
    parser.add_argument("--tab-docs", type=int, default=555)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/litura-bench-models"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch._dynamo.config.disable = True
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmark device: {device}", flush=True)

    uk_docs: list[tuple[str, list[tuple[int, int]]]] = []
    for p in args.uk_dev:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            spans = [(int(s["start"]), int(s["end"])) for s in d.get("spans", [])]
            uk_docs.append((d["text"], spans))
    print(f"Loaded UK Legal eval: {len(uk_docs)} docs", flush=True)

    tab_ds = load_dataset("ildpil/text-anonymization-benchmark", split="test")
    tab_rows = [row for _, row in zip(range(args.tab_docs), tab_ds)]
    print(f"Loaded TAB test split: {len(tab_rows)} docs", flush=True)

    rb_docs = load_redaction_bench()

    results: list[dict[str, Any]] = []
    completed: dict[str, dict[str, Any]] = {}
    if args.output.is_file():
        for row in json.loads(args.output.read_text(encoding="utf-8")):
            if "error" not in row:
                completed[row["model"]] = row
    for spec in MODELS:
        if spec.name in completed:
            print(f"==> Reusing completed result for {spec.name}", flush=True)
            results.append(completed[spec.name])
            continue
        print(f"==> Benchmarking {spec.name} ...", flush=True)
        try:
            runner = ModelRunner(spec, args.cache_dir, device)
            uk_res = eval_span_dataset(runner, uk_docs, "uk")
            tab_res = eval_tab(runner, tab_rows)
            rb_res = eval_span_dataset(runner, rb_docs, "rb") if rb_docs else {}
            row = {
                "model": spec.name,
                "repo_id": spec.repo_id,
                "params_m": spec.params_m,
                "size_mb": spec.size_mb,
                "licence": spec.licence,
                **uk_res,
                **tab_res,
                **rb_res,
            }
            results.append(row)
            print(json.dumps(row), flush=True)
            del runner
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"FAILED {spec.name}: {exc}", flush=True)
            results.append({"model": spec.name, "repo_id": spec.repo_id, "error": str(exc)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = args.output.with_suffix(".csv")
    keys: list[str] = []
    for r in results:
        for k in r:
            if k not in keys:
                keys.append(k)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved JSON to {args.output} and CSV to {csv_path}", flush=True)


if __name__ == "__main__":
    main()
