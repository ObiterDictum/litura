#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from transformers import AutoTokenizer


def resolve_onnx_path(model_dir: Path, dtype: str) -> Path:
    candidates = {
        "q8": ["onnx/model_q8.onnx", "onnx/model_quantized.onnx"],
        "fp16": ["onnx/model_fp16.onnx"],
        "q4": ["onnx/model_q4.onnx"],
        "fp32": ["onnx/model.onnx"],
    }[dtype]
    for rel in candidates:
        p = model_dir / rel
        if p.is_file():
            return p
    raise FileNotFoundError(f"No {dtype} ONNX file found under {model_dir / 'onnx'}")


def predict_spans_onnx(
    text: str,
    session: ort.InferenceSession,
    tokenizer: Any,
    id2label: dict[int, str],
    min_score: float = 0.4,
    chunk_tokens: int = 480,
    overlap: int = 64,
) -> list[tuple[int, int, str]]:
    infer_text = text.replace("-", " ")
    enc = tokenizer(
        infer_text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=chunk_tokens + 2,
        stride=overlap,
        return_overflowing_tokens=True,
        padding=False,
    )
    input_names = {inp.name for inp in session.get_inputs()}
    spans: list[tuple[int, int, str]] = []
    for w in range(len(enc["input_ids"])):
        ids = np.asarray([enc["input_ids"][w]], dtype=np.int64)
        mask = np.asarray([enc["attention_mask"][w]], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        logits = session.run(["logits"], feed)[0][0]
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=-1, keepdims=True)
        pred_ids = probs.argmax(axis=-1)
        pred_scores = probs.max(axis=-1)

        cur_start = -1
        cur_end = -1
        cur_base = ""
        for idx, (cs, ce) in enumerate(enc["offset_mapping"][w]):
            if ce <= cs:
                if cur_start >= 0:
                    spans.append((cur_start, cur_end, cur_base))
                    cur_start = -1
                continue
            lbl = id2label.get(int(pred_ids[idx]), "O")
            score = float(pred_scores[idx])
            if lbl == "O" or score < min_score:
                if cur_start >= 0:
                    spans.append((cur_start, cur_end, cur_base))
                    cur_start = -1
                continue
            prefix, base = lbl.split("-", 1) if "-" in lbl else ("B", lbl)
            if cur_start >= 0 and cur_base == base and (prefix == "I" or cur_end == cs):
                cur_end = int(ce)
            else:
                if cur_start >= 0:
                    spans.append((cur_start, cur_end, cur_base))
                cur_start = int(cs)
                cur_end = int(ce)
                cur_base = base
        if cur_start >= 0:
            spans.append((cur_start, cur_end, cur_base))
    return spans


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


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate exported ONNX model on TAB (real ECHR English court judgments, eval-only)"
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=["q8", "fp16", "q4", "fp32"], default="q8")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-docs", type=int, default=200)
    parser.add_argument("--min-score", type=float, default=0.4)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    onnx_path = resolve_onnx_path(args.model_dir, args.dtype)
    with (args.model_dir / "config.json").open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    id2label = {int(k): str(v) for k, v in cfg["id2label"].items()}
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(onnx_path), providers=providers)

    ds = load_dataset("ildpil/text-anonymization-benchmark", split=args.split)
    docs_run = 0
    direct_total = 0
    direct_hit = 0
    all_mask_total = 0
    all_mask_hit = 0
    total_non_pii_chars = 0
    over_redacted_chars = 0
    t0 = time.perf_counter()

    for row in ds:
        if args.max_docs > 0 and docs_run >= args.max_docs:
            break
        text = str(row.get("text") or "")
        if not text:
            continue
        gold = extract_tab_mentions(row)
        preds = predict_spans_onnx(
            text, session, tokenizer, id2label, min_score=args.min_score
        )
        pred_ranges = [(s, e) for s, e, _ in preds]

        for gs, ge, id_type in gold:
            hit = any(overlaps((gs, ge), pr) for pr in pred_ranges)
            all_mask_total += 1
            if hit:
                all_mask_hit += 1
            if id_type == "DIRECT":
                direct_total += 1
                if hit:
                    direct_hit += 1

        gold_mask = np.zeros(len(text), dtype=bool)
        for gs, ge, _ in gold:
            gold_mask[max(0, gs) : min(len(text), ge)] = True
        pred_mask = np.zeros(len(text), dtype=bool)
        for ps, pe in pred_ranges:
            pred_mask[max(0, ps) : min(len(text), pe)] = True
        non_pii = ~gold_mask
        total_non_pii_chars += int(non_pii.sum())
        over_redacted_chars += int((pred_mask & non_pii).sum())
        docs_run += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    direct_recall = direct_hit / max(1, direct_total)
    report = {
        "benchmark": "ildpil/text-anonymization-benchmark",
        "split": args.split,
        "model_dir": str(args.model_dir),
        "dtype": args.dtype,
        "model_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "docs_evaluated": docs_run,
        "direct_identifiers": direct_total,
        "direct_recall": round(direct_recall, 4),
        "direct_leak_rate": round(1.0 - direct_recall, 4),
        "all_mask_recall": round(all_mask_hit / max(1, all_mask_total), 4),
        "char_over_redaction_rate": round(
            over_redacted_chars / max(1, total_non_pii_chars), 4
        ),
        "ms_per_doc": round(elapsed_ms / max(1, docs_run), 2),
    }
    print(json.dumps(report, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
