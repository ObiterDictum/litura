#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from transformers import AutoTokenizer

from benchmark_models import (
    decode_token_logits,
    eval_span_dataset,
    eval_tab,
    load_redaction_bench,
)


def load_uk_jsonl(path: Path) -> list[tuple[str, list[tuple[int, int]]]]:
    docs: list[tuple[str, list[tuple[int, int]]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        spans = [(int(s["start"]), int(s["end"])) for s in r.get("spans", [])]
        docs.append((str(r["text"]), spans))
    return docs


class LocalOnnxRunner:
    def __init__(self, model_dir: Path, min_score: float, hyphen_to_space: bool = True) -> None:
        self.min_score = min_score
        self.hyphen_to_space = hyphen_to_space
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): str(v) for k, v in cfg["id2label"].items()}
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_q8.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def predict(self, text: str) -> list[tuple[int, int]]:
        infer_text = text.replace("-", " ") if self.hyphen_to_space else text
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
            feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            logits = self.session.run(["logits"], feed)[0][0]
            all_spans.extend(
                decode_token_logits(logits, enc["offset_mapping"][w], self.id2label, self.min_score)
            )
        return all_spans


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate local Litura v2 ONNX exports on all 995 docs and merge with existing competitor rows."
    )
    parser.add_argument("--existing-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--uk-dev", type=Path, nargs="+", required=True)
    parser.add_argument("--litura-17m-dir", type=Path, required=True)
    parser.add_argument("--litura-32m-dir", type=Path, required=True)
    args = parser.parse_args()

    existing: list[dict[str, Any]] = json.loads(args.existing_json.read_text(encoding="utf-8"))
    competitors = [r for r in existing if not str(r.get("repo_id", "")).startswith("Obiter/")]

    uk_docs: list[tuple[str, list[tuple[int, int]]]] = []
    for p in args.uk_dev:
        uk_docs.extend(load_uk_jsonl(p))
    import zipfile
    from huggingface_hub import hf_hub_download

    tab_zip = hf_hub_download(
        repo_id="ildpil/text-anonymization-benchmark",
        filename="echr_test.zip",
        repo_type="dataset",
    )
    tab_rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(tab_zip, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".json"):
                data = json.loads(zf.read(name).decode("utf-8"))
                if isinstance(data, list):
                    tab_rows.extend(data)
                elif isinstance(data, dict):
                    tab_rows.append(data)
    rb_docs = load_redaction_bench()
    print(f"Loaded datasets: UK={len(uk_docs)}, TAB={len(tab_rows)}, RB={len(rb_docs)}", flush=True)

    specs = [
        ("Obiter/litura-17m v2 (q8, thr=0.40)", "Obiter/litura-17m-v2", 16.8, args.litura_17m_dir, 0.40),
        ("Obiter/litura-17m v2 (q8, thr=0.55)", "Obiter/litura-17m-v2@0.55", 16.8, args.litura_17m_dir, 0.55),
        ("Obiter/litura-32m v2 (q8, thr=0.40)", "Obiter/litura-32m-v2", 31.9, args.litura_32m_dir, 0.40),
        ("Obiter/litura-32m v2 (q8, thr=0.55)", "Obiter/litura-32m-v2@0.55", 31.9, args.litura_32m_dir, 0.55),
    ]

    v2_rows: list[dict[str, Any]] = []
    for name, repo_id, params_m, mdir, thr in specs:
        q8_mb = round((mdir / "onnx" / "model_q8.onnx").stat().st_size / (1024 * 1024), 2)
        print(f"==> Benchmarking {name} ({q8_mb} MB) ...", flush=True)
        runner = LocalOnnxRunner(mdir, min_score=thr, hyphen_to_space=True)
        row: dict[str, Any] = {
            "model": name,
            "repo_id": repo_id,
            "params_m": params_m,
            "size_mb": q8_mb,
            "licence": "MIT",
        }
        row.update(eval_span_dataset(runner, uk_docs, "uk"))
        row.update(eval_tab(runner, tab_rows))
        row.update(eval_span_dataset(runner, rb_docs, "rb"))
        print(json.dumps(row), flush=True)
        v2_rows.append(row)

    merged = v2_rows + competitors
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    keys = list(merged[0].keys())
    with args.out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(merged)
    print(f"Saved merged results ({len(merged)} rows) to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
