#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForTokenClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def assert_external_path(path: Path, kind: str) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
        raise ValueError(
            f"{kind} path '{resolved}' is inside the public repository '{REPO_ROOT}'. "
            "Export ONNX artifacts to an external directory."
        )
    except ValueError as exc:
        if "inside the public repository" in str(exc):
            raise


class TokenCalibrationReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self._iter = iter(samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def build_calibration_samples(
    tokenizer: Any,
    val_jsonl: Path | None,
    max_samples: int,
    max_length: int = 482,
) -> list[dict[str, np.ndarray]]:
    texts: list[str] = []
    if val_jsonl is not None and val_jsonl.is_file():
        with val_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(texts) >= max_samples:
                    break
                row = json.loads(line)
                text = (row.get("text") or row.get("content") or "").replace("-", " ")
                if text:
                    texts.append(text)
    if not texts:
        texts = [
            "Mr Jonathan Ashworth resides at 14 Chancery Lane London WC2A 1PL and can be reached on 020 7946 0192.",
            "The Claimant filed a Witness Statement on 12 March 2026 in the High Court of Justice.",
        ]
    samples: list[dict[str, np.ndarray]] = []
    for text in texts[:max_samples]:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors="np",
        )
        samples.append(
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
        )
    return samples


def export_fp32_onnx(
    model: torch.nn.Module,
    tokenizer: Any,
    out_path: Path,
    opset: int,
) -> None:
    model.eval()
    dummy = tokenizer(
        "Mr Jonathan Ashworth resides at 14 Chancery Lane London.",
        return_tensors="pt",
    )
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    onnx.checker.check_model(str(out_path))


def export_fp16_onnx(fp32_path: Path, fp16_path: Path) -> None:
    model_fp32 = onnx.load(str(fp32_path))
    model_fp16 = float16.convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        op_block_list=["LayerNormalization", "SkipLayerNormalization", "Softmax", "ReduceMean"],
    )
    onnx.save(model_fp16, str(fp16_path))


def export_q8_onnx(
    fp32_path: Path,
    q8_path: Path,
    mode: str,
    calibration_samples: list[dict[str, np.ndarray]],
) -> None:
    prep_path = fp32_path.with_name("model_prep.onnx")
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
        src_path = prep_path
    except Exception:
        src_path = fp32_path
    model_proto = onnx.load(str(src_path))
    nodes_to_exclude = [
        node.name
        for node in model_proto.graph.node
        if node.name
        and (
            "classifier" in node.name.lower()
            or "head" in node.name.lower()
            or "mlp/wo" in node.name.lower()
        )
    ]
    try:
        if mode == "static":
            quantize_static(
                model_input=str(src_path),
                model_output=str(q8_path),
                calibration_data_reader=TokenCalibrationReader(calibration_samples),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                nodes_to_exclude=nodes_to_exclude,
                op_types_to_quantize=["MatMul", "Gemm", "Gather"],
            )
        else:
            quantize_dynamic(
                model_input=str(src_path),
                model_output=str(q8_path),
                weight_type=QuantType.QUInt8,
                per_channel=True,
                reduce_range=True,
                nodes_to_exclude=nodes_to_exclude,
                op_types_to_quantize=["MatMul", "Gemm", "Gather"],
                extra_options={"MatMulConstBOnly": True},
            )
    finally:
        if prep_path.exists():
            prep_path.unlink()


def verify_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    samples: list[dict[str, np.ndarray]],
) -> dict[str, float]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_abs_diffs: list[float] = []
    agreements = 0
    total_tokens = 0
    cos_sims: list[float] = []

    with torch.no_grad():
        for sample in samples[:32]:
            pt_out = model(
                input_ids=torch.from_numpy(sample["input_ids"]),
                attention_mask=torch.from_numpy(sample["attention_mask"]),
            ).logits.numpy()
            ort_out = session.run(["logits"], sample)[0]
            diff = np.abs(pt_out - ort_out)
            max_abs_diffs.append(float(diff.max()))
            pt_arg = pt_out.argmax(axis=-1)
            ort_arg = ort_out.argmax(axis=-1)
            mask = sample["attention_mask"] > 0
            agreements += int((pt_arg[mask] == ort_arg[mask]).sum())
            total_tokens += int(mask.sum())
            a = pt_out.reshape(-1)
            b = ort_out.reshape(-1)
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            cos_sims.append(float(np.dot(a, b) / denom) if denom > 0 else 1.0)

    return {
        "max_abs_diff": max(max_abs_diffs) if max_abs_diffs else 0.0,
        "mean_cosine_sim": float(np.mean(cos_sims)) if cos_sims else 1.0,
        "argmax_token_agreement": agreements / max(1, total_tokens),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export distilled/QAT student to Transformers.js ONNX layout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-jsonl", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--q8-mode", choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--calibration-samples", type=int, default=256)
    parser.add_argument("--max-q8-mb", type=float, default=25.0)
    parser.add_argument("--min-agreement", type=float, default=0.995)
    args = parser.parse_args()

    assert_external_path(args.output_dir, "output-dir")

    model = AutoModelForTokenClassification.from_pretrained(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)

    out_dir = args.output_dir
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    model.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    fp32_path = onnx_dir / "model.onnx"
    fp16_path = onnx_dir / "model_fp16.onnx"
    q8_path = onnx_dir / "model_quantized.onnx"
    q8_alias = onnx_dir / "model_q8.onnx"

    export_fp32_onnx(model, tokenizer, fp32_path, args.opset)
    export_fp16_onnx(fp32_path, fp16_path)

    cal_samples = build_calibration_samples(
        tokenizer, args.calibration_jsonl, args.calibration_samples
    )
    export_q8_onnx(fp32_path, q8_path, args.q8_mode, cal_samples)
    shutil.copy2(q8_path, q8_alias)

    report = {
        "checkpoint": str(args.checkpoint),
        "opset": args.opset,
        "q8_mode": args.q8_mode,
        "num_labels": int(model.config.num_labels),
        "fp32": verify_parity(model, fp32_path, cal_samples),
        "fp16": verify_parity(model, fp16_path, cal_samples),
        "q8": verify_parity(model, q8_path, cal_samples),
    }
    report_path = out_dir / "onnx_export_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))

    if report["q8"]["size_mb"] > args.max_q8_mb:
        raise SystemExit(
            f"FAIL: q8 size {report['q8']['size_mb']} MB exceeds budget {args.max_q8_mb} MB"
        )
    if report["q8"]["argmax_token_agreement"] < args.min_agreement:
        raise SystemExit(
            f"FAIL: q8 argmax agreement {report['q8']['argmax_token_agreement']:.4f} < {args.min_agreement}"
        )


if __name__ == "__main__":
    main()
