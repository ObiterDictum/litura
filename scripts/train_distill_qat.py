#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from seqeval.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CharSpan:
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    text: str
    spans: list[CharSpan]
    source: str = "uk_legal"
    unlabeled: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_external_path(path: Path, kind: str, allow_repo: bool = False) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
        inside_repo = True
    except ValueError:
        inside_repo = False
    if inside_repo and not allow_repo:
        raise ValueError(
            f"{kind} path '{resolved}' is inside the public repository '{REPO_ROOT}'. "
            "Use an external corpus/output root (e.g. /external/private-corpus or /ephemeral/obiter-redact-train)."
        )


def load_label_schema(schema_path: Path) -> dict[str, Any]:
    with schema_path.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)
    id2label = {int(k): v for k, v in schema["id2label"].items()}
    label2id = {k: int(v) for k, v in schema["label2id"].items()}
    schema["id2label"] = id2label
    schema["label2id"] = label2id
    return schema


def normalize_span_label(
    raw_label: str,
    text_slice: str,
    aliases: dict[str, str],
    valid_base_labels: set[str],
) -> list[tuple[int, int, str]]:
    key = raw_label.strip().lower().replace("-", "_")
    upper = raw_label.strip().upper()
    if upper in valid_base_labels:
        return [(0, len(text_slice), upper)]
    mapped = aliases.get(key)
    if mapped is None:
        return []
    if key in {"person", "private_person", "person_private", "person_protected", "person_professional"}:
        parts = text_slice.split()
        if len(parts) >= 2:
            split_at = text_slice.rfind(parts[-1])
            given_end = text_slice[:split_at].rstrip().__len__()
            if given_end > 0 and split_at < len(text_slice):
                return [
                    (0, given_end, "GIVEN_NAME"),
                    (split_at, len(text_slice), "SURNAME"),
                ]
    return [(0, len(text_slice), mapped)]


def load_jsonl_corpus(path: Path, schema: dict[str, Any]) -> list[DocumentRecord]:
    aliases = schema["corpus_label_aliases"]
    valid_base = {
        label.split("-", 1)[1]
        for label in schema["label2id"]
        if label != "O" and "-" in label
    }
    records: list[DocumentRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text") or row.get("content") or ""
            if not text:
                continue
            raw_spans = row.get("spans") or row.get("entities") or row.get("annotations") or []
            extracted: list[tuple[int, int, str]] = []
            if isinstance(raw_spans, dict):
                for key, ranges in raw_spans.items():
                    raw_label = str(key).split(":", 1)[0].strip()
                    if not isinstance(ranges, list):
                        continue
                    for pair in ranges:
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                            extracted.append((int(pair[0]), int(pair[1]), raw_label))
            elif isinstance(raw_spans, list):
                for item in raw_spans:
                    raw_label = str(item.get("label") or item.get("category") or item.get("type") or "")
                    extracted.append((int(item["start"]), int(item["end"]), raw_label))
            spans: list[CharSpan] = []
            for start, end, raw_label in extracted:
                if end <= start or start < 0 or end > len(text):
                    continue
                for rel_s, rel_e, norm_label in normalize_span_label(
                    raw_label, text[start:end], aliases, valid_base
                ):
                    if norm_label in valid_base:
                        spans.append(CharSpan(start + rel_s, start + rel_e, norm_label))
            spans.sort(key=lambda s: (s.start, s.end))
            records.append(
                DocumentRecord(
                    str(row.get("id", f"doc-{idx}")),
                    text,
                    spans,
                    str(row.get("source", "uk_legal")),
                    bool(row.get("unlabeled", False)),
                )
            )
    return records


class WindowedNerDataset(Dataset):
    def __init__(
        self,
        docs: list[DocumentRecord],
        tokenizer: Any,
        label2id: dict[str, int],
        chunk_tokens: int = 480,
        overlap: int = 64,
        hyphen_to_space: bool = True,
    ) -> None:
        self.samples: list[dict[str, Any]] = []
        max_len = chunk_tokens + 2
        for doc in docs:
            infer_text = doc.text.replace("-", " ") if hyphen_to_space else doc.text
            enc = tokenizer(
                infer_text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=max_len,
                stride=overlap,
                return_overflowing_tokens=True,
                padding=False,
            )
            num_windows = len(enc["input_ids"])
            for w in range(num_windows):
                input_ids = enc["input_ids"][w]
                attention_mask = enc["attention_mask"][w]
                offsets = enc["offset_mapping"][w]
                if doc.unlabeled:
                    labels = [-100 for _ in offsets]
                else:
                    labels = self._align_bio(offsets, doc.spans, label2id)
                has_pii = any(lbl > 0 for lbl in labels)
                self.samples.append(
                    {
                        "doc_id": doc.doc_id,
                        "doc_source": doc.source,
                        "unlabeled": doc.unlabeled,
                        "doc_text": infer_text,
                        "window_idx": w,
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "offsets": offsets,
                        "labels": labels,
                        "has_pii": int(has_pii),
                    }
                )

    @staticmethod
    def _align_bio(
        offsets: list[tuple[int, int]],
        spans: list[CharSpan],
        label2id: dict[str, int],
    ) -> list[int]:
        labels: list[int] = []
        active_span_idx = -1
        for start, end in offsets:
            if start == 0 and end == 0:
                labels.append(-100)
                active_span_idx = -1
                continue
            matched_idx = -1
            for s_idx, span in enumerate(spans):
                if start < span.end and end > span.start:
                    matched_idx = s_idx
                    break
            if matched_idx < 0:
                labels.append(0)
                active_span_idx = -1
                continue
            span = spans[matched_idx]
            prefix = "I" if matched_idx == active_span_idx else "B"
            labels.append(label2id.get(f"{prefix}-{span.label}", 0))
            active_span_idx = matched_idx
        return labels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_ner(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    has_pii = torch.zeros((bsz,), dtype=torch.float32)
    unlabeled = torch.zeros((bsz,), dtype=torch.bool)
    sample_indices = torch.zeros((bsz,), dtype=torch.long)
    for i, item in enumerate(batch):
        seq = len(item["input_ids"])
        input_ids[i, :seq] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :seq] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[i, :seq] = torch.tensor(item["labels"], dtype=torch.long)
        has_pii[i] = float(item["has_pii"])
        unlabeled[i] = bool(item.get("unlabeled", False))
        sample_indices[i] = int(item.get("_idx", i))
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "has_pii": has_pii,
        "unlabeled": unlabeled,
        "sample_indices": sample_indices,
    }


def build_teacher_label_projection(
    teacher_id2label: dict[int, str],
    student_label2id: dict[str, int],
    aliases: dict[str, str],
) -> torch.Tensor:
    num_t = len(teacher_id2label)
    num_s = len(student_label2id)
    proj = torch.zeros((num_t, num_s), dtype=torch.float32)
    valid_base = {
        label.split("-", 1)[1]
        for label in student_label2id
        if label != "O" and "-" in label
    }
    for t_idx, raw in teacher_id2label.items():
        if raw == "O":
            proj[t_idx, 0] = 1.0
            continue
        if "-" in raw:
            prefix, base = raw.split("-", 1)
        else:
            prefix, base = "B", raw
        bio_prefix = "I" if prefix in {"I", "E"} else "B"
        upper = base.strip().upper()
        mapped = upper if upper in valid_base else aliases.get(base.strip().lower().replace("-", "_"))
        target_id = student_label2id.get(f"{bio_prefix}-{mapped}", 0) if mapped else 0
        proj[t_idx, target_id] = 1.0
    return proj


@torch.no_grad()
def precompute_cross_tokenizer_teacher_logits(
    teacher_model: nn.Module,
    teacher_tok: Any,
    dataset: WindowedNerDataset,
    student_label2id: dict[str, int],
    aliases: dict[str, str],
    device: torch.device,
    only_source: str | None = None,
    batch_size: int = 32,
) -> list[torch.Tensor | None]:
    teacher_model.eval()
    raw_id2label = getattr(teacher_model.config, "id2label", {})
    teacher_id2label = {int(k): str(v) for k, v in raw_id2label.items()}
    proj = build_teacher_label_projection(teacher_id2label, student_label2id, aliases).to(device)
    num_s = len(student_label2id)
    allowed_sources = (
        {s.strip() for s in only_source.split(",") if s.strip()} if only_source else None
    )

    unique_texts: dict[str, str] = {}
    sample_keys: list[str | None] = []
    for item in dataset.samples:
        if allowed_sources is not None and item.get("doc_source") not in allowed_sources:
            sample_keys.append(None)
            continue
        text_key = hashlib.sha256(item["doc_text"].encode("utf-8")).hexdigest()
        if text_key not in unique_texts:
            unique_texts[text_key] = item["doc_text"]
        sample_keys.append(text_key)

    window_records: list[tuple[str, list[int], list[int], list[tuple[int, int]]]] = []
    for text_key, text in unique_texts.items():
        enc = teacher_tok(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=510,
            stride=64,
            return_overflowing_tokens=True,
            padding=False,
        )
        for w in range(len(enc["input_ids"])):
            window_records.append(
                (text_key, enc["input_ids"][w], enc["attention_mask"][w], enc["offset_mapping"][w])
            )

    t_pad_id = teacher_tok.pad_token_id if teacher_tok.pad_token_id is not None else 0
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    doc_probs_cache: dict[str, list[tuple[int, int, np.ndarray]]] = {k: [] for k in unique_texts}
    for start in range(0, len(window_records), batch_size):
        chunk = window_records[start : start + batch_size]
        max_len = max(len(r[1]) for r in chunk)
        ids = torch.full((len(chunk), max_len), t_pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, (_, t_ids, t_mask, _) in enumerate(chunk):
            ids[i, : len(t_ids)] = torch.tensor(t_ids, dtype=torch.long, device=device)
            mask[i, : len(t_mask)] = torch.tensor(t_mask, dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = teacher_model(input_ids=ids, attention_mask=mask).logits
        probs = F.softmax(logits.float(), dim=-1)
        projected = (probs @ proj).cpu().numpy()
        for i, (text_key, _, _, offsets) in enumerate(chunk):
            bucket = doc_probs_cache[text_key]
            for j, (cs, ce) in enumerate(offsets):
                if ce > cs:
                    bucket.append((int(cs), int(ce), projected[i, j]))

    cached: list[torch.Tensor | None] = []
    for item, text_key in zip(dataset.samples, sample_keys):
        if text_key is None:
            cached.append(None)
            continue
        t_spans = doc_probs_cache[text_key]
        seq_len = len(item["input_ids"])
        out_probs = np.zeros((seq_len, num_s), dtype=np.float32)
        out_probs[:, 0] = 1.0
        for tok_i, (s_start, s_end) in enumerate(item["offsets"]):
            if s_end <= s_start:
                continue
            acc = np.zeros((num_s,), dtype=np.float32)
            weight_sum = 0.0
            for t_start, t_end, p_vec in t_spans:
                if t_end <= s_start:
                    continue
                if t_start >= s_end:
                    break
                ov = float(min(s_end, t_end) - max(s_start, t_start))
                if ov > 0.0:
                    acc += ov * p_vec
                    weight_sum += ov
            if weight_sum > 0.0:
                out_probs[tok_i] = acc / weight_sum
        log_probs = np.log(np.clip(out_probs, 1e-6, 1.0))
        cached.append(torch.from_numpy(log_probs).to(dtype=torch.float16))
    return cached


def compute_distill_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    unlabeled: torch.Tensor,
    class_weights: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    teacher_mask: torch.Tensor | None,
    temperature: float,
    kl_alpha: float,
    full_label_kl: bool = False,
) -> torch.Tensor:
    labeled_tokens = labels != -100
    ce = (
        F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            labels.view(-1),
            weight=class_weights,
            ignore_index=-100,
        )
        if labeled_tokens.any()
        else student_logits.sum() * 0.0
    )
    if teacher_logits is None or kl_alpha <= 0.0:
        return ce
    labeled_kl_mask = (
        labeled_tokens
        if full_label_kl
        else ((labels == 0) | ((labels >= 1) & (labels <= 4)))
    )
    unlabeled_kl_mask = unlabeled.unsqueeze(1) & (attention_mask > 0)
    valid_mask = labeled_kl_mask | unlabeled_kl_mask
    if teacher_mask is not None:
        valid_mask = valid_mask & teacher_mask.unsqueeze(1)
    if not valid_mask.any():
        return ce
    s_valid = student_logits[valid_mask]
    t_valid = teacher_logits[valid_mask.to(teacher_logits.device)].to(
        dtype=s_valid.dtype, device=s_valid.device
    )
    kl = F.kl_div(
        F.log_softmax(s_valid / temperature, dim=-1),
        F.softmax(t_valid / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature * temperature)
    if not labeled_tokens.any():
        return kl
    return (1.0 - kl_alpha) * ce + kl_alpha * kl


@torch.no_grad()
def evaluate_ner(
    model: nn.Module,
    loader: DataLoader,
    id2label: dict[int, str],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    y_true: list[list[str]] = []
    y_pred: list[list[str]] = []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        preds = out.logits.argmax(dim=-1).cpu().tolist()
        gold = batch["labels"].tolist()
        for p_seq, g_seq in zip(preds, gold):
            t_row: list[str] = []
            p_row: list[str] = []
            for p_id, g_id in zip(p_seq, g_seq):
                if g_id == -100:
                    continue
                t_row.append(id2label[g_id])
                p_row.append(id2label[p_id])
            if t_row:
                y_true.append(t_row)
                y_pred.append(p_row)
    p = float(precision_score(y_true, y_pred, zero_division=0))
    r = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = (5.0 * p * r / (4.0 * p + r)) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "f2": f2}


def prepare_linear_qat(model: nn.Module, backend: str = "fbgemm") -> nn.Module:
    model.train()
    torch.backends.quantized.engine = backend
    qconfig = torch.ao.quantization.get_default_qat_qconfig(backend)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.qconfig = qconfig
        else:
            module.qconfig = None
    torch.ao.quantization.prepare_qat(model, inplace=True)
    return model


def strip_qat_fake_quant_state(model: nn.Module) -> dict[str, torch.Tensor]:
    clean: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if any(
            marker in k
            for marker in (
                "weight_fake_quant",
                "activation_post_process",
                "observer",
                "scale",
                "zero_point",
                "fake_quant_enabled",
                "observer_enabled",
            )
        ):
            continue
        clean[k] = v.detach().cpu()
    return clean


def train_epochs(
    model: nn.Module,
    train_ds: WindowedNerDataset,
    val_loader: DataLoader,
    pad_id: int,
    id2label: dict[int, str],
    class_weights: torch.Tensor,
    teacher_cache: list[torch.Tensor | None] | None,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    temperature: float,
    kl_alpha: float,
    bf16: bool,
    device: torch.device,
    freeze_observers_after_epoch: int | None = None,
    stage_label: str = "distill",
    full_label_kl: bool = False,
) -> dict[str, float]:
    for idx, sample in enumerate(train_ds.samples):
        sample["_idx"] = idx
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_ner(b, pad_id),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * warmup_ratio), total_steps
    )
    use_amp = bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_metrics: dict[str, float] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f2": -1.0}
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        if freeze_observers_after_epoch is not None and epoch > freeze_observers_after_epoch:
            model.apply(torch.ao.quantization.disable_observer)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            unlabeled = batch["unlabeled"].to(device)
            t_logits: torch.Tensor | None = None
            t_mask: torch.Tensor | None = None
            if teacher_cache is not None:
                max_seq = input_ids.size(1)
                num_labels = len(id2label)
                t_logits = torch.zeros(
                    (input_ids.size(0), max_seq, num_labels), dtype=torch.float16
                )
                t_mask = torch.zeros((input_ids.size(0),), dtype=torch.bool, device=device)
                for row_i, sample_i in enumerate(batch["sample_indices"].tolist()):
                    cached = teacher_cache[sample_i]
                    if cached is not None:
                        t_logits[row_i, : cached.size(0)] = cached
                        t_mask[row_i] = True
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_distill_loss(
                    out.logits,
                    labels,
                    attention_mask,
                    unlabeled,
                    class_weights,
                    t_logits,
                    t_mask,
                    temperature,
                    kl_alpha,
                    full_label_kl=full_label_kl,
                )
                loss = loss / grad_accum
            loss.backward()
            running_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        metrics = evaluate_ner(model, val_loader, id2label, device)
        avg_loss = running_loss / max(1, len(train_loader))
        print(
            f"[{stage_label}] epoch={epoch}/{epochs} loss={avg_loss:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} F2={metrics['f2']:.4f}"
        )
        if metrics["f2"] >= best_metrics["f2"]:
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_metrics


def train_skip_gate(
    cfg: dict[str, Any],
    train_docs: list[DocumentRecord],
    val_docs: list[DocumentRecord],
    label2id: dict[str, int],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    gate_cfg = cfg["skip_gate"]
    gate_tok = AutoTokenizer.from_pretrained(gate_cfg["backbone"], use_fast=True)
    gate_pad_id = gate_tok.pad_token_id if gate_tok.pad_token_id is not None else 0
    gate_train_ds = WindowedNerDataset(
        train_docs, gate_tok, label2id, chunk_tokens=480, overlap=64, hyphen_to_space=True
    )
    gate_val_ds = WindowedNerDataset(
        val_docs, gate_tok, label2id, chunk_tokens=480, overlap=64, hyphen_to_space=True
    )
    gate_model = AutoModelForSequenceClassification.from_pretrained(
        gate_cfg["backbone"], num_labels=1
    ).to(device)
    train_loader = DataLoader(
        gate_train_ds,
        batch_size=int(gate_cfg["batch_size"]),
        shuffle=True,
        collate_fn=lambda b: collate_ner(b, gate_pad_id),
    )
    val_loader = DataLoader(
        gate_val_ds,
        batch_size=int(gate_cfg["batch_size"]),
        shuffle=False,
        collate_fn=lambda b: collate_ner(b, gate_pad_id),
    )
    optimizer = torch.optim.AdamW(gate_model.parameters(), lr=float(gate_cfg["learning_rate"]))
    pos_weight = torch.tensor([float(gate_cfg["pos_weight"])], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for epoch in range(1, int(gate_cfg["epochs"]) + 1):
        gate_model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = gate_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss = criterion(out.logits.squeeze(-1), batch["has_pii"].to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"[skip-gate] epoch={epoch}/{gate_cfg['epochs']} loss={total_loss / max(1, len(train_loader)):.4f}")

    gate_model.eval()
    probs: list[float] = []
    targets: list[int] = []
    with torch.no_grad():
        for batch in val_loader:
            out = gate_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probs.extend(torch.sigmoid(out.logits.squeeze(-1)).cpu().tolist())
            targets.extend([int(x) for x in batch["has_pii"].tolist()])

    pos_probs = sorted(p for p, y in zip(probs, targets) if y == 1)
    target_recall = float(gate_cfg["target_recall"])
    if pos_probs:
        allowed_misses = int(math.floor((1.0 - target_recall) * len(pos_probs)))
        threshold = max(1e-4, pos_probs[min(allowed_misses, len(pos_probs) - 1)] - 1e-4)
    else:
        threshold = 0.05
    tp = sum(1 for p, y in zip(probs, targets) if y == 1 and p >= threshold)
    total_pos = sum(targets)
    skipped = sum(1 for p in probs if p < threshold)
    calibration = {
        "threshold": threshold,
        "dev_window_recall": (tp / total_pos) if total_pos > 0 else 1.0,
        "dev_skip_rate": skipped / max(1, len(probs)),
        "dev_windows": len(probs),
        "dev_positive_windows": total_pos,
    }
    gate_dir = out_dir / "skip_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    gate_model.save_pretrained(gate_dir)
    gate_tok.save_pretrained(gate_dir)
    with (gate_dir / "skip_gate_calibration.json").open("w", encoding="utf-8") as fh:
        json.dump(calibration, fh, indent=2)
    print(f"[skip-gate] calibration={json.dumps(calibration)}")
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill + QAT INT8 trainer for Obiter Redact NER")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=str, default=None)
    parser.add_argument("--teacher-only-source", type=str, default=None)
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--skip-qat", action="store_true")
    parser.add_argument("--train-skip-gate", action="store_true")
    parser.add_argument("--allow-eval-smoke", action="store_true")
    args = parser.parse_args()

    assert_external_path(args.train_data, "train-data", allow_repo=args.allow_eval_smoke)
    assert_external_path(args.val_data, "val-data", allow_repo=args.allow_eval_smoke)
    assert_external_path(args.output_dir, "output-dir", allow_repo=False)

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    set_seed(int(cfg["seed"]))
    schema_path = (REPO_ROOT / cfg["label_schema"]).resolve()
    schema = load_label_schema(schema_path)
    id2label: dict[int, str] = schema["id2label"]
    label2id: dict[str, int] = schema["label2id"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student_cfg = cfg["student"]
    student_rev = student_cfg.get("revision")
    tok_backbone = student_cfg.get("tokenizer_backbone", student_cfg["backbone"])
    tok_rev = None if "tokenizer_backbone" in student_cfg else student_rev
    tokenizer = AutoTokenizer.from_pretrained(
        tok_backbone, revision=tok_rev, use_fast=True
    )

    train_docs = load_jsonl_corpus(args.train_data, schema)
    val_docs = load_jsonl_corpus(args.val_data, schema)
    print(f"Loaded docs: train={len(train_docs)} val={len(val_docs)}")

    train_ds = WindowedNerDataset(
        train_docs,
        tokenizer,
        label2id,
        chunk_tokens=int(student_cfg["chunk_tokens"]),
        overlap=int(student_cfg["token_overlap"]),
        hyphen_to_space=bool(student_cfg["hyphen_to_space"]),
    )
    val_ds = WindowedNerDataset(
        val_docs,
        tokenizer,
        label2id,
        chunk_tokens=int(student_cfg["chunk_tokens"]),
        overlap=int(student_cfg["token_overlap"]),
        hyphen_to_space=bool(student_cfg["hyphen_to_space"]),
    )
    print(f"Windowed samples (480/64): train={len(train_ds)} val={len(val_ds)}")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["distillation"]["batch_size"]),
        shuffle=False,
        collate_fn=lambda b: collate_ner(b, pad_id),
    )

    teacher_cache: list[torch.Tensor | None] | None = None
    teacher_cfg = cfg["teacher"]
    if not args.skip_teacher and float(teacher_cfg["kl_alpha"]) > 0.0:
        teacher_src = args.teacher_checkpoint or teacher_cfg.get("override_checkpoint") or teacher_cfg["model_id"]
        teacher_rev = None if (args.teacher_checkpoint or teacher_cfg.get("override_checkpoint")) else teacher_cfg.get("revision")
        teacher_tok = AutoTokenizer.from_pretrained(teacher_src, revision=teacher_rev, use_fast=True)
        teacher_model = AutoModelForTokenClassification.from_pretrained(
            teacher_src, revision=teacher_rev
        ).to(device)
        teacher_cache = precompute_cross_tokenizer_teacher_logits(
            teacher_model,
            teacher_tok,
            train_ds,
            label2id,
            schema["corpus_label_aliases"],
            device,
            only_source=args.teacher_only_source,
            batch_size=int(teacher_cfg.get("batch_size", 32)),
        )
        del teacher_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        distilled_windows = sum(1 for x in teacher_cache if x is not None)
        print(
            f"Cached projected teacher soft-logits from {teacher_src} "
            f"({distilled_windows}/{len(teacher_cache)} windows)"
        )

    model_config = AutoConfig.from_pretrained(
        student_cfg["backbone"],
        revision=student_rev,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )
    if hasattr(model_config, "reference_compile"):
        model_config.reference_compile = False
    torch._dynamo.config.disable = True
    model = AutoModelForTokenClassification.from_pretrained(
        student_cfg["backbone"],
        revision=student_rev,
        config=model_config,
        ignore_mismatched_sizes=True,
    ).to(device)

    distill_cfg = cfg["distillation"]
    class_weights = torch.full(
        (len(id2label),), float(distill_cfg["entity_loss_weight"]), device=device
    )
    class_weights[0] = float(distill_cfg["o_loss_weight"])

    distill_metrics = train_epochs(
        model=model,
        train_ds=train_ds,
        val_loader=val_loader,
        pad_id=pad_id,
        id2label=id2label,
        class_weights=class_weights,
        teacher_cache=teacher_cache,
        epochs=int(distill_cfg["epochs"]),
        batch_size=int(distill_cfg["batch_size"]),
        grad_accum=int(distill_cfg["grad_accum_steps"]),
        lr=float(distill_cfg["learning_rate"]),
        weight_decay=float(distill_cfg["weight_decay"]),
        warmup_ratio=float(distill_cfg["warmup_ratio"]),
        temperature=float(teacher_cfg["temperature"]),
        kl_alpha=float(teacher_cfg["kl_alpha"]) if teacher_cache is not None else 0.0,
        bf16=bool(distill_cfg["bf16"]),
        device=device,
        stage_label="distill",
        full_label_kl=bool(teacher_cfg.get("full_label_kl", False)),
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir = out_dir / "student_fp32"
    model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(fp32_dir)

    qat_metrics: dict[str, float] | None = None
    qat_cfg = cfg["qat"]
    if bool(qat_cfg["enabled"]) and not args.skip_qat:
        model.to("cpu")
        model = prepare_linear_qat(model, backend=str(qat_cfg["backend"]))
        model.to(device)
        qat_metrics = train_epochs(
            model=model,
            train_ds=train_ds,
            val_loader=val_loader,
            pad_id=pad_id,
            id2label=id2label,
            class_weights=class_weights,
            teacher_cache=teacher_cache,
            epochs=int(qat_cfg["epochs"]),
            batch_size=int(qat_cfg["batch_size"]),
            grad_accum=int(qat_cfg["grad_accum_steps"]),
            lr=float(qat_cfg["learning_rate"]),
            weight_decay=float(distill_cfg["weight_decay"]),
            warmup_ratio=float(qat_cfg["warmup_ratio"]),
            temperature=float(teacher_cfg["temperature"]),
            kl_alpha=float(qat_cfg["kl_alpha"]) if teacher_cache is not None else 0.0,
            bf16=False,
            device=device,
            freeze_observers_after_epoch=int(qat_cfg["freeze_observers_after_epoch"]),
            stage_label="qat-int8",
        )
        qat_dir = out_dir / "student_qat_fp32"
        clean_model = AutoModelForTokenClassification.from_config(model_config)
        clean_model.load_state_dict(strip_qat_fake_quant_state(model), strict=True)
        clean_model.save_pretrained(qat_dir)
        tokenizer.save_pretrained(qat_dir)

    skip_gate_metrics: dict[str, Any] | None = None
    if args.train_skip_gate or bool(cfg.get("skip_gate", {}).get("enabled", False)):
        skip_gate_metrics = train_skip_gate(cfg, train_docs, val_docs, label2id, out_dir, device)

    summary = {
        "run_name": cfg["run_name"],
        "student_backbone": student_cfg["backbone"],
        "num_labels": len(id2label),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "distill_metrics": distill_metrics,
        "qat_metrics": qat_metrics,
        "skip_gate_metrics": skip_gate_metrics,
    }
    with (out_dir / "training_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Done. Summary written to {out_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
