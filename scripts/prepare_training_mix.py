#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
TITLES = ("Mr", "Ms", "Mrs", "Dr", "Prof")

OPENPII_LABEL_MAP: dict[str, str] = {
    "GIVENNAME": "GIVEN_NAME",
    "GIVEN_NAME": "GIVEN_NAME",
    "FIRSTNAME": "GIVEN_NAME",
    "SURNAME": "SURNAME",
    "LASTNAME": "SURNAME",
    "EMAIL": "EMAIL",
    "TELEPHONENUM": "PHONE",
    "PHONE": "PHONE",
    "URL": "URL",
    "TAXNUM": "TAX_ID",
    "TAX_ID": "TAX_ID",
    "ACCOUNTNUM": "BANK_ACCOUNT",
    "BANK_ACCOUNT": "BANK_ACCOUNT",
    "IBAN": "BANK_ACCOUNT",
    "ROUTING_NUMBER": "ROUTING_NUMBER",
    "IDCARDNUM": "GOVERNMENT_ID",
    "GOVERNMENT_ID": "GOVERNMENT_ID",
    "SOCIALNUM": "GOVERNMENT_ID",
    "PASSPORT": "PASSPORT",
    "DRIVERLICENSENUM": "DRIVERS_LICENSE",
    "DRIVERS_LICENSE": "DRIVERS_LICENSE",
    "BUILDINGNUM": "BUILDING_NUMBER",
    "BUILDING_NUMBER": "BUILDING_NUMBER",
    "STREET": "STREET_NAME",
    "STREET_NAME": "STREET_NAME",
    "SECONDARY_ADDRESS": "SECONDARY_ADDRESS",
    "SECADDRESS": "SECONDARY_ADDRESS",
    "CITY": "CITY",
    "STATE": "STATE",
    "ZIPCODE": "ZIP_CODE",
    "ZIP_CODE": "ZIP_CODE",
}

VALID_RAMPART_LABELS = set(OPENPII_LABEL_MAP.values())


def assert_external_path(path: Path, kind: str) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
        raise ValueError(
            f"{kind} path '{resolved}' is inside the public repository '{REPO_ROOT}'. "
            "Use an external path such as /ephemeral/obiter-redact-train/data."
        )
    except ValueError as exc:
        if "inside the public repository" in str(exc):
            raise


def augment_name_forms(
    text: str,
    spans: list[dict[str, Any]],
    rng: random.Random,
    prob: float,
) -> tuple[str, list[dict[str, Any]]]:
    if prob <= 0.0 or len(spans) < 2:
        return text, spans
    spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
    out_parts: list[str] = []
    new_spans: list[dict[str, Any]] = []
    cursor = 0
    out_len = 0
    i = 0

    def emit_plain(chunk: str) -> None:
        nonlocal out_len
        if chunk:
            out_parts.append(chunk)
            out_len += len(chunk)

    def emit_span(chunk: str, label: str) -> None:
        nonlocal out_len
        if not chunk:
            return
        start = out_len
        out_parts.append(chunk)
        out_len += len(chunk)
        new_spans.append({"start": start, "end": out_len, "label": label, "text": chunk})

    while i < len(spans):
        cur = spans[i]
        if (
            i + 1 < len(spans)
            and cur["label"] == "GIVEN_NAME"
            and spans[i + 1]["label"] == "SURNAME"
            and 0 <= spans[i + 1]["start"] - cur["end"] <= 2
            and text[cur["end"] : spans[i + 1]["start"]].strip() == ""
            and rng.random() < prob
        ):
            nxt = spans[i + 1]
            emit_plain(text[cursor : cur["start"]])
            given = text[cur["start"] : cur["end"]]
            surname = text[nxt["start"] : nxt["end"]]
            mode = rng.choice(("bare_surname", "initial_surname", "title_surname"))
            if mode == "bare_surname":
                emit_span(surname, "SURNAME")
            elif mode == "initial_surname" and given:
                initial = f"{given[0].upper()}."
                emit_span(initial, "GIVEN_NAME")
                emit_plain(" ")
                emit_span(surname, "SURNAME")
            else:
                emit_plain(f"{rng.choice(TITLES)} ")
                emit_span(surname, "SURNAME")
            cursor = nxt["end"]
            i += 2
            continue

        emit_plain(text[cursor : cur["start"]])
        emit_span(text[cur["start"] : cur["end"]], cur["label"])
        cursor = cur["end"]
        i += 1

    emit_plain(text[cursor:])
    return "".join(out_parts), new_spans


def validate_record(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    last_end = -1
    for s in sorted(spans, key=lambda x: (x["start"], x["end"])):
        start = int(s["start"])
        end = int(s["end"])
        label = str(s["label"])
        if label not in VALID_RAMPART_LABELS:
            continue
        if start < 0 or end <= start or end > len(text) or start < last_end:
            continue
        clean.append({"start": start, "end": end, "label": label, "text": text[start:end]})
        last_end = end
    return clean


def load_uk_legal_docs(path: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row["text"]
            spans = validate_record(text, row.get("spans", []))
            docs.append(
                {
                    "id": row.get("id", f"uk-legal-{idx:05d}"),
                    "split": "train",
                    "source": "uk_legal",
                    "genre": row.get("genre", "uk_legal"),
                    "text": text,
                    "spans": spans,
                }
            )
    return docs


def sample_openpii_docs(
    dataset_name: str,
    max_rows: int,
    name_aug_prob: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    stream = load_dataset(dataset_name, split="train", streaming=True)
    docs: list[dict[str, Any]] = []
    for row in stream:
        if len(docs) >= max_rows:
            break
        lang = str(row.get("language") or row.get("locale") or "en").lower()
        if not lang.startswith("en"):
            continue
        text = row.get("source_text") or row.get("text") or ""
        if not text or len(text) < 20:
            continue
        raw_mask = row.get("privacy_mask") or row.get("spans") or []
        spans: list[dict[str, Any]] = []
        for item in raw_mask:
            raw_lbl = str(item.get("label") or item.get("type") or "").upper()
            mapped = OPENPII_LABEL_MAP.get(raw_lbl)
            if mapped is None:
                continue
            start = int(item["start"])
            end = int(item["end"])
            if 0 <= start < end <= len(text):
                spans.append({"start": start, "end": end, "label": mapped, "text": text[start:end]})
        spans = validate_record(text, spans)
        if not spans:
            continue
        aug_text, aug_spans = augment_name_forms(text, spans, rng, name_aug_prob)
        aug_spans = validate_record(aug_text, aug_spans)
        docs.append(
            {
                "id": f"openpii-{len(docs):06d}",
                "split": "train",
                "source": "openpii_aug",
                "genre": "general_en_pii",
                "text": aug_text,
                "spans": aug_spans,
            }
        )
    return docs


def sample_real_ner_person_docs(
    max_conll: int,
    max_wikiann: int,
) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []

    def add_bio_dataset(
        name: str,
        subset: str | None,
        split: str,
        limit: int,
        per_b_id: int,
        per_i_id: int,
        tag_col: str,
        source_tag: str,
    ) -> None:
        if limit <= 0:
            return
        try:
            ds = (
                load_dataset(name, subset, split=split, streaming=True, trust_remote_code=True)
                if subset
                else load_dataset(name, split=split, streaming=True, trust_remote_code=True)
            )
        except Exception as exc:
            print(f"WARNING: skipping {name} ({subset}): {exc}")
            return
        count = 0
        for row in ds:
            if count >= limit:
                break
            tokens = row.get("tokens") or []
            tags = row.get(tag_col) or []
            if len(tokens) < 4 or len(tokens) != len(tags):
                continue
            parts: list[str] = []
            spans: list[dict[str, Any]] = []
            cursor = 0
            cur_toks: list[tuple[int, int, str]] = []

            def flush_person() -> None:
                if not cur_toks:
                    return
                if len(cur_toks) == 1:
                    s, e, w = cur_toks[0]
                    spans.append({"start": s, "end": e, "label": "SURNAME", "text": w})
                else:
                    g_start = cur_toks[0][0]
                    g_end = cur_toks[-2][1]
                    s_start, s_end, _ = cur_toks[-1]
                    spans.append(
                        {"start": g_start, "end": g_end, "label": "GIVEN_NAME", "text": ""}
                    )
                    spans.append(
                        {"start": s_start, "end": s_end, "label": "SURNAME", "text": ""}
                    )
                cur_toks.clear()

            for tok, tag in zip(tokens, tags):
                tok = str(tok)
                if parts and tok not in {".", ",", ";", ":", "!", "?", ")", "]", "'s", "n't"}:
                    parts.append(" ")
                    cursor += 1
                start = cursor
                parts.append(tok)
                cursor += len(tok)
                end = cursor
                if tag == per_b_id:
                    flush_person()
                    cur_toks.append((start, end, tok))
                elif tag == per_i_id and cur_toks:
                    cur_toks.append((start, end, tok))
                else:
                    flush_person()
            flush_person()
            text = "".join(parts)
            clean_spans = validate_record(text, spans)
            docs.append(
                {
                    "id": f"{source_tag}-{count:06d}",
                    "split": "train",
                    "source": source_tag,
                    "genre": "real_en_ner",
                    "text": text,
                    "spans": clean_spans,
                }
            )
            count += 1

    add_bio_dataset("eriktks/conll2003", None, "train", max_conll, 1, 2, "ner_tags", "conll2003")
    if not any(d["source"] == "conll2003" for d in docs) and max_conll > 0:
        add_bio_dataset("lhoestq/conll2003", None, "train", max_conll, 1, 2, "ner_tags", "conll2003")
    add_bio_dataset("unimelb-nlp/wikiann", "en", "train", max_wikiann, 1, 2, "ner_tags", "wikiann_en")
    return docs


def sample_cjeu_legal_prose(max_rows: int) -> list[dict[str, Any]]:
    if max_rows <= 0:
        return []
    docs: list[dict[str, Any]] = []
    try:
        ds = load_dataset("davidwickerhf/cjeu-opendata", split="train", streaming=True)
    except Exception as exc:
        print(f"WARNING: skipping davidwickerhf/cjeu-opendata: {exc}")
        return docs
    for row in ds:
        if len(docs) >= max_rows:
            break
        raw_text = ""
        for key in ("text", "content", "judgment", "document", "body"):
            val = row.get(key)
            if isinstance(val, str) and len(val) >= 200:
                raw_text = val
                break
        if not raw_text:
            continue
        paras = [p.strip() for p in raw_text.split("\n\n") if len(p.strip()) >= 180]
        chunk = ""
        for p in paras:
            if len(docs) >= max_rows:
                break
            if len(chunk) + len(p) + 2 <= 1400:
                chunk = f"{chunk}\n\n{p}" if chunk else p
            else:
                if len(chunk) >= 250:
                    docs.append(
                        {
                            "id": f"cjeu-{len(docs):06d}",
                            "split": "train",
                            "source": "cjeu_unlabeled",
                            "genre": "real_court_judgment",
                            "unlabeled": True,
                            "text": chunk,
                            "spans": [],
                        }
                    )
                chunk = p[:1400]
        if len(chunk) >= 250 and len(docs) < max_rows:
            docs.append(
                {
                    "id": f"cjeu-{len(docs):06d}",
                    "split": "train",
                    "source": "cjeu_unlabeled",
                    "genre": "real_court_judgment",
                    "unlabeled": True,
                    "text": chunk,
                    "spans": [],
                }
            )
    return docs


UK_COURT_ADDRESSES = (
    ("Royal Courts of Justice", "Strand, London WC2A 2LL"),
    ("The Rolls Building", "7 Rolls Buildings, Fetter Lane, London EC4A 1NL"),
    ("The Supreme Court of the United Kingdom", "Parliament Square, London SW1P 3BD"),
    ("Manchester Civil Justice Centre", "1 Bridge Street West, Manchester M60 9DJ"),
    ("Birmingham Civil and Family Justice Centre", "Priory Courts, 33 Bull Street, Birmingham B4 6DS"),
    ("Central Family Court", "First Avenue House, 42-49 High Holborn, London WC1V 6NP"),
    ("Cardiff Civil and Family Justice Centre", "2 Park Street, Cardiff CF10 1ET"),
    ("Leeds Combined Court Centre", "1 Oxford Row, Leeds LS1 3BG"),
    ("Bristol Civil and Family Justice Centre", "2 Redcliff Street, Bristol BS1 6GR"),
    ("European Court of Human Rights", "Allée des Droits de l'Homme, 67075 Strasbourg"),
    ("Upper Tribunal (Lands Chamber)", "5th Floor, Rolls Building, 7 Rolls Buildings, London EC4A 1NL"),
    ("Central London County Court", "Thomas More Building, Royal Courts of Justice, Strand, London WC2A 2LL"),
)

JUDICIAL_REFS = (
    "Mr Justice Henderson",
    "Lady Justice Macur",
    "Lord Justice Coulson",
    "Mrs Justice Steyn",
    "HHJ Clarke",
    "Master Davison",
    "Lord Neuberger",
    "District Judge Mahmood",
)

CASE_CITATIONS = (
    "Arnold v Britton [2015] UKSC 36",
    "Caparo Industries plc v Dickman [1990] 2 AC 605",
    "Cavendish Square Holding BV v Makdessi [2015] UKSC 67",
    "Donoghue v Stevenson [1932] AC 562",
    "R (Miller) v Prime Minister [2019] UKSC 41",
    "Patel v Mirza [2016] UKSC 42",
)


def build_court_location_negatives(count: int, seed: int) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    rng = random.Random(seed + 777)
    docs: list[dict[str, Any]] = []
    for i in range(count):
        court, addr = rng.choice(UK_COURT_ADDRESSES)
        judge = rng.choice(JUDICIAL_REFS)
        cite = rng.choice(CASE_CITATIONS)
        claim_no = f"KB-2026-{rng.randint(100000, 999999)}"
        templates = (
            f"IN THE HIGH COURT OF JUSTICE\nKING'S BENCH DIVISION\nClaim No. {claim_no}\n"
            f"Sitting at {court}, {addr}.\n"
            f"Before {judge}. The hearing shall take place in England and Wales in accordance with CPR Part 32. "
            f"Counsel referred the Court to {cite} and the Civil Procedure Rules 1998. "
            f"All bundles must be lodged at {court}, {addr} by 16:00 on Friday.",
            f"NOTICE OF HEARING\nThe application in Claim {claim_no} has been listed before {judge} "
            f"at {court} ({addr}). Parties attending from London, Manchester, Birmingham, or Edinburgh "
            f"should report to the Clerk of the Court at least 30 minutes prior to the sitting. "
            f"Reference was made to {cite} and the Senior Courts Act 1981.",
            f"DIRECTIONS ORDER\nUPON reading the submissions filed at {court}, {addr}, "
            f"IT IS ORDERED by {judge} that the trial window shall open in London or Leeds as directed by the Listing Office. "
            f"Pursuant to {cite} and the Data Protection Act 2018, this order applies throughout England and Wales.",
        )
        docs.append(
            {
                "id": f"court-neg-{i:05d}",
                "split": "train",
                "source": "uk_legal",
                "genre": "court_location_negative",
                "text": rng.choice(templates),
                "spans": [],
            }
        )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build mixed UK legal + augmented openpii-1m + real EN NER + CJEU legal prose training JSONL"
    )
    parser.add_argument("--uk-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--openpii-dataset", type=str, default="ai4privacy/pii-masking-openpii-1m")
    parser.add_argument("--openpii-rows", type=int, default=100000)
    parser.add_argument("--conll-rows", type=int, default=14000)
    parser.add_argument("--wikiann-rows", type=int, default=10000)
    parser.add_argument("--cjeu-rows", type=int, default=10000)
    parser.add_argument("--court-neg-rows", type=int, default=500)
    parser.add_argument("--uk-upweight", type=int, default=3)
    parser.add_argument("--name-aug-prob", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_external_path(args.uk_train, "uk-train")
    assert_external_path(args.output, "output")

    uk_docs = load_uk_legal_docs(args.uk_train)
    openpii_docs = (
        sample_openpii_docs(args.openpii_dataset, args.openpii_rows, args.name_aug_prob, args.seed)
        if args.openpii_rows > 0
        else []
    )
    real_ner_docs = sample_real_ner_person_docs(args.conll_rows, args.wikiann_rows)
    cjeu_docs = sample_cjeu_legal_prose(args.cjeu_rows)
    court_neg_docs = build_court_location_negatives(args.court_neg_rows, args.seed)

    mixed: list[dict[str, Any]] = []
    for rep in range(max(1, args.uk_upweight)):
        for doc in uk_docs:
            entry = dict(doc)
            entry["id"] = f"{doc['id']}__rep{rep}"
            mixed.append(entry)
    mixed.extend(openpii_docs)
    mixed.extend(real_ner_docs)
    mixed.extend(cjeu_docs)
    mixed.extend(court_neg_docs)

    rng = random.Random(args.seed)
    rng.shuffle(mixed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    label_counts: Counter[str] = Counter()
    zero_pii = 0
    hasher = hashlib.sha256()
    with args.output.open("w", encoding="utf-8") as fh:
        for row in mixed:
            if not row["spans"]:
                zero_pii += 1
            for s in row["spans"]:
                label_counts[s["label"]] += 1
            line = json.dumps(row, ensure_ascii=False) + "\n"
            fh.write(line)
            hasher.update(line.encode("utf-8"))

    report = {
        "output": str(args.output),
        "sha256": hasher.hexdigest(),
        "total_docs": len(mixed),
        "uk_legal_unique_docs": len(uk_docs),
        "uk_upweight": args.uk_upweight,
        "openpii_docs": len(openpii_docs),
        "real_ner_docs": len(real_ner_docs),
        "cjeu_unlabeled_docs": len(cjeu_docs),
        "court_neg_docs": len(court_neg_docs),
        "name_aug_prob": args.name_aug_prob,
        "zero_pii_docs": zero_pii,
        "total_spans": sum(label_counts.values()),
        "label_counts": dict(sorted(label_counts.items())),
    }
    report_path = args.output.with_suffix(".report.json")
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
