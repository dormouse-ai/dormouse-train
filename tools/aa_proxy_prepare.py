#!/usr/bin/env python3
"""Build normalized stdlib-readable JSONL from raw AA-proxy downloads.

Run with an env that has pandas+pyarrow (train/.venv/bin/python).
Raw files stay in data-aa-proxy/<name>/; normalized files land in
data-aa-proxy/normalized/ and are what aa_proxy.py reads.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data-aa-proxy"
OUT = ROOT / "normalized"


def dump(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")


def as_list(v):
    if isinstance(v, str):
        return json.loads(v)
    if hasattr(v, "tolist"):
        return v.tolist()
    return list(v)


def main() -> None:
    # GPQA Diamond mirror (198): question already contains lettered options A-D.
    d = pd.read_parquet(ROOT / "gpqa-diamond/gpqa_diamond.parquet")
    dump("gpqa_diamond.jsonl", [
        {"id": f"gpqa-{i}", "question": str(r.question), "answer": str(r.answer).strip().upper()}
        for i, r in d.iterrows()
    ])

    # AIME 2024 + 2025 (60)
    rows = []
    d = pd.read_parquet(ROOT / "aime/aime_2024_problems.parquet")
    for _, r in d.iterrows():
        rows.append({"id": f"aime-{r.ID}", "question": str(r.Problem), "answer": str(int(r.Answer))})
    for suffix in ("I", "II"):
        with (ROOT / f"aime/aime2025-{suffix}.jsonl").open(encoding="utf-8") as f:
            for n, line in enumerate(f):
                j = json.loads(line)
                rows.append({
                    "id": f"aime-2025-{suffix}-{n}",
                    "question": j["question"],
                    "answer": str(j["answer"]).strip(),
                })
    dump("aime.jsonl", rows)

    # HLE text-only mirror (2370 rows, answers included)
    d = pd.read_parquet(ROOT / "hle-text-only/hle_text_only.parquet")
    rows = []
    for i, r in d.iterrows():
        rows.append({
            "id": str(r.id) if str(r.id) not in ("", "None") else f"hle-{i}",
            "question": str(r.question),
            "answer": str(r.answer),
            "answer_type": str(getattr(r, "answer_type", "exactMatch")),
            "category": str(getattr(r, "category", "")),
            "subject": str(getattr(r, "raw_subject", "")),
        })
    dump("hle_text_only.jsonl", rows)

    # AA-Omniscience public v1.1 (300 = 10% stratified subset of 3000)
    d = pd.read_csv(ROOT / "aa-omniscience-v1.1/AA-Omniscience_dataset_public.csv")
    dump("omniscience_public_v1.1.jsonl", [
        {
            "id": f"omni-{r.question_id}",
            "domain": str(r.domain),
            "subtopic": str(r.subtopic),
            "question": str(r.question),
            "answer": str(r.answer),
        }
        for _, r in d.iterrows()
    ])

    # AA-LCR (100 questions; context assembled from the extracted-text zip by runner)
    d = pd.read_csv(ROOT / "aa-lcr/AA-LCR_Dataset.csv")
    dump("aa_lcr.jsonl", [
        {
            "id": f"lcr-{i}",
            "question_id": int(r.question_id),
            "document_set_id": str(r.document_set_id),
            "document_category": str(r.document_category),
            "question": str(r.question),
            "answer": str(r.answer),
        }
        for i, r in d.iterrows()
    ])

    # IFBench test (300; scoring needs the official verifier from ifbench/repo)
    d = pd.read_parquet(ROOT / "ifbench/IFBench_test.parquet")
    dump("ifbench_test.jsonl", [
        {
            "id": str(r.key),
            "prompt": str(r.prompt),
            "instruction_id_list": as_list(r.instruction_id_list),
            "kwargs": as_list(r.kwargs),
        }
        for _, r in d.iterrows()
    ])


if __name__ == "__main__":
    main()
