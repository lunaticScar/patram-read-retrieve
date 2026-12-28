"""Evaluation dataset loaders (MP-DocVQA, TAT-QA subsets, & custom Hindi-on-English JSONL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from src.schemas import STATUS_ANSWERED, EvalExample


def load_jsonl_eval_set(path: str | Path) -> List[EvalExample]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation JSONL not found: {p}")
    items: List[EvalExample] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(EvalExample.from_dict(json.loads(line)))
    return items


def load_mp_docvqa_subset(path: str | Path, limit: Optional[int] = None) -> List[EvalExample]:
    """Load an MP-DocVQA JSON file ({"data": [...]}) into unified EvalExample schema."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data.get("data", data) if isinstance(data, dict) else data
    out: List[EvalExample] = []
    for i, r in enumerate(rows[:limit] if limit else rows):
        answers = r.get("answers", [])
        expected = answers[0] if answers else ""
        page_ids = r.get("page_ids", [])
        answer_page_idx = r.get("answer_page_idx")
        doc_id = page_ids[0].split("_p")[0] if page_ids else r.get("doc_id")
        page_num = (int(answer_page_idx) + 1) if answer_page_idx is not None else None
        out.append(
            EvalExample(
                query_id=str(r.get("questionId", f"mpdoc_{i}")),
                question=str(r["question"]),
                language="en",
                expected_answer=str(expected),
                answer_aliases=[str(a) for a in answers],
                expected_status=STATUS_ANSWERED,
                gold_doc_id=doc_id,
                gold_page=page_num,
                category="mp_docvqa",
                requires_vision=True,
            )
        )
    return out


def load_tatqa_subset(path: str | Path, limit: Optional[int] = None) -> List[EvalExample]:
    """Load a TAT-QA JSON subset into unified EvalExample schema."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    out: List[EvalExample] = []
    count = 0
    for block in data:
        doc_id = str(block.get("table", {}).get("uid", "tatqa_doc"))
        for q in block.get("questions", []):
            ans = q.get("answer", "")
            ans_str = ", ".join(str(x) for x in ans) if isinstance(ans, list) else str(ans)
            out.append(
                EvalExample(
                    query_id=str(q.get("uid", f"tatqa_{count}")),
                    question=str(q["question"]),
                    language="en",
                    expected_answer=ans_str,
                    answer_aliases=[ans_str],
                    expected_status=STATUS_ANSWERED,
                    gold_doc_id=doc_id,
                    gold_page=1,
                    category="tat_qa",
                    requires_vision=False,
                )
            )
            count += 1
            if limit and count >= limit:
                return out
    return out
