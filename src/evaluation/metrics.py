"""Evaluation Metrics: Recall@k, Answer Accuracy, Citation Acc, Abstention P/R/F1, Latency, Tokens."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Tuple

from src.schemas import (
    STATUS_ANSWERED,
    STATUS_ILLEGIBLE,
    STATUS_NOT_FOUND,
    EvalExample,
    QAResult,
)


def normalize_text(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"\[[^\]]+,\s*page\s*\d+\]", " ", t)  # remove citation brackets
    t = re.sub(r"[^a-z0-9\u0900-\u097F\.%]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_text(prediction).split()
    gold_toks = normalize_text(ground_truth).split()
    if not pred_toks or not gold_toks:
        return 1.0 if pred_toks == gold_toks else 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def is_answer_correct(example: EvalExample, result: QAResult) -> Tuple[bool, float]:
    """Compute (exact_or_alias_match, f1_score)."""
    if example.expected_status in (STATUS_NOT_FOUND, STATUS_ILLEGIBLE):
        ok = result.status == example.expected_status
        return ok, (1.0 if ok else 0.0)

    if result.status != STATUS_ANSWERED:
        return False, 0.0

    pred_norm = normalize_text(result.answer)
    candidates = [example.expected_answer] + list(example.answer_aliases)
    best_f1 = 0.0
    matched = False
    for cand in candidates:
        cand_norm = normalize_text(cand)
        if not cand_norm:
            continue
        if cand_norm in pred_norm:
            matched = True
        best_f1 = max(best_f1, token_f1(result.answer, cand))
    return matched, (1.0 if matched else best_f1)


def is_page_in_top_k(example: EvalExample, result: QAResult, k: int) -> bool:
    if example.gold_doc_id is None or example.gold_page is None:
        return True
    seen: List[Tuple[str, int]] = []
    for rc in result.retrieved_chunks:
        key = (rc.chunk.doc_id, rc.chunk.page_number)
        if key not in seen:
            seen.append(key)
        if len(seen) >= k:
            break
    return (example.gold_doc_id, example.gold_page) in seen


def is_citation_correct(example: EvalExample, result: QAResult) -> bool:
    if example.expected_status == STATUS_NOT_FOUND:
        return len(result.citations) == 0
    if example.gold_doc_id is None or example.gold_page is None:
        return False
    return any(
        c.doc_id == example.gold_doc_id and c.page_number == example.gold_page
        for c in result.citations
    )


def _prf1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def compute_aggregate_metrics(
    records: List[Tuple[EvalExample, QAResult]],
    avg_parse_latency_sec: float = 0.0,
    avg_parse_tokens: float = 0.0,
) -> Dict[str, Any]:
    """Compute complete benchmark metric suite for one experiment configuration."""
    retrievable = [(ex, res) for ex, res in records if ex.gold_doc_id is not None and ex.gold_page is not None]
    answerable = [(ex, res) for ex, res in records if ex.expected_status == STATUS_ANSWERED]
    cross_lingual = [(ex, res) for ex, res in records if ex.category == "cross_lingual"]
    vision_qs = [(ex, res) for ex, res in records if ex.requires_vision]
    table_qs = [(ex, res) for ex, res in records if ex.category == "table"]

    recall_3 = sum(is_page_in_top_k(ex, res, 3) for ex, res in retrievable) / max(1, len(retrievable))
    recall_5 = sum(is_page_in_top_k(ex, res, 5) for ex, res in retrievable) / max(1, len(retrievable))

    acc_hits = 0
    f1_sum = 0.0
    for ex, res in records:
        ok, f1 = is_answer_correct(ex, res)
        acc_hits += int(ok)
        f1_sum += f1

    ans_hits = sum(is_answer_correct(ex, res)[0] for ex, res in answerable)
    cl_recall_3 = sum(is_page_in_top_k(ex, res, 3) for ex, res in cross_lingual) / max(1, len(cross_lingual))
    cl_acc = sum(is_answer_correct(ex, res)[0] for ex, res in cross_lingual) / max(1, len(cross_lingual))
    vis_acc = sum(is_answer_correct(ex, res)[0] for ex, res in vision_qs) / max(1, len(vision_qs))
    tbl_acc = sum(is_answer_correct(ex, res)[0] for ex, res in table_qs) / max(1, len(table_qs))

    cite_hits = sum(is_citation_correct(ex, res) for ex, res in records)

    # Three-Way Abstention P/R/F1
    nf_tp = sum(1 for ex, r in records if ex.expected_status == STATUS_NOT_FOUND and r.status == STATUS_NOT_FOUND)
    nf_fp = sum(1 for ex, r in records if ex.expected_status != STATUS_NOT_FOUND and r.status == STATUS_NOT_FOUND)
    nf_fn = sum(1 for ex, r in records if ex.expected_status == STATUS_NOT_FOUND and r.status != STATUS_NOT_FOUND)

    il_tp = sum(1 for ex, r in records if ex.expected_status == STATUS_ILLEGIBLE and r.status == STATUS_ILLEGIBLE)
    il_fp = sum(1 for ex, r in records if ex.expected_status != STATUS_ILLEGIBLE and r.status == STATUS_ILLEGIBLE)
    il_fn = sum(1 for ex, r in records if ex.expected_status == STATUS_ILLEGIBLE and r.status != STATUS_ILLEGIBLE)

    nf_prf = _prf1(nf_tp, nf_fp, nf_fn)
    il_prf = _prf1(il_tp, il_fp, il_fn)
    abst_macro_f1 = (nf_prf["f1"] + il_prf["f1"]) / 2.0

    avg_qa_lat = sum(r.latency_sec for _, r in records) / max(1, len(records))
    avg_qa_tok = sum(r.token_count for _, r in records) / max(1, len(records))

    return {
        "n_queries": len(records),
        "page_recall_at_3": round(recall_3, 4),
        "page_recall_at_5": round(recall_5, 4),
        "answer_accuracy": round(acc_hits / max(1, len(records)), 4),
        "answerable_accuracy": round(ans_hits / max(1, len(answerable)), 4),
        "answer_f1": round(f1_sum / max(1, len(records)), 4),
        "citation_accuracy": round(cite_hits / max(1, len(records)), 4),
        "table_accuracy": round(tbl_acc, 4),
        "vision_accuracy": round(vis_acc, 4),
        "cross_lingual_recall_at_3": round(cl_recall_3, 4),
        "cross_lingual_accuracy": round(cl_acc, 4),
        "abstention_not_found": nf_prf,
        "abstention_illegible": il_prf,
        "abstention_macro_f1": round(abst_macro_f1, 4),
        "avg_parse_latency_sec": round(avg_parse_latency_sec, 3),
        "avg_parse_tokens": round(avg_parse_tokens, 1),
        "avg_qa_latency_sec": round(avg_qa_lat, 3),
        "avg_qa_tokens": round(avg_qa_tok, 1),
    }
