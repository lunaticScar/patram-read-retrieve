"""Text-Only Grounded QA Generator with strict [Doc, Page X] citations & 3-way abstention.

Three-Way Abstention:
- `answered`  : Clear, verifiable evidence exists in retrieved chunks.
- `not_found` : Evidence is absent across the retrieved document corpus.
- `illegible` : Evidence is located on a page/block tagged `illegible` or `partly_blurred`
                -> returns "Illegible — Needs Human Review" + citation + cropped region path.
"""

from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from src.retrieval.indexer import tokenize_for_bm25
from src.retrieval.retriever import translate_and_expand_query
from src.schemas import (
    LEGIBILITY_ILLEGIBLE,
    LEGIBILITY_PARTLY_BLURRED,
    STATUS_ANSWERED,
    STATUS_ILLEGIBLE,
    STATUS_NOT_FOUND,
    Citation,
    QAResult,
    RetrievedChunk,
    count_tokens_approx,
)

_STOPWORDS: Set[str] = {
    "what",
    "was",
    "were",
    "is",
    "are",
    "the",
    "for",
    "and",
    "with",
    "from",
    "that",
    "this",
    "how",
    "much",
    "many",
    "did",
    "does",
    "can",
    "you",
    "tell",
    "give",
    "show",
    "find",
    "page",
    "document",
    "report",
    "according",
    "value",
    "figure",
    "state",
    "who",
    "when",
    "where",
    "which",
    "in",
    "of",
    "on",
    "to",
    "at",
    "by",
    "as",
    "a",
    "an",
}


def extract_query_terms(query: str, translated_query: Optional[str] = None) -> List[str]:
    base = translated_query or translate_and_expand_query(query, allow_online=False)
    toks = tokenize_for_bm25(base)
    filtered = [t for t in toks if len(t) > 1 and t not in _STOPWORDS]
    return filtered or toks


def make_citation(rc: RetrievedChunk, snippet: str = "") -> Citation:
    c = rc.chunk
    clean_snip = re.sub(r"<[^>]+>", " ", snippet or c.payload_text)
    clean_snip = re.sub(r"\s+", " ", clean_snip).strip()[:200]
    return Citation(
        doc_id=c.doc_id,
        page_number=c.page_number,
        block_type=c.block_type,
        legibility_status=c.legibility_status,
        image_path=c.image_path,
        crop_image_path=c.crop_image_path,
        bbox=c.bbox,
        snippet=clean_snip,
    )


def _line_specificity_score(candidate: str, q_terms: List[str], term_weights: Dict[str, float]) -> float:
    low = candidate.lower()
    score = 0.0
    hits = 0
    for t in q_terms:
        if t in low:
            hits += 1
            score += term_weights.get(t, 1.0)
    if hits == 0:
        return 0.0
    # Slight bonus for numeric / currency / percentage values (typical grounded answers)
    if re.search(r"(\d[\d,\.]*\s*%|\brs\.?\s*[\d,]+|₹\s*[\d,]+|\b\d+[\d,\.]*\s*(?:hours|hrs|cr|days)\b)", low):
        score += 0.45
    return score


def _compute_term_weights(candidates: List[str], q_terms: List[str]) -> Dict[str, float]:
    """Lightweight intra-chunk IDF weighting so specific field terms beat generic doc words."""
    n = max(1, len(candidates))
    weights: Dict[str, float] = {}
    for t in q_terms:
        df = sum(1 for c in candidates if t in c.lower())
        weights[t] = 1.0 + max(0.0, (n - df) / n)
    return weights


def _extract_from_html(html: str, q_terms: List[str]) -> Optional[str]:
    """Extract row-aligned fact from HTML tables (preserving rowspan/colspan context)."""
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I)
    if not rows:
        return None
    header_cells: List[str] = []
    data_rows: List[str] = []

    for row_html in rows:
        ths = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<th[^>]*>(.*?)</th>", row_html, flags=re.S | re.I)]
        tds = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row_html, flags=re.S | re.I)]
        if ths and not tds:
            header_cells = [h for h in ths if h]
            continue
        cells = ths + tds
        row_str = " | ".join(c for c in cells if c)
        if row_str:
            data_rows.append(row_str)

    if not data_rows:
        return None
    weights = _compute_term_weights(data_rows, q_terms)
    best_row_text = ""
    best_score = 0.0
    for row_str in data_rows:
        sc = _line_specificity_score(row_str, q_terms, weights)
        if sc > best_score:
            best_score = sc
            best_row_text = row_str

    if best_score > 0 and best_row_text:
        if header_cells:
            return f"{best_row_text} (columns: {' | '.join(header_cells[:6])})"
        return best_row_text
    return None


def _extract_from_json(raw_json: str, q_terms: List[str]) -> Optional[str]:
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None

    flat: Dict[str, str] = {}
    if isinstance(obj, dict):
        fields = obj.get("fields", obj)
        if isinstance(fields, dict):
            for k, v in fields.items():
                if isinstance(v, (str, int, float)):
                    flat[str(k)] = str(v)
        items = obj.get("line_items", [])
        if isinstance(items, list):
            for idx, item in enumerate(items):
                if isinstance(item, dict):
                    desc = str(item.get("description", item.get("item", f"item_{idx+1}")))
                    flat[desc] = ", ".join(f"{k}={v}" for k, v in item.items())

    if not flat:
        return None
    all_lines = [f"{k}: {v}" for k, v in flat.items()]
    weights = _compute_term_weights(all_lines, q_terms)

    best_k, best_v, best_score = "", "", 0.0
    for k, v in flat.items():
        k_toks = set(tokenize_for_bm25(k))
        v_toks = set(tokenize_for_bm25(v))
        # Exact whole-word token match (prevents "inv" colliding with "invoice")
        sc = 0.0
        for t in q_terms:
            if t == "invoice" and k.lower().startswith("invoice "):
                sc += 0.15  # weak generic doc-type cue
            elif t in k_toks:
                sc += weights.get(t, 1.0) * 1.8
            elif t in v_toks:
                sc += weights.get(t, 1.0) * 0.45
        if k.lower() in ("invoice no", "invoice number") and not any(t in ("no", "number", "id") for t in q_terms):
            sc *= 0.35
        if sc > best_score:
            best_score = sc
            best_k, best_v = k, v
    if best_score > 0:
        return f"{best_k}: {best_v}"
    return None


def _extract_best_line(text: str, q_terms: List[str]) -> Tuple[str, int]:
    cleaned = re.sub(r"<[^>]+>", " ", text)
    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    candidates: List[str] = []
    for raw_ln in raw_lines:
        # Skip pure markdown table divider rows like |---|---:|
        if re.match(r"^[\s|\-:]+$", raw_ln):
            continue
        is_heading = raw_ln.startswith("#")
        ln = re.sub(r"\s+", " ", raw_ln).strip(" -*|#")
        if not ln:
            continue
        if len(ln) > 220 and not is_heading:
            for sent in re.split(r"(?<=[.!?])\s+", ln):
                if sent.strip():
                    candidates.append(sent.strip())
        else:
            candidates.append(raw_ln if is_heading else ln)

    if not candidates:
        return "", 0

    weights = _compute_term_weights(candidates, q_terms)
    best_line = ""
    best_hits = 0
    best_score = 0.0
    for cand in candidates:
        is_heading = cand.startswith("#")
        display = cand.strip(" -*|#").strip()
        if not display:
            continue
        low = display.lower()
        hits = sum(1 for t in q_terms if t in low)
        if hits == 0:
            continue
        sc = _line_specificity_score(display, q_terms, weights)
        # Prefer data rows / body statements over headings and markdown table headers
        if is_heading:
            sc *= 0.65
        if re.match(r"(?i)^region\s*\|", display):
            sc *= 0.5
        if re.match(r"(?i)^invoice\s+no\b", display) and not any(t in ("no", "number", "id") for t in q_terms):
            sc *= 0.72
        if sc > best_score:
            best_score = sc
            best_hits = hits
            best_line = display
    return best_line, best_hits


def build_text_qa_prompt(query: str, retrieved: List[RetrievedChunk]) -> str:
    context_blocks = []
    for rc in retrieved:
        c = rc.chunk
        context_blocks.append(
            f"--- SOURCE [{c.doc_id}, Page {c.page_number}] | type={c.block_type} | "
            f"format={c.output_format} | legibility={c.legibility_status} ---\n{c.payload_text}"
        )
    ctx = "\n\n".join(context_blocks)
    return (
        "Answer the question strictly using the document excerpts below.\n"
        "Cite every claim as `[DocID, Page X]`.\n"
        "Three-way abstention rules:\n"
        "- If clearly supported and legibility=clear -> status='answered'.\n"
        "- If absent from all excerpts -> status='not_found', answer='Not found'.\n"
        "- If the relevant excerpt has legibility='illegible' or 'partly_blurred' -> "
        "status='illegible', answer='Illegible — Needs Human Review'.\n\n"
        f"Question: {query}\n\n"
        f"Excerpts:\n{ctx}"
    )


def answer_text_only(
    query: str,
    retrieved: List[RetrievedChunk],
    translated_query: Optional[str] = None,
    cross_lingual_strategy: str = "hybrid_translate",
    min_retrieval_score: float = 0.12,
    abstention_enabled: bool = True,
    mode: str = "mock",
) -> QAResult:
    """Generate a grounded answer strictly from retrieved parsed text/HTML/JSON chunks."""
    t0 = time.perf_counter()
    prompt = build_text_qa_prompt(query, retrieved)
    tok_count = count_tokens_approx(prompt)

    if not retrieved:
        return QAResult(
            query=query,
            answer="Not found",
            status=STATUS_NOT_FOUND,
            qa_mode="text_only",
            citations=[],
            retrieved_chunks=[],
            latency_sec=round(time.perf_counter() - t0, 4),
            token_count=tok_count,
            translated_query=translated_query,
            cross_lingual_strategy=cross_lingual_strategy,
            mode=mode,
            reasoning="No chunks retrieved from index.",
        )

    q_terms = extract_query_terms(query, translated_query=translated_query)
    top = retrieved[0]

    # Measure best lexical/evidence alignment across retrieved chunks
    best_rc: Optional[RetrievedChunk] = None
    best_snippet = ""
    best_hits = 0

    for rc in retrieved:
        ch = rc.chunk
        hits = 0
        key_match_bonus = 0.0
        snip = ""
        # Check chunk-level term coverage across full payload + summary (so doc IDs like INV-2025-884 count!)
        chunk_hay = f"{ch.payload_text} {ch.metadata.get('summary', '')}".lower()
        chunk_hits = sum(1 for t in q_terms if t in chunk_hay)

        if ch.output_format == "html":
            h_snip = _extract_from_html(ch.payload_text, q_terms)
            if h_snip:
                low = h_snip.lower()
                hits = max(chunk_hits, sum(1 for t in q_terms if t in low))
                snip = h_snip
        elif ch.output_format == "json":
            j_snip = _extract_from_json(ch.payload_text, q_terms)
            if j_snip:
                low = j_snip.lower()
                key_part = j_snip.split(":", 1)[0].lower()
                key_hits = sum(1 for t in q_terms if t in key_part)
                # Structured JSON exact field-name match bonus
                key_match_bonus = 0.65 * key_hits
                hits = chunk_hits if key_hits > 0 else sum(1 for t in q_terms if t in low)
                snip = j_snip
        if not snip:
            snip, line_hits = _extract_best_line(ch.payload_text, q_terms)
            hits = max(line_hits, chunk_hits if line_hits > 0 else 0)

        # Slight preference for higher retrieval rank when hit counts tie
        rank_bonus = 0.35 if rc.rank == 1 else (0.12 if rc.rank == 2 else 0.0)
        # Never let a single stray word match trigger an answer unless the chunk actually aligns
        total_score = (hits + key_match_bonus + rank_bonus) if snip else 0.0
        if total_score > best_hits:
            best_hits = total_score
            best_rc = rc
            best_snippet = snip

    min_required_hits = 2 if len(q_terms) >= 3 else 1

    # 1. Not Found check (Three-Way Abstention)
    if abstention_enabled and (
        top.score < min_retrieval_score
        or best_rc is None
        or best_hits < min_required_hits
        or not best_snippet.strip()
    ):
        return QAResult(
            query=query,
            answer="Not found",
            status=STATUS_NOT_FOUND,
            qa_mode="text_only",
            citations=[],
            retrieved_chunks=retrieved,
            latency_sec=round((time.perf_counter() - t0) + (0.25 if mode == "mock" else 0.0), 4),
            token_count=tok_count,
            translated_query=translated_query,
            cross_lingual_strategy=cross_lingual_strategy,
            mode=mode,
            reasoning=(
                f"Evidence absent: top_score={top.score:.3f} (min={min_retrieval_score:.2f}), "
                f"term_hits={best_hits}/{len(q_terms)}."
            ),
        )

    assert best_rc is not None
    cite = make_citation(best_rc, snippet=best_snippet)

    # 2. Illegible / Partly Blurred check (Three-Way Abstention)
    if abstention_enabled and best_rc.chunk.legibility_status in (LEGIBILITY_ILLEGIBLE, LEGIBILITY_PARTLY_BLURRED):
        crop_path = best_rc.chunk.crop_image_path or best_rc.chunk.image_path
        return QAResult(
            query=query,
            answer=(
                f"Illegible — Needs Human Review. Relevant region found at {cite.label} "
                f"(status: `{best_rc.chunk.legibility_status}`), but text cannot be verified reliably."
            ),
            status=STATUS_ILLEGIBLE,
            qa_mode="text_only",
            citations=[cite],
            retrieved_chunks=retrieved,
            latency_sec=round((time.perf_counter() - t0) + (0.28 if mode == "mock" else 0.0), 4),
            token_count=tok_count,
            translated_query=translated_query,
            cross_lingual_strategy=cross_lingual_strategy,
            human_review_crop=crop_path,
            mode=mode,
            reasoning=(
                f"Located matching section on {cite.label} tagged "
                f"`{best_rc.chunk.legibility_status}` during OCR 3.0 ingestion."
            ),
        )

    # 3. Answered with strict [Doc, Page X] citation
    answer_text = f"{best_snippet} {cite.label}"
    if "[ILLEGIBLE]" in best_snippet:
        return QAResult(
            query=query,
            answer=(
                f"Illegible — Needs Human Review. The matching span at {cite.label} "
                "contains unreadable characters (`[ILLEGIBLE]`)."
            ),
            status=STATUS_ILLEGIBLE,
            qa_mode="text_only",
            citations=[cite],
            retrieved_chunks=retrieved,
            latency_sec=round((time.perf_counter() - t0) + (0.28 if mode == "mock" else 0.0), 4),
            token_count=tok_count,
            translated_query=translated_query,
            cross_lingual_strategy=cross_lingual_strategy,
            human_review_crop=best_rc.chunk.crop_image_path or best_rc.chunk.image_path,
            mode=mode,
            reasoning="Span contains explicit [ILLEGIBLE] marker.",
        )

    return QAResult(
        query=query,
        answer=answer_text,
        status=STATUS_ANSWERED,
        qa_mode="text_only",
        citations=[cite],
        retrieved_chunks=retrieved,
        latency_sec=round((time.perf_counter() - t0) + (0.35 if mode == "mock" else 0.0), 4),
        token_count=tok_count,
        translated_query=translated_query,
        cross_lingual_strategy=cross_lingual_strategy,
        mode=mode,
        reasoning=(
            f"Answered from parsed {best_rc.chunk.output_format} block ({best_rc.chunk.block_type}) "
            f"(score={best_hits:.2f}, {len(q_terms)} query terms)."
        ),
    )
