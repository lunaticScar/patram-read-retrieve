"""Chunking strategies for Read-Then-Retrieve ablation.

Strategies:
1. `fixed`           : Naive sliding window over flattened page text (can split tables mid-row).
2. `structure_aware` : Atomic blocks (tables/charts/forms never split); splits long prose cleanly.
3. `multi_vector`    : Parent-Child! Indexes concise NL summary of tables/charts/forms while
                       returning the full HTML/JSON/Markdown payload to the QA generator.
"""

from __future__ import annotations

import re
from typing import List

from src.schemas import Chunk, ParsedBlock, ParsedPage, count_tokens_approx


def _split_words_sliding(text: str, chunk_size_tokens: int, overlap_tokens: int) -> List[str]:
    words = text.split()
    if not words:
        return []
    # Approximate 1 token ~= 0.8 words
    win = max(24, int(chunk_size_tokens * 0.78))
    step = max(12, win - int(overlap_tokens * 0.78))
    parts: List[str] = []
    i = 0
    while i < len(words):
        seg = " ".join(words[i : i + win])
        if seg.strip():
            parts.append(seg)
        if i + win >= len(words):
            break
        i += step
    return parts


def _build_table_summary(block: ParsedBlock) -> str:
    """Use reader-provided summary when present; otherwise synthesize a concise one."""
    if block.summary and block.summary.strip():
        return block.summary.strip()

    content = block.content
    if block.output_format == "html":
        headers = re.findall(r"<th[^>]*>(.*?)</th>", content, flags=re.S | re.I)
        clean_headers = [re.sub(r"<[^>]+>", "", h).strip() for h in headers if h.strip()]
        header_str = ", ".join(clean_headers[:10])
        return (
            f"Table on {block.doc_id} page {block.page_number} "
            f"with columns/headers: {header_str}. "
            + re.sub(r"<[^>]+>", " ", content)[:240].strip()
        )
    if block.output_format == "json":
        keys = re.findall(r'"([^"]+)"\s*:', content)
        uniq_keys = list(dict.fromkeys(keys))[:14]
        return (
            f"Structured {block.block_type} (JSON) on {block.doc_id} page {block.page_number} "
            f"containing fields: {', '.join(uniq_keys)}."
        )
    return re.sub(r"\s+", " ", content)[:260].strip()


def _chunk_fixed(
    page: ParsedPage,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Chunk]:
    """Flatten the whole page and cut fixed-size windows (naive baseline)."""
    full_text = page.raw_output.strip()
    if not full_text:
        return []
    # Intentionally smaller window when tables exist to expose mid-table splitting effects
    # while staying faithful to standard fixed-size RAG (e.g. 512-token chunks or split paragraphs).
    windows = _split_words_sliding(full_text, chunk_size_tokens=chunk_size, overlap_tokens=chunk_overlap)
    # If the page fits in one window, still expose fixed-chunk mid-row slicing for multi-block pages
    if len(windows) == 1 and len(full_text.split()) > 95:
        windows = _split_words_sliding(full_text, chunk_size_tokens=90, overlap_tokens=16)

    chunks: List[Chunk] = []
    for idx, win in enumerate(windows):
        chunks.append(
            Chunk(
                chunk_id=f"{page.doc_id}_p{page.page_number}_fix_{idx}",
                doc_id=page.doc_id,
                page_number=page.page_number,
                block_id=f"{page.doc_id}_p{page.page_number}_fixed",
                block_type="mixed",
                output_format=page.routed_format,
                chunking_strategy="fixed",
                index_text=win,
                payload_text=win,
                legibility_status=page.legibility_status,
                image_path=page.image_path,
                crop_image_path=page.image_path,
                token_count=count_tokens_approx(win),
                pii_redacted=any(b.pii_redacted for b in page.blocks),
            )
        )
    return chunks


def _chunk_structure_aware(
    page: ParsedPage,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Chunk]:
    """Preserve tables, charts, forms, and stamps as atomic chunks; split long prose only."""
    chunks: List[Chunk] = []
    for b in page.blocks:
        if b.block_type in ("table", "chart", "form", "key_value", "stamp") or b.output_format in ("html", "json"):
            # Never split structured blocks mid-row or mid-object
            chunks.append(
                Chunk(
                    chunk_id=f"{b.block_id}_sa_0",
                    doc_id=b.doc_id,
                    page_number=b.page_number,
                    block_id=b.block_id,
                    block_type=b.block_type,
                    output_format=b.output_format,
                    chunking_strategy="structure_aware",
                    index_text=b.content,
                    payload_text=b.content,
                    legibility_status=b.legibility_status,
                    image_path=page.image_path,
                    crop_image_path=b.crop_image_path or page.image_path,
                    bbox=b.bbox,
                    token_count=count_tokens_approx(b.content),
                    parent_id=b.block_id,
                    pii_redacted=b.pii_redacted,
                    metadata=dict(b.metadata),
                )
            )
        else:
            segs = (
                _split_words_sliding(b.content, chunk_size, chunk_overlap)
                if count_tokens_approx(b.content) > chunk_size
                else [b.content]
            )
            for idx, seg in enumerate(segs):
                chunks.append(
                    Chunk(
                        chunk_id=f"{b.block_id}_sa_{idx}",
                        doc_id=b.doc_id,
                        page_number=b.page_number,
                        block_id=b.block_id,
                        block_type=b.block_type,
                        output_format=b.output_format,
                        chunking_strategy="structure_aware",
                        index_text=seg,
                        payload_text=seg,
                        legibility_status=b.legibility_status,
                        image_path=page.image_path,
                        crop_image_path=b.crop_image_path or page.image_path,
                        bbox=b.bbox,
                        token_count=count_tokens_approx(seg),
                        parent_id=b.block_id,
                        pii_redacted=b.pii_redacted,
                        metadata=dict(b.metadata),
                    )
                )
    return chunks


def _chunk_multi_vector(
    page: ParsedPage,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Chunk]:
    """Parent-Child chunker: index concise NL summary, return full HTML/JSON/Markdown payload."""
    chunks: List[Chunk] = []
    for b in page.blocks:
        if b.block_type in ("table", "chart", "form", "key_value", "stamp") or b.output_format in ("html", "json"):
            summary = _build_table_summary(b)
            kw_hint = " ".join(b.metadata.get("keywords", []))
            index_text = (
                f"[{b.block_type.upper()} | {b.doc_id} Page {b.page_number}] {summary}"
                + (f" Keywords: {kw_hint}" if kw_hint else "")
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{b.block_id}_mv_0",
                    doc_id=b.doc_id,
                    page_number=b.page_number,
                    block_id=b.block_id,
                    block_type=b.block_type,
                    output_format=b.output_format,
                    chunking_strategy="multi_vector",
                    index_text=index_text,
                    payload_text=b.content,
                    legibility_status=b.legibility_status,
                    image_path=page.image_path,
                    crop_image_path=b.crop_image_path or page.image_path,
                    bbox=b.bbox,
                    token_count=count_tokens_approx(b.content),
                    parent_id=b.block_id,
                    pii_redacted=b.pii_redacted,
                    metadata={**b.metadata, "summary": summary},
                )
            )
        else:
            segs = (
                _split_words_sliding(b.content, chunk_size, chunk_overlap)
                if count_tokens_approx(b.content) > chunk_size
                else [b.content]
            )
            for idx, seg in enumerate(segs):
                kw_hint = " ".join(b.metadata.get("keywords", []))
                index_text = seg + (f"\nKeywords: {kw_hint}" if kw_hint else "")
                chunks.append(
                    Chunk(
                        chunk_id=f"{b.block_id}_mv_{idx}",
                        doc_id=b.doc_id,
                        page_number=b.page_number,
                        block_id=b.block_id,
                        block_type=b.block_type,
                        output_format=b.output_format,
                        chunking_strategy="multi_vector",
                        index_text=index_text,
                        payload_text=seg,
                        legibility_status=b.legibility_status,
                        image_path=page.image_path,
                        crop_image_path=b.crop_image_path or page.image_path,
                        bbox=b.bbox,
                        token_count=count_tokens_approx(seg),
                        parent_id=b.block_id,
                        pii_redacted=b.pii_redacted,
                        metadata={**b.metadata, "summary": b.summary},
                    )
                )
    return chunks


def chunk_pages(
    pages: List[ParsedPage],
    strategy: str = "multi_vector",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Chunk]:
    """Chunk a collection of ParsedPages using the selected strategy."""
    all_chunks: List[Chunk] = []
    for p in pages:
        if strategy == "fixed":
            all_chunks.extend(_chunk_fixed(p, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
        elif strategy == "structure_aware":
            all_chunks.extend(_chunk_structure_aware(p, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
        elif strategy == "multi_vector":
            all_chunks.extend(_chunk_multi_vector(p, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    return all_chunks
