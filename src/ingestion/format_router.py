"""Adaptive Format Router: selects Markdown, HTML, or JSON per page/block.

Routing policy:
- Prose-heavy pages           -> markdown  (lowest token cost, clean semantics)
- Complex tables (row/colspan)-> html      (preserves multi-level grid structure)
- Forms / invoices / KV sheets-> json      (field-level precision & validation)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


@dataclass
class PageFeatures:
    width: int
    height: int
    text_density: float
    horizontal_line_score: float
    vertical_line_score: float
    grid_intersection_score: float
    form_keyword_hits: int
    table_keyword_hits: int
    kv_line_ratio: float
    sharpness_score: float


@dataclass
class RoutingDecision:
    page_category: str  # prose | complex_table | form_invoice
    selected_format: str  # markdown | html | json
    confidence: float
    reason: str
    features: Optional[PageFeatures] = None


_FORM_KEYWORDS = (
    "invoice",
    "bill to",
    "receipt",
    "gstin",
    "pan",
    "aadhaar",
    "tax invoice",
    "po number",
    "purchase order",
    "subtotal",
    "amount due",
    "due date",
    "invoice no",
    "account number",
    "ifsc",
    "applicant",
    "form ",
    "authorized signatory",
)

_TABLE_KEYWORDS = (
    "region",
    "quarter",
    "q1",
    "q2",
    "q3",
    "q4",
    "fy24",
    "fy25",
    "yoy",
    "breakdown",
    "metric",
    "table",
    "rowspan",
    "colspan",
    "revenue",
    "ebitda",
    "total",
    "variance",
    "segment",
    "margin",
)


def compute_sharpness_score(image_path: str | Path) -> float:
    """Compute Laplacian variance as a fast, dependency-free sharpness metric."""
    img = Image.open(image_path).convert("L")
    # Downsample large images for speed & consistent threshold scale
    max_side = 1024
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    arr = np.asarray(img, dtype=np.float32)
    # 2D discrete Laplacian kernel
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def extract_page_features(
    image_path: str | Path,
    text_hint: str = "",
) -> PageFeatures:
    """Analyze visual line/grid structure and text cues without heavy models."""
    img = Image.open(image_path).convert("L")
    width, height = img.size

    # Work on a normalized grayscale grid for fast numpy projection analysis
    work_w = 512
    work_h = max(64, int(height * (work_w / max(1, width))))
    small = np.asarray(img.resize((work_w, work_h)), dtype=np.float32)
    ink = (small < 200).astype(np.float32)
    text_density = float(ink.mean())

    # Long horizontal rules (table borders / form underlines)
    row_fill = ink.mean(axis=1)
    h_lines = float((row_fill > 0.45).sum()) / work_h

    # Long vertical rules (table column dividers / box borders)
    col_fill = ink.mean(axis=0)
    v_lines = float((col_fill > 0.30).sum()) / work_w

    # Grid intersections occur where dense horizontal & vertical bands meet
    h_mask = row_fill > 0.45
    v_mask = col_fill > 0.30
    grid_score = float(h_mask.sum() * v_mask.sum()) / float(max(1, work_w * work_h)) * 100.0

    low_text = (text_hint or "").lower()
    form_hits = sum(1 for kw in _FORM_KEYWORDS if kw in low_text)
    table_hits = sum(1 for kw in _TABLE_KEYWORDS if kw in low_text)

    lines = [ln.strip() for ln in (text_hint or "").splitlines() if ln.strip()]
    kv_lines = sum(1 for ln in lines if re.match(r"^[A-Za-z][A-Za-z0-9\s/().#-]{1,32}:\s+\S+", ln))
    kv_ratio = kv_lines / max(1, len(lines)) if lines else 0.0

    sharpness = compute_sharpness_score(image_path)

    return PageFeatures(
        width=width,
        height=height,
        text_density=round(text_density, 4),
        horizontal_line_score=round(h_lines, 4),
        vertical_line_score=round(v_lines, 4),
        grid_intersection_score=round(grid_score, 4),
        form_keyword_hits=form_hits,
        table_keyword_hits=table_hits,
        kv_line_ratio=round(kv_ratio, 4),
        sharpness_score=round(sharpness, 2),
    )


def route_format(
    requested_format: str,
    image_path: str | Path,
    text_hint: str = "",
    block_type_hint: Optional[str] = None,
) -> RoutingDecision:
    """Return the output format to request from Patram 1.5."""
    req = requested_format.lower().strip()
    if req in ("markdown", "html", "json"):
        return RoutingDecision(
            page_category="forced",
            selected_format=req,
            confidence=1.0,
            reason=f"Explicitly forced to '{req}' (ablation override).",
        )

    # Direct hint from layout cropper or block metadata
    if block_type_hint == "form" or block_type_hint == "key_value":
        return RoutingDecision(
            page_category="form_invoice",
            selected_format="json",
            confidence=0.95,
            reason="Layout classifier tagged region as form/key-value sheet -> JSON.",
        )
    if block_type_hint == "table":
        return RoutingDecision(
            page_category="complex_table",
            selected_format="html",
            confidence=0.94,
            reason="Layout classifier tagged region as complex table -> HTML.",
        )
    if block_type_hint in ("prose", "narrative", "chart", "stamp"):
        return RoutingDecision(
            page_category=block_type_hint if block_type_hint in ("chart", "stamp") else "prose",
            selected_format="markdown",
            confidence=0.90,
            reason=f"Layout classifier tagged region as {block_type_hint} -> Markdown for concise structure.",
        )

    feats = extract_page_features(image_path, text_hint=text_hint)

    # Scoring across the 3 structural archetypes
    form_score = (
        feats.form_keyword_hits * 1.15
        + feats.kv_line_ratio * 4.0
        + (0.5 if feats.horizontal_line_score > 0.02 and feats.vertical_line_score < 0.05 else 0.0)
    )
    table_score = (
        feats.table_keyword_hits * 0.65
        + feats.horizontal_line_score * 35.0
        + feats.vertical_line_score * 30.0
        + feats.grid_intersection_score * 2.5
    )
    prose_score = 1.6 + (0.6 if feats.horizontal_line_score < 0.015 and feats.vertical_line_score < 0.015 else 0.0)

    scores = {
        "form_invoice": form_score,
        "complex_table": table_score,
        "prose": prose_score,
    }
    winner = max(scores, key=lambda k: scores[k])
    total = sum(max(0.05, v) for v in scores.values())
    confidence = round(max(0.05, scores[winner]) / total, 3)

    if winner == "form_invoice":
        return RoutingDecision(
            page_category="form_invoice",
            selected_format="json",
            confidence=confidence,
            reason=(
                f"Detected form/invoice cues (form_kw={feats.form_keyword_hits}, "
                f"kv_ratio={feats.kv_line_ratio:.2f}) -> JSON for field-level precision."
            ),
            features=feats,
        )
    if winner == "complex_table":
        return RoutingDecision(
            page_category="complex_table",
            selected_format="html",
            confidence=confidence,
            reason=(
                f"Detected tabular grid structure (h_lines={feats.horizontal_line_score:.3f}, "
                f"v_lines={feats.vertical_line_score:.3f}, table_kw={feats.table_keyword_hits}) -> HTML."
            ),
            features=feats,
        )
    return RoutingDecision(
        page_category="prose",
        selected_format="markdown",
        confidence=confidence,
        reason=(
            f"Detected prose-dominant layout (h_lines={feats.horizontal_line_score:.3f}, "
            f"v_lines={feats.vertical_line_score:.3f}) -> Markdown for lowest token cost."
        ),
        features=feats,
    )
