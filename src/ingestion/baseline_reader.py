"""Baseline Reader: PyMuPDF + pytesseract (classic OCR pipeline).

Runs through the exact same retrieval, citation, and QA evaluation pipeline
as Patram 1.5 so we can empirically quantify accuracy, abstention, and latency trade-offs.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from src.schemas import (
    LEGIBILITY_CLEAR,
    PageImage,
    ParsedBlock,
    ParsedPage,
    count_tokens_approx,
    redact_pii,
)


class BaselineReader:
    """Classic PyMuPDF text layer + pytesseract OCR baseline."""

    def __init__(self, mock: bool = True) -> None:
        self.mock = mock

    def _load_companion_meta(self, page: PageImage) -> Optional[Dict[str, Any]]:
        meta_path = Path(page.source_pdf).with_suffix(".meta.json")
        if not meta_path.exists():
            return None
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            for p in data.get("pages", []):
                if int(p.get("page_number", -1)) == page.page_number:
                    return p
        except Exception:
            return None
        return None

    def _ocr_with_tesseract(self, image_path: str) -> Optional[str]:
        try:
            import pytesseract  # type: ignore

            img = Image.open(image_path).convert("RGB")
            return pytesseract.image_to_string(img)
        except Exception:
            return None

    def parse_page(
        self,
        page: PageImage,
        requested_format: str = "markdown",
        parsing_mode: str = "whole_page",
        privacy_mode: bool = False,
        **_: Any,
    ) -> ParsedPage:
        """Extract flat plain text using PyMuPDF/Tesseract (no native OCR 3.0 legibility tags)."""
        t0 = time.perf_counter()
        text = ""
        mode = "mock" if self.mock else "production"

        if not self.mock:
            if page.embedded_text and len(page.embedded_text.strip()) > 40:
                text = page.embedded_text.strip()
            else:
                tess = self._ocr_with_tesseract(page.image_path)
                if tess is not None:
                    text = tess.strip()
                else:
                    text = page.embedded_text.strip()
                    mode = "mock"

        if self.mock or not text:
            meta = self._load_companion_meta(page)
            if meta and meta.get("baseline_text"):
                text = str(meta["baseline_text"])
            elif meta and meta.get("blocks"):
                # Simulate classic OCR flattening: strip HTML tags & table rowspan/colspan cues
                parts: List[str] = []
                for b in meta["blocks"]:
                    if b.get("baseline_text"):
                        parts.append(str(b["baseline_text"]))
                    else:
                        plain = re.sub(r"<[^>]+>", " ", str(b.get("markdown", "")))
                        parts.append(re.sub(r"\s+", " ", plain).strip())
                text = "\n".join(parts)
            else:
                text = page.embedded_text.strip() or f"[BASELINE OCR] {page.doc_id} page {page.page_number}"

        redactions = 0
        if privacy_mode:
            # Post-hoc regex only (baseline has no native promptable redaction at reading time)
            text, redactions = redact_pii(text)

        tok_count = count_tokens_approx(text)
        block = ParsedBlock(
            block_id=f"{page.doc_id}_p{page.page_number}_baseline_0",
            doc_id=page.doc_id,
            page_number=page.page_number,
            block_type="mixed",
            output_format="plain_text",
            content=text,
            summary=text[:180],
            # Baseline OCR cannot natively detect blur / abstain on illegible spans!
            legibility_status=LEGIBILITY_CLEAR,
            bbox=(0, 0, page.width, page.height),
            crop_image_path=page.image_path,
            token_count=tok_count,
            pii_redacted=privacy_mode and redactions > 0,
            redaction_count=redactions,
            metadata={"reader": "pymupdf+pytesseract"},
        )

        elapsed_real = time.perf_counter() - t0
        sim_latency = 0.48 if self.mock else elapsed_real

        return ParsedPage(
            doc_id=page.doc_id,
            page_number=page.page_number,
            image_path=page.image_path,
            reader="baseline",
            requested_format=requested_format,
            routed_format="plain_text",
            parsing_mode="whole_page",
            privacy_mode=privacy_mode,
            latency_sec=round(sim_latency, 3),
            token_count=tok_count,
            legibility_status=LEGIBILITY_CLEAR,
            blocks=[block],
            raw_output=text,
            routing_reason="Baseline PyMuPDF + pytesseract outputs unformatted plain text.",
            mode=mode,
        )
