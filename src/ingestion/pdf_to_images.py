"""PDF -> high-DPI page images using PyMuPDF (with pure-Python JPEG-PDF fallback)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw

from src.schemas import PageImage


def _extract_embedded_jpegs_from_pdf(pdf_path: Path) -> List[bytes]:
    """Minimal pure-Python extractor for JPEG XObjects inside PDF 1.4 streams.

    Used only when PyMuPDF is not installed locally so our synthetic sample PDFs
    still render as exact full-resolution page images without extra packages.
    """
    raw = pdf_path.read_bytes()
    jpegs: List[bytes] = []
    pos = 0
    marker = b"stream"
    while True:
        idx = raw.find(marker, pos)
        if idx == -1:
            break
        start = idx + len(marker)
        if raw[start : start + 2] == b"\r\n":
            start += 2
        elif raw[start : start + 1] in (b"\n", b"\r"):
            start += 1
        end = raw.find(b"endstream", start)
        if end == -1:
            break
        payload = raw[start:end].rstrip(b"\r\n")
        if payload.startswith(b"\xff\xd8\xff") and payload.endswith(b"\xff\xd9"):
            jpegs.append(payload)
        pos = end + len(b"endstream")
    return jpegs


def _extract_pdf_text_blocks_fallback(pdf_path: Path) -> List[str]:
    """Extract simple literal text strings from uncompressed PDF content streams."""
    raw = pdf_path.read_bytes().decode("latin-1", errors="ignore")
    pages_text: List[str] = []
    # Match our generator's BT ... ET blocks or fallback to whole file
    for block in re.findall(r"% PAGE_TEXT_START\n(.*?)\n% PAGE_TEXT_END", raw, flags=re.S):
        cleaned = block.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
        lines = re.findall(r"\((.*?)\)\s*Tj", cleaned)
        pages_text.append("\n".join(lines))
    return pages_text


def render_pdf_to_images(
    pdf_path: str | Path,
    output_dir: str | Path,
    dpi: int = 200,
    doc_id: Optional[str] = None,
) -> List[PageImage]:
    """Render each page of a PDF to a high-resolution PNG image."""
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    doc_name = doc_id or pdf_file.stem
    out_dir = Path(output_dir) / doc_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Primary path: PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_file))
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        results: List[PageImage] = []
        for idx, page in enumerate(doc):
            page_num = idx + 1
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out_path = out_dir / f"page_{page_num:03d}.png"
            pix.save(str(out_path))
            results.append(
                PageImage(
                    doc_id=doc_name,
                    page_number=page_num,
                    image_path=str(out_path),
                    width=pix.width,
                    height=pix.height,
                    source_pdf=str(pdf_file),
                    embedded_text=page.get_text("text") or "",
                    dpi=dpi,
                )
            )
        doc.close()
        return results
    except ImportError:
        pass

    # Fallback path: extract embedded JPEG page images from PDF 1.4
    jpegs = _extract_embedded_jpegs_from_pdf(pdf_file)
    text_pages = _extract_pdf_text_blocks_fallback(pdf_file)
    results = []
    if jpegs:
        for idx, jpg_bytes in enumerate(jpegs):
            page_num = idx + 1
            img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
            out_path = out_dir / f"page_{page_num:03d}.png"
            img.save(out_path)
            results.append(
                PageImage(
                    doc_id=doc_name,
                    page_number=page_num,
                    image_path=str(out_path),
                    width=img.width,
                    height=img.height,
                    source_pdf=str(pdf_file),
                    embedded_text=text_pages[idx] if idx < len(text_pages) else "",
                    dpi=dpi,
                )
            )
        return results

    # Last-resort placeholder renderer if PDF uses compressed streams and PyMuPDF is absent
    placeholder = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(placeholder)
    draw.rectangle([40, 40, 1200, 1714], outline="#334155", width=3)
    draw.text((80, 100), f"Document: {doc_name}", fill="#0f172a")
    draw.text((80, 140), "Install PyMuPDF (pip install PyMuPDF) for full PDF rasterization.", fill="#64748b")
    out_path = out_dir / "page_001.png"
    placeholder.save(out_path)
    return [
        PageImage(
            doc_id=doc_name,
            page_number=1,
            image_path=str(out_path),
            width=placeholder.width,
            height=placeholder.height,
            source_pdf=str(pdf_file),
            embedded_text="\n".join(text_pages),
            dpi=dpi,
        )
    ]


def collect_document_images(
    input_dir: str | Path,
    output_dir: str | Path,
    dpi: int = 200,
) -> List[PageImage]:
    """Render all PDFs (and pick up any standalone PNG/JPG pages) in a directory."""
    in_path = Path(input_dir)
    if not in_path.exists():
        return []

    pages: List[PageImage] = []
    for pdf_file in sorted(in_path.glob("*.pdf")):
        pages.extend(render_pdf_to_images(pdf_file, output_dir=output_dir, dpi=dpi))

    for img_ext in ("*.png", "*.jpg", "*.jpeg"):
        for img_file in sorted(in_path.glob(img_ext)):
            img = Image.open(img_file).convert("RGB")
            pages.append(
                PageImage(
                    doc_id=img_file.stem,
                    page_number=1,
                    image_path=str(img_file),
                    width=img.width,
                    height=img.height,
                    source_pdf=str(img_file),
                    dpi=dpi,
                )
            )
    return pages
