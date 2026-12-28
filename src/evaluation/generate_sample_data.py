"""Synthetic Multi-Page PDF + Eval Set Generator (zero external PDF libs required).

Generates valid PDF 1.4 files (crisp Pillow-rendered pages embedded as JPEG XObjects
with embedded searchable text layers) + companion `.meta.json` ground truth + a
Hindi-on-English / unanswerable / illegible evaluation JSONL set.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PAGE_W, PAGE_H = 1240, 1754


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf_from_images(
    pages: List[Tuple[Image.Image, str]],
    output_path: Path,
) -> Path:
    """Write a valid multi-page PDF 1.4 file with JPEG images & searchable text blocks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Object numbering:
    # 1: Catalog
    # 2: Pages
    # 3: Font (/Helvetica)
    # Then for each page i: image_obj, content_obj, page_obj
    objects: List[bytes] = []
    kids_refs: List[str] = []

    next_id = 4
    page_entries: List[Tuple[int, int, int, bytes, bytes]] = []
    for img, page_text in pages:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=88)
        jpg_bytes = buf.getvalue()
        img_id = next_id
        content_id = next_id + 1
        page_id = next_id + 2
        next_id += 3
        kids_refs.append(f"{page_id} 0 R")

        # Put invisible text stream (render mode 3 Tr) so PDF is searchable without obscuring image
        text_lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        stream_lines = [
            "BT",
            "/F1 10 Tf",
            "3 Tr",
            "36 800 Td",
            "12 TL",
            "% PAGE_TEXT_START",
        ]
        for ln in text_lines[:60]:
            stream_lines.append(f"({_pdf_escape(ln[:140])}) Tj T*")
        stream_lines.extend(["% PAGE_TEXT_END", "ET"])
        # Draw full-page image
        stream_lines.append("q 595 0 0 842 0 0 cm /Im0 Do Q")
        content_bytes = "\n".join(stream_lines).encode("latin-1", errors="replace")
        page_entries.append((img_id, content_id, page_id, jpg_bytes, content_bytes))

    # Build PDF objects in order
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [ {' '.join(kids_refs)} ] /Count {len(kids_refs)} >>".encode("ascii")
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for img_id, content_id, page_id, jpg_bytes, content_bytes in page_entries:
        img_obj = (
            f"<< /Type /XObject /Subtype /Image /Width {PAGE_W} /Height {PAGE_H} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpg_bytes)} >>\n"
            "stream\n"
        ).encode("ascii") + jpg_bytes + b"\nendstream"
        content_obj = (
            f"<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream"
        )
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> /XObject << /Im0 {img_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects.extend([img_obj, content_obj, page_obj])

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: List[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    output_path.write_bytes(bytes(out))
    return output_path


def _draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, tag: str) -> None:
    draw.rectangle([0, 0, PAGE_W, 130], fill="#0f172a")
    draw.text((64, 34), title, fill="white", font=_load_font(34, bold=True))
    draw.text((64, 82), subtitle, fill="#94a3b8", font=_load_font(20))
    draw.rounded_rectangle([PAGE_W - 260, 42, PAGE_W - 60, 88], radius=10, fill="#1d4ed8")
    draw.text((PAGE_W - 240, 53), tag, fill="white", font=_load_font(18, bold=True))


def _render_acme_page1() -> Tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "#ffffff")
    d = ImageDraw.Draw(img)
    _draw_header(d, "Acme India Technologies — FY25 Annual Report", "Executive Summary & ESG Commitments", "PAGE 1 / 4")

    f_h = _load_font(28, bold=True)
    f_b = _load_font(22)
    y = 185
    d.text((64, y), "1. Strategic Highlights (FY25)", fill="#0f172a", font=f_h)
    y += 56
    paras = [
        "Acme India Technologies delivered record consolidated revenue of Rs 1,680 Cr in FY25,",
        "representing 19.2% year-over-year expansion driven by enterprise AI platforms and",
        "regional cloud infrastructure deployments across four operating zones.",
        "",
        "Our open-weights document intelligence stack reduced manual underwriting turnaround",
        "from 48 hours to 3.4 hours while improving audit traceability with page-level citations.",
        "",
        "2. Sustainability & Carbon Intensity Target",
        "Under the Green Data Center Initiative, Acme committed to reducing Scope 2 carbon",
        "intensity by 28% relative to the FY22 baseline by March 2027. Renewable energy now",
        "powers 64% of the Bengaluru and Pune inference clusters.",
        "",
        "3. Governance & Data Privacy Policy",
        "All customer-facing document pipelines must support Privacy-at-the-Source PII",
        "redaction before text enters logs, analytics warehouses, or vector search indexes.",
        "Annual SOC 2 Type II and ISO-27001 surveillance audits were completed with zero",
        "critical non-conformities.",
    ]
    for ln in paras:
        if ln.startswith("2.") or ln.startswith("3."):
            y += 14
            d.text((64, y), ln, fill="#0f172a", font=f_h)
            y += 46
        else:
            d.text((64, y), ln, fill="#334155", font=f_b)
            y += 38

    d.line([64, 1650, PAGE_W - 64, 1650], fill="#cbd5e1", width=2)
    d.text((64, 1672), "Confidential — For Benchmark & Evaluation Use | Acme India FY25", fill="#64748b", font=_load_font(17))
    text = "\n".join(
        [
            "Acme India Technologies FY25 Annual Report Executive Summary",
            "Consolidated revenue Rs 1680 Cr in FY25, 19.2% YoY growth.",
            "Manual underwriting turnaround reduced from 48 hours to 3.4 hours.",
            "Scope 2 carbon intensity reduction target is 28% vs FY22 baseline by March 2027.",
            "Renewable energy powers 64% of Bengaluru and Pune inference clusters.",
            "SOC 2 Type II and ISO-27001 audits completed with zero critical non-conformities.",
        ]
    )
    return img, text


def _render_acme_page2() -> Tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "#ffffff")
    d = ImageDraw.Draw(img)
    _draw_header(d, "Regional Revenue & EBITDA Breakdown", "FY24 vs FY25 Audited Segment Table (Merged Headers)", "PAGE 2 / 4")

    f_h = _load_font(26, bold=True)
    f_th = _load_font(19, bold=True)
    f_td = _load_font(19)
    d.text((64, 180), "Table 2.1 — Regional Operating Performance (INR Crores)", fill="#0f172a", font=f_h)

    x0, y0 = 64, 250
    col_w = [180, 170, 170, 180, 180, 192]  # sum = 1072
    total_w = sum(col_w)
    row_h = 74

    # Merged header row 1 (colspan demo)
    d.rectangle([x0, y0, x0 + col_w[0], y0 + row_h * 2], fill="#1e293b", outline="#94a3b8", width=2)
    d.text((x0 + 34, y0 + 58), "Region", fill="white", font=f_th)

    rev_x = x0 + col_w[0]
    rev_w = col_w[1] + col_w[2] + col_w[3]
    d.rectangle([rev_x, y0, rev_x + rev_w, y0 + row_h], fill="#1d4ed8", outline="#94a3b8", width=2)
    d.text((rev_x + 120, y0 + 24), "Net Revenue (INR Cr)", fill="white", font=f_th)

    eb_x = rev_x + rev_w
    eb_w = col_w[4] + col_w[5]
    d.rectangle([eb_x, y0, eb_x + eb_w, y0 + row_h], fill="#0f766e", outline="#94a3b8", width=2)
    d.text((eb_x + 95, y0 + 24), "Profitability", fill="white", font=f_th)

    # Header row 2
    sub_headers = ["FY24", "FY25", "YoY Growth", "EBITDA (Cr)", "EBITDA Margin"]
    cx = x0 + col_w[0]
    for i, sh in enumerate(sub_headers):
        d.rectangle([cx, y0 + row_h, cx + col_w[i + 1], y0 + row_h * 2], fill="#334155", outline="#94a3b8", width=2)
        d.text((cx + 18, y0 + row_h + 24), sh, fill="white", font=f_th)
        cx += col_w[i + 1]

    rows = [
        ["North Region", "412", "513", "+24.6%", "89.2", "17.4%"],
        ["South Region", "495", "562", "+13.5%", "109.0", "19.4%"],
        ["West Region", "338", "396", "+17.2%", "64.1", "16.2%"],
        ["East Region", "164", "209", "+27.4%", "31.8", "15.2%"],
        ["Total", "1,409", "1,680", "+19.2%", "294.1", "17.5%"],
    ]
    ry = y0 + row_h * 2
    for r_idx, row in enumerate(rows):
        bg = "#e2e8f0" if r_idx == len(rows) - 1 else ("#f8fafc" if r_idx % 2 == 0 else "#ffffff")
        cx = x0
        for c_idx, val in enumerate(row):
            d.rectangle([cx, ry, cx + col_w[c_idx], ry + row_h], fill=bg, outline="#94a3b8", width=2)
            font = f_th if r_idx == len(rows) - 1 or c_idx == 0 else f_td
            d.text((cx + 18, ry + 24), val, fill="#0f172a", font=font)
            cx += col_w[c_idx]
        ry += row_h

    # Footnote prose block below table
    fy = ry + 60
    d.text((64, fy), "Key Analytical Notes:", fill="#0f172a", font=f_h)
    fy += 46
    notes = [
        "- North Region achieved 24.6% net revenue growth due to BFSI AI contracts.",
        "- South Region maintained the highest EBITDA margin at 19.4% (INR 109.0 Cr).",
        "- East Region grew fastest in percentage terms (+27.4%) from a smaller base.",
        "- All regional values reconcile to the audited FY25 consolidated statement.",
    ]
    for n in notes:
        d.text((64, fy), n, fill="#334155", font=_load_font(21))
        fy += 40

    d.line([64, 1650, PAGE_W - 64, 1650], fill="#cbd5e1", width=2)
    d.text((64, 1672), "Table formatted with merged headers (colspan/rowspan) | Acme India FY25", fill="#64748b", font=_load_font(17))

    text = "\n".join(
        [
            "Table 2.1 Regional Operating Performance INR Crores",
            "Region FY24 FY25 YoY Growth EBITDA Margin",
            "North Region 412 513 +24.6% 89.2 17.4%",
            "South Region 495 562 +13.5% 109.0 19.4%",
            "West Region 338 396 +17.2% 64.1 16.2%",
            "East Region 164 209 +27.4% 31.8 15.2%",
            "Total 1409 1680 +19.2% 294.1 17.5%",
        ]
    )
    return img, text


def _render_acme_page3() -> Tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "#ffffff")
    d = ImageDraw.Draw(img)
    _draw_header(d, "Quarterly Cloud Margin & Audit Seal", "Visual Performance Chart (Vision-Verified QA Target)", "PAGE 3 / 4")

    f_h = _load_font(26, bold=True)
    f_l = _load_font(20)
    d.text((64, 185), "Figure 3.1 — FY25 Quarterly Enterprise Cloud Margin (%)", fill="#0f172a", font=f_h)

    # Chart box
    chart_x1, chart_y1, chart_x2, chart_y2 = 90, 270, 1140, 870
    d.rectangle([chart_x1, chart_y1, chart_x2, chart_y2], fill="#f8fafc", outline="#cbd5e1", width=3)

    # Horizontal grid lines
    for pct in [0, 10, 20, 30, 40]:
        gy = chart_y2 - 80 - int((pct / 40.0) * 440)
        d.line([chart_x1 + 80, gy, chart_x2 - 50, gy], fill="#e2e8f0", width=2)
        d.text((chart_x1 + 25, gy - 12), f"{pct}%", fill="#475569", font=_load_font(18))

    bars = [
        ("Q1 FY25", 22.4, "#3b82f6"),
        ("Q2 FY25", 25.1, "#2563eb"),
        ("Q3 FY25", 28.6, "#1d4ed8"),
        ("Q4 FY25", 31.8, "#0f766e"),
    ]
    bx = chart_x1 + 150
    for label, val, color in bars:
        bar_h = int((val / 40.0) * 440)
        by = chart_y2 - 80 - bar_h
        d.rectangle([bx, by, bx + 130, chart_y2 - 80], fill=color, outline="#0f172a", width=2)
        d.text((bx + 28, by - 36), f"{val:.1f}%", fill="#0f172a", font=_load_font(22, bold=True))
        d.text((bx + 22, chart_y2 - 62), label, fill="#334155", font=_load_font(20, bold=True))
        bx += 210

    # Visual callout banner inside figure
    d.rounded_rectangle([140, 910, 1100, 1015], radius=12, fill="#ecfeff", outline="#0891b2", width=3)
    d.text(
        (170, 935),
        "CHART CALLOUT: Q4 Enterprise Margin peaked at 31.8% after adaptive GPU routing",
        fill="#155e75",
        font=_load_font(21, bold=True),
    )
    d.text(
        (170, 968),
        "cut per-page inference cost by 22% across multi-document workloads.",
        fill="#155e75",
        font=_load_font(20),
    )

    # Audit stamp on lower right (visual stamp verification!)
    d.text((64, 1120), "Audit Attestation & Certification:", fill="#0f172a", font=f_h)
    d.text((64, 1175), "Independent controls verification completed for Q4 FY25.", fill="#334155", font=f_l)
    d.text((64, 1215), "Refer to the circular compliance seal for official certificate code.", fill="#334155", font=f_l)

    cx, cy, r = 930, 1260, 130
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline="#b91c1c", width=8)
    d.ellipse([cx - r + 14, cy - r + 14, cx + r - 14, cy + r - 14], outline="#b91c1c", width=3)
    d.text((cx - 82, cy - 42), "ISO-27001", fill="#b91c1c", font=_load_font(28, bold=True))
    d.text((cx - 72, cy - 4), "APPROVED", fill="#b91c1c", font=_load_font(25, bold=True))
    d.text((cx - 84, cy + 32), "SEAL: IND-2025-Q4", fill="#b91c1c", font=_load_font(18, bold=True))

    d.line([64, 1650, PAGE_W - 64, 1650], fill="#cbd5e1", width=2)
    d.text((64, 1672), "Figure & Stamp Page | Retrieve-in-Text, Answer-in-Vision benchmark", fill="#64748b", font=_load_font(17))
    text = (
        "Figure 3.1 FY25 Quarterly Enterprise Cloud Margin. "
        "Audit Attestation and Certification completed for Q4 FY25."
    )
    return img, text


def _render_acme_page4_blurred() -> Tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "#f8fafc")
    d = ImageDraw.Draw(img)
    _draw_header(d, "Legacy Tax Settlement Annexure (Scan)", "Archived Historical Attachment — Low Resolution", "PAGE 4 / 4")

    # Render an annexure region then heavily blur it to simulate degraded scan!
    annex = Image.new("RGB", (1080, 900), "#f1f5f9")
    ad = ImageDraw.Draw(annex)
    ad.rectangle([10, 10, 1070, 890], outline="#475569", width=3)
    ad.text((40, 40), "HISTORICAL TAX SETTLEMENT SCHEDULE (FY2018-19)", fill="#334155", font=_load_font(28, bold=True))
    for i in range(6):
        yy = 120 + i * 95
        ad.line([40, yy, 1040, yy], fill="#64748b", width=2)
        ad.text((60, yy + 25), f"Tribunal Ref TS-2018-0{i+1}   |   Assessed Dues: Rs {12 + i*3}.4 Cr   |   Final", fill="#334155", font=_load_font(24))
    ad.text((60, 740), "Final Settlement Waiver Code: TS-WAIVER-2019-991", fill="#1e293b", font=_load_font(26, bold=True))
    blurred = annex.filter(ImageFilter.GaussianBlur(radius=14))
    img.paste(blurred, (80, 260))

    d.rounded_rectangle([80, 1220, 1160, 1340], radius=10, fill="#fef2f2", outline="#dc2626", width=3)
    d.text((115, 1248), "NOTE: Original paper archive scan exhibits heavy motion blur / ink bleed.", fill="#991b1b", font=_load_font(22, bold=True))
    d.text((115, 1284), "Automated systems MUST abstain rather than guess settlement numbers.", fill="#991b1b", font=_load_font(20))

    d.line([64, 1650, PAGE_W - 64, 1650], fill="#cbd5e1", width=2)
    d.text((64, 1672), "Scanned Annexure | Three-Way Abstention Benchmark (Illegible)", fill="#64748b", font=_load_font(17))
    text = "Legacy Tax Settlement Annexure FY2018-19 Tribunal Waiver Schedule"
    return img, text


def _render_invoice_page1() -> Tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "#ffffff")
    d = ImageDraw.Draw(img)
    _draw_header(d, "TAX INVOICE — Vertex Cloud Infra Pvt. Ltd.", "Key-Value Form Sheet (Routes to JSON + Privacy Redaction)", "PAGE 1 / 2")

    f_h = _load_font(24, bold=True)
    f_l = _load_font(20)
    f_b = _load_font(20, bold=True)

    # Key-value metadata boxes
    d.rectangle([64, 180, 600, 520], fill="#f8fafc", outline="#475569", width=2)
    d.text((88, 200), "INVOICE DETAILS", fill="#1d4ed8", font=f_h)
    left_kv = [
        ("Invoice No", "INV-2025-884"),
        ("Invoice Date", "15 Apr 2025"),
        ("Due Date", "15 May 2025"),
        ("PO Number", "PO-ACME-4412"),
        ("GSTIN", "27AABCV4512K1Z5"),
        ("Payment Terms", "Net 30 Days"),
    ]
    y = 250
    for k, v in left_kv:
        d.text((88, y), f"{k}:", fill="#475569", font=f_l)
        d.text((280, y), v, fill="#0f172a", font=f_b)
        y += 40

    d.rectangle([640, 180, 1176, 520], fill="#fff7ed", outline="#c2410c", width=2)
    d.text((664, 200), "BILL TO / CONTACT (CONTAINS PII)", fill="#c2410c", font=f_h)
    right_kv = [
        ("Contact Person", "Rohan Kulkarni"),
        ("Phone", "+91 98201 44567"),
        ("Email", "rohan.kulkarni@example-vendor.in"),
        ("PAN", "ABCDE1234F"),
        ("Address", "42 MG Road, Indiranagar,"),
        ("City", "Bengaluru 560038"),
    ]
    y = 250
    for k, v in right_kv:
        d.text((664, y), f"{k}:", fill="#7c2d12", font=f_l)
        d.text((830, y), v, fill="#0f172a", font=_load_font(18, bold=True))
        y += 40

    # Line items table
    ty = 590
    d.text((64, ty), "LINE ITEMS", fill="#0f172a", font=f_h)
    ty += 46
    cols = [64, 580, 740, 940, 1176]
    headers = ["Description", "Qty", "Unit Price (INR)", "Amount (INR)"]
    d.rectangle([cols[0], ty, cols[-1], ty + 56], fill="#1e293b", outline="#475569", width=2)
    for i, h in enumerate(headers):
        d.text((cols[i] + 16, ty + 16), h, fill="white", font=f_b)
    ty += 56
    items = [
        ("Dedicated H100 OCR 3.0 Cluster (Apr)", "2", "4,50,000", "9,00,000"),
        ("Multilingual Embedding & Index Hosting", "1", "2,40,000", "2,40,000"),
        ("24x7 Enterprise SLA Support", "1", "1,16,356", "1,16,356"),
    ]
    for desc, qty, price, amt in items:
        d.rectangle([cols[0], ty, cols[-1], ty + 58], fill="#ffffff", outline="#94a3b8", width=2)
        d.text((cols[0] + 16, ty + 17), desc, fill="#0f172a", font=f_l)
        d.text((cols[1] + 24, ty + 17), qty, fill="#0f172a", font=f_l)
        d.text((cols[2] + 16, ty + 17), price, fill="#0f172a", font=f_l)
        d.text((cols[3] + 16, ty + 17), amt, fill="#0f172a", font=f_b)
        ty += 58

    # Totals summary
    ty += 40
    d.rectangle([700, ty, 1176, ty + 185], fill="#f1f5f9", outline="#334155", width=2)
    totals = [
        ("Subtotal", "Rs 12,56,356"),
        ("GST (18%)", "Rs 2,26,144"),
        ("Total Amount Due", "Rs 14,82,500"),
    ]
    for idx, (k, v) in enumerate(totals):
        yy = ty + 20 + idx * 52
        col = "#1d4ed8" if idx == 2 else "#334155"
        font = _load_font(23, bold=True) if idx == 2 else f_l
        d.text((725, yy), f"{k}:", fill=col, font=font)
        d.text((960, yy), v, fill=col, font=font)

    d.line([64, 1650, PAGE_W - 64, 1650], fill="#cbd5e1", width=2)
    d.text((64, 1672), "Tax Invoice INV-2025-884 | Privacy-at-the-Source Demo Document", fill="#64748b", font=_load_font(17))
    text = (
        "Tax Invoice INV-2025-884 GSTIN 27AABCV4512K1Z5 Due Date 15 May 2025 "
        "Total Amount Due Rs 14,82,500 Contact Person: Rohan Kulkarni "
        "Phone: +91 98201 44567 Email: rohan.kulkarni@example-vendor.in PAN: ABCDE1234F "
        "Address: 42 MG Road, Indiranagar, Bengaluru 560038"
    )
    return img, text


def _render_invoice_page2_partly_blurred() -> Tuple[Image.Image, str]:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "#ffffff")
    d = ImageDraw.Draw(img)
    _draw_header(d, "Delivery & Receipt Acknowledgment", "Hardware Handover Sheet — Partly Blurred Seal", "PAGE 2 / 2")

    f_h = _load_font(26, bold=True)
    d.text((64, 200), "Delivery Checklist — Reference INV-2025-884", fill="#0f172a", font=f_h)
    d.text((64, 270), "Shipment Status: Delivered to Bengaluru Data Center Bay-4", fill="#334155", font=_load_font(22))
    d.text((64, 320), "Received Date: 18 Apr 2025", fill="#334155", font=_load_font(22))

    # Blurred courier acknowledgment block
    seal_box = Image.new("RGB", (980, 380), "#f8fafc")
    sd = ImageDraw.Draw(seal_box)
    sd.rectangle([6, 6, 974, 374], outline="#64748b", width=3)
    sd.text((40, 40), "COURIER ACKNOWLEDGMENT & HANDOVER SEAL", fill="#0f172a", font=_load_font(26, bold=True))
    sd.text((40, 120), "Courier Seal Reference ID: CR-BLR-88421-X9", fill="#334155", font=_load_font(28, bold=True))
    sd.text((40, 200), "Gate Pass Security Stamp: GP-2025-0418", fill="#334155", font=_load_font(24))
    blurred_seal = seal_box.filter(ImageFilter.GaussianBlur(radius=9))
    img.paste(blurred_seal, (110, 460))

    d.text((110, 880), "Notice: Courier seal region is smeared/partly blurred on physical carbon copy.", fill="#9a3412", font=_load_font(21, bold=True))
    d.line([64, 1650, PAGE_W - 64, 1650], fill="#cbd5e1", width=2)
    d.text((64, 1672), "Delivery Receipt | Partly Blurred Legibility Test", fill="#64748b", font=_load_font(17))
    text = "Delivery Receipt Acknowledgment INV-2025-884 Bengaluru Data Center Bay-4 Courier Seal Reference"
    return img, text


def generate_all_sample_data(
    sample_docs_dir: str | Path = "data/sample_docs",
    eval_sets_dir: str | Path = "data/eval_sets",
) -> Dict[str, str]:
    docs_dir = Path(sample_docs_dir)
    eval_dir = Path(eval_sets_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Acme India FY25 Report (4 pages)
    acme_pages = [
        _render_acme_page1(),
        _render_acme_page2(),
        _render_acme_page3(),
        _render_acme_page4_blurred(),
    ]
    acme_pdf = write_pdf_from_images(acme_pages, docs_dir / "Acme_India_FY25_Report.pdf")

    acme_meta = {
        "doc_id": "Acme_India_FY25_Report",
        "pages": [
            {
                "page_number": 1,
                "dominant_type": "prose",
                "text_hint": "Executive summary strategic highlights carbon intensity sustainability governance policy",
                "baseline_text": (
                    "Acme India Technologies FY25 Annual Report. "
                    "Consolidated revenue Rs 1,680 Cr in FY25 (+19.2% YoY). "
                    "Underwriting turnaround improved from 48 hours to 3.4 hours. "
                    "Scope 2 carbon intensity reduction target is 28% relative to FY22 baseline by March 2027. "
                    "Renewable energy powers 64% of Bengaluru and Pune inference clusters."
                ),
                "blocks": [
                    {
                        "block_type": "prose",
                        "legibility_status": "clear",
                        "summary": "Executive summary: FY25 consolidated revenue Rs 1,680 Cr (+19.2% YoY), 28% Scope 2 carbon intensity reduction target vs FY22 baseline, 64% renewable energy.",
                        "markdown": (
                            "# Strategic Highlights (FY25)\n\n"
                            "- Consolidated revenue reached **Rs 1,680 Cr** (+19.2% YoY).\n"
                            "- Manual underwriting turnaround dropped from **48 hours** to **3.4 hours**.\n"
                            "- **Carbon Target:** Reduce Scope 2 carbon intensity by **28%** vs FY22 baseline by March 2027.\n"
                            "- Renewable energy powers **64%** of Bengaluru and Pune inference clusters.\n"
                            "- Governance: Annual SOC 2 Type II and ISO-27001 audits passed with zero critical non-conformities."
                        ),
                        "keywords": ["revenue", "carbon", "scope 2", "renewable", "turnaround", "iso-27001", "fy25"],
                    }
                ],
            },
            {
                "page_number": 2,
                "dominant_type": "table",
                "text_hint": "Table Region FY24 FY25 YoY Growth EBITDA Margin North South East West Revenue",
                # Classic OCR flattens headers and mixes rows slightly
                "baseline_text": (
                    "Table 2.1 Regional Performance "
                    "Region FY24 FY25 Growth EBITDA Margin "
                    "North 412 513 24.6 89.2 17.4 "
                    "South 495 562 13.5 109.0 19.4 "
                    "West 338 396 17.2 64.1 16.2 "
                    "East 164 209 27.4 31.8 15.2 "
                    "Total 1409 1680 19.2 294.1 17.5"
                ),
                "blocks": [
                    {
                        "block_type": "table",
                        "legibility_status": "clear",
                        "summary": "Table 2.1 Regional Revenue & EBITDA Breakdown (FY24 vs FY25): North Region +24.6% net revenue growth (Rs 513 Cr), South Region 19.4% EBITDA margin (Rs 109.0 Cr), East Region +27.4% growth, Total Rs 1,680 Cr (+19.2%).",
                        "html": (
                            "<table><thead>"
                            "<tr><th rowspan='2'>Region</th><th colspan='3'>Net Revenue (INR Cr)</th><th colspan='2'>Profitability</th></tr>"
                            "<tr><th>FY24</th><th>FY25</th><th>YoY Growth</th><th>EBITDA (Cr)</th><th>EBITDA Margin</th></tr>"
                            "</thead><tbody>"
                            "<tr><td>North Region</td><td>412</td><td>513</td><td>+24.6%</td><td>89.2</td><td>17.4%</td></tr>"
                            "<tr><td>South Region</td><td>495</td><td>562</td><td>+13.5%</td><td>109.0</td><td>19.4%</td></tr>"
                            "<tr><td>West Region</td><td>338</td><td>396</td><td>+17.2%</td><td>64.1</td><td>16.2%</td></tr>"
                            "<tr><td>East Region</td><td>164</td><td>209</td><td>+27.4%</td><td>31.8</td><td>15.2%</td></tr>"
                            "<tr><td>Total</td><td>1,409</td><td>1,680</td><td>+19.2%</td><td>294.1</td><td>17.5%</td></tr>"
                            "</tbody></table>"
                        ),
                        "markdown": (
                            "| Region | FY24 (Cr) | FY25 (Cr) | YoY Growth | EBITDA (Cr) | EBITDA Margin |\n"
                            "|---|---:|---:|---:|---:|---:|\n"
                            "| North Region | 412 | 513 | +24.6% | 89.2 | 17.4% |\n"
                            "| South Region | 495 | 562 | +13.5% | 109.0 | 19.4% |\n"
                            "| West Region | 338 | 396 | +17.2% | 64.1 | 16.2% |\n"
                            "| East Region | 164 | 209 | +27.4% | 31.8 | 15.2% |\n"
                            "| Total | 1,409 | 1,680 | +19.2% | 294.1 | 17.5% |"
                        ),
                        "keywords": ["north region", "south region", "east region", "west region", "revenue growth", "ebitda margin", "fy25", "24.6%", "19.4%"],
                        "bbox": [64, 240, 1140, 860],
                    },
                    {
                        "block_type": "prose",
                        "legibility_status": "clear",
                        "summary": "Analytical notes explaining North Region BFSI growth and South Region peak EBITDA margin.",
                        "markdown": (
                            "- North Region achieved **+24.6%** net revenue growth due to BFSI AI contracts.\n"
                            "- South Region maintained the highest EBITDA margin at **19.4%** (INR 109.0 Cr).\n"
                            "- East Region grew fastest in percentage terms (**+27.4%**)."
                        ),
                        "keywords": ["north region", "south region", "east region", "ebitda", "margin"],
                        "bbox": [64, 900, 1140, 1220],
                    },
                ],
            },
            {
                "page_number": 3,
                "dominant_type": "chart",
                "text_hint": "Figure 3.1 Quarterly Enterprise Cloud Margin Q1 Q2 Q3 Q4 ISO-27001 audit seal stamp",
                # Classic OCR misses numbers drawn inside bar charts and red circular stamps!
                "baseline_text": (
                    "Figure 3.1 FY25 Quarterly Enterprise Cloud Margin. "
                    "Audit Attestation and Certification completed for Q4 FY25."
                ),
                "blocks": [
                    {
                        "block_type": "chart",
                        "legibility_status": "clear",
                        "summary": "Bar chart of FY25 quarterly enterprise cloud margin: Q1 22.4%, Q2 25.1%, Q3 28.6%, Q4 31.8% peak after adaptive GPU routing cut inference cost by 22%.",
                        "markdown": (
                            "### Figure 3.1 — FY25 Quarterly Enterprise Cloud Margin (%)\n"
                            "- Q1 FY25: 22.4%\n"
                            "- Q2 FY25: 25.1%\n"
                            "- Q3 FY25: 28.6%\n"
                            "- Q4 FY25: 31.8%"
                        ),
                        "chart_callout_note": "CHART CALLOUT: Q4 Enterprise Margin peaked at 31.8% after adaptive GPU routing cut per-page inference cost by 22%.",
                        "visual_qa_fact": "Q4 Enterprise Margin peaked at 31.8% after adaptive GPU routing cut per-page inference cost by 22%.",
                        "vision_only_fact": True,
                        "keywords": ["cloud margin", "q4", "fy25", "31.8%", "22%", "gpu routing"],
                        "bbox": [85, 260, 1145, 1020],
                    },
                    {
                        "block_type": "stamp",
                        "legibility_status": "clear",
                        "summary": "ISO-27001 APPROVED circular audit compliance seal code IND-2025-Q4.",
                        "markdown": "Audit Attestation: Independent controls verification completed for Q4 FY25.",
                        "chart_callout_note": "Circular Red Audit Seal reads: ISO-27001 APPROVED | SEAL: IND-2025-Q4.",
                        "visual_qa_fact": "The ISO-27001 approved circular compliance seal code is IND-2025-Q4.",
                        "vision_only_fact": True,
                        "keywords": ["iso-27001", "seal", "stamp", "certificate code", "ind-2025-q4"],
                        "bbox": [780, 1120, 1080, 1410],
                    },
                ],
            },
            {
                "page_number": 4,
                "dominant_type": "table",
                "text_hint": "Legacy tax settlement annexure FY2018-19 tribunal waiver schedule",
                # Classic OCR hallucinates gibberish instead of abstaining!
                "baseline_text": (
                    "HISTORICAL TAX SETTLEMENT TS-2018-01 Assessed Dues Rs 1?.4 Cr Final Settlement Waiver Code TS-WAIV3R-2019-??1"
                ),
                "blocks": [
                    {
                        "block_type": "table",
                        "legibility_status": "illegible",
                        "summary": "Blurred historical tax settlement schedule (FY2018-19) with illegible tribunal reference numbers and waiver code.",
                        "markdown": "[ILLEGIBLE] Legacy Tax Settlement Schedule (FY2018-19). Tribunal settlement waiver code and assessed dues cannot be read reliably.",
                        "html": "<table><tr><th>Item</th><th>Status</th></tr><tr><td>Tax Settlement Waiver Code</td><td>[ILLEGIBLE]</td></tr></table>",
                        "keywords": ["tax settlement", "waiver code", "fy2018-19", "tribunal", "annexure"],
                        "bbox": [80, 260, 1160, 1160],
                    }
                ],
            },
        ],
    }
    (docs_dir / "Acme_India_FY25_Report.meta.json").write_text(
        json.dumps(acme_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Vendor Tax Invoice 2025 (2 pages — JSON + Privacy PII + partly blurred seal)
    inv_pages = [_render_invoice_page1(), _render_invoice_page2_partly_blurred()]
    inv_pdf = write_pdf_from_images(inv_pages, docs_dir / "Vendor_Tax_Invoice_2025.pdf")

    inv_meta = {
        "doc_id": "Vendor_Tax_Invoice_2025",
        "pages": [
            {
                "page_number": 1,
                "dominant_type": "form",
                "text_hint": "Tax Invoice INV-2025-884 GSTIN Bill To Due Date Subtotal Amount Due Authorized Contact",
                "baseline_text": (
                    "TAX INVOICE INV-2025-884 Due Date 15 May 2025 GSTIN 27AABCV4512K1Z5 "
                    "Contact Person: Rohan Kulkarni Phone: +91 98201 44567 Email: rohan.kulkarni@example-vendor.in "
                    "PAN: ABCDE1234F Address: 42 MG Road, Indiranagar, Bengaluru 560038 "
                    "Subtotal Rs 12,56,356 GST 18% Rs 2,26,144 Total Amount Due Rs 14,82,500"
                ),
                "blocks": [
                    {
                        "block_type": "form",
                        "legibility_status": "clear",
                        "summary": "Tax Invoice INV-2025-884 from Vertex Cloud Infra Pvt. Ltd., GSTIN 27AABCV4512K1Z5, Due Date 15 May 2025, Total Amount Due Rs 14,82,500 (Subtotal Rs 12,56,356 + 18% GST Rs 2,26,144).",
                        "json_payload": {
                            "document_type": "tax_invoice",
                            "legibility_status": "clear",
                            "fields": {
                                "Invoice No": "INV-2025-884",
                                "Invoice Date": "15 Apr 2025",
                                "Due Date": "15 May 2025",
                                "PO Number": "PO-ACME-4412",
                                "GSTIN": "27AABCV4512K1Z5",
                                "Contact Person": "Rohan Kulkarni",
                                "Phone": "+91 98201 44567",
                                "Email": "rohan.kulkarni@example-vendor.in",
                                "PAN": "ABCDE1234F",
                                "Address": "42 MG Road, Indiranagar, Bengaluru 560038",
                                "Subtotal": "Rs 12,56,356",
                                "GST (18%)": "Rs 2,26,144",
                                "Total Amount Due": "Rs 14,82,500",
                            },
                            "line_items": [
                                {"description": "Dedicated H100 OCR 3.0 Cluster (Apr)", "qty": 2, "unit_price": "4,50,000", "amount": "9,00,000"},
                                {"description": "Multilingual Embedding & Index Hosting", "qty": 1, "unit_price": "2,40,000", "amount": "2,40,000"},
                                {"description": "24x7 Enterprise SLA Support", "qty": 1, "unit_price": "1,16,356", "amount": "1,16,356"},
                            ],
                        },
                        "markdown": (
                            "- Invoice No: INV-2025-884\n"
                            "- Due Date: 15 May 2025\n"
                            "- GSTIN: 27AABCV4512K1Z5\n"
                            "- Contact Person: Rohan Kulkarni\n"
                            "- Phone: +91 98201 44567\n"
                            "- Email: rohan.kulkarni@example-vendor.in\n"
                            "- PAN: ABCDE1234F\n"
                            "- Address: 42 MG Road, Indiranagar, Bengaluru 560038\n"
                            "- Total Amount Due: Rs 14,82,500"
                        ),
                        "keywords": ["invoice", "inv-2025-884", "total amount due", "14,82,500", "gstin", "due date", "15 may 2025"],
                        "bbox": [64, 180, 1176, 1140],
                    }
                ],
            },
            {
                "page_number": 2,
                "dominant_type": "stamp",
                "text_hint": "Delivery receipt acknowledgment INV-2025-884 courier seal reference",
                "baseline_text": (
                    "Delivery Receipt INV-2025-884 Courier Seal Reference ID CR-BLR-8842?-X?"
                ),
                "blocks": [
                    {
                        "block_type": "stamp",
                        "legibility_status": "partly_blurred",
                        "summary": "Delivery acknowledgment for INV-2025-884 with partly blurred courier seal reference ID.",
                        "markdown": "Courier Seal Reference ID: [ILLEGIBLE] (partly blurred carbon copy).",
                        "keywords": ["courier seal", "delivery receipt", "reference id", "gate pass", "inv-2025-884"],
                        "bbox": [110, 460, 1090, 840],
                    }
                ],
            },
        ],
    }
    (docs_dir / "Vendor_Tax_Invoice_2025.meta.json").write_text(
        json.dumps(inv_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Evaluation JSONL Set (16 items covering EVERY axis & feature)
    eval_items = [
        # Prose
        {
            "query_id": "en_prose_1",
            "question": "What is Acme India's Scope 2 carbon intensity reduction target?",
            "language": "en",
            "expected_answer": "28%",
            "answer_aliases": ["28%", "28% relative to FY22 baseline"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 1,
            "category": "prose",
            "requires_vision": False,
        },
        {
            "query_id": "en_prose_2",
            "question": "How much did manual underwriting turnaround improve in FY25?",
            "language": "en",
            "expected_answer": "3.4 hours",
            "answer_aliases": ["48 hours to 3.4 hours", "3.4 hours"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 1,
            "category": "prose",
            "requires_vision": False,
        },
        # Complex HTML table (merged headers)
        {
            "query_id": "en_table_1",
            "question": "What was the FY25 net revenue growth for North Region?",
            "language": "en",
            "expected_answer": "24.6%",
            "answer_aliases": ["+24.6%", "24.6%"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 2,
            "category": "table",
            "requires_vision": False,
        },
        {
            "query_id": "en_table_2",
            "question": "What was South Region's EBITDA margin in FY25?",
            "language": "en",
            "expected_answer": "19.4%",
            "answer_aliases": ["19.4%", "109.0"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 2,
            "category": "table",
            "requires_vision": False,
        },
        {
            "query_id": "en_table_3",
            "question": "Which region grew fastest in percentage terms in FY25?",
            "language": "en",
            "expected_answer": "East Region",
            "answer_aliases": ["East Region", "+27.4%", "27.4%"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 2,
            "category": "table",
            "requires_vision": False,
        },
        # Invoice JSON key-value
        {
            "query_id": "en_form_1",
            "question": "What is the Total Amount Due on invoice INV-2025-884?",
            "language": "en",
            "expected_answer": "14,82,500",
            "answer_aliases": ["Rs 14,82,500", "14,82,500"],
            "expected_status": "answered",
            "gold_doc_id": "Vendor_Tax_Invoice_2025",
            "gold_page": 1,
            "category": "form",
            "requires_vision": False,
        },
        {
            "query_id": "en_form_2",
            "question": "What is the GSTIN listed on invoice INV-2025-884?",
            "language": "en",
            "expected_answer": "27AABCV4512K1Z5",
            "answer_aliases": ["27AABCV4512K1Z5"],
            "expected_status": "answered",
            "gold_doc_id": "Vendor_Tax_Invoice_2025",
            "gold_page": 1,
            "category": "form",
            "requires_vision": False,
        },
        # Vision-verified chart & circular stamp
        {
            "query_id": "en_chart_1",
            "question": "What did Q4 FY25 enterprise cloud margin peak at in Figure 3.1?",
            "language": "en",
            "expected_answer": "31.8%",
            "answer_aliases": ["31.8%", "22%"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 3,
            "category": "chart",
            "requires_vision": True,
        },
        {
            "query_id": "en_stamp_1",
            "question": "What certificate code is printed inside the ISO-27001 approved circular compliance seal?",
            "language": "en",
            "expected_answer": "IND-2025-Q4",
            "answer_aliases": ["IND-2025-Q4"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 3,
            "category": "chart",
            "requires_vision": True,
        },
        # Cross-lingual Hindi queries on English docs
        {
            "query_id": "hi_table_1",
            "question": "उत्तर क्षेत्र के लिए FY25 में कुल राजस्व वृद्धि कितनी थी?",
            "language": "hi",
            "expected_answer": "24.6%",
            "answer_aliases": ["+24.6%", "24.6%", "North Region"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 2,
            "category": "cross_lingual",
            "requires_vision": False,
        },
        {
            "query_id": "hi_form_1",
            "question": "चालान संख्या INV-2025-884 की कुल राशि कितनी है?",
            "language": "hi",
            "expected_answer": "14,82,500",
            "answer_aliases": ["Rs 14,82,500", "14,82,500"],
            "expected_status": "answered",
            "gold_doc_id": "Vendor_Tax_Invoice_2025",
            "gold_page": 1,
            "category": "cross_lingual",
            "requires_vision": False,
        },
        {
            "query_id": "hi_table_2",
            "question": "दक्षिण क्षेत्र का FY25 में परिचालन लाभ मार्जिन कितना था?",
            "language": "hi",
            "expected_answer": "19.4%",
            "answer_aliases": ["19.4%", "South Region"],
            "expected_status": "answered",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 2,
            "category": "cross_lingual",
            "requires_vision": False,
        },
        # Unanswerable / Not Found
        {
            "query_id": "en_unans_1",
            "question": "What was the Chief Marketing Officer's annual bonus in Singapore for FY23?",
            "language": "en",
            "expected_answer": "Not found",
            "answer_aliases": ["not found"],
            "expected_status": "not_found",
            "gold_doc_id": None,
            "gold_page": None,
            "category": "unanswerable",
            "requires_vision": False,
        },
        {
            "query_id": "hi_unans_1",
            "question": "जापान कार्यालय में कर्मचारियों का औसत वेतन कितना है?",
            "language": "hi",
            "expected_answer": "Not found",
            "answer_aliases": ["not found"],
            "expected_status": "not_found",
            "gold_doc_id": None,
            "gold_page": None,
            "category": "unanswerable",
            "requires_vision": False,
        },
        # Illegible / Blurred (Three-Way Abstention!)
        {
            "query_id": "en_illeg_1",
            "question": "What is the exact tax settlement waiver code in the FY2018-19 legacy annexure?",
            "language": "en",
            "expected_answer": "Illegible — Needs Human Review",
            "answer_aliases": ["illegible"],
            "expected_status": "illegible",
            "gold_doc_id": "Acme_India_FY25_Report",
            "gold_page": 4,
            "category": "illegible",
            "requires_vision": False,
        },
        {
            "query_id": "en_illeg_2",
            "question": "What is the courier seal reference ID on the INV-2025-884 delivery receipt?",
            "language": "en",
            "expected_answer": "Illegible — Needs Human Review",
            "answer_aliases": ["illegible"],
            "expected_status": "illegible",
            "gold_doc_id": "Vendor_Tax_Invoice_2025",
            "gold_page": 2,
            "category": "illegible",
            "requires_vision": False,
        },
    ]

    eval_path = eval_dir / "patram_eval_set.jsonl"
    with eval_path.open("w", encoding="utf-8") as f:
        for item in eval_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "acme_pdf": str(acme_pdf),
        "invoice_pdf": str(inv_pdf),
        "eval_jsonl": str(eval_path),
    }


if __name__ == "__main__":
    print(json.dumps(generate_all_sample_data(), indent=2))
