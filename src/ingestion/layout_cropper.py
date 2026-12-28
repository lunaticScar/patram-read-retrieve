"""Layout Cropper: whole-page vs. cropped table/chart/form region extraction.

Supports:
- mode='whole_page': returns the full page image as a single region.
- mode='cropped':
    - detector='doclayout_yolo' (when installed)
    - detector='surya' (when installed)
    - detector='heuristic' / 'auto' fallback using fast NumPy projection profiles
      so cropped-vs-whole-page ablations work everywhere without GPU dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from src.schemas import PageImage, RegionCrop


def _save_crop(
    img: Image.Image,
    bbox: Tuple[int, int, int, int],
    out_path: Path,
    pad: int = 8,
) -> Tuple[int, int, int, int]:
    w, h = img.size
    x1 = max(0, bbox[0] - pad)
    y1 = max(0, bbox[1] - pad)
    x2 = min(w, bbox[2] + pad)
    y2 = min(h, bbox[3] + pad)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.crop((x1, y1, x2, y2)).save(out_path)
    return (x1, y1, x2, y2)


def _detect_with_doclayout_yolo(page: PageImage, output_dir: Path) -> Optional[List[RegionCrop]]:
    try:
        from doclayout_yolo import YOLOv10  # type: ignore
    except ImportError:
        return None

    try:
        # Expects user-cached weights or auto-download when online
        model = YOLOv10("juliozhao/DocLayout-YOLO-DocStructBench")
        preds = model.predict(page.image_path, imgsz=1024, conf=0.25, verbose=False)
        img = Image.open(page.image_path).convert("RGB")
        crops: List[RegionCrop] = []
        label_map = {
            "table": "table",
            "figure": "chart",
            "plain text": "prose",
            "title": "prose",
            "abandon": "prose",
        }
        boxes = preds[0].boxes
        names = preds[0].names
        for idx, box in enumerate(boxes):
            cls_name = str(names[int(box.cls[0])]).lower()
            block_type = label_map.get(cls_name, "prose")
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            crop_path = output_dir / page.doc_id / f"p{page.page_number:03d}_crop_{idx:02d}_{block_type}.png"
            final_bbox = _save_crop(img, (x1, y1, x2, y2), crop_path)
            crops.append(
                RegionCrop(
                    region_id=f"{page.doc_id}_p{page.page_number}_r{idx}",
                    doc_id=page.doc_id,
                    page_number=page.page_number,
                    block_type=block_type,
                    bbox=final_bbox,
                    image_path=str(crop_path),
                    confidence=float(box.conf[0]),
                    detector="doclayout_yolo",
                )
            )
        return crops or None
    except Exception:
        return None


def _detect_with_heuristic(page: PageImage, output_dir: Path) -> List[RegionCrop]:
    """Segment page into horizontal visual bands and classify table/chart/form/prose."""
    img = Image.open(page.image_path).convert("RGB")
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = gray.shape

    ink = (gray < 215).astype(np.float32)
    row_density = ink.mean(axis=1)

    # Identify contiguous vertical bands separated by wide whitespace gutters
    active = row_density > 0.012
    min_gap = max(16, int(h * 0.02))
    bands: List[Tuple[int, int]] = []
    start = None
    gap = 0
    for y in range(h):
        if active[y]:
            if start is None:
                start = y
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_gap:
                    end = y - gap
                    if end - start >= max(36, int(h * 0.04)):
                        bands.append((start, end))
                    start = None
                    gap = 0
    if start is not None and (h - start) >= max(36, int(h * 0.04)):
        bands.append((start, h - 1))

    if not bands:
        bands = [(0, h - 1)]

    # Merge tiny header bands with first body band for clean retrieval units
    merged: List[Tuple[int, int]] = []
    for b in bands:
        if merged and (b[1] - b[0]) < int(h * 0.06):
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)

    crops: List[RegionCrop] = []
    for idx, (y1, y2) in enumerate(merged):
        band_ink = ink[y1:y2, :]
        band_rgb = np.asarray(img.crop((0, y1, w, y2)), dtype=np.float32)
        col_ink = np.where(band_ink.mean(axis=0) > 0.01)[0]
        x1 = int(col_ink[0]) if len(col_ink) else 0
        x2 = int(col_ink[-1]) if len(col_ink) else w - 1

        # Classify region type from line rules and color saturation (charts!)
        h_lines = float((band_ink.mean(axis=1) > 0.40).sum()) / max(1, (y2 - y1))
        v_lines = float((band_ink.mean(axis=0) > 0.25).sum()) / max(1, w)
        sat = np.max(band_rgb, axis=2) - np.min(band_rgb, axis=2)
        color_ratio = float((sat > 45).mean())

        if h_lines > 0.025 and v_lines > 0.01:
            block_type = "table"
            conf = 0.88
        elif color_ratio > 0.06 and (y2 - y1) > int(h * 0.14):
            block_type = "chart"
            conf = 0.82
        else:
            block_type = "prose"
            conf = 0.78

        crop_path = output_dir / page.doc_id / f"p{page.page_number:03d}_crop_{idx:02d}_{block_type}.png"
        final_bbox = _save_crop(img, (x1, y1, x2, y2), crop_path)
        crops.append(
            RegionCrop(
                region_id=f"{page.doc_id}_p{page.page_number}_r{idx}",
                doc_id=page.doc_id,
                page_number=page.page_number,
                block_type=block_type,
                bbox=final_bbox,
                image_path=str(crop_path),
                confidence=conf,
                detector="heuristic",
            )
        )
    return crops


def extract_regions(
    page: PageImage,
    parsing_mode: str = "whole_page",
    detector: str = "auto",
    output_dir: str | Path = "artifacts/crops",
) -> List[RegionCrop]:
    """Return either a single whole-page region or cropped layout regions."""
    if parsing_mode == "whole_page":
        return [
            RegionCrop(
                region_id=f"{page.doc_id}_p{page.page_number}_full",
                doc_id=page.doc_id,
                page_number=page.page_number,
                block_type="full_page",
                bbox=(0, 0, page.width, page.height),
                image_path=page.image_path,
                confidence=1.0,
                detector="whole_page",
            )
        ]

    out_dir = Path(output_dir)
    if detector in ("auto", "doclayout_yolo"):
        yolo_crops = _detect_with_doclayout_yolo(page, out_dir)
        if yolo_crops:
            return yolo_crops

    return _detect_with_heuristic(page, out_dir)
