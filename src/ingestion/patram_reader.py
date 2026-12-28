"""Patram 1.5 (bharatgenai/Patram1.5-7B) wrapper.

Supports:
- OCR 3.0 structured output prompts for Markdown, HTML (rowspan/colspan), and JSON
- Native legibility tagging (`clear`, `partly_blurred`, `illegible`)
- Privacy-at-the-Source PII redaction (`privacy_mode=True`) *during page reading*
- Multi-image grounded QA (`answer_with_vision`) for Retrieve-in-Text, Answer-in-Vision
- Three execution backends:
    - `vllm` (high-throughput production GPU serving)
    - `transformers` (Hugging Face single-GPU / Colab inference)
    - `mock` (fast deterministic local simulation for 8GB RAM dev machines)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.ingestion.format_router import compute_sharpness_score, route_format
from src.ingestion.layout_cropper import extract_regions
from src.schemas import (
    LEGIBILITY_CLEAR,
    LEGIBILITY_ILLEGIBLE,
    LEGIBILITY_PARTLY_BLURRED,
    PageImage,
    ParsedBlock,
    ParsedPage,
    RegionCrop,
    count_tokens_approx,
    redact_pii,
)

# ---------------------------------------------------------------------------
# Promptable OCR 3.0 Templates (used verbatim in vLLM & Transformers modes)
# ---------------------------------------------------------------------------

_BASE_LEGIBILITY_CLAUSE = (
    "Assess the visual sharpness of every region you transcribe. "
    "Tag each block with `legibility_status` strictly as one of: "
    "`clear`, `partly_blurred`, or `illegible`. "
    "If text is smeared, low-contrast, or unreadable, NEVER hallucinate characters — "
    "set `legibility_status` to `illegible` (or `partly_blurred`) and write `[ILLEGIBLE]` "
    "for unreadable spans."
)

_PRIVACY_CLAUSE = (
    "PRIVACY-AT-THE-SOURCE REDACTION IS ENABLED. Before outputting any text, "
    "replace ALL personally identifiable information (personal names, phone numbers, "
    "emails, physical addresses, PAN/Aadhaar/government IDs) with "
    "[REDACTED_NAME], [REDACTED_PHONE], [REDACTED_EMAIL], [REDACTED_ADDRESS], or [REDACTED_GOV_ID]."
)


def build_ocr_prompt(
    output_format: str,
    privacy_mode: bool = False,
    block_type: str = "full_page",
) -> str:
    """Build Patram 1.5 OCR 3.0 extraction prompt."""
    format_instructions = {
        "markdown": (
            "Transcribe this document region into clean GitHub-Flavored Markdown. "
            "Preserve headings, bullet lists, and numeric values faithfully. "
            "For any chart/figure, add a concise `Chart Summary:` block."
        ),
        "html": (
            "Transcribe all tables and structured layout into semantic HTML "
            "using <table>, <thead>, <tbody>, <tr>, <th>, and <td>. "
            "Explicitly preserve merged headers using `rowspan` and `colspan` attributes. "
            "Do NOT flatten multi-level tables."
        ),
        "json": (
            "Extract this form/invoice/key-value sheet into strict, valid JSON with keys "
            "`document_type`, `fields` (flat key-value map), `line_items` (list of objects), "
            "and `legibility_status`. Preserve exact currency symbols and IDs."
        ),
    }
    parts = [
        "You are Patram 1.5 OCR 3.0 reading a document page image.",
        f"Target region type: {block_type}.",
        format_instructions.get(output_format, format_instructions["markdown"]),
        _BASE_LEGIBILITY_CLAUSE,
    ]
    if privacy_mode:
        parts.append(_PRIVACY_CLAUSE)
    parts.append(
        "Return a JSON envelope with keys: "
        '{"legibility_status": "...", "block_type": "...", "summary": "...", "content": "..."}.'
    )
    return "\n\n".join(parts)


def build_vision_qa_prompt(question: str, page_labels: List[str]) -> str:
    """Build multi-image grounded QA prompt for Retrieve-in-Text, Answer-in-Vision."""
    label_str = ", ".join(page_labels)
    return (
        f"You are Patram 1.5 answering a question directly from {len(page_labels)} "
        f"original document page images: {label_str}.\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "1. Answer ONLY from what is visibly legible in the provided images (charts, tables, stamps, forms, text).\n"
        "2. Cite every fact using exact format `[DocID, Page X]`.\n"
        "3. Three-Way Abstention:\n"
        "   - If the answer is clearly legible -> status = `answered`.\n"
        "   - If the requested information is NOT present in these pages -> status = `not_found` and answer = `Not found`.\n"
        "   - If the relevant field/section is visible on a page but blurred/unreadable -> status = `illegible` "
        "and answer = `Illegible — Needs Human Review`.\n"
        "4. Return JSON: {\"status\": \"...\", \"answer\": \"...\", \"citations\": [\"[Doc, Page X]\"], \"reasoning\": \"...\"}."
    )


class PatramReader:
    """Unified Patram 1.5 reader supporting mock, transformers, and vLLM backends."""

    def __init__(
        self,
        model_id: str = "bharatgenai/Patram1.5-7B",
        backend: str = "mock",
        dtype: str = "bfloat16",
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        blur_threshold_partly: float = 120.0,
        blur_threshold_illegible: float = 45.0,
    ) -> None:
        self.model_id = model_id
        self.backend = backend
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.blur_threshold_partly = blur_threshold_partly
        self.blur_threshold_illegible = blur_threshold_illegible
        self._hf_model = None
        self._hf_processor = None
        self._vllm_engine = None

        if backend == "auto":
            self.backend = self._detect_backend()

    @staticmethod
    def _detect_backend() -> str:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                try:
                    import vllm  # type: ignore  # noqa: F401

                    return "vllm"
                except ImportError:
                    return "transformers"
        except ImportError:
            pass
        return "mock"

    def _ensure_transformers(self) -> None:
        if self._hf_model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoProcessor  # type: ignore

        try:
            from transformers import AutoModelForImageTextToText as _VisionModelCls  # type: ignore
        except ImportError:
            from transformers import AutoModelForVision2Seq as _VisionModelCls  # type: ignore

        torch_dtype = getattr(torch, self.dtype, torch.bfloat16)
        self._hf_processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": "auto",
            "trust_remote_code": True,
        }
        # Reserve extra headroom on GPU 0 (where vision encoder + input tensors run) on multi-T4 setups
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            load_kwargs["max_memory"] = {
                0: "9GiB",
                **{i: "13GiB" for i in range(1, torch.cuda.device_count())},
            }
        self._hf_model = _VisionModelCls.from_pretrained(self.model_id, **load_kwargs)

    def _ensure_vllm(self) -> None:
        if self._vllm_engine is not None:
            return
        from vllm import LLM  # type: ignore

        self._vllm_engine = LLM(
            model=self.model_id,
            max_model_len=32768,
            limit_mm_per_prompt={"image": 4},
            dtype=self.dtype,
            trust_remote_code=True,
        )

    def _infer_images_production(self, image_paths: List[str], prompt: str) -> str:
        """Run multi-image inference through vLLM or Hugging Face Transformers."""
        from PIL import Image

        pil_images = [Image.open(p).convert("RGB") for p in image_paths]

        if self.backend == "vllm":
            from vllm import SamplingParams  # type: ignore

            self._ensure_vllm()
            sampling = SamplingParams(temperature=self.temperature, max_tokens=self.max_new_tokens)
            placeholders = "\n".join("<image>" for _ in pil_images)
            request = {
                "prompt": f"{placeholders}\n{prompt}",
                "multi_modal_data": {"image": pil_images if len(pil_images) > 1 else pil_images[0]},
            }
            outputs = self._vllm_engine.generate([request], sampling)
            return outputs[0].outputs[0].text.strip()

        if self.backend == "transformers":
            import torch  # type: ignore

            self._ensure_transformers()
            # Cap resolution slightly for multi-image vision calls to avoid VRAM spikes on T4
            max_side = 1024 if len(pil_images) >= 2 else 1280
            resized: List[Any] = []
            for img in pil_images:
                if max(img.size) > max_side:
                    scale = max_side / max(img.size)
                    img = img.resize((int(img.width * scale), int(img.height * scale)))
                resized.append(img)
            pil_images = resized

            content = [{"type": "image", "image": img} for img in pil_images]
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            try:
                text_prompt = self._hf_processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self._hf_processor(
                    text=[text_prompt], images=pil_images, return_tensors="pt", padding=True
                )
            except Exception:
                # Fallback for processors whose chat template expects inline image objects
                inputs = self._hf_processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            # Support both single-GPU and device_map="auto" multi-GPU (e.g. Kaggle T4 x2)
            target_device = getattr(self._hf_model, "device", None)
            if target_device is None or str(target_device) == "meta":
                target_device = next(self._hf_model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in inputs.items() if hasattr(v, "to")}
            with torch.inference_mode():
                gen_ids = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0,
                )
            trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
            out_text = self._hf_processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            del inputs, gen_ids, trimmed
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return out_text

        raise ValueError(f"Unsupported production backend: {self.backend}")

    def _assess_legibility_from_image(self, image_path: str, meta_hint: Optional[str] = None) -> str:
        if meta_hint in (LEGIBILITY_CLEAR, LEGIBILITY_PARTLY_BLURRED, LEGIBILITY_ILLEGIBLE):
            return meta_hint
        sharpness = compute_sharpness_score(image_path)
        if sharpness < self.blur_threshold_illegible:
            return LEGIBILITY_ILLEGIBLE
        if sharpness < self.blur_threshold_partly:
            return LEGIBILITY_PARTLY_BLURRED
        return LEGIBILITY_CLEAR

    def _load_companion_meta(self, page: PageImage) -> Optional[Dict[str, Any]]:
        """Load optional companion sidecar JSON written alongside synthetic sample PDFs."""
        pdf_path = Path(page.source_pdf)
        meta_path = pdf_path.with_suffix(".meta.json")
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

    def _format_mock_block_content(
        self,
        block_meta: Dict[str, Any],
        output_format: str,
    ) -> str:
        """Render a block in the requested format (honestly reflecting format trade-offs)."""
        if output_format == "html" and block_meta.get("html"):
            return str(block_meta["html"])
        if output_format == "json" and block_meta.get("json_payload") is not None:
            return json.dumps(block_meta["json_payload"], indent=2, ensure_ascii=False)
        if output_format == "markdown" and block_meta.get("markdown"):
            return str(block_meta["markdown"])
        # Cross-format fallbacks when ablation forces a mismatched format
        if output_format == "markdown":
            if block_meta.get("markdown"):
                return str(block_meta["markdown"])
            if block_meta.get("json_payload") is not None:
                kv = block_meta["json_payload"].get("fields", {})
                return "\n".join(f"- **{k}**: {v}" for k, v in kv.items())
            if block_meta.get("html"):
                return re.sub(r"<[^>]+>", " ", str(block_meta["html"])).strip()
        if output_format == "html":
            text = block_meta.get("markdown", "")
            return f"<section><p>{text}</p></section>"
        if output_format == "json":
            return json.dumps(
                {
                    "block_type": block_meta.get("block_type", "prose"),
                    "summary": block_meta.get("summary", ""),
                    "text": block_meta.get("markdown", ""),
                },
                indent=2,
                ensure_ascii=False,
            )
        return str(block_meta.get("markdown") or block_meta.get("text") or "")

    def _parse_page_mock(
        self,
        page: PageImage,
        requested_format: str,
        parsing_mode: str,
        privacy_mode: bool,
        layout_detector: str,
        crops_dir: str | Path,
    ) -> ParsedPage:
        t0 = time.perf_counter()
        meta = self._load_companion_meta(page)
        text_hint = (meta.get("text_hint", "") if meta else "") or page.embedded_text
        block_type_hint = meta.get("dominant_type") if meta else None

        routing = route_format(
            requested_format=requested_format,
            image_path=page.image_path,
            text_hint=text_hint,
            block_type_hint=block_type_hint,
        )
        regions: List[RegionCrop] = extract_regions(
            page=page,
            parsing_mode=parsing_mode,
            detector=layout_detector,
            output_dir=crops_dir,
        )

        blocks: List[ParsedBlock] = []
        raw_parts: List[str] = []
        page_legibility = LEGIBILITY_CLEAR

        if meta and meta.get("blocks"):
            meta_blocks = meta["blocks"]
            for idx, bmeta in enumerate(meta_blocks):
                btype = bmeta.get("block_type", "prose")
                # In adaptive mode, each block can take its ideal format!
                block_fmt = (
                    route_format(requested_format, page.image_path, text_hint=text_hint, block_type_hint=btype).selected_format
                    if requested_format == "adaptive"
                    else routing.selected_format
                )
                content = self._format_mock_block_content(bmeta, block_fmt)
                summary = bmeta.get("summary", "")

                # Simulate why cropping helps dense tables/charts/stamps:
                # whole_page occasionally drops a footnote or subtle chart callout
                if parsing_mode == "whole_page" and bmeta.get("chart_callout_note"):
                    content = content.replace(bmeta["chart_callout_note"], "").strip()
                elif parsing_mode == "cropped" and bmeta.get("chart_callout_note"):
                    if bmeta["chart_callout_note"] not in content:
                        content = f"{content}\n{bmeta['chart_callout_note']}"

                legibility = self._assess_legibility_from_image(
                    page.image_path, meta_hint=bmeta.get("legibility_status")
                )
                if legibility == LEGIBILITY_ILLEGIBLE:
                    page_legibility = LEGIBILITY_ILLEGIBLE
                elif legibility == LEGIBILITY_PARTLY_BLURRED and page_legibility != LEGIBILITY_ILLEGIBLE:
                    page_legibility = LEGIBILITY_PARTLY_BLURRED

                # Privacy-at-the-Source: redact BEFORE block enters output, logs, or index
                redactions = 0
                if privacy_mode:
                    content, n1 = redact_pii(content)
                    summary, n2 = redact_pii(summary)
                    redactions = n1 + n2

                # Map matching crop image/bbox if available
                matched_region = regions[min(idx, len(regions) - 1)]
                bbox = tuple(bmeta["bbox"]) if bmeta.get("bbox") else matched_region.bbox
                crop_path = matched_region.image_path if parsing_mode == "cropped" else page.image_path
                tok_count = count_tokens_approx(content)

                pb = ParsedBlock(
                    block_id=f"{page.doc_id}_p{page.page_number}_b{idx}",
                    doc_id=page.doc_id,
                    page_number=page.page_number,
                    block_type=btype,
                    output_format=block_fmt,
                    content=content,
                    summary=summary,
                    legibility_status=legibility,
                    bbox=bbox,
                    crop_image_path=crop_path,
                    token_count=tok_count,
                    pii_redacted=privacy_mode and redactions > 0,
                    redaction_count=redactions,
                    metadata={
                        "keywords": bmeta.get("keywords", []),
                        "vision_only_fact": bmeta.get("vision_only_fact", False),
                        "mock_note": "deterministic local simulation",
                    },
                )
                blocks.append(pb)
                raw_parts.append(content)
        else:
            # Generic fallback for arbitrary user PDFs in --mock mode
            legibility = self._assess_legibility_from_image(page.image_path)
            page_legibility = legibility
            content = page.embedded_text.strip() or (
                f"[MOCK PATRAM OCR 3.0] Parsed {page.doc_id} page {page.page_number} "
                f"in {routing.selected_format} format (legibility={legibility})."
            )
            redactions = 0
            if privacy_mode:
                content, redactions = redact_pii(content)
            pb = ParsedBlock(
                block_id=f"{page.doc_id}_p{page.page_number}_b0",
                doc_id=page.doc_id,
                page_number=page.page_number,
                block_type=routing.page_category if routing.page_category != "forced" else "mixed",
                output_format=routing.selected_format,
                content=content,
                summary=content[:180],
                legibility_status=legibility,
                bbox=regions[0].bbox,
                crop_image_path=regions[0].image_path,
                token_count=count_tokens_approx(content),
                pii_redacted=privacy_mode and redactions > 0,
                redaction_count=redactions,
            )
            blocks.append(pb)
            raw_parts.append(content)

        raw_output = "\n\n".join(raw_parts)
        # Simulated realistic Patram 1.5 latency differential (cropped parses regions sequentially)
        elapsed_real = time.perf_counter() - t0
        fmt_latency = {"markdown": 1.45, "html": 1.95, "json": 2.15, "adaptive": 1.82}
        sim_latency = fmt_latency.get(requested_format, 1.82) + (0.35 if parsing_mode == "cropped" else 0.0)
        total_tokens = sum(b.token_count for b in blocks)

        return ParsedPage(
            doc_id=page.doc_id,
            page_number=page.page_number,
            image_path=page.image_path,
            reader="patram",
            requested_format=requested_format,
            routed_format=routing.selected_format,
            parsing_mode=parsing_mode,
            privacy_mode=privacy_mode,
            latency_sec=round(sim_latency + elapsed_real, 3),
            token_count=total_tokens,
            legibility_status=page_legibility,
            blocks=blocks,
            raw_output=raw_output,
            routing_reason=routing.reason,
            mode="mock",
            metadata={"model_id": self.model_id, "region_count": len(regions)},
        )

    def parse_page(
        self,
        page: PageImage,
        requested_format: str = "adaptive",
        parsing_mode: str = "cropped",
        privacy_mode: bool = False,
        layout_detector: str = "auto",
        crops_dir: str | Path = "artifacts/crops",
    ) -> ParsedPage:
        """Parse one document page image into structured, legibility-tagged blocks."""
        if self.backend == "mock":
            return self._parse_page_mock(
                page=page,
                requested_format=requested_format,
                parsing_mode=parsing_mode,
                privacy_mode=privacy_mode,
                layout_detector=layout_detector,
                crops_dir=crops_dir,
            )

        # Production vLLM / Transformers path
        t0 = time.perf_counter()
        routing = route_format(
            requested_format=requested_format,
            image_path=page.image_path,
            text_hint=page.embedded_text,
        )
        regions = extract_regions(
            page=page,
            parsing_mode=parsing_mode,
            detector=layout_detector,
            output_dir=crops_dir,
        )

        blocks: List[ParsedBlock] = []
        raw_parts: List[str] = []
        page_legibility = LEGIBILITY_CLEAR

        for idx, reg in enumerate(regions):
            block_fmt = (
                route_format(requested_format, reg.image_path, block_type_hint=reg.block_type).selected_format
                if requested_format == "adaptive"
                else routing.selected_format
            )
            prompt = build_ocr_prompt(
                output_format=block_fmt,
                privacy_mode=privacy_mode,
                block_type=reg.block_type,
            )
            raw_text = self._infer_images_production([reg.image_path], prompt)
            parsed_env = self._try_parse_json_envelope(raw_text)
            content = str(parsed_env.get("content", raw_text))
            summary = str(parsed_env.get("summary", content[:220]))
            legibility = str(parsed_env.get("legibility_status", LEGIBILITY_CLEAR))
            if legibility not in (LEGIBILITY_CLEAR, LEGIBILITY_PARTLY_BLURRED, LEGIBILITY_ILLEGIBLE):
                legibility = self._assess_legibility_from_image(reg.image_path)

            if legibility == LEGIBILITY_ILLEGIBLE:
                page_legibility = LEGIBILITY_ILLEGIBLE
            elif legibility == LEGIBILITY_PARTLY_BLURRED and page_legibility != LEGIBILITY_ILLEGIBLE:
                page_legibility = LEGIBILITY_PARTLY_BLURRED

            redactions = 0
            if privacy_mode:
                # Defense-in-depth regex sweep after prompt-level redaction
                content, n1 = redact_pii(content)
                summary, n2 = redact_pii(summary)
                redactions = n1 + n2

            blocks.append(
                ParsedBlock(
                    block_id=f"{page.doc_id}_p{page.page_number}_b{idx}",
                    doc_id=page.doc_id,
                    page_number=page.page_number,
                    block_type=str(parsed_env.get("block_type", reg.block_type)),
                    output_format=block_fmt,
                    content=content,
                    summary=summary,
                    legibility_status=legibility,
                    bbox=reg.bbox,
                    crop_image_path=reg.image_path,
                    token_count=count_tokens_approx(content),
                    pii_redacted=privacy_mode and redactions > 0,
                    redaction_count=redactions,
                )
            )
            raw_parts.append(content)

        elapsed = time.perf_counter() - t0
        return ParsedPage(
            doc_id=page.doc_id,
            page_number=page.page_number,
            image_path=page.image_path,
            reader="patram",
            requested_format=requested_format,
            routed_format=routing.selected_format,
            parsing_mode=parsing_mode,
            privacy_mode=privacy_mode,
            latency_sec=round(elapsed, 3),
            token_count=sum(b.token_count for b in blocks),
            legibility_status=page_legibility,
            blocks=blocks,
            raw_output="\n\n".join(raw_parts),
            routing_reason=routing.reason,
            mode="production",
            metadata={"model_id": self.model_id, "backend": self.backend},
        )

    def answer_with_vision(
        self,
        image_paths: List[str],
        page_labels: List[str],
        question: str,
    ) -> Tuple[Dict[str, Any], float, int]:
        """Multi-image Patram 1.5 QA call for Retrieve-in-Text, Answer-in-Vision."""
        prompt = build_vision_qa_prompt(question=question, page_labels=page_labels)
        t0 = time.perf_counter()
        raw = self._infer_images_production(image_paths, prompt)
        elapsed = time.perf_counter() - t0
        env = self._try_parse_json_envelope(raw)
        toks = count_tokens_approx(prompt) + count_tokens_approx(raw) + len(image_paths) * 768
        return env, round(elapsed, 3), toks

    @staticmethod
    def _try_parse_json_envelope(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
        return {"content": cleaned, "legibility_status": LEGIBILITY_CLEAR}
