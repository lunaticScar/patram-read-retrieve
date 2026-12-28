"""Automated Ablation Runner -> results/*.json + Markdown comparison tables.

Systematically evaluates all 6 architectural axes:
1. Reader               : Patram 1.5 vs Baseline (PyMuPDF + Tesseract)
2. Output Format        : Markdown vs HTML vs JSON vs Adaptive Router
3. Parsing Mode         : Whole-Page vs Cropped
4. Chunking Strategy    : Fixed vs Structure-Aware vs Multi-Vector (Parent-Child)
5. Answering Mode       : Text-Only RAG vs Vision-Verified RAG
6. Cross-Lingual Mode   : Direct Multilingual vs Hybrid Translate + Dense
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.evaluation.datasets import load_jsonl_eval_set
from src.evaluation.metrics import compute_aggregate_metrics, is_answer_correct, is_citation_correct, is_page_in_top_k
from src.ingestion.baseline_reader import BaselineReader
from src.ingestion.patram_reader import PatramReader
from src.ingestion.pdf_to_images import collect_document_images
from src.qa.generator import answer_text_only
from src.qa.visual_verifier import answer_vision_verified
from src.retrieval.chunker import chunk_pages
from src.retrieval.indexer import HybridIndex
from src.retrieval.retriever import CrossLingualRetriever
from src.schemas import EvalExample, ParsedPage, QAResult, save_json


def run_single_experiment(
    name: str,
    config: Dict[str, Any],
    pages_images: List[Any],
    eval_examples: List[EvalExample],
    overrides: Dict[str, Any],
    mock: bool = True,
    shared_patram: PatramReader | None = None,
    shared_baseline: BaselineReader | None = None,
    parse_cache: Dict[Tuple[str, str, str, bool], List[ParsedPage]] | None = None,
    index_cache: Dict[Tuple[Any, ...], HybridIndex] | None = None,
) -> Dict[str, Any]:
    """Run parse -> chunk -> index -> retrieve -> QA -> score for one configuration."""
    cfg = copy.deepcopy(config)
    for k, v in overrides.items():
        if k in ("reader", "format", "parsing_mode", "privacy_mode"):
            cfg["ingestion"][k] = v
        elif k in ("chunking", "cross_lingual_strategy"):
            cfg["retrieval"][k] = v
        elif k == "qa_mode":
            cfg["qa"]["mode"] = v

    reader_name = cfg["ingestion"]["reader"]
    req_format = cfg["ingestion"]["format"]
    parsing_mode = cfg["ingestion"]["parsing_mode"]
    privacy_mode = bool(cfg["ingestion"]["privacy_mode"])
    chunking = cfg["retrieval"]["chunking"]
    cl_strategy = cfg["retrieval"]["cross_lingual_strategy"]
    qa_mode = cfg["qa"]["mode"]

    backend = "mock" if mock else cfg["models"].get("backend", "auto")
    patram = shared_patram or PatramReader(
        model_id=cfg["models"]["patram_model_id"],
        backend=backend,
        dtype=cfg["models"].get("dtype", "bfloat16"),
        max_new_tokens=int(cfg["models"].get("max_new_tokens", 1024)),
        temperature=float(cfg["models"].get("temperature", 0.0)),
        blur_threshold_partly=float(cfg["ingestion"].get("blur_threshold_partly", 120.0)),
        blur_threshold_illegible=float(cfg["ingestion"].get("blur_threshold_illegible", 45.0)),
    )
    baseline = shared_baseline or BaselineReader(mock=mock)

    # 1. Ingestion (reuses cached ParsedPages across identical ingestion configs on GPU!)
    parse_key = (reader_name, req_format, parsing_mode, privacy_mode)
    if parse_cache is not None and parse_key in parse_cache:
        parsed_pages = parse_cache[parse_key]
    else:
        parsed_pages = []
        for pimg in pages_images:
            if reader_name == "baseline":
                pp = baseline.parse_page(
                    pimg,
                    requested_format=req_format,
                    parsing_mode=parsing_mode,
                    privacy_mode=privacy_mode,
                )
            else:
                pp = patram.parse_page(
                    pimg,
                    requested_format=req_format,
                    parsing_mode=parsing_mode,
                    privacy_mode=privacy_mode,
                    layout_detector=cfg["ingestion"].get("layout_detector", "auto"),
                    crops_dir=cfg["project"].get("crops_dir", "artifacts/crops"),
                )
            parsed_pages.append(pp)
        if parse_cache is not None:
            parse_cache[parse_key] = parsed_pages

    avg_parse_lat = sum(p.latency_sec for p in parsed_pages) / max(1, len(parsed_pages))
    avg_parse_tok = sum(p.token_count for p in parsed_pages) / max(1, len(parsed_pages))

    # 2. Chunking & Indexing (reuses cached HybridIndex across identical chunking configs!)
    idx_key = (parse_key, chunking)
    if index_cache is not None and idx_key in index_cache:
        index = index_cache[idx_key]
    else:
        chunks = chunk_pages(
            parsed_pages,
            strategy=chunking,
            chunk_size=int(cfg["retrieval"].get("chunk_size", 512)),
            chunk_overlap=int(cfg["retrieval"].get("chunk_overlap", 64)),
        )
        index = HybridIndex(embedder_model_id=cfg["models"]["embedder_model_id"], mock=mock)
        index.build(chunks)
        if index_cache is not None:
            index_cache[idx_key] = index
    retriever = CrossLingualRetriever(
        index=index,
        cross_lingual_strategy=cl_strategy,
        bm25_weight=float(cfg["retrieval"].get("bm25_weight", 0.45)),
        dense_weight=float(cfg["retrieval"].get("dense_weight", 0.55)),
        rrf_k=int(cfg["retrieval"].get("rrf_k", 60)),
        use_reranker=bool(cfg["retrieval"].get("use_reranker", True)),
        reranker_model_id=cfg["models"]["reranker_model_id"],
        mock=mock,
    )

    # 3. Retrieval + QA
    records: List[Tuple[EvalExample, QAResult]] = []
    details: List[Dict[str, Any]] = []
    for ex in eval_examples:
        retrieved, translated_q = retriever.retrieve(
            ex.question,
            top_k=int(cfg["retrieval"].get("top_k", 5)),
        )
        if qa_mode == "vision_verify" and reader_name == "patram":
            qa_res = answer_vision_verified(
                query=ex.question,
                retrieved=retrieved,
                patram_reader=patram,
                max_vision_pages=int(cfg["qa"].get("max_vision_pages", 3)),
                translated_query=translated_q,
                cross_lingual_strategy=cl_strategy,
                min_retrieval_score=float(cfg["qa"].get("min_retrieval_score", 0.12)),
                abstention_enabled=bool(cfg["qa"].get("abstention_enabled", True)),
                privacy_mode=privacy_mode,
                sample_docs_dir=cfg["project"].get("sample_docs_dir", "data/sample_docs"),
            )
        else:
            qa_res = answer_text_only(
                query=ex.question,
                retrieved=retrieved,
                translated_query=translated_q,
                cross_lingual_strategy=cl_strategy,
                min_retrieval_score=float(cfg["qa"].get("min_retrieval_score", 0.12)),
                abstention_enabled=bool(cfg["qa"].get("abstention_enabled", True)),
                mode="mock" if mock else "production",
            )
        records.append((ex, qa_res))
        ok, f1 = is_answer_correct(ex, qa_res)
        details.append(
            {
                "query_id": ex.query_id,
                "category": ex.category,
                "language": ex.language,
                "expected_status": ex.expected_status,
                "pred_status": qa_res.status,
                "correct": ok,
                "f1": round(f1, 3),
                "recall_at_3": is_page_in_top_k(ex, qa_res, 3),
                "citation_ok": is_citation_correct(ex, qa_res),
                "answer": qa_res.answer,
            }
        )

    metrics = compute_aggregate_metrics(
        records,
        avg_parse_latency_sec=avg_parse_lat,
        avg_parse_tokens=avg_parse_tok,
    )
    return {
        "name": name,
        "config": {
            "reader": reader_name,
            "format": req_format,
            "parsing_mode": parsing_mode,
            "chunking": chunking,
            "qa_mode": qa_mode,
            "cross_lingual_strategy": cl_strategy,
            "privacy_mode": privacy_mode,
        },
        "mode": "mock" if mock else "production",
        "metrics": metrics,
        "details": details,
    }


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def render_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Patram 1.5 \"Read, Then Retrieve\" — Empirical Ablation Report",
        "",
        f"> **Execution Mode:** `{summary['mode'].upper()}` | **Timestamp:** `{summary['timestamp']}` | **Queries:** `{summary['n_queries']}` | **Pages:** `{summary['n_pages']}`",
        "",
    ]
    if summary["mode"] == "mock":
        lines.extend(
            [
                "> ⚠️ **MOCK MODE NOTICE:** These metrics were produced by the deterministic local simulator (`--mock`) on CPU to verify the complete pipeline end-to-end. Run with `--backend vllm` or `--backend transformers` on a GPU for final competition numbers.",
                "",
            ]
        )

    for axis, runs in summary["axes"].items():
        title = axis.replace("_", " ").title()
        lines.append(f"## Axis: {title}")
        lines.append("")
        lines.append(
            "| Variant | R@3 | R@5 | Ans Acc | Citation Acc | Table Acc | Vision Acc | Abst. F1 | Parse s/pg | Parse Toks | QA s/q |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in runs:
            m = r["metrics"]
            lines.append(
                f"| **{r['name']}** | {_pct(m['page_recall_at_3'])} | {_pct(m['page_recall_at_5'])} | "
                f"{_pct(m['answer_accuracy'])} | {_pct(m['citation_accuracy'])} | "
                f"{_pct(m['table_accuracy'])} | {_pct(m['vision_accuracy'])} | "
                f"{_pct(m['abstention_macro_f1'])} | {m['avg_parse_latency_sec']:.2f} | "
                f"{m['avg_parse_tokens']:.0f} | {m['avg_qa_latency_sec']:.2f} |"
            )
        lines.append("")

    # Dedicated Cross-Lingual Highlight Table
    cl_runs = summary["axes"].get("cross_lingual", [])
    if cl_runs:
        lines.append("## Cross-Lingual Highlight (Hindi Queries → English Docs)")
        lines.append("")
        lines.append("| Strategy | Hindi Recall@3 | Hindi Accuracy | Overall Recall@3 | Overall Accuracy |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in cl_runs:
            m = r["metrics"]
            lines.append(
                f"| **{r['name']}** | {_pct(m['cross_lingual_recall_at_3'])} | "
                f"{_pct(m['cross_lingual_accuracy'])} | {_pct(m['page_recall_at_3'])} | {_pct(m['answer_accuracy'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_ablation_suite(
    config: Dict[str, Any],
    mock: bool = True,
    eval_file: str | None = None,
    output_json: str | None = None,
    output_md: str | None = None,
    shared_patram: PatramReader | None = None,
    axes_filter: List[str] | None = None,
) -> Dict[str, Any]:
    """Run all 6 ablation axes (reusing model & parse/index caches) and export JSON + Markdown."""
    docs_dir = config["project"]["sample_docs_dir"]
    images_dir = config["project"]["images_dir"]
    dpi = int(config["ingestion"].get("dpi", 200))
    pages_images = collect_document_images(docs_dir, output_dir=images_dir, dpi=dpi)
    if not pages_images:
        raise RuntimeError(f"No documents found in {docs_dir}. Run `python cli.py generate-data` first.")

    eval_path = eval_file or config["evaluation"]["eval_file"]
    eval_examples = load_jsonl_eval_set(eval_path)

    backend = "mock" if mock else config["models"].get("backend", "auto")
    patram = shared_patram or PatramReader(
        model_id=config["models"]["patram_model_id"],
        backend=backend,
        dtype=config["models"].get("dtype", "bfloat16"),
        max_new_tokens=int(config["models"].get("max_new_tokens", 1024)),
        temperature=float(config["models"].get("temperature", 0.0)),
        blur_threshold_partly=float(config["ingestion"].get("blur_threshold_partly", 120.0)),
        blur_threshold_illegible=float(config["ingestion"].get("blur_threshold_illegible", 45.0)),
    )
    baseline = BaselineReader(mock=mock)
    parse_cache: Dict[Tuple[str, str, str, bool], List[ParsedPage]] = {}
    index_cache: Dict[Tuple[Any, ...], HybridIndex] = {}

    # Strong reference config so each axis isolates ONE architectural choice cleanly
    anchor = {
        "reader": "patram",
        "format": "adaptive",
        "parsing_mode": "cropped",
        "chunking": "multi_vector",
        "qa_mode": "vision_verify",
        "cross_lingual_strategy": "hybrid_translate",
        "privacy_mode": False,
    }

    axis_specs: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
        "reader": [
            ("Baseline (PyMuPDF+Tesseract)", {**anchor, "reader": "baseline", "qa_mode": "text_only"}),
            ("Patram 1.5 (OCR 3.0 + Vision)", {**anchor, "reader": "patram"}),
        ],
        "output_format": [
            ("Markdown Only", {**anchor, "format": "markdown", "qa_mode": "text_only"}),
            ("HTML Only", {**anchor, "format": "html", "qa_mode": "text_only"}),
            ("JSON Only", {**anchor, "format": "json", "qa_mode": "text_only"}),
            ("Adaptive Router", {**anchor, "format": "adaptive", "qa_mode": "text_only"}),
        ],
        "parsing_mode": [
            ("Whole-Page", {**anchor, "parsing_mode": "whole_page", "qa_mode": "text_only"}),
            ("Cropped (Layout)", {**anchor, "parsing_mode": "cropped", "qa_mode": "text_only"}),
        ],
        "chunking": [
            ("Fixed-Size", {**anchor, "chunking": "fixed", "qa_mode": "text_only"}),
            ("Structure-Aware", {**anchor, "chunking": "structure_aware", "qa_mode": "text_only"}),
            ("Multi-Vector (Parent-Child)", {**anchor, "chunking": "multi_vector", "qa_mode": "text_only"}),
        ],
        "qa_mode": [
            ("Text-Only RAG", {**anchor, "qa_mode": "text_only"}),
            ("Vision-Verified RAG", {**anchor, "qa_mode": "vision_verify"}),
        ],
        "cross_lingual": [
            ("Direct Multilingual", {**anchor, "cross_lingual_strategy": "direct_multilingual"}),
            ("Hybrid Translate + Dense", {**anchor, "cross_lingual_strategy": "hybrid_translate"}),
        ],
    }

    axes_out: Dict[str, List[Dict[str, Any]]] = {}
    for axis_name, variants in axis_specs.items():
        if axes_filter and axis_name not in axes_filter:
            continue
        axes_out[axis_name] = []
        for label, overrides in variants:
            print(f"[EVAL] Axis={axis_name} | Variant={label}")
            res = run_single_experiment(
                name=label,
                config=config,
                pages_images=pages_images,
                eval_examples=eval_examples,
                overrides=overrides,
                mock=mock,
                shared_patram=patram,
                shared_baseline=baseline,
                parse_cache=parse_cache,
                index_cache=index_cache,
            )
            axes_out[axis_name].append(res)

    summary = {
        "mode": "mock" if mock else "production",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_pages": len(pages_images),
        "n_queries": len(eval_examples),
        "axes": axes_out,
    }

    json_path = Path(output_json or config["evaluation"]["output_json"])
    md_path = Path(output_md or config["evaluation"]["output_md"])
    save_json(summary, json_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary
