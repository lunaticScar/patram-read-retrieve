"""Unified CLI for Patram 1.5 "Read, Then Retrieve".

Subcommands:
  generate-data : Create synthetic multi-page PDFs + Hindi-on-English / illegible eval JSONL
  parse         : Convert PDFs -> images -> structured OCR 3.0 ParsedPages
  index         : Chunk ParsedPages and build Hybrid FAISS + BM25 index
  query         : Run a single English or Hindi question with citations & 3-way abstention
  evaluate      : Run full 6-axis ablation suite -> results/*.json + Markdown tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from src.evaluation.generate_sample_data import generate_all_sample_data
from src.evaluation.run_eval import render_markdown_report, run_ablation_suite
from src.ingestion.baseline_reader import BaselineReader
from src.ingestion.patram_reader import PatramReader
from src.ingestion.pdf_to_images import collect_document_images
from src.qa.generator import answer_text_only
from src.qa.visual_verifier import answer_vision_verified
from src.retrieval.chunker import chunk_pages
from src.retrieval.indexer import HybridIndex
from src.retrieval.retriever import CrossLingualRetriever
from src.schemas import (
    VALID_CHUNKINGS,
    VALID_CROSS_LINGUAL,
    VALID_FORMATS,
    VALID_PARSING_MODES,
    VALID_QA_MODES,
    VALID_READERS,
    ParsedPage,
    load_config,
    load_json,
    save_json,
)


def _cmd_generate_data(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    res = generate_all_sample_data(
        sample_docs_dir=cfg["project"]["sample_docs_dir"],
        eval_sets_dir=cfg["project"]["eval_sets_dir"],
    )
    print("Generated sample PDFs and eval dataset:")
    print(json.dumps(res, indent=2))


def _cmd_parse(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    docs_dir = args.input_dir or cfg["project"]["sample_docs_dir"]
    images_dir = cfg["project"]["images_dir"]
    parsed_dir = Path(cfg["project"]["parsed_dir"])
    parsed_dir.mkdir(parents=True, exist_ok=True)

    reader_name = args.reader or cfg["ingestion"]["reader"]
    req_format = args.format or cfg["ingestion"]["format"]
    parsing_mode = args.parsing_mode or cfg["ingestion"]["parsing_mode"]
    privacy_mode = args.privacy_mode if args.privacy_mode is not None else bool(cfg["ingestion"]["privacy_mode"])
    mock = True if args.mock else (args.backend == "mock" if args.backend else bool(cfg["ingestion"]["mock"]))
    backend = "mock" if mock else (args.backend or cfg["models"]["backend"])

    pages = collect_document_images(docs_dir, output_dir=images_dir, dpi=int(cfg["ingestion"]["dpi"]))
    if not pages:
        raise SystemExit(f"No PDFs/images found in {docs_dir}. Run `python cli.py generate-data` first.")

    patram = PatramReader(model_id=cfg["models"]["patram_model_id"], backend=backend)
    baseline = BaselineReader(mock=mock)

    parsed_pages: List[ParsedPage] = []
    for pimg in pages:
        if reader_name == "baseline":
            pp = baseline.parse_page(pimg, requested_format=req_format, parsing_mode=parsing_mode, privacy_mode=privacy_mode)
        else:
            pp = patram.parse_page(
                pimg,
                requested_format=req_format,
                parsing_mode=parsing_mode,
                privacy_mode=privacy_mode,
                layout_detector=cfg["ingestion"]["layout_detector"],
                crops_dir=cfg["project"]["crops_dir"],
            )
        parsed_pages.append(pp)
        print(
            f"  [PARSED] {pp.doc_id} p.{pp.page_number} | reader={pp.reader} "
            f"fmt={pp.routed_format} legibility={pp.legibility_status} "
            f"toks={pp.token_count} pii_redacted={any(b.pii_redacted for b in pp.blocks)}"
        )

    out_file = parsed_dir / "parsed_pages.json"
    save_json([p.to_dict() for p in parsed_pages], out_file)
    print(f"Saved {len(parsed_pages)} parsed pages -> {out_file} (mode={'mock' if mock else 'production'})")


def _cmd_index(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    parsed_file = Path(cfg["project"]["parsed_dir"]) / "parsed_pages.json"
    if not parsed_file.exists():
        raise SystemExit(f"Parsed pages not found at {parsed_file}. Run `python cli.py parse` first.")

    chunking = args.chunking or cfg["retrieval"]["chunking"]
    mock = True if args.mock else bool(cfg["ingestion"]["mock"])
    raw = load_json(parsed_file)
    pages = [ParsedPage.from_dict(x) for x in raw]

    chunks = chunk_pages(
        pages,
        strategy=chunking,
        chunk_size=int(cfg["retrieval"]["chunk_size"]),
        chunk_overlap=int(cfg["retrieval"]["chunk_overlap"]),
    )
    index = HybridIndex(embedder_model_id=cfg["models"]["embedder_model_id"], mock=mock)
    index.build(chunks)
    out = index.save(cfg["project"]["index_dir"])
    print(
        f"Indexed {len(chunks)} chunks (strategy={chunking}, dense={index.dense_backend}, "
        f"bm25={index._bm25_backend}) -> {out}"
    )


def _cmd_query(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    index_dir = Path(cfg["project"]["index_dir"])
    if not (index_dir / "chunks.json").exists():
        raise SystemExit(f"Index not found at {index_dir}. Run `python cli.py index` first.")

    mock = True if args.mock else bool(cfg["ingestion"]["mock"])
    backend = "mock" if mock else (args.backend or cfg["models"]["backend"])
    qa_mode = args.qa_mode or cfg["qa"]["mode"]
    cl_strategy = args.cross_lingual or cfg["retrieval"]["cross_lingual_strategy"]
    privacy_mode = args.privacy_mode if args.privacy_mode is not None else bool(cfg["ingestion"]["privacy_mode"])

    index = HybridIndex.load(index_dir)
    retriever = CrossLingualRetriever(
        index=index,
        cross_lingual_strategy=cl_strategy,
        bm25_weight=float(cfg["retrieval"]["bm25_weight"]),
        dense_weight=float(cfg["retrieval"]["dense_weight"]),
        use_reranker=bool(cfg["retrieval"]["use_reranker"]),
        reranker_model_id=cfg["models"]["reranker_model_id"],
        mock=mock,
    )
    retrieved, translated = retriever.retrieve(args.question, top_k=int(cfg["retrieval"]["top_k"]))

    if qa_mode == "vision_verify":
        patram = PatramReader(model_id=cfg["models"]["patram_model_id"], backend=backend)
        res = answer_vision_verified(
            query=args.question,
            retrieved=retrieved,
            patram_reader=patram,
            max_vision_pages=int(cfg["qa"]["max_vision_pages"]),
            translated_query=translated,
            cross_lingual_strategy=cl_strategy,
            min_retrieval_score=float(cfg["qa"]["min_retrieval_score"]),
            abstention_enabled=bool(cfg["qa"]["abstention_enabled"]),
            privacy_mode=privacy_mode,
            sample_docs_dir=cfg["project"]["sample_docs_dir"],
        )
    else:
        res = answer_text_only(
            query=args.question,
            retrieved=retrieved,
            translated_query=translated,
            cross_lingual_strategy=cl_strategy,
            min_retrieval_score=float(cfg["qa"]["min_retrieval_score"]),
            abstention_enabled=bool(cfg["qa"]["abstention_enabled"]),
            mode="mock" if mock else "production",
        )

    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


def _cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    mock = True if args.mock else (args.backend == "mock" if args.backend else bool(cfg["ingestion"]["mock"]))
    if args.backend:
        cfg["models"]["backend"] = args.backend
    summary = run_ablation_suite(
        config=cfg,
        mock=mock,
        eval_file=args.eval_file,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(render_markdown_report(summary))
    print(f"\nSaved JSON -> {args.output_json or cfg['evaluation']['output_json']}")
    print(f"Saved MD   -> {args.output_md or cfg['evaluation']['output_md']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Patram 1.5 "Read, Then Retrieve" CLI')
    p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file")
    sub = p.add_subparsers(dest="command", required=True)

    gp = sub.add_parser("generate-data", help="Generate synthetic multi-page PDFs & eval JSONL")
    gp.set_defaults(func=_cmd_generate_data)

    pp = sub.add_parser("parse", help="Parse PDFs/images into structured OCR 3.0 output")
    pp.add_argument("--input-dir", default=None)
    pp.add_argument("--reader", choices=VALID_READERS, default=None)
    pp.add_argument("--format", choices=VALID_FORMATS, default=None)
    pp.add_argument("--parsing-mode", choices=VALID_PARSING_MODES, default=None)
    pp.add_argument("--privacy-mode", action="store_true", default=None)
    pp.add_argument("--backend", choices=("auto", "vllm", "transformers", "mock"), default=None)
    pp.add_argument("--mock", action="store_true", help="Use deterministic local mock mode")
    pp.set_defaults(func=_cmd_parse)

    ip = sub.add_parser("index", help="Chunk parsed pages & build hybrid FAISS+BM25 index")
    ip.add_argument("--chunking", choices=VALID_CHUNKINGS, default=None)
    ip.add_argument("--cross-lingual", choices=VALID_CROSS_LINGUAL, default=None)
    ip.add_argument("--mock", action="store_true")
    ip.set_defaults(func=_cmd_index)

    qp = sub.add_parser("query", help="Ask a grounded English or Hindi question")
    qp.add_argument("--question", required=True)
    qp.add_argument("--qa-mode", choices=VALID_QA_MODES, default=None)
    qp.add_argument("--cross-lingual", choices=VALID_CROSS_LINGUAL, default=None)
    qp.add_argument("--privacy-mode", action="store_true", default=None)
    qp.add_argument("--backend", choices=("auto", "vllm", "transformers", "mock"), default=None)
    qp.add_argument("--mock", action="store_true")
    qp.set_defaults(func=_cmd_query)

    ep = sub.add_parser("evaluate", help="Run full 6-axis ablation benchmark suite")
    ep.add_argument("--eval-file", default=None)
    ep.add_argument("--output-json", default=None)
    ep.add_argument("--output-md", default=None)
    ep.add_argument("--backend", choices=("auto", "vllm", "transformers", "mock"), default=None)
    ep.add_argument("--mock", action="store_true")
    ep.set_defaults(func=_cmd_evaluate)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
