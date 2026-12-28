"""Shared data schemas, config loading, token estimation, and PII utilities."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Canonical statuses for Three-Way Abstention
STATUS_ANSWERED = "answered"
STATUS_NOT_FOUND = "not_found"
STATUS_ILLEGIBLE = "illegible"

LEGIBILITY_CLEAR = "clear"
LEGIBILITY_PARTLY_BLURRED = "partly_blurred"
LEGIBILITY_ILLEGIBLE = "illegible"

VALID_FORMATS = ("markdown", "html", "json", "adaptive")
VALID_READERS = ("patram", "baseline")
VALID_PARSING_MODES = ("whole_page", "cropped")
VALID_CHUNKINGS = ("fixed", "structure_aware", "multi_vector")
VALID_QA_MODES = ("text_only", "vision_verify")
VALID_CROSS_LINGUAL = ("direct_multilingual", "hybrid_translate")


@dataclass
class PageImage:
    doc_id: str
    page_number: int
    image_path: str
    width: int
    height: int
    source_pdf: str
    embedded_text: str = ""
    dpi: int = 200

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PageImage":
        return cls(**data)


@dataclass
class RegionCrop:
    region_id: str
    doc_id: str
    page_number: int
    block_type: str  # prose | table | chart | form | stamp | full_page
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    image_path: str
    confidence: float = 1.0
    detector: str = "whole_page"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegionCrop":
        d = dict(data)
        d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class ParsedBlock:
    block_id: str
    doc_id: str
    page_number: int
    block_type: str  # prose | table | chart | form | key_value | stamp | mixed
    output_format: str  # markdown | html | json | plain_text
    content: str
    summary: str = ""
    legibility_status: str = LEGIBILITY_CLEAR  # clear | partly_blurred | illegible
    bbox: Optional[Tuple[int, int, int, int]] = None
    crop_image_path: Optional[str] = None
    token_count: int = 0
    pii_redacted: bool = False
    redaction_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["bbox"] is not None:
            d["bbox"] = list(d["bbox"])
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParsedBlock":
        d = dict(data)
        if d.get("bbox") is not None:
            d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class ParsedPage:
    doc_id: str
    page_number: int
    image_path: str
    reader: str
    requested_format: str
    routed_format: str
    parsing_mode: str
    privacy_mode: bool
    latency_sec: float
    token_count: int
    legibility_status: str
    blocks: List[ParsedBlock] = field(default_factory=list)
    raw_output: str = ""
    routing_reason: str = ""
    mode: str = "mock"  # mock | production
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["blocks"] = [b.to_dict() for b in self.blocks]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParsedPage":
        d = dict(data)
        d["blocks"] = [ParsedBlock.from_dict(b) for b in d.get("blocks", [])]
        return cls(**d)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_number: int
    block_id: str
    block_type: str
    output_format: str
    chunking_strategy: str
    # Text used for embedding/BM25 search (concise summary in multi_vector mode)
    index_text: str
    # Full payload returned to generator (full HTML/JSON/Markdown)
    payload_text: str
    legibility_status: str = LEGIBILITY_CLEAR
    image_path: str = ""
    crop_image_path: Optional[str] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    token_count: int = 0
    parent_id: Optional[str] = None
    pii_redacted: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["bbox"] is not None:
            d["bbox"] = list(d["bbox"])
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        d = dict(data)
        if d.get("bbox") is not None:
            d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": round(self.score, 6),
            "dense_score": round(self.dense_score, 6),
            "bm25_score": round(self.bm25_score, 6),
            "rerank_score": round(self.rerank_score, 6),
            "rank": self.rank,
        }


@dataclass
class Citation:
    doc_id: str
    page_number: int
    block_type: str = "mixed"
    legibility_status: str = LEGIBILITY_CLEAR
    image_path: str = ""
    crop_image_path: Optional[str] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    snippet: str = ""

    @property
    def label(self) -> str:
        return f"[{self.doc_id}, Page {self.page_number}]"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["bbox"] is not None:
            d["bbox"] = list(d["bbox"])
        d["label"] = self.label
        return d


@dataclass
class QAResult:
    query: str
    answer: str
    status: str  # answered | not_found | illegible
    qa_mode: str  # text_only | vision_verify
    citations: List[Citation] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    latency_sec: float = 0.0
    token_count: int = 0
    translated_query: Optional[str] = None
    cross_lingual_strategy: str = "hybrid_translate"
    human_review_crop: Optional[str] = None
    mode: str = "mock"
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "status": self.status,
            "qa_mode": self.qa_mode,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_pages": [
                {
                    "doc_id": r.chunk.doc_id,
                    "page_number": r.chunk.page_number,
                    "score": round(r.score, 4),
                    "block_type": r.chunk.block_type,
                    "legibility_status": r.chunk.legibility_status,
                }
                for r in self.retrieved_chunks
            ],
            "latency_sec": round(self.latency_sec, 4),
            "token_count": self.token_count,
            "translated_query": self.translated_query,
            "cross_lingual_strategy": self.cross_lingual_strategy,
            "human_review_crop": self.human_review_crop,
            "mode": self.mode,
            "reasoning": self.reasoning,
        }


@dataclass
class EvalExample:
    query_id: str
    question: str
    language: str  # en | hi
    expected_answer: str
    answer_aliases: List[str] = field(default_factory=list)
    expected_status: str = STATUS_ANSWERED  # answered | not_found | illegible
    gold_doc_id: Optional[str] = None
    gold_page: Optional[int] = None
    category: str = "general"  # table | prose | form | chart | cross_lingual | unanswerable | illegible | pii
    requires_vision: bool = False
    keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalExample":
        return cls(**data)


def load_config(config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def save_json(data: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return p


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def count_tokens_approx(text: str) -> int:
    """Estimate token count using tiktoken when available, else a robust heuristic."""
    if not text:
        return 0
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Word + punctuation split scaled slightly for HTML/JSON tags & Devanagari
        tokens = re.findall(r"<[^>]+>|[\w\u0900-\u097F]+|[^\s\w]", text)
        return max(1, int(len(tokens) * 1.15))


# Privacy-at-the-source PII patterns (Indian & international formats)
_PII_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("AADHAAR", re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b"), "[REDACTED_GOV_ID]"),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_GOV_ID]"),
    ("PHONE", re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b"), "[REDACTED_PHONE]"),
    (
        "PHONE_GEN",
        re.compile(r"\b(?:\+\d{1,3}[\s-]?)?(?:\(\d{3}\)|\d{3})[\s-]\d{3}[\s-]\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (
        "LABELED_NAME",
        re.compile(
            r"(?i)((?:authorized signatory|signatory|contact person|applicant|patient|employee|customer|name|bill to|prepared by)\"?\s*[:=]\s*\"?)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"
        ),
        r"\1[REDACTED_NAME]",
    ),
    (
        "LABELED_ADDR",
        re.compile(
            r"(?i)((?:address|billing address|residence|location)\"?\s*[:=]\s*\"?)([^\n\"|<]{10,80})"
        ),
        r"\1[REDACTED_ADDRESS]",
    ),
]


def redact_pii(text: str) -> Tuple[str, int]:
    """Redact PII entities from text. Returns (redacted_text, redaction_count)."""
    if not text:
        return text, 0
    total = 0
    out = text
    for _, pattern, replacement in _PII_PATTERNS:
        out, n = pattern.subn(replacement, out)
        total += n
    return out, total
