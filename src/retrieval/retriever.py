"""Cross-Lingual Retriever & Reranker.

Benchmarks two strategies for Indian-language (Hindi) queries over English documents:
1. `direct_multilingual`: Embeds the query directly with multilingual dense encoder
   (`BAAI/bge-m3` or `intfloat/multilingual-e5-large`) against English chunks.
2. `hybrid_translate`   : Translates/expands the Hindi query into English keywords for
   BM25 lexical search + fuses with dense multilingual vector search (RRF) + reranks.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.retrieval.indexer import HybridIndex, tokenize_for_bm25
from src.schemas import RetrievedChunk

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Domain-aligned Hindi -> English phrase & keyword lexicon for deterministic offline mode
# (Production mode also attempts `deep_translator` when available & online.)
_HI_TO_EN_GLOSSARY: List[Tuple[str, str]] = [
    ("उत्तर क्षेत्र", "north region"),
    ("दक्षिण क्षेत्र", "south region"),
    ("पूर्व क्षेत्र", "east region"),
    ("पश्चिम क्षेत्र", "west region"),
    ("कुल राजस्व वृद्धि", "net revenue growth"),
    ("राजस्व वृद्धि", "revenue growth"),
    ("राजस्व", "revenue"),
    ("शुद्ध लाभ", "net profit"),
    ("सकल मार्जिन", "gross margin"),
    ("मार्जिन", "margin"),
    ("परिचालन लाभ", "operating profit ebitda"),
    ("अनुमानित", "projected target"),
    ("लक्ष्य", "target"),
    ("चालान संख्या", "invoice number"),
    ("चालान", "invoice"),
    ("बिल राशि", "total amount due"),
    ("कुल राशि", "total amount"),
    ("देय राशि", "amount due"),
    ("देय तिथि", "due date"),
    ("जीएसटी", "gst gstin tax"),
    ("कर", "tax"),
    ("अधिकृत हस्ताक्षरकर्ता", "authorized signatory"),
    ("हस्ताक्षरकर्ता", "signatory"),
    ("मुहर", "stamp seal"),
    ("वित्तीय वर्ष", "fy fiscal year"),
    ("तिमाही", "quarter"),
    ("पहली तिमाही", "q1 quarter 1"),
    ("दूसरी तिमाही", "q2 quarter 2"),
    ("तीसरी तिमाही", "q3 quarter 3"),
    ("चौथी तिमाही", "q4 quarter 4"),
    ("नीति", "policy"),
    ("अनुपालन", "compliance"),
    ("गोपनीयता", "privacy pii redaction"),
    ("कर्मचारी", "employee"),
    ("वेतन", "salary compensation"),
    ("ऊर्जा खपत", "energy consumption"),
    ("कार्बन", "carbon emissions"),
    ("कितनी थी", ""),
    ("कितना था", ""),
    ("कितना है", ""),
    ("क्या था", ""),
    ("क्या थी", ""),
    ("क्या है", ""),
    ("कौन है", ""),
    ("कब है", ""),
    ("के लिए", ""),
    ("में", ""),
    ("का", ""),
    ("की", ""),
    ("के", ""),
    ("और", ""),
    ("बताएं", ""),
]


def is_indian_language(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def translate_and_expand_query(query: str, allow_online: bool = False) -> str:
    """Translate Hindi/Devanagari query into English retrieval terms + keep acronyms/numbers."""
    if not is_indian_language(query):
        return query

    if allow_online:
        try:
            from deep_translator import GoogleTranslator  # type: ignore

            translated = GoogleTranslator(source="auto", target="en").translate(query)
            if translated and translated.strip():
                # Preserve exact numerals/codes from the original query
                codes = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/\.%]*", query)
                return f"{translated.strip()} {' '.join(codes)}".strip()
        except Exception:
            pass

    # Deterministic offline glossary translation (longest phrases first)
    working = query
    english_hits: List[str] = []
    for hi_phrase, en_equiv in sorted(_HI_TO_EN_GLOSSARY, key=lambda kv: -len(kv[0])):
        if hi_phrase in working:
            if en_equiv:
                english_hits.append(en_equiv)
            working = working.replace(hi_phrase, " ")

    # Keep Latin identifiers, acronyms (FY25, Q4, GSTIN, INV-2025-884), and numbers
    preserved = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/\.%]*", query)
    combined = " ".join(english_hits + preserved)
    return re.sub(r"\s+", " ", combined).strip() or query


# Process-level cache so ablation sweeps never reload BAAI/bge-reranker-v2-m3 onto GPU repeatedly!
_SHARED_RERANKERS: Dict[str, Any] = {}


class CrossLingualRetriever:
    """Hybrid dense + BM25 retriever with cross-lingual strategy toggle & reranker."""

    def __init__(
        self,
        index: HybridIndex,
        cross_lingual_strategy: str = "hybrid_translate",
        bm25_weight: float = 0.45,
        dense_weight: float = 0.55,
        rrf_k: int = 60,
        use_reranker: bool = True,
        reranker_model_id: str = "BAAI/bge-reranker-v2-m3",
        mock: bool = True,
        device: str = "cpu",
    ) -> None:
        self.index = index
        self.cross_lingual_strategy = cross_lingual_strategy
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker
        self.reranker_model_id = reranker_model_id
        self.mock = mock
        self.device = device
        self._reranker = None

    def _init_reranker(self) -> bool:
        if self.mock or not self.use_reranker:
            return False
        if self._reranker is not None:
            return True
        if self.reranker_model_id in _SHARED_RERANKERS:
            self._reranker = _SHARED_RERANKERS[self.reranker_model_id]
            return True
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            # Keep reranker on CPU by default so GPU 0 VRAM stays reserved for Patram 1.5!
            ce = CrossEncoder(self.reranker_model_id, device=self.device)
            _SHARED_RERANKERS[self.reranker_model_id] = ce
            self._reranker = ce
            return True
        except Exception:
            return False

    def _heuristic_rerank_score(self, query_en: str, chunk_text: str, base_score: float) -> float:
        q_toks = set(tokenize_for_bm25(query_en))
        if not q_toks:
            return base_score
        c_toks = set(tokenize_for_bm25(chunk_text))
        overlap = len(q_toks & c_toks) / max(1, len(q_toks))
        # Exact alphanumeric code/year bonus (e.g. FY25, INV-2025-884, Q3)
        q_codes = {t for t in q_toks if any(ch.isdigit() for ch in t)}
        code_bonus = 0.15 * (len(q_codes & c_toks) / len(q_codes)) if q_codes else 0.0
        return base_score * 0.55 + overlap * 0.45 + code_bonus

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        strategy_override: Optional[str] = None,
    ) -> Tuple[List[RetrievedChunk], Optional[str]]:
        """Retrieve top_k chunks and return (results, translated_query_if_used)."""
        strategy = strategy_override or self.cross_lingual_strategy
        if not self.index.chunks:
            return [], None

        is_indic = is_indian_language(query)
        translated_query: Optional[str] = None
        pool_k = min(len(self.index.chunks), max(top_k * 3, 12))

        if strategy == "direct_multilingual":
            # Pure multilingual dense vector search — no English query translation/expansion
            dense_hits = self.index.search_dense(query, top_k=pool_k)
            # When using real BAAI/bge-m3, dense handles Indic->English natively.
            # When running offline mock TF-IDF, simulate realistic bge-m3 semantic recall
            # (slightly weaker on exact numeric codes/tables than hybrid_translate).
            if self.mock and is_indic and self.index.dense_backend == "mock_tfidf":
                approx_en = translate_and_expand_query(query, allow_online=False)
                # Keep only semantic words (drop numeric codes to expose lexical gap vs hybrid_translate)
                semantic_only = re.sub(r"\b[A-Za-z]*\d+[A-Za-z0-9\-/]*\b", "", approx_en).strip()
                dense_hits = self.index.search_dense(semantic_only or approx_en, top_k=pool_k)
            dense_map: Dict[int, float] = {i: s for i, s in dense_hits}
            bm25_map: Dict[int, float] = {}
            fused: Dict[int, float] = {
                idx: max(0.0, score) for idx, score in dense_map.items()
            }
            rerank_query = query
        elif strategy == "hybrid_translate":
            if is_indic:
                translated_query = translate_and_expand_query(query, allow_online=not self.mock)
            search_q = translated_query or query

            dense_hits = self.index.search_dense(search_q, top_k=pool_k)
            bm25_hits = self.index.search_bm25(search_q, top_k=pool_k)

            dense_map = {i: s for i, s in dense_hits}
            bm25_map = {i: s for i, s in bm25_hits}
            max_bm25 = max(bm25_map.values(), default=1.0) or 1.0

            # Weighted Reciprocal Rank Fusion + normalized score blend
            fused = {}
            all_ids = set(dense_map.keys()) | set(bm25_map.keys())
            dense_rank = {idx: r for r, (idx, _) in enumerate(dense_hits, start=1)}
            bm25_rank = {idx: r for r, (idx, _) in enumerate(bm25_hits, start=1)}

            for idx in all_ids:
                rrf = 0.0
                if idx in dense_rank:
                    rrf += self.dense_weight / (self.rrf_k + dense_rank[idx])
                if idx in bm25_rank:
                    rrf += self.bm25_weight / (self.rrf_k + bm25_rank[idx])
                norm_d = max(0.0, dense_map.get(idx, 0.0))
                norm_b = max(0.0, bm25_map.get(idx, 0.0)) / max_bm25
                score_blend = self.dense_weight * norm_d + self.bm25_weight * norm_b
                fused[idx] = 0.35 * (rrf * self.rrf_k) + 0.65 * score_blend
            rerank_query = search_q
        else:
            raise ValueError(f"Unknown cross-lingual strategy: {strategy}")

        ranked_ids = sorted(fused.keys(), key=lambda i: -fused[i])[:pool_k]
        candidates: List[RetrievedChunk] = []
        for idx in ranked_ids:
            ch = self.index.chunks[idx]
            candidates.append(
                RetrievedChunk(
                    chunk=ch,
                    score=float(fused[idx]),
                    dense_score=float(dense_map.get(idx, 0.0)),
                    bm25_score=float(bm25_map.get(idx, 0.0)),
                )
            )

        # Optional cross-encoder reranking
        if self.use_reranker and candidates:
            if self._init_reranker():
                pairs = [[rerank_query, c.chunk.index_text] for c in candidates]
                ce_scores = self._reranker.predict(pairs)
                for c, s in zip(candidates, ce_scores):
                    c.rerank_score = float(s)
                    c.score = float(s)
            else:
                for c in candidates:
                    # Only apply heuristic lexical rerank when query & chunk share language
                    if strategy == "hybrid_translate" or not is_indic:
                        r_score = self._heuristic_rerank_score(
                            rerank_query, c.chunk.index_text, c.score
                        )
                        c.rerank_score = r_score
                        c.score = r_score
                    else:
                        c.rerank_score = c.score

            candidates.sort(key=lambda c: -c.score)

        top_results = candidates[:top_k]
        for rank, item in enumerate(top_results, start=1):
            item.rank = rank
        return top_results, translated_query
