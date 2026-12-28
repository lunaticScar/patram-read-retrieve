"""Hybrid FAISS + BM25 Index storing full page, block_type, and legibility metadata.

Production path:
- Dense encoder: `sentence-transformers` (`BAAI/bge-m3` or `intfloat/multilingual-e5-large`)
- Dense store  : `faiss.IndexFlatIP` (cosine similarity on L2-normalized vectors)
- Lexical store: `rank_bm25.BM25Okapi`

Local 8GB RAM / offline fallback:
- Dense encoder: scikit-learn TF-IDF (word + subword char n-grams) L2-normalized vectors
- Lexical store: exact built-in BM25Okapi implementation
"""

from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.schemas import Chunk

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", flags=re.U)


def tokenize_for_bm25(text: str) -> List[str]:
    """Unicode-aware tokenizer that preserves English, numbers, and Devanagari words."""
    # Strip HTML tags before tokenizing so markup attributes don't drown real terms
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return [t.lower() for t in _TOKEN_RE.findall(cleaned)]


class _SimpleBM25:
    """Zero-dependency BM25Okapi matching rank_bm25 semantics."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus_tokens
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, self.doc_count)
        self.doc_freqs: List[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        df: Counter[str] = Counter()
        for tf in self.doc_freqs:
            for term in tf.keys():
                df[term] += 1
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((self.doc_count - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.doc_count, dtype=np.float32)
        if not query_tokens or self.doc_count == 0:
            return scores
        for i in range(self.doc_count):
            tf_map = self.doc_freqs[i]
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(1e-6, self.avgdl))
            s = 0.0
            for q in query_tokens:
                tf = tf_map.get(q, 0)
                if tf > 0:
                    s += self.idf.get(q, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores[i] = s
        return scores


# Process-level cache so ablation sweeps never reload BAAI/bge-m3 onto GPU repeatedly!
_SHARED_ST_MODELS: Dict[str, Any] = {}


class HybridIndex:
    """Stores chunk metadata alongside both dense vector and BM25 lexical indexes."""

    def __init__(
        self,
        embedder_model_id: str = "BAAI/bge-m3",
        mock: bool = True,
        device: str = "cpu",
    ) -> None:
        self.embedder_model_id = embedder_model_id
        self.mock = mock
        self.device = device
        self.chunks: List[Chunk] = []
        self.dense_backend: str = "mock_tfidf" if mock else "sentence_transformers"
        self._st_model = None
        self._faiss_index = None
        self._embeddings: Optional[np.ndarray] = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._bm25: Any = None
        self._bm25_backend: str = "simple_bm25"

    def _init_sentence_transformer(self) -> bool:
        if self.mock:
            return False
        if self._st_model is not None:
            return True
        if self.embedder_model_id in _SHARED_ST_MODELS:
            self._st_model = _SHARED_ST_MODELS[self.embedder_model_id]
            self.dense_backend = f"sentence_transformers:{self.embedder_model_id}"
            return True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            # Keep embedder on CPU by default so GPU 0 VRAM stays reserved for Patram 1.5!
            model = SentenceTransformer(self.embedder_model_id, device=self.device)
            _SHARED_ST_MODELS[self.embedder_model_id] = model
            self._st_model = model
            self.dense_backend = f"sentence_transformers:{self.embedder_model_id}"
            return True
        except Exception:
            self.dense_backend = "mock_tfidf"
            return False

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        if self._init_sentence_transformer():
            vecs = self._st_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        # Fallback: word TF-IDF with mild unicode support
        if self._tfidf is None:
            raise RuntimeError("Index TF-IDF vectorizer is not fitted yet.")
        mat = self._tfidf.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def build(self, chunks: List[Chunk]) -> None:
        """Build dense (FAISS / NumPy cosine) and BM25 indexes over chunks."""
        self.chunks = list(chunks)
        texts = [c.index_text for c in self.chunks]
        if not texts:
            return

        # 1. Dense index
        if self._init_sentence_transformer():
            vecs = self.encode(texts)
        else:
            clean_texts = [re.sub(r"<[^>]+>", " ", t) for t in texts]
            self._tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)[\w\u0900-\u097F]{2,}",
                max_features=8192,
            )
            mat = self._tfidf.fit_transform(clean_texts).toarray().astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = mat / norms

        self._embeddings = vecs
        try:
            import faiss  # type: ignore

            dim = vecs.shape[1]
            idx = faiss.IndexFlatIP(dim)
            idx.add(vecs)
            self._faiss_index = idx
        except ImportError:
            self._faiss_index = None

        # 2. BM25 lexical index
        tokenized = [tokenize_for_bm25(t) for t in texts]
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._bm25 = BM25Okapi(tokenized)
            self._bm25_backend = "rank_bm25"
        except ImportError:
            self._bm25 = _SimpleBM25(tokenized)
            self._bm25_backend = "simple_bm25"

    def search_dense(self, query_text: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return (chunk_idx, cosine_similarity) sorted descending."""
        if not self.chunks or self._embeddings is None:
            return []
        q_vec = self.encode([query_text], is_query=True)
        k = min(top_k, len(self.chunks))

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]

        sims = (self._embeddings @ q_vec[0]).astype(np.float32)
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def search_bm25(self, query_text: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return (chunk_idx, bm25_score) sorted descending."""
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = tokenize_for_bm25(query_text)
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        k = min(top_k, len(self.chunks))
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    def save(self, index_dir: str | Path) -> Path:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "embedder_model_id": self.embedder_model_id,
            "mock": self.mock,
            "dense_backend": self.dense_backend,
            "bm25_backend": self._bm25_backend,
            "chunk_count": len(self.chunks),
            "chunks": [c.to_dict() for c in self.chunks],
        }
        with (out / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        if self._embeddings is not None:
            np.save(out / "embeddings.npy", self._embeddings)
        if self._tfidf is not None:
            with (out / "tfidf.pkl").open("wb") as f:
                pickle.dump(self._tfidf, f)
        if self._faiss_index is not None:
            try:
                import faiss  # type: ignore

                faiss.write_index(self._faiss_index, str(out / "dense.faiss"))
            except Exception:
                pass
        return out

    @classmethod
    def load(cls, index_dir: str | Path) -> "HybridIndex":
        src = Path(index_dir)
        with (src / "chunks.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)

        obj = cls(
            embedder_model_id=meta.get("embedder_model_id", "BAAI/bge-m3"),
            mock=bool(meta.get("mock", True)),
        )
        obj.dense_backend = meta.get("dense_backend", "mock_tfidf")
        obj.chunks = [Chunk.from_dict(c) for c in meta.get("chunks", [])]

        emb_path = src / "embeddings.npy"
        if emb_path.exists():
            obj._embeddings = np.load(emb_path)
        tfidf_path = src / "tfidf.pkl"
        if tfidf_path.exists():
            with tfidf_path.open("rb") as f:
                obj._tfidf = pickle.load(f)
        faiss_path = src / "dense.faiss"
        if faiss_path.exists():
            try:
                import faiss  # type: ignore

                obj._faiss_index = faiss.read_index(str(faiss_path))
            except Exception:
                obj._faiss_index = None

        if obj.chunks:
            tokenized = [tokenize_for_bm25(c.index_text) for c in obj.chunks]
            try:
                from rank_bm25 import BM25Okapi  # type: ignore

                obj._bm25 = BM25Okapi(tokenized)
                obj._bm25_backend = "rank_bm25"
            except ImportError:
                obj._bm25 = _SimpleBM25(tokenized)
                obj._bm25_backend = "simple_bm25"
        return obj
