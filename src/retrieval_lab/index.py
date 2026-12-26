"""Hybrid retrieval index: TF-IDF cosine + BM25, fused with Reciprocal Rank Fusion.

Design notes
------------
* Zero runtime dependencies: the whole index is standard-library Python, so
  anyone can clone and run it. An optional sentence-transformers backend can
  replace the TF-IDF vectors without changing the public API.
* Two rankers with different failure modes (TF-IDF cosine is length-normalized
  and smooth; BM25 saturates term frequency and rewards rare-term matches) are
  fused with RRF, which needs no score calibration between them.
* Search can abstain: below a confidence threshold it returns no results
  instead of confidently returning the wrong document. In an LLM pipeline
  this is the guardrail that stops retrieval from feeding hallucinated context.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .tokenize import tokenize


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float          # fused RRF score
    tfidf_rank: int | None
    bm25_rank: int | None


class HybridIndex:
    def __init__(self, *, bm25_k1: float = 1.5, bm25_b: float = 0.75, rrf_k: int = 60):
        # 1.1.0: refuse nonsense parameters by name instead of silently
        # producing meaningless rankings (negative k1, b outside [0,1],
        # rrf_k <= 0 could even divide by zero at rank == -rrf_k).
        if isinstance(bm25_k1, bool) or not isinstance(bm25_k1, (int, float)) or not bm25_k1 > 0:
            raise ValueError(f"bm25_k1 must be a positive number, got {bm25_k1!r}")
        if isinstance(bm25_b, bool) or not isinstance(bm25_b, (int, float)) or not 0.0 <= bm25_b <= 1.0:
            raise ValueError(f"bm25_b must be between 0 and 1, got {bm25_b!r}")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError(f"rrf_k must be a positive int, got {rrf_k!r}")
        self.bm25_k1, self.bm25_b, self.rrf_k = bm25_k1, bm25_b, rrf_k
        self._docs: list[Document] = []
        self._tf: list[Counter] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._avg_len = 0.0
        self._postings: dict[str, set[int]] = defaultdict(set)

    # ------------------------------------------------------------------ build
    def add(self, documents: list[Document]) -> "HybridIndex":
        documents = list(documents)
        seen = {d.id for d in self._docs}
        for doc in documents:
            if not isinstance(doc, Document):
                raise TypeError(f"documents must be Document, got {type(doc).__name__}")
            if not doc.id or not isinstance(doc.id, str):
                raise ValueError(f"document id must be a non-empty str, got {doc.id!r}")
            if doc.id in seen:
                raise ValueError(f"duplicate document id: {doc.id!r}")
            seen.add(doc.id)
        self._docs.extend(documents)
        self._rebuild()
        return self

    def _rebuild(self) -> None:
        self._tf = [Counter(tokenize(f"{d.title} {d.text}")) for d in self._docs]
        n = len(self._docs)
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        # Smoothed idf (sklearn-style): never zero, never negative.
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._vectors = []
        for tf in self._tf:
            vec = {t: (1 + math.log(c)) * self._idf[t] for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._vectors.append({t: v / norm for t, v in vec.items()})
        lengths = [sum(tf.values()) for tf in self._tf]
        self._avg_len = (sum(lengths) / n) if n else 0.0
        self._postings = defaultdict(set)
        for i, tf in enumerate(self._tf):
            for term in tf:
                self._postings[term].add(i)

    # ---------------------------------------------------------------- scoring
    def _tfidf_scores(self, query_terms: list[str]) -> dict[int, float]:
        qtf = Counter(query_terms)
        qvec = {t: (1 + math.log(c)) * self._idf.get(t, 0.0) for t, c in qtf.items()}
        norm = math.sqrt(sum(v * v for v in qvec.values()))
        if norm == 0:
            return {}
        qvec = {t: v / norm for t, v in qvec.items()}
        scores: dict[int, float] = defaultdict(float)
        for term, weight in qvec.items():
            for i in self._postings.get(term, ()):
                scores[i] += weight * self._vectors[i].get(term, 0.0)
        return dict(scores)

    def _bm25_scores(self, query_terms: list[str]) -> dict[int, float]:
        n = len(self._docs)
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_terms):
            postings = self._postings.get(term, ())
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i in postings:
                tf = self._tf[i][term]
                doc_len = sum(self._tf[i].values())
                denom = tf + self.bm25_k1 * (1 - self.bm25_b + self.bm25_b * doc_len / (self._avg_len or 1))
                scores[i] += idf * tf * (self.bm25_k1 + 1) / denom
        return dict(scores)

    @staticmethod
    def _ranks(scores: dict[int, float]) -> dict[int, int]:
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return {doc: rank + 1 for rank, (doc, _) in enumerate(ordered) if scores[doc] > 0}

    # ----------------------------------------------------------------- search
    def search(self, query: str, *, top_k: int = 5, min_score: float = 0.0, min_coverage: float = 0.0) -> list[SearchResult]:
        """Return up to ``top_k`` results. Empty list means the index abstains."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive int, got {top_k!r}")
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError(f"min_coverage must be between 0 and 1, got {min_coverage!r}")
        if min_score < 0:
            raise ValueError(f"min_score must be >= 0, got {min_score!r}")
        terms = tokenize(query)
        if not terms or not self._docs:
            return []
        tfidf_ranks = self._ranks(self._tfidf_scores(terms))
        bm25_ranks = self._ranks(self._bm25_scores(terms))
        fused: dict[int, float] = defaultdict(float)
        for ranks in (tfidf_ranks, bm25_ranks):
            for doc, rank in ranks.items():
                fused[doc] += 1.0 / (self.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        distinct = set(terms)
        results = []
        for i, score in ordered:
            if score < min_score:
                continue
            # Coverage guardrail: a single shared word ("match") must not make
            # an out-of-scope query look confident. Require a real fraction of
            # the query's distinct terms to appear in the document.
            coverage = len(distinct & self._tf[i].keys()) / len(distinct)
            if coverage < min_coverage:
                continue
            results.append(SearchResult(self._docs[i], score, tfidf_ranks.get(i), bm25_ranks.get(i)))
            if len(results) == top_k:
                break
        return results

    def __len__(self) -> int:
        return len(self._docs)
