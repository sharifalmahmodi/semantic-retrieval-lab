"""Offline evaluation harness: measure retrieval before trusting it.

Metrics (computed over labelled queries with known relevant documents):
  Recall@k  - fraction of relevant docs found in the top k
  MRR       - mean reciprocal rank of the first relevant doc
  nDCG@k    - ranking quality with position discount
  Abstention accuracy - how often out-of-scope queries correctly return nothing
"""
from __future__ import annotations
import math
from dataclasses import dataclass

from .index import HybridIndex


@dataclass(frozen=True)
class EvalReport:
    queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    abstention_accuracy: float | None

    def summary(self) -> str:
        lines = [
            f"queries evaluated : {self.queries}",
            f"Recall@1          : {self.recall_at_1:.3f}",
            f"Recall@3          : {self.recall_at_3:.3f}",
            f"Recall@5          : {self.recall_at_5:.3f}",
            f"MRR               : {self.mrr:.3f}",
            f"nDCG@5            : {self.ndcg_at_5:.3f}",
        ]
        if self.abstention_accuracy is not None:
            lines.append(f"Abstention acc.   : {self.abstention_accuracy:.3f}")
        return "\n".join(lines)


def _dcg(gains: list[int]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate(index: HybridIndex, labelled: list[dict], *, min_score: float = 0.0, min_coverage: float = 0.0) -> EvalReport:
    """``labelled`` items: {"query": str, "relevant": [doc_id, ...]}.
    An empty ``relevant`` list marks an out-of-scope query that must abstain."""
    for item in labelled:
        if not isinstance(item, dict) or "query" not in item or "relevant" not in item:
            raise ValueError(f"labelled item must have 'query' and 'relevant': {item!r}")
        if not isinstance(item["relevant"], (list, tuple)):
            raise ValueError(f"'relevant' must be a list of doc ids: {item!r}")
    in_scope = [q for q in labelled if q["relevant"]]
    out_scope = [q for q in labelled if not q["relevant"]]
    recalls = {1: [], 3: [], 5: []}
    reciprocal_ranks, ndcgs = [], []
    for item in in_scope:
        relevant = set(item["relevant"])
        hits = [r.document.id for r in index.search(item["query"], top_k=5, min_score=min_score, min_coverage=min_coverage)]
        for k in recalls:
            recalls[k].append(len(relevant & set(hits[:k])) / len(relevant))
        rr = next((1.0 / (i + 1) for i, h in enumerate(hits) if h in relevant), 0.0)
        reciprocal_ranks.append(rr)
        gains = [1 if h in relevant else 0 for h in hits]
        ideal = _dcg([1] * min(len(relevant), 5))
        ndcgs.append(_dcg(gains) / ideal if ideal else 0.0)
    abstention = None
    if out_scope:
        correct = sum(1 for q in out_scope if not index.search(q["query"], top_k=5, min_score=min_score, min_coverage=min_coverage))
        abstention = correct / len(out_scope)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return EvalReport(
        queries=len(labelled),
        recall_at_1=mean(recalls[1]), recall_at_3=mean(recalls[3]), recall_at_5=mean(recalls[5]),
        mrr=mean(reciprocal_ranks), ndcg_at_5=mean(ndcgs), abstention_accuracy=abstention,
    )
