"""Semantic Retrieval Lab: hybrid retrieval with an offline evaluation harness."""
from .index import HybridIndex, Document, SearchResult
from .evaluate import evaluate, EvalReport

__all__ = ["HybridIndex", "Document", "SearchResult", "evaluate", "EvalReport"]
__version__ = "1.0.0"
