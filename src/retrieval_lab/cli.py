"""Command line: search the demo corpus, or run the evaluation harness."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .index import Document, HybridIndex

DATA = Path(__file__).resolve().parents[2] / "data"

def load_index() -> HybridIndex:
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    return HybridIndex().add([Document(**doc) for doc in corpus])

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retrieval-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="search the demo corpus")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--min-score", type=float, default=0.0,
                        help="abstain (return nothing) below this fused score")
    search.add_argument("--min-coverage", type=float, default=0.3,
                        help="abstain unless this fraction of query terms appears in a document")
    sub.add_parser("eval", help="run the offline evaluation harness")
    args = parser.parse_args(argv)
    index = load_index()
    if args.command == "eval":
        queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
        print(evaluate(index, queries, min_coverage=0.3).summary())
        return 0
    results = index.search(args.query, top_k=args.top_k, min_score=args.min_score, min_coverage=args.min_coverage)
    if not results:
        print("No confident match — abstaining instead of guessing.")
        return 0
    for rank, result in enumerate(results, 1):
        print(f"{rank}. [{result.document.id}] {result.document.title} "
              f"(score={result.score:.4f}, tfidf_rank={result.tfidf_rank}, bm25_rank={result.bm25_rank})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
