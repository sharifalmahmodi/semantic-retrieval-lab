import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retrieval_lab import Document, HybridIndex, evaluate

DATA = Path(__file__).resolve().parents[1] / "data"

def load():
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    return HybridIndex().add([Document(**d) for d in corpus]), queries

def test_top_hit_is_relevant_for_in_scope_queries():
    index, queries = load()
    for item in queries:
        if not item["relevant"]:
            continue
        hits = index.search(item["query"], top_k=3)
        assert hits, item["query"]
        assert hits[0].document.id in item["relevant"], (item["query"], hits[0].document.id)

def test_abstains_on_out_of_scope_queries():
    index, queries = load()
    for item in queries:
        if item["relevant"]:
            continue
        assert index.search(item["query"], top_k=5, min_coverage=0.3) == [], item["query"]

def test_empty_and_stopword_queries_abstain():
    index, _ = load()
    assert index.search("") == []
    assert index.search("the and of") == []

def test_evaluation_metrics_are_strong_and_honest():
    index, queries = load()
    report = evaluate(index, queries, min_coverage=0.3)
    assert report.recall_at_3 >= 0.9
    assert report.mrr >= 0.9
    assert report.abstention_accuracy == 1.0

def test_ranking_is_deterministic():
    index, _ = load()
    first = [r.document.id for r in index.search("embeddings vector search", top_k=5)]
    second = [r.document.id for r in index.search("embeddings vector search", top_k=5)]
    assert first == second

def test_new_documents_are_searchable_after_add():
    index, _ = load()
    index.add([Document(id="new", title="Quantum sensors", text="Quantum sensors measure magnetic fields precisely.")])
    assert index.search("quantum magnetic sensors", top_k=1)[0].document.id == "new"
