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

def test_arabic_query_retrieves_arabic_document():
    index = HybridIndex().add([
        Document(id="ar-retrieval", title="استرجاع المعلومات",
                 text="البحث الدلالي يسترجع المستندات ذات الصلة بالاستعلام"),
        Document(id="ar-cooking", title="الطبخ",
                 text="وصفات الطعام والحلويات الشرقية التقليدية"),
    ])
    hits = index.search("البحث الدلالي واسترجاع المستندات", top_k=1, min_coverage=0.25)
    assert hits and hits[0].document.id == "ar-retrieval"

def test_arabic_diacritics_and_variants_fold():
    from retrieval_lab.tokenize import tokenize
    assert tokenize("الإِسْتِرْجَاعُ") == tokenize("الاسترجاع")
    assert tokenize("المدرسة") == tokenize("المدرسه")

def test_duplicate_document_id_refused_by_name():
    index = HybridIndex().add([Document(id="x", title="a", text="alpha beta")])
    try:
        index.add([Document(id="x", title="b", text="gamma delta")])
    except ValueError as exc:
        assert "duplicate document id" in str(exc)
    else:
        raise AssertionError("duplicate id accepted")

def test_invalid_parameters_refused_by_name():
    for kwargs in ({"bm25_k1": 0}, {"bm25_b": 1.5}, {"rrf_k": 0}):
        try:
            HybridIndex(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(kwargs)
    index, _ = load()
    for kwargs in ({"top_k": 0}, {"min_coverage": 1.5}, {"min_score": -1}):
        try:
            index.search("embeddings", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(kwargs)
