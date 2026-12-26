# Semantic Retrieval Lab

A small, dependency-free retrieval engine in Python — **hybrid TF-IDF + BM25
ranking fused with Reciprocal Rank Fusion**, an **abstention guardrail**, and an
**offline evaluation harness** that measures quality before anyone trusts it.

Built as a focused study of the retrieval layer behind LLM features: company
profiles, role descriptions and previously accepted messages go in; ranked,
verifiable context comes out — or nothing, when confidence is too low.

## Why hybrid?

TF-IDF cosine and BM25 fail in different ways. TF-IDF is length-normalized and
smooth; BM25 saturates term frequency and rewards rare-term matches. Fusing
their *ranks* with Reciprocal Rank Fusion (RRF) combines both without needing
to calibrate two incompatible score scales.

## The guardrail: abstention

An LLM assistant that retrieves the wrong company profile will confidently
invent facts. So search can **abstain**: a coverage check requires a real
fraction of the query's distinct terms to appear in a document before it is
returned. One shared word (a football "match" vs. "matching findings") must not
make an out-of-scope query look confident.

## Measured, not vibes

The demo corpus (24 documents: companies, roles, accepted outreach messages,
technical notes) ships with 24 labelled queries, including 3 out-of-scope
queries that must return nothing.

```bash
PYTHONPATH=src python -m retrieval_lab.cli eval
```

```
queries evaluated : 24
Recall@1          : 0.968
Recall@3          : 1.000
Recall@5          : 1.000
MRR               : 1.000
nDCG@5            : 1.000
Abstention acc.   : 1.000
```

Honest scope: this is a small labelled set I wrote, so these numbers prove the
harness works and the ranker behaves — not production quality. The harness is
the point: swap in real labelled queries and the same code reports the truth.

## Try it

```bash
PYTHONPATH=src python -m retrieval_lab.cli search "embeddings and vector search evaluation"
# 1. [role-ml] Machine Learning Engineer role (score=0.0328, tfidf_rank=1, bm25_rank=1)
# 2. [doc-embeddings] Embeddings explained ...

PYTHONPATH=src python -m retrieval_lab.cli search "chocolate cake recipe" --min-score 0
# No confident match — abstaining instead of guessing.
```

## Use it as a library

```python
from retrieval_lab import Document, HybridIndex, evaluate

index = HybridIndex().add([
    Document(id="co-1", title="NorthPay", text="Payment APIs for marketplaces..."),
    Document(id="co-2", title="MediTrack", text="Remote patient monitoring..."),
])

for result in index.search("payments for sellers", top_k=3, min_coverage=0.3):
    print(result.document.id, result.score, result.tfidf_rank, result.bm25_rank)
```

## Design decisions

- **Zero runtime dependencies.** Standard-library Python only (>= 3.10), so
  anyone can clone and run it. A sentence-transformers backend can replace the
  TF-IDF vectors later without changing the public API.
- **Deterministic ranking.** Ties break by document order, never by hash or
  clock, so evaluation results are reproducible.
- **Tests cover the failure paths**: out-of-scope abstention, empty and
  stopword-only queries, determinism, and adding documents after build.

```bash
python -m pytest tests -q   # 10 passed
```

## Arabic retrieval (1.1.0)

1.0.0 silently deleted Arabic in the tokenizer (`ascii/ignore`), so every
Arabic query abstained. 1.1.0 keeps Arabic, folds diacritics/tatweel and
alef/ya/ta-marbuta variants, drops Arabic stopwords, and applies conservative
light stemming. Measured on 30 real Arabic Wikipedia intros (CC BY-SA 4.0,
fetched live by `scripts/arabic_benchmark.py`, not bundled) with 23
hand-labelled Arabic paraphrase queries at `min_coverage=0.25`:
**Recall@1 0.000 -> 0.750, Recall@5 0.900, MRR 0.812, abstention 0.667**
(`docs/arabic-benchmark.json`). Honest ceiling: lexical matching cannot
bridge paraphrases with no shared roots, and one of three out-of-scope
queries still returns a document — that is printed, not hidden. English
demo metrics above are unchanged.

![Arabic benchmark, real output](docs/screenshots/01-arabic-benchmark.png)

## Roadmap

- Optional dense-embedding backend (sentence-transformers) behind the same API
- Caching layer keyed by document version, with latency measurement
- Larger labelled query set and per-query failure report

## License

MIT — see [LICENSE](LICENSE).

Built by [Sharif Al-Mahmodi](https://github.com/sharifalmahmodi), final-year IT student
at Saba University, Yemen.
