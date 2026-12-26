# Changelog

## 1.1.0 — 2026-12-26
- Arabic retrieval: the 1.0.0 tokenizer deleted Arabic (`ascii/ignore`), so
  every Arabic query abstained. Unicode tokenization with Arabic folding
  (diacritics/tatweel/alef/ya/ta-marbuta), Arabic stopwords and conservative
  light stemming. Measured on 30 Arabic Wikipedia intros + 23 labelled
  queries: Recall@1 0.000 -> 0.750, Recall@5 0.900, MRR 0.812, abstention
  0.667 at min_coverage=0.25 (docs/arabic-benchmark.json,
  scripts/arabic_benchmark.py). English demo metrics unchanged.
- Validation by name: duplicate document ids, invalid BM25/RRF parameters,
  top_k/min_coverage/min_score, malformed labelled evaluation items.
- CI workflow (Python 3.10-3.12), real-output screenshot, README author link.

## 1.0.0
- Hybrid TF-IDF + BM25 with RRF, abstention guardrail, evaluation harness.
