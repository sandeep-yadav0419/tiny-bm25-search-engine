# Tiny BM25 Search Engine

A dependency-free search engine that builds an inverted index and ranks documents with BM25. Every result exposes per-term score contributions, making ranking behavior easy to explain in interviews.

## Features

- Tokenization and stop-word removal
- Inverted index for fast candidate retrieval
- BM25 length normalization and inverse-document frequency
- Deterministic tie-breaking and explainable term scores
- JSONL dataset loader, CLI, tests, and CI

## Run

```bash
python search_engine.py "search ranking" --documents data/documents.jsonl
python -m unittest discover -s tests -v
```

Input documents use one JSON object per line:

```json
{"id":"doc-1","title":"Example","text":"Document body"}
```

## Complexity

- Indexing: `O(total tokens)`
- Candidate retrieval: proportional to matching posting lists
- Ranking: `O(candidate documents × query terms)`

## Ideas to extend

Add stemming, phrase queries, field boosts, index persistence, pagination, and offline relevance evaluation with NDCG.

Built by **Sandeep Yadav**.
