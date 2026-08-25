"""A compact inverted index and BM25 search engine built from scratch."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = {"a", "an", "and", "are", "for", "in", "is", "of", "on", "the", "to", "with"}


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOP_WORDS]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    title: str
    score: float
    matched_terms: dict[str, float]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1")
        self.k1, self.b = k1, b
        self.documents: dict[str, Document] = {}
        self.term_frequencies: dict[str, Counter[str]] = {}
        self.document_frequencies: Counter[str] = Counter()
        self.inverted_index: dict[str, set[str]] = defaultdict(set)
        self.average_length = 0.0

    def build(self, documents: Iterable[Document]) -> None:
        self.documents.clear()
        self.term_frequencies.clear()
        self.document_frequencies.clear()
        self.inverted_index.clear()
        total_length = 0

        for document in documents:
            if document.id in self.documents:
                raise ValueError(f"duplicate document id: {document.id}")
            terms = tokenize(f"{document.title} {document.text}")
            frequencies = Counter(terms)
            self.documents[document.id] = document
            self.term_frequencies[document.id] = frequencies
            total_length += sum(frequencies.values())
            for term in frequencies:
                self.document_frequencies[term] += 1
                self.inverted_index[term].add(document.id)

        self.average_length = total_length / len(self.documents) if self.documents else 0.0

    def _idf(self, term: str) -> float:
        document_count = len(self.documents)
        frequency = self.document_frequencies[term]
        return math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_terms = Counter(tokenize(query))
        candidates: set[str] = set()
        for term in query_terms:
            candidates.update(self.inverted_index.get(term, set()))

        hits: list[SearchHit] = []
        for document_id in candidates:
            frequencies = self.term_frequencies[document_id]
            length = sum(frequencies.values())
            contributions: dict[str, float] = {}
            for term, query_frequency in query_terms.items():
                term_frequency = frequencies[term]
                if not term_frequency:
                    continue
                length_norm = 1 - self.b + self.b * length / (self.average_length or 1)
                contribution = self._idf(term) * (
                    term_frequency * (self.k1 + 1) / (term_frequency + self.k1 * length_norm)
                )
                contributions[term] = round(contribution * query_frequency, 4)

            score = sum(contributions.values())
            document = self.documents[document_id]
            hits.append(SearchHit(document_id, document.title, round(score, 4), contributions))

        return sorted(hits, key=lambda hit: (-hit.score, hit.document_id))[:limit]


def load_jsonl(path: Path) -> list[Document]:
    documents = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            documents.append(Document(**json.loads(line)))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSONL at line {line_number}") from exc
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--documents", type=Path, default=Path("data/documents.jsonl"))
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    index = BM25Index()
    index.build(load_jsonl(args.documents))
    print(json.dumps([asdict(hit) for hit in index.search(args.query, args.limit)], indent=2))


if __name__ == "__main__":
    main()
