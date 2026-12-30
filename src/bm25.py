"""Implementasi Okapi BM25."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from .indexing import DEFAULT_INDEX, load_index
from .preprocessing import preprocess_query


class BM25Retriever:
    def __init__(self, index: dict, k1: float = 1.2, b: float = 0.75):
        self.index = index
        self.k1 = k1
        self.b = b
        self.n_docs = int(index["metadata"]["jumlah_dokumen"])
        self.avg_doc_length = float(index["metadata"]["rata_rata_panjang_dokumen"])
        self.doc_length = {
            doc_id: int(document["length"]) for doc_id, document in index["documents"].items()
        }
        self.idf: dict[str, float] = {}
        for term, entry in index["index"].items():
            df = int(entry["df"])
            self.idf[term] = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def candidates(self, query_tokens: list[str]) -> set[str]:
        result: set[str] = set()
        for term in set(query_tokens):
            entry = self.index["index"].get(term)
            if entry:
                result.update(entry["postings"].keys())
        return result

    def term_score(self, term: str, tf: int, doc_id: str) -> float:
        if tf <= 0 or term not in self.idf:
            return 0.0
        dl = self.doc_length.get(doc_id, 0)
        denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_doc_length)
        return self.idf[term] * (tf * (self.k1 + 1)) / denominator

    def score_document(self, query_tokens: list[str], doc_id: str) -> tuple[float, list[dict]]:
        contributions = []
        score = 0.0
        q_counts = Counter(query_tokens)
        for term, qtf in q_counts.items():
            entry = self.index["index"].get(term)
            if not entry:
                continue
            tf = int(entry["postings"].get(doc_id, {}).get("tf", 0))
            contribution = qtf * self.term_score(term, tf, doc_id)
            score += contribution
            contributions.append(
                {
                    "term": term,
                    "qtf": qtf,
                    "tf_dokumen": tf,
                    "idf": self.idf.get(term, 0.0),
                    "panjang_dokumen": self.doc_length.get(doc_id, 0),
                    "kontribusi": contribution,
                }
            )
        contributions.sort(key=lambda item: item["kontribusi"], reverse=True)
        return score, contributions

    def score_query(self, query_tokens: list[str]) -> list[tuple[str, float]]:
        if not query_tokens:
            return []
        q_counts = Counter(query_tokens)
        scores = []
        for doc_id in self.candidates(query_tokens):
            score, _ = self.score_document(query_tokens, doc_id)
            if score > 0:
                scores.append((doc_id, score))
        scores.sort(key=lambda item: (-item[1], int(item[0][1:])))
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        return self.score_query(preprocess_query(query))[:top_k]

    def explain(self, query: str, doc_id: str) -> dict:
        tokens = preprocess_query(query)
        score, contributions = self.score_document(tokens, doc_id)
        return {
            "query": query,
            "query_tokens": tokens,
            "doc_id": doc_id,
            "k1": self.k1,
            "b": self.b,
            "avg_doc_length": self.avg_doc_length,
            "panjang_dokumen": self.doc_length.get(doc_id, 0),
            "score": score,
            "contributions": contributions,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pencarian BM25")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()

    index = load_index(args.index)
    retriever = BM25Retriever(index, k1=args.k1, b=args.b)
    results = retriever.search(args.query, args.top_k)
    if not results:
        print("Tidak ada dokumen yang cocok.")
        return
    for rank, (doc_id, score) in enumerate(results, start=1):
        document = index["documents"][doc_id]
        print(f"{rank:2d}. {doc_id} {score:.6f} {document['title']}")


if __name__ == "__main__":
    main()
