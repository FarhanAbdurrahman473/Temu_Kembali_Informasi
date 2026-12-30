"""TF-IDF, Vector Space Model, dan cosine similarity."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from .indexing import DEFAULT_INDEX, load_index
from .preprocessing import preprocess_query


def sublinear_tf(tf: int) -> float:
    return 1.0 + math.log10(tf) if tf > 0 else 0.0


def inverse_document_frequency(n_docs: int, df: int) -> float:
    if df <= 0 or n_docs <= 0:
        return 0.0
    return math.log10(n_docs / df)


class TFIDFRetriever:
    def __init__(self, index: dict):
        self.index = index
        self.n_docs = int(index["metadata"]["jumlah_dokumen"])
        self.doc_ids = list(index["documents"].keys())
        self.idf: dict[str, float] = {}
        self.doc_weights: dict[str, dict[str, float]] = {}
        self.doc_norms: dict[str, float] = {}

        for term, entry in index["index"].items():
            df = int(entry["df"])
            idf = inverse_document_frequency(self.n_docs, df)
            self.idf[term] = idf
            if idf == 0:
                continue
            for doc_id, payload in entry["postings"].items():
                weight = sublinear_tf(int(payload["tf"])) * idf
                if weight:
                    self.doc_weights.setdefault(doc_id, {})[term] = weight

        for doc_id in self.doc_ids:
            norm = math.sqrt(sum(weight * weight for weight in self.doc_weights.get(doc_id, {}).values()))
            self.doc_norms[doc_id] = norm
        self._candidates: dict[str, set[str]] = {}

    def query_weights(self, query_tokens: list[str]) -> dict[str, float]:
        counts = Counter(query_tokens)
        weights = {}
        for term, tf in counts.items():
            idf = self.idf.get(term, 0.0)
            if idf:
                weights[term] = sublinear_tf(tf) * idf
        return weights

    def candidates(self, query_tokens: list[str]) -> set[str]:
        result: set[str] = set()
        for term in set(query_tokens):
            entry = self.index["index"].get(term)
            if entry:
                result.update(entry["postings"].keys())
        return result

    def score_document(
        self, query_tokens: list[str], doc_id: str
    ) -> tuple[float, list[dict], float, float]:
        q_weights = self.query_weights(query_tokens)
        q_norm = math.sqrt(sum(weight * weight for weight in q_weights.values()))
        doc_weights = self.doc_weights.get(doc_id, {})
        doc_norm = self.doc_norms.get(doc_id, 0.0)
        contributions = []
        dot = 0.0
        for term, q_weight in q_weights.items():
            d_weight = doc_weights.get(term, 0.0)
            product = q_weight * d_weight
            dot += product
            contributions.append(
                {
                    "term": term,
                    "tf_dokumen": self.index["index"][term]["postings"].get(doc_id, {}).get("tf", 0),
                    "idf": self.idf.get(term, 0.0),
                    "bobot_query": q_weight,
                    "bobot_dokumen": d_weight,
                    "kontribusi_dot": product,
                }
            )
        cosine = dot / (q_norm * doc_norm) if q_norm and doc_norm else 0.0
        contributions.sort(key=lambda item: item["kontribusi_dot"], reverse=True)
        return cosine, contributions, q_norm, doc_norm

    def score_query(self, query_tokens: list[str]) -> list[tuple[str, float]]:
        if not query_tokens:
            return []
        q_weights = self.query_weights(query_tokens)
        if not q_weights:
            return []
        q_norm = math.sqrt(sum(weight * weight for weight in q_weights.values()))
        scores = []
        for doc_id in self.candidates(query_tokens):
            doc_norm = self.doc_norms.get(doc_id, 0.0)
            if not doc_norm:
                continue
            dot = sum(
                q_weight * self.doc_weights.get(doc_id, {}).get(term, 0.0)
                for term, q_weight in q_weights.items()
            )
            if dot:
                scores.append((doc_id, dot / (q_norm * doc_norm)))
        scores.sort(key=lambda item: (-item[1], int(item[0][1:])))
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        return self.score_query(preprocess_query(query))[:top_k]

    def document_vector(self, doc_id: str, top_n: int = 10) -> list[tuple[str, float]]:
        weights = self.doc_weights.get(doc_id, {})
        return sorted(weights.items(), key=lambda item: (-item[1], item[0]))[:top_n]

    def explain(self, query: str, doc_id: str) -> dict:
        tokens = preprocess_query(query)
        cosine, contributions, q_norm, doc_norm = self.score_document(tokens, doc_id)
        return {
            "query": query,
            "query_tokens": tokens,
            "doc_id": doc_id,
            "q_norm": q_norm,
            "doc_norm": doc_norm,
            "cosine": cosine,
            "contributions": contributions,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pencarian TF-IDF + cosine similarity")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()

    index = load_index(args.index)
    retriever = TFIDFRetriever(index)
    results = retriever.search(args.query, args.top_k)
    if not results:
        print("Tidak ada dokumen yang cocok.")
        return
    for rank, (doc_id, score) in enumerate(results, start=1):
        document = index["documents"][doc_id]
        print(f"{rank:2d}. {doc_id} {score:.6f} {document['title']}")


if __name__ == "__main__":
    main()
