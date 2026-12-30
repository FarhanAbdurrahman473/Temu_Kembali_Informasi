"""Hybrid search: Reciprocal Rank Fusion (RRF) antara BM25 dan Semantic Search."""

from __future__ import annotations

import argparse
from typing import Iterable, Sequence

from .preprocessing import preprocess_query

DEFAULT_RRF_K = 60
DEFAULT_DEPTH = 50


def _to_doc_ids(ranking: Sequence) -> list[str]:
    doc_ids = []
    for item in ranking:
        if isinstance(item, str):
            doc_ids.append(item)
        else:
            doc_ids.append(str(item[0]))
    return doc_ids


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence],
    k: int = DEFAULT_RRF_K,
    depth: int | None = None,
) -> list[tuple[str, float]]:
    """Gabungkan beberapa daftar peringkat dengan RRF(d) = sum_i 1 / (k + rank_i(d))."""
    if k <= 0:
        raise ValueError("Parameter k RRF harus > 0")
    scores: dict[str, float] = {}
    for ranking in rankings:
        doc_ids = _to_doc_ids(ranking)
        if depth is not None:
            doc_ids = doc_ids[:depth]
        for rank, doc_id in enumerate(doc_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _doc_sort_key(doc_id: str) -> tuple[int, str]:
    if doc_id.startswith("D") and doc_id[1:].isdigit():
        return (int(doc_id[1:]), doc_id)
    return (10**9, doc_id)


def sort_ranked(ranked: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return sorted(ranked, key=lambda item: (-item[1], _doc_sort_key(item[0])))


class HybridRetriever:
    """RRF dari peringkat BM25 (leksikal) dan semantic search (embedding)."""

    name = "hybrid"

    def __init__(
        self,
        bm25,
        semantic,
        rrf_k: int = DEFAULT_RRF_K,
        depth: int = DEFAULT_DEPTH,
    ):
        self.bm25 = bm25
        self.semantic = semantic
        self.rrf_k = rrf_k
        self.depth = depth

    def component_rankings(self, query: str) -> dict[str, list[tuple[str, float]]]:
        tokens = preprocess_query(query)
        bm25_ranked = self.bm25.score_query(tokens) if tokens else []
        semantic_ranked = self.semantic.search(query, top_k=self.depth)
        return {"bm25": bm25_ranked, "semantic": semantic_ranked}

    def score_query(self, query: str) -> list[tuple[str, float]]:
        if not isinstance(query, str) or not query.strip():
            return []
        components = self.component_rankings(query)
        fused = reciprocal_rank_fusion(
            [components["bm25"], components["semantic"]],
            k=self.rrf_k,
            depth=self.depth,
        )
        return sort_ranked(fused)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        return self.score_query(query)[:top_k]


def main() -> None:
    from .bm25 import BM25Retriever
    from .indexing import DEFAULT_INDEX, load_index
    from .semantic_search import SemanticSearch

    parser = argparse.ArgumentParser(description="Hybrid search BM25 + semantic (RRF)")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    args = parser.parse_args()

    index = load_index(DEFAULT_INDEX)
    bm25 = BM25Retriever(index)
    semantic = SemanticSearch()
    hybrid = HybridRetriever(bm25, semantic, rrf_k=args.rrf_k, depth=args.depth)
    results = hybrid.search(args.query, args.top_k)
    if not results:
        print("Tidak ada dokumen yang cocok.")
        return
    print(f"Query: {args.query} (RRF k={args.rrf_k}, depth={args.depth})")
    for rank, (doc_id, score) in enumerate(results, start=1):
        document = semantic.documents[doc_id]
        print(f"{rank:2d}. {doc_id}  RRF={score:.6f}  {document.title}")


if __name__ == "__main__":
    main()
