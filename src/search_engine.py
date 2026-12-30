"""Mesin pencari Tugas 3: TF-IDF, BM25, Semantic Search, dan Hybrid (RRF)."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import pandas as pd

from .bm25 import BM25Retriever
from .hybrid_search import DEFAULT_DEPTH as HYBRID_DEPTH
from .hybrid_search import DEFAULT_RRF_K, HybridRetriever
from .indexing import DEFAULT_INDEX, load_index
from .preprocessing import preprocess_query
from .semantic_search import (
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_MODEL,
    SemanticSearch,
)
from .tfidf_retrieval import TFIDFRetriever

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = BASE_DIR / "data" / "dataset_preprocessed.csv"

METHODS = ("tfidf", "bm25", "semantic", "hybrid")
METHOD_LABELS = {
    "tfidf": "TF-IDF + Cosine",
    "bm25": "BM25",
    "semantic": "Semantic Search (E5)",
    "hybrid": "Hybrid (RRF BM25 + Semantic)",
}


def _surface_terms(query: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z]+", query) if len(token) > 1]


def highlight_html(text: str, query: str) -> str:
    escaped = html.escape(text)
    terms = _surface_terms(query)
    if not terms:
        return escaped
    pattern = re.compile(
        r"\b("
        + "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
        + r")\w*",
        re.IGNORECASE,
    )

    def replace(match: re.Match) -> str:
        return f"<mark>{html.escape(match.group(0))}</mark>"

    return pattern.sub(replace, escaped)


def make_snippet(
    content: str,
    query: str,
    window: int = 30,
    highlight: bool = True,
) -> tuple[str, str]:
    if not isinstance(content, str) or not content.strip():
        return "", ""
    words = content.split()
    if not words:
        return "", ""
    terms = _surface_terms(query)
    match_index = None
    if terms:
        lowered = [re.sub(r"^\W+|\W+$", "", word.lower()) for word in words]
        for index, word in enumerate(lowered):
            if any(word == term or word.startswith(term) for term in terms):
                match_index = index
                break
    if match_index is None:
        match_index = 0
    start = max(0, match_index - window // 2)
    end = min(len(words), start + window)
    start = max(0, end - window)
    snippet_words = words[start:end]
    text = " ".join(snippet_words)
    if start > 0:
        text = "..." + text
    if end < len(words):
        text = text + "..."

    if not highlight:
        return text, html.escape(text)
    return text, highlight_html(text, query)


class SearchEngine:
    def __init__(
        self,
        dataset_path: Path = DEFAULT_DATASET,
        index_path: Path = DEFAULT_INDEX,
        model_name: str = DEFAULT_MODEL,
        embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
        k1: float = 1.2,
        b: float = 0.75,
        rrf_k: int = DEFAULT_RRF_K,
        hybrid_depth: int = HYBRID_DEPTH,
    ):
        self.dataset = pd.read_csv(dataset_path, encoding="utf-8")
        self.dataset["content_clean"] = self.dataset["content_clean"].fillna("").astype(str)
        self.dataset["title"] = self.dataset["title"].fillna("").astype(str)
        self.documents = {
            str(row.doc_id): row for row in self.dataset.itertuples(index=False)
        }
        self.index = load_index(index_path)
        self.tfidf = TFIDFRetriever(self.index)
        self.bm25 = BM25Retriever(self.index, k1=k1, b=b)
        self.semantic = SemanticSearch(
            dataset_path=dataset_path,
            model_name=model_name,
            embeddings_dir=embeddings_dir,
        )
        self.hybrid = HybridRetriever(
            self.bm25, self.semantic, rrf_k=rrf_k, depth=hybrid_depth
        )

    # ---------------------------------------------------------------- ranking
    def rank(self, query: str, method: str) -> list[tuple[str, float]]:
        if method not in METHODS:
            raise ValueError(f"Metode tidak dikenal: {method!r}. Pilihan: {METHODS}")
        if not isinstance(query, str) or not query.strip():
            return []
        if method in {"tfidf", "bm25"}:
            tokens = preprocess_query(query)
            if not tokens:
                return []
            retriever = self.bm25 if method == "bm25" else self.tfidf
            return retriever.score_query(tokens)
        if method == "semantic":
            return self.semantic.search(query, top_k=None)
        return self.hybrid.score_query(query)

    # -------------------------------------------------------------- formatting
    def _format_classic(
        self, ranked: list[tuple[str, float]], query: str, method: str, top_k: int
    ) -> list[dict]:
        results = []
        for rank, (doc_id, score) in enumerate(ranked[:top_k], start=1):
            document = self.documents.get(doc_id)
            metadata = self.index["documents"].get(doc_id, {})
            if document is None:
                continue
            snippet, snippet_html = make_snippet(document.content_clean, query)
            results.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "title": metadata.get("title", document.title),
                    "url": metadata.get("url", document.url),
                    "score": float(score),
                    "snippet": snippet,
                    "snippet_html": snippet_html,
                    "snippet_score": None,
                    "snippet_source": "keyword window",
                    "content_clean": document.content_clean,
                    "method": method,
                }
            )
        return results

    def _format_semantic(
        self,
        ranked: list[tuple[str, float]],
        query: str,
        method: str,
        top_k: int,
        query_embedding=None,
    ) -> list[dict]:
        if query_embedding is None:
            query_embedding = self.semantic.encode_query(query)
        results = []
        for rank, (doc_id, score) in enumerate(ranked[:top_k], start=1):
            document = self.documents.get(doc_id)
            if document is None:
                continue
            if query_embedding is not None:
                snippet, snippet_score = self.semantic.best_sentence(query_embedding, doc_id)
            else:
                snippet, snippet_score = "", 0.0
            results.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "title": document.title,
                    "url": document.url,
                    "score": float(score),
                    "snippet": snippet,
                    "snippet_html": highlight_html(snippet, query),
                    "snippet_score": snippet_score,
                    "snippet_source": "kalimat paling mirip (embedding)",
                    "content_clean": document.content_clean,
                    "method": method,
                }
            )
        return results

    # ----------------------------------------------------------------- search
    def search(self, query: str, method: str = "tfidf", top_k: int = 10) -> list[dict]:
        ranked = self.rank(query, method)
        if not ranked:
            return []
        if method in {"tfidf", "bm25"}:
            return self._format_classic(ranked, query, method, top_k)
        return self._format_semantic(ranked, query, method, top_k)

    def compare(self, query: str, top_k: int = 10, methods=None) -> dict:
        methods = tuple(methods) if methods is not None else METHODS
        tokens = preprocess_query(query)
        if not isinstance(query, str) or not query.strip():
            return {"query": query, "tokens": [], "results": {method: [] for method in methods}}
        payload: dict[str, list[dict]] = {}
        query_embedding = None
        for method in methods:
            ranked = self.rank(query, method)
            if method in {"tfidf", "bm25"}:
                payload[method] = self._format_classic(ranked, query, method, top_k)
            else:
                if query_embedding is None:
                    query_embedding = self.semantic.encode_query(query)
                payload[method] = self._format_semantic(
                    ranked, query, method, top_k, query_embedding=query_embedding
                )
        return {"query": query, "tokens": tokens, "results": payload}

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        metadata = self.index["metadata"]
        semantic_stats = self.semantic.stats()
        return {
            "jumlah_dokumen": metadata["jumlah_dokumen"],
            "jumlah_term_unik": metadata["jumlah_term_unik"],
            "total_token": metadata["total_token"],
            "rata_rata_panjang_dokumen": metadata["rata_rata_panjang_dokumen"],
            "k1": self.bm25.k1,
            "b": self.bm25.b,
            "model_embedding": semantic_stats["model_name"],
            "dimensi_embedding": semantic_stats["dimension"],
            "max_seq_length": semantic_stats["max_seq_length"],
            "cache_embedding_tersedia": semantic_stats["cache_tersedia"],
            "rrf_k": self.hybrid.rrf_k,
            "hybrid_depth": self.hybrid.depth,
        }


def _print_results(results: list[dict], method: str) -> None:
    if not results:
        print("Tidak ada dokumen yang cocok dengan query.")
        return
    print(f"Metode: {METHOD_LABELS.get(method, method)} | Jumlah hasil: {len(results)}")
    for item in results:
        print(f"\n[{item['rank']}] {item['title']}")
        print(f"    doc_id : {item['doc_id']}")
        print(f"    URL    : {item['url']}")
        print(f"    Skor   : {item['score']:.6f}")
        print(f"    Cuplikan: {item['snippet']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesin pencari Tugas 3 IR (semantic + klasik + hybrid)")
    parser.add_argument("query", help="Query pencarian")
    parser.add_argument(
        "--method",
        choices=["tfidf", "bm25", "semantic", "hybrid", "all"],
        default="semantic",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    args = parser.parse_args()

    engine = SearchEngine(
        args.dataset,
        args.index,
        model_name=args.model,
        embeddings_dir=args.embeddings_dir,
    )
    methods = METHODS if args.method == "all" else (args.method,)
    comparison = engine.compare(args.query, args.top_k, methods=methods)
    for index, method in enumerate(methods):
        if index:
            print("\n" + "=" * 70)
        _print_results(comparison["results"][method], method)


if __name__ == "__main__":
    main()
