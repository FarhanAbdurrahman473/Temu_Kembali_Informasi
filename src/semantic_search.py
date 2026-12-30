"""Semantic search: embedding dokumen & query dengan Sentence Transformers, cosine similarity."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = BASE_DIR / "data" / "dataset_preprocessed.csv"
DEFAULT_EMBEDDINGS_DIR = BASE_DIR / "embeddings"
DEFAULT_MODEL = "intfloat/multilingual-e5-base"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
MAX_SEQ_LENGTH = 512

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def build_document_text(title: str, content: str) -> str:
    title = title.strip() if isinstance(title, str) else ""
    content = content.strip() if isinstance(content, str) else ""
    if title and content:
        return f"{title}. {content}"
    return title or content


def split_sentences(text: str, min_chars: int = 20) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    parts = [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]
    filtered = [part for part in parts if len(part) >= min_chars]
    return filtered or parts


def truncate_words(text: str, max_words: int = 60) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


class SemanticSearch:
    """Mencari dokumen relevan berdasarkan kedekatan vektor embedding (cosine similarity)."""

    def __init__(
        self,
        dataset_path: Path | str = DEFAULT_DATASET,
        model_name: str = DEFAULT_MODEL,
        embeddings_dir: Path | str = DEFAULT_EMBEDDINGS_DIR,
        batch_size: int = 16,
    ):
        self.dataset_path = Path(dataset_path)
        self.model_name = model_name
        self.embeddings_dir = Path(embeddings_dir)
        self.batch_size = batch_size
        self.max_seq_length = MAX_SEQ_LENGTH

        self.dataset = pd.read_csv(self.dataset_path, encoding="utf-8")
        self.dataset["title"] = self.dataset["title"].fillna("").astype(str)
        self.dataset["content_clean"] = self.dataset["content_clean"].fillna("").astype(str)
        self.doc_ids = [str(value) for value in self.dataset["doc_id"].tolist()]
        self.documents = {str(row.doc_id): row for row in self.dataset.itertuples(index=False)}

        self._model = None
        self._embeddings: np.ndarray | None = None
        self._meta: dict | None = None

    # ------------------------------------------------------------------ paths
    @property
    def embeddings_path(self) -> Path:
        return self.embeddings_dir / "doc_embeddings.npy"

    @property
    def doc_ids_path(self) -> Path:
        return self.embeddings_dir / "doc_ids.json"

    @property
    def meta_path(self) -> Path:
        return self.embeddings_dir / "embedding_meta.json"

    # ------------------------------------------------------------------ model
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            model.max_seq_length = self.max_seq_length
            self._model = model
        return self._model

    @property
    def dimension(self) -> int:
        meta = self.meta
        if meta and meta.get("dimension"):
            return int(meta["dimension"])
        model = self.model
        getter = getattr(model, "get_embedding_dimension", None)
        if getter is None:
            getter = model.get_sentence_embedding_dimension
        return int(getter())

    # ------------------------------------------------------------------ cache
    @property
    def meta(self) -> dict | None:
        if self._meta is None and self.meta_path.exists():
            try:
                self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._meta = None
        return self._meta

    def has_cache(self) -> bool:
        if not (self.embeddings_path.exists() and self.doc_ids_path.exists()):
            return False
        try:
            cached_ids = json.loads(self.doc_ids_path.read_text(encoding="utf-8"))
            meta = self.meta or {}
        except (json.JSONDecodeError, OSError):
            return False
        return cached_ids == self.doc_ids and meta.get("model_name") == self.model_name

    def _build_meta(self, dimension: int) -> dict:
        import sentence_transformers
        import torch
        import transformers

        return {
            "model_name": self.model_name,
            "dimension": dimension,
            "max_seq_length": self.max_seq_length,
            "query_prefix": QUERY_PREFIX,
            "passage_prefix": PASSAGE_PREFIX,
            "normalize_embeddings": True,
            "document_text": "title + '. ' + content_clean",
            "jumlah_dokumen": len(self.doc_ids),
            "library_versions": {
                "python": ".".join(map(str, __import__("sys").version_info[:3])),
                "torch": torch.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "transformers": transformers.__version__,
            },
            "dibuat_pada": datetime.now().isoformat(timespec="seconds"),
        }

    def load_embeddings(self) -> np.ndarray:
        if not self.has_cache():
            raise FileNotFoundError(
                "Cache embedding belum tersedia atau tidak cocok dengan model/dataset. "
                "Jalankan: python -m src.semantic_search --build"
            )
        self._embeddings = np.load(self.embeddings_path).astype(np.float32)
        self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return self._embeddings

    @property
    def embeddings(self) -> np.ndarray:
        if self._embeddings is None:
            self.load_embeddings()
        return self._embeddings

    def encode_documents(self, force: bool = False, batch_size: int | None = None) -> np.ndarray:
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        if not force and self.has_cache():
            return self.load_embeddings()

        texts = [
            PASSAGE_PREFIX + build_document_text(row.title, row.content_clean)
            for row in self.dataset.itertuples(index=False)
        ]
        started = time.perf_counter()
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        elapsed = time.perf_counter() - started
        embeddings = np.asarray(embeddings, dtype=np.float32)

        meta = self._build_meta(int(embeddings.shape[1]))
        meta["waktu_encoding_detik"] = round(elapsed, 2)
        np.save(self.embeddings_path, embeddings)
        self.doc_ids_path.write_text(
            json.dumps(self.doc_ids, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._embeddings = embeddings
        self._meta = meta
        return embeddings

    # ---------------------------------------------------------------- encoding
    def encode_query(self, query: str) -> np.ndarray | None:
        if not isinstance(query, str) or not query.strip():
            return None
        embedding = self.model.encode(
            [QUERY_PREFIX + query.strip()],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embedding[0], dtype=np.float32)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        texts = [QUERY_PREFIX + query.strip() for query in queries]
        embeddings = self.model.encode(
            texts,
            batch_size=min(self.batch_size, max(len(texts), 1)),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    # ------------------------------------------------------------------ search
    def cosine_scores(self, query: str) -> np.ndarray:
        """Skor cosine seluruh dokumen (vektor sudah dinormalisasi -> dot product)."""
        query_embedding = self.encode_query(query)
        if query_embedding is None:
            return np.zeros(len(self.doc_ids), dtype=np.float32)
        return self.embeddings @ query_embedding

    def search(self, query: str, top_k: int | None = 10) -> list[tuple[str, float]]:
        query_embedding = self.encode_query(query)
        if query_embedding is None:
            return []
        scores = self.embeddings @ query_embedding
        order = np.argsort(-scores, kind="stable")
        if top_k is not None:
            order = order[:top_k]
        return [(self.doc_ids[int(index)], float(scores[int(index)])) for index in order]

    def search_with_embedding(
        self, query: str, query_embedding: np.ndarray | None = None, top_k: int | None = 10
    ) -> list[tuple[str, float]]:
        if query_embedding is None:
            query_embedding = self.encode_query(query)
        if query_embedding is None:
            return []
        scores = self.embeddings @ query_embedding
        order = np.argsort(-scores, kind="stable")
        if top_k is not None:
            order = order[:top_k]
        return [(self.doc_ids[int(index)], float(scores[int(index)])) for index in order]

    # ----------------------------------------------------------------- snippet
    def best_sentence(
        self,
        query_embedding: np.ndarray,
        doc_id: str,
        max_words: int = 60,
        min_chars: int = 20,
    ) -> tuple[str, float]:
        document = self.documents.get(doc_id)
        if document is None:
            return "", 0.0
        sentences = split_sentences(document.content_clean, min_chars=min_chars)
        if not sentences:
            return "", 0.0
        embeddings = self.model.encode(
            [PASSAGE_PREFIX + sentence for sentence in sentences],
            batch_size=min(self.batch_size, len(sentences)),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = np.asarray(embeddings, dtype=np.float32) @ query_embedding
        best_index = int(np.argmax(scores))
        return truncate_words(sentences[best_index], max_words), float(scores[best_index])

    def snippet_for_query(self, query: str, doc_id: str, **kwargs) -> tuple[str, float]:
        query_embedding = self.encode_query(query)
        if query_embedding is None:
            return "", 0.0
        return self.best_sentence(query_embedding, doc_id, **kwargs)

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict:
        meta = self.meta or {}
        return {
            "model_name": self.model_name,
            "dimension": meta.get("dimension"),
            "max_seq_length": self.max_seq_length,
            "jumlah_dokumen": len(self.doc_ids),
            "cache_tersedia": self.has_cache(),
            "query_prefix": QUERY_PREFIX,
            "passage_prefix": PASSAGE_PREFIX,
            "normalize_embeddings": True,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search Tugas 3 IR (Sentence Transformers)")
    parser.add_argument("--build", action="store_true", help="Bangun cache embedding dokumen")
    parser.add_argument("--force", action="store_true", help="Timpa cache embedding yang ada")
    parser.add_argument("--query", default=None, help="Query pencarian")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    args = parser.parse_args()

    search = SemanticSearch(
        dataset_path=args.dataset,
        model_name=args.model,
        embeddings_dir=args.embeddings_dir,
    )

    if args.build or args.query is None:
        embeddings = search.encode_documents(force=args.force)
        meta = search.meta or {}
        print("Cache embedding dokumen:")
        print(f"  Path        : {search.embeddings_path}")
        print(f"  Bentuk      : {embeddings.shape}")
        print(f"  Model       : {search.model_name}")
        print(f"  Dimensi     : {meta.get('dimension')}")
        print(f"  Max token   : {search.max_seq_length}")
        print(f"  Waktu encode: {meta.get('waktu_encoding_detik')} detik")
        if args.query is None:
            return

    if args.query is not None:
        results = search.search(args.query, top_k=args.top_k)
        if not results:
            print("Tidak ada dokumen yang cocok.")
            return
        query_embedding = search.encode_query(args.query)
        print(f"Query: {args.query}")
        for rank, (doc_id, score) in enumerate(results, start=1):
            document = search.documents[doc_id]
            snippet, _ = search.best_sentence(query_embedding, doc_id)
            print(f"\n[{rank}] {document.title}")
            print(f"    doc_id : {doc_id}")
            print(f"    URL    : {document.url}")
            print(f"    cosine : {score:.4f}")
            print(f"    snippet: {snippet}")


if __name__ == "__main__":
    main()
