"""Pembangunan inverted index term -> postings list."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = BASE_DIR / "data" / "dataset_preprocessed.csv"
DEFAULT_INDEX = BASE_DIR / "index" / "inverted_index.json"


def load_preprocessed(path: Path = DEFAULT_DATASET) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    if "tokens_text" not in df.columns:
        raise ValueError("Kolom tokens_text tidak ditemukan pada dataset preprocessed")
    df["tokens_text"] = df["tokens_text"].fillna("").astype(str)
    return df


def build_inverted_index(df: pd.DataFrame) -> dict:
    postings: dict[str, dict[str, dict]] = defaultdict(dict)
    documents: dict[str, dict] = {}
    total_tokens = 0

    for row in df.itertuples(index=False):
        doc_id = str(row.doc_id)
        tokens = row.tokens_text.split()
        documents[doc_id] = {
            "title": str(row.title),
            "url": str(row.url),
            "length": len(tokens),
        }
        total_tokens += len(tokens)
        if not tokens:
            continue

        positions: dict[str, list[int]] = defaultdict(list)
        for position, term in enumerate(tokens):
            positions[term].append(position)

        for term, term_positions in positions.items():
            postings[term][doc_id] = {
                "tf": len(term_positions),
                "positions": term_positions,
            }

    index = {}
    for term in sorted(postings):
        term_postings = postings[term]
        index[term] = {
            "df": len(term_postings),
            "postings": dict(sorted(term_postings.items())),
        }

    doc_count = len(documents)
    avg_doc_length = total_tokens / doc_count if doc_count else 0.0
    return {
        "metadata": {
            "jumlah_dokumen": doc_count,
            "jumlah_term_unik": len(index),
            "total_token": total_tokens,
            "rata_rata_panjang_dokumen": round(avg_doc_length, 4),
            "dibuat_pada": datetime.now().isoformat(timespec="seconds"),
            "model_tf": "raw term frequency (tf)",
            "keterangan": "postings berisi tf dan posisi term di dalam dokumen",
        },
        "documents": dict(sorted(documents.items())),
        "index": index,
    }


def save_index(index: dict, path: Path = DEFAULT_INDEX) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(index, handle, ensure_ascii=False, indent=2)


def load_index(path: Path = DEFAULT_INDEX) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def term_stats(index: dict, term: str) -> dict:
    entry = index["index"].get(term)
    if entry is None:
        return {"term": term, "df": 0, "postings": []}
    return {
        "term": term,
        "df": entry["df"],
        "postings": [
            {
                "doc_id": doc_id,
                "tf": payload["tf"],
                "positions": payload["positions"],
            }
            for doc_id, payload in entry["postings"].items()
        ],
    }


def print_report(index: dict, sample_terms: list[str] | None = None) -> None:
    metadata = index["metadata"]
    dictionary = index["index"]
    print("Metadata index:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")

    top_terms = sorted(dictionary.items(), key=lambda item: item[1]["df"], reverse=True)[:15]
    print("\nTerm dengan DF tertinggi:")
    for term, entry in top_terms:
        print(f"  {term:20s} df={entry['df']:3d} tf_total={sum(p['tf'] for p in entry['postings'].values()):4d}")

    if sample_terms is None:
        sample_terms = [term for term, _ in top_terms[:5]]
    print("\nContoh postings list:")
    for term in sample_terms:
        stats = term_stats(index, term)
        postings = ", ".join(
            f"{item['doc_id']}(tf={item['tf']})" for item in stats["postings"][:8]
        )
        suffix = " ..." if len(stats["postings"]) > 8 else ""
        print(f"  {term} -> df={stats['df']} [{postings}{suffix}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun inverted index Tugas 2 IR")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--terms", nargs="*", default=None)
    args = parser.parse_args()

    dataframe = load_preprocessed(args.dataset)
    index = build_inverted_index(dataframe)
    save_index(index, args.output)
    print_report(index, args.terms)
    print(f"\nIndex tersimpan di: {args.output}")


if __name__ == "__main__":
    main()
