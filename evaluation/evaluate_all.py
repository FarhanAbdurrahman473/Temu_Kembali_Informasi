"""Evaluasi Tugas 3: TF-IDF, BM25, Semantic Search, dan Hybrid (RRF).

Metrik: Precision@K, Recall@K, MRR (dipotong Top-K), dan MAP (Average Precision penuh).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.search_engine import SearchEngine

DEFAULT_QUERIES = BASE_DIR / "evaluation" / "queries.csv"
DEFAULT_OUTPUT = BASE_DIR / "evaluation"
DEFAULT_METHODS = ("tfidf", "bm25", "semantic", "hybrid")
K_VALUES = (5, 10)
MRR_CUTOFF = 10


def parse_relevant(value: str) -> set[str]:
    return {
        doc_id.strip()
        for doc_id in str(value).replace(",", ";").split(";")
        if doc_id.strip()
    }


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str], cutoff: int = MRR_CUTOFF) -> float:
    if not relevant:
        return 0.0
    for rank, doc_id in enumerate(ranked[:cutoff], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    cumulative = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            cumulative += hits / rank
    return cumulative / len(relevant)


def evaluate_method(
    engine: SearchEngine,
    query: str,
    relevant: set[str],
    method: str,
) -> tuple[dict, list[dict]]:
    ranked_scores = engine.rank(query, method)
    ranked = [doc_id for doc_id, _ in ranked_scores]

    row = {
        "query": query,
        "method": method,
        "n_relevant": len(relevant),
        "n_retrieved": len(ranked),
        "mrr": reciprocal_rank(ranked, relevant, cutoff=MRR_CUTOFF),
        "ap": average_precision(ranked, relevant),
    }
    for k in K_VALUES:
        row[f"p_at_{k}"] = precision_at_k(ranked, relevant, k)
        row[f"r_at_{k}"] = recall_at_k(ranked, relevant, k)

    details = []
    for rank, (doc_id, score) in enumerate(ranked_scores[:MRR_CUTOFF], start=1):
        document = engine.documents.get(doc_id)
        details.append(
            {
                "query": query,
                "method": method,
                "rank": rank,
                "doc_id": doc_id,
                "score": float(score),
                "relevant": int(doc_id in relevant),
                "title": document.title if document is not None else "",
                "url": document.url if document is not None else "",
            }
        )
    return row, details


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    metrics = ["p_at_5", "r_at_5", "p_at_10", "r_at_10", "mrr", "ap"]
    summary = (
        results.groupby("method", as_index=False)
        .agg(
            jumlah_query=("query", "count"),
            rata_rata_relevan=("n_relevant", "mean"),
            rata_rata_kandidat=("n_retrieved", "mean"),
            **{metric: (metric, "mean") for metric in metrics},
        )
        .rename(columns={"ap": "map"})
    )
    order = {method: index for index, method in enumerate(DEFAULT_METHODS)}
    summary["_order"] = summary["method"].map(order).fillna(99)
    summary = summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    for column in ["rata_rata_relevan", "rata_rata_kandidat", *metrics[:-1], "map"]:
        summary[column] = summary[column].round(4)
    return summary


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for values in frame.itertuples(index=False, name=None):
        cells = []
        for value in values:
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    path: Path,
    methods: tuple[str, ...],
    n_queries: int,
) -> None:
    per_query = results[
        [
            "query",
            "method",
            "n_relevant",
            "n_retrieved",
            "p_at_5",
            "r_at_5",
            "p_at_10",
            "r_at_10",
            "mrr",
            "ap",
        ]
    ].copy()
    per_query["method"] = pd.Categorical(per_query["method"], categories=list(methods), ordered=True)
    query_order = {query: index for index, query in enumerate(dict.fromkeys(results["query"]))}
    per_query["_q_order"] = per_query["query"].map(query_order)
    per_query = per_query.sort_values(["_q_order", "method"]).drop(columns="_q_order")
    for column in per_query.columns:
        if column not in {"query", "method"}:
            per_query[column] = per_query[column].round(4)

    lines = [
        "# Hasil Evaluasi Retrieval Tugas 3",
        "",
        f"Jumlah query: {n_queries} | K = {', '.join(str(k) for k in K_VALUES)} | "
        f"MRR dipotong Top-{MRR_CUTOFF} | MAP dihitung dari seluruh daftar peringkat.",
        "",
        "Metode: TF-IDF + cosine, BM25 (k1=1.2; b=0.75), Semantic Search "
        "(intfloat/multilingual-e5-base, cosine similarity), Hybrid RRF "
        "(BM25 + semantic, k=60, depth=50).",
        "",
        "## Ringkasan per Metode",
        "",
        markdown_table(summary),
        "",
        "## Hasil per Query",
        "",
        markdown_table(per_query),
        "",
        "Keterangan: `p_at_5`/`p_at_10` = Precision@5/10, `r_at_5`/`r_at_10` = Recall@5/10, "
        "`mrr` = Mean Reciprocal Rank per query (dipotong Top-10), `ap` = Average Precision "
        "(kontribusi per query terhadap MAP).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi TF-IDF, BM25, Semantic, dan Hybrid (RRF)")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=None, help="Override nama model embedding")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    args = parser.parse_args()
    methods = tuple(args.methods)

    queries = pd.read_csv(args.queries, encoding="utf-8", keep_default_na=False)
    required = {"query", "relevant_doc_ids", "kriteria"}
    missing = required - set(queries.columns)
    if missing:
        raise ValueError(f"Kolom queries.csv tidak lengkap: {sorted(missing)}")

    engine_kwargs = {}
    if args.model:
        engine_kwargs["model_name"] = args.model
    engine = SearchEngine(**engine_kwargs)

    all_rows = []
    all_details = []
    for record in queries.itertuples(index=False):
        query = str(record.query).strip()
        relevant = parse_relevant(record.relevant_doc_ids)
        unknown = sorted(doc_id for doc_id in relevant if doc_id not in engine.documents)
        if unknown:
            raise ValueError(f"Ground truth {query!r} memuat dokumen tidak dikenal: {unknown}")
        for method in methods:
            row, details = evaluate_method(engine, query, relevant, method)
            all_rows.append(row)
            all_details.extend(details)

    results = pd.DataFrame(all_rows)
    details = pd.DataFrame(all_details)
    summary = summarize(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "results.csv", index=False, encoding="utf-8")
    details.to_csv(args.output_dir / "details.csv", index=False, encoding="utf-8")
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8")
    write_markdown(results, summary, args.output_dir / "summary.md", methods, len(queries))

    print("Ringkasan evaluasi:")
    print(summary.to_string(index=False))
    print(f"\nDetail tersimpan di: {args.output_dir}")


if __name__ == "__main__":
    main()
