"""Antarmuka prototipe Tugas 3: Streamlit UI dan mode CLI.

Metode: TF-IDF + cosine, BM25, Semantic Search (Sentence Transformers), Hybrid RRF.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.preprocessing import preprocess_query
from src.search_engine import METHOD_LABELS, METHODS, SearchEngine

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "data" / "dataset_preprocessed.csv"
INDEX = BASE_DIR / "index" / "inverted_index.json"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
SUMMARY_CSV = BASE_DIR / "evaluation" / "summary.csv"

SAMPLE_QUERIES = [
    "penipuan daring",
    "pembunuhan ibu dan anak",
    "kejahatan di dunia maya",
    "polisi menembak rekan sendiri",
    "pencurian sepeda motor",
    "pembunuhan satu keluarga",
    "curanmor",
    "judi online",
]

SCORE_LABELS = {
    "tfidf": "Cosine TF-IDF",
    "bm25": "Skor BM25",
    "semantic": "Cosine similarity",
    "hybrid": "Skor RRF",
}


def _format_score(score: float) -> str:
    return f"{score:.4f}"


def _print_cli_results(results: list[dict]) -> None:
    if not results:
        print("Tidak ada dokumen yang cocok dengan query.")
        return
    for item in results:
        print(f"[{item['rank']}] {item['title']}")
        print(f"    doc_id : {item['doc_id']}")
        print(f"    URL    : {item['url']}")
        print(f"    Skor   : {_format_score(item['score'])}")
        print(f"    {item['snippet']}")
        print()


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Mesin pencari berita kriminal Tugas 3 IR (CLI)")
    parser.add_argument("--query", required=True, help="Query pencarian")
    parser.add_argument(
        "--method",
        choices=[*METHODS, "all"],
        default="semantic",
        help="Metode retrieval (default: semantic)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    engine = SearchEngine(DATASET, INDEX, embeddings_dir=EMBEDDINGS_DIR)
    methods = METHODS if args.method == "all" else (args.method,)
    comparison = engine.compare(args.query, args.top_k, methods=methods)

    print(f"Query: {args.query}")
    if comparison["tokens"]:
        print(f"Token klasik: {', '.join(comparison['tokens'])}")
    print()
    for index, method in enumerate(methods):
        if index:
            print("=" * 70)
            print()
        print(f"=== {METHOD_LABELS.get(method, method)} ===")
        _print_cli_results(comparison["results"][method])


def render_result(item: dict) -> None:
    import streamlit as st

    label = SCORE_LABELS.get(item["method"], "Skor")
    st.markdown(
        f"**{item['rank']}. [{item['title']}]({item['url']})**  \n"
        f"`{item['doc_id']}` · {label} **{_format_score(item['score'])}**"
    )
    if item.get("snippet_html"):
        st.markdown(item["snippet_html"], unsafe_allow_html=True)
    if item.get("snippet_source"):
        caption = f"Cuplikan dari {item['snippet_source']}"
        if item.get("snippet_score") is not None:
            caption += f" · cosine kalimat-query {item['snippet_score']:.4f}"
        st.caption(caption)
    document = item.get("content_clean") or ""
    if document:
        with st.expander("Lihat teks dokumen"):
            st.write(document[:1500] + ("..." if len(document) > 1500 else ""))
    st.caption(item["url"])
    st.divider()


def _render_results(method: str, results: list[dict], top_k: int, query: str) -> None:
    import streamlit as st

    if not results:
        st.warning(
            "Tidak ada dokumen yang cocok dengan metode ini. "
            "Coba query lain, perbesar Top-k, atau gunakan Semantic Search."
        )
        return
    st.caption(f"{METHOD_LABELS.get(method, method)} · menampilkan {len(results)} dari Top-{top_k}")
    for item in results:
        render_result(item)


def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Semantic Search Berita Kriminal — Tugas 3 IR",
        layout="wide",
    )

    @st.cache_resource(show_spinner="Memuat index, model embedding, dan data...")
    def get_engine() -> SearchEngine:
        return SearchEngine(DATASET, INDEX, embeddings_dir=EMBEDDINGS_DIR)

    st.title("Semantic Search Berita Kriminal")
    st.caption(
        "Tugas 3 Temu Kembali Informasi — Semantic Search (Sentence Transformers) "
        "dibandingkan dengan TF-IDF, BM25, dan Hybrid RRF pada 250 berita kriminal Antara News."
    )

    if not DATASET.exists() or not INDEX.exists():
        st.error(
            "Dataset atau inverted index belum tersedia. Jalankan terlebih dahulu:\n\n"
            "```bash\npython -m src.preprocessing\npython -m src.indexing\n```"
        )
        st.stop()

    if not (EMBEDDINGS_DIR / "doc_embeddings.npy").exists():
        st.error(
            "Cache embedding belum tersedia. Jalankan terlebih dahulu:\n\n"
            "```bash\npython -m src.semantic_search --build\n```"
        )
        st.stop()

    engine = get_engine()
    stats = engine.stats()

    with st.sidebar:
        st.header("Pengaturan")
        method = st.selectbox(
            "Metode retrieval",
            options=["semantic", "bm25", "tfidf", "hybrid", "compare"],
            format_func=lambda value: "Bandingkan semua metode" if value == "compare" else METHOD_LABELS[value],
            index=0,
        )
        top_k = st.slider("Jumlah hasil (Top-k)", min_value=1, max_value=20, value=5)

        st.divider()
        st.subheader("Model Embedding")
        st.markdown(f"**{stats['model_embedding']}**")
        st.caption(
            f"Dimensi: {stats['dimensi_embedding']} · max token: {stats['max_seq_length']}  \n"
            "Prefix: `query: ` (query) / `passage: ` (dokumen)  \n"
            "Cosine similarity dihitung dari vektor ternormalisasi."
        )

        st.divider()
        st.subheader("Koleksi & Index")
        st.metric("Dokumen", stats["jumlah_dokumen"])
        st.metric("Term unik", f"{stats['jumlah_term_unik']:,}")
        st.metric("Total token", f"{stats['total_token']:,}")
        st.caption(
            f"Rata-rata panjang dokumen: {stats['rata_rata_panjang_dokumen']:.1f} token  \n"
            f"BM25: k1={stats['k1']}, b={stats['b']}  \n"
            f"Hybrid RRF: k={stats['rrf_k']}, depth={stats['hybrid_depth']}"
        )

        if SUMMARY_CSV.exists():
            with st.expander("Ringkasan evaluasi (16 query)"):
                summary = pd.read_csv(SUMMARY_CSV)
                st.dataframe(summary, width="stretch", hide_index=True)

    with st.form("search_form"):
        query = st.text_input(
            "Masukkan query (boleh berupa kalimat/parafrase)",
            placeholder="Contoh: kejahatan di dunia maya, pembunuhan satu keluarga, curanmor...",
        )
        submitted = st.form_submit_button("Cari", type="primary")

    if submitted:
        st.session_state["query"] = query.strip()

    st.write("Contoh query:")
    columns = st.columns(4)
    for index, sample in enumerate(SAMPLE_QUERIES):
        if columns[index % 4].button(sample, width="stretch", key=f"sample_{index}"):
            st.session_state["query"] = sample

    active_query = st.session_state.get("query", "").strip()
    if not active_query:
        st.info("Masukkan query lalu tekan **Cari**, atau pilih salah satu contoh query di atas.")
        return

    st.markdown(f"### Query: `{active_query}`")
    tokens = preprocess_query(active_query)
    if tokens:
        st.caption("Token setelah preprocessing (untuk metode klasik): " + ", ".join(tokens))
    else:
        st.caption("Query tidak menghasilkan token klasik; Semantic Search tetap dapat mencari.")

    if method == "compare":
        comparison = engine.compare(active_query, top_k, methods=METHODS)
        tabs = st.tabs([METHOD_LABELS[name] for name in METHODS])
        for tab, name in zip(tabs, METHODS):
            with tab:
                _render_results(name, comparison["results"][name], top_k, active_query)
        return

    results = engine.search(active_query, method, top_k)
    _render_results(method, results, top_k, active_query)


if __name__ == "__main__":
    if "--query" in sys.argv:
        run_cli()
    else:
        run_streamlit()
