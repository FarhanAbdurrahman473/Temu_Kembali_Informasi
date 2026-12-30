# Tugas 3 Temu Kembali Informasi — Semantic Search

Sistem temu kembali informasi modern untuk koleksi 250 berita kriminal Antara News (hasil crawling Tugas 1). Proyek ini membangun **Semantic Search** berbasis embedding Sentence Transformers, membandingkannya dengan metode klasik Tugas 2 (**TF-IDF + cosine** dan **BM25**) pada dataset, query, dan ground truth yang sama, mengevaluasinya dengan **Precision@K, Recall@K, MRR, dan MAP**, serta menerapkan pengayaan **Hybrid Search (Reciprocal Rank Fusion)**.

## Ringkasan Data

- Koleksi: 250 dokumen berita kriminal (`doc_id` D1–D250), 6 kolom pada data mentah.
- Setelah prapemrosesan Tugas 2: 250 dokumen, 4.955 term unik, 47.367 token, rata-rata 189,47 token bersih/dokumen.
- Query evaluasi: 16 query (12 query lama Tugas 2 + 4 query parafrase baru) dengan ground truth manual di `evaluation/queries.csv`.

## Model Embedding

- **Model:** `intfloat/multilingual-e5-base` (Sentence Transformers) — 768 dimensi, konteks maksimal 512 token.
- **Alasan:** model retrieval multibahasa (termasuk Bahasa Indonesia), dilatih untuk *retrieval* query–passage, konteks lebih panjang daripada MiniLM 128 token, dan cukup cepat di CPU untuk 250 dokumen.
- **Konvensi:** prefix `query: ` untuk query, `passage: ` untuk dokumen, `normalize_embeddings=True`, cosine similarity = dot product vektor ternormalisasi.
- **Teks dokumen:** `title + ". " + content_clean` (teks alami, tanpa stemming).
- Cache embedding: `embeddings/doc_embeddings.npy` (250 × 768), `doc_ids.json`, `embedding_meta.json`.

## Struktur Folder

```text
tugas3_ir/
├── app.py                              # prototipe Streamlit + mode CLI
├── Tugas3_Semantic_Search.ipynb        # notebook deliverable
├── requirements.txt
├── data/
│   ├── dataset_crawling_ir.csv         # salinan Tugas 1 (250 dokumen)
│   └── dataset_preprocessed.csv        # salinan Tugas 2 (content_clean, tokens_text)
├── index/
│   └── inverted_index.json             # salinan Tugas 2
├── embeddings/
│   ├── doc_embeddings.npy              # 250 × 768, float32, ternormalisasi
│   ├── doc_ids.json
│   └── embedding_meta.json
├── src/
│   ├── preprocessing.py                # salinan Tugas 2
│   ├── indexing.py                     # salinan Tugas 2
│   ├── boolean_retrieval.py            # salinan Tugas 2
│   ├── tfidf_retrieval.py              # salinan Tugas 2
│   ├── bm25.py                         # salinan Tugas 2
│   ├── semantic_search.py              # BARU: embedding, cosine, snippet kalimat termirip
│   ├── hybrid_search.py                # BARU: Reciprocal Rank Fusion
│   └── search_engine.py                # mesin pencari terpadu (tfidf|bm25|semantic|hybrid)
└── evaluation/
    ├── queries.csv                     # 16 query + ground truth + kriteria
    ├── evaluate_all.py                 # evaluasi 4 metode: P@K, R@K, MRR, MAP
    ├── results.csv                     # metrik per query × metode
    ├── details.csv                     # Top-10 per query × metode + status relevan
    ├── summary.csv                     # rata-rata per metode
    └── summary.md                      # tabel siap laporan
```

## Instalasi

Jalankan dari folder `tugas3_ir` (memakai venv yang sama dengan Tugas 2):

```powershell
..\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dependensi utama: `pandas`, `numpy`, `PySastrawi`, `scikit-learn`, `streamlit`, `sentence-transformers`, `torch`. Model E5 akan diunduh otomatis dari Hugging Face saat pertama kali dipakai.

## Menjalankan Pipeline

### 1. Bangun Cache Embedding Dokumen (sekali saja, ±4–5 menit di CPU)

```powershell
..\venv\Scripts\python.exe -m src.semantic_search --build
```

Opsional: timpa cache dengan `--build --force`. Untuk uji cepat pencarian semantic melalui CLI:

```powershell
..\venv\Scripts\python.exe -m src.semantic_search --query "kejahatan di dunia maya" --top-k 5
```

### 2. Pencarian Semua Metode melalui CLI

```powershell
..\venv\Scripts\python.exe -m src.search_engine "pembunuhan satu keluarga" --method all --top-k 5
```

Pilihan `--method`: `tfidf`, `bm25`, `semantic`, `hybrid`, atau `all`. Melalui `app.py`:

```powershell
..\venv\Scripts\python.exe app.py --query "polisi menembak rekan sendiri" --method semantic --top-k 5
```

### 3. Evaluasi Semua Metode (16 Query)

```powershell
..\venv\Scripts\python.exe evaluation\evaluate_all.py
```

Keluaran: `results.csv`, `details.csv`, `summary.csv`, `summary.md`.

### 4. Prototipe Streamlit

```powershell
..\venv\Scripts\streamlit.exe run app.py
```

Buka `http://localhost:8501`. Fitur prototipe:

- Input query (kalimat/parafrase) dan tombol contoh query.
- Pilihan metode: Semantic Search, BM25, TF-IDF, Hybrid (RRF), atau bandingkan semua metode.
- Top-k 1–20 (default 5); setiap hasil menampilkan peringkat, judul, `doc_id`, URL, skor, dan cuplikan.
- Cuplikan semantic/hybrid adalah **kalimat paling mirip** dengan query di dalam dokumen (beserta cosine kalimat-query), bukan sekadar potongan awal.
- Teks lengkap dokumen tersedia pada expander; sidebar menampilkan model, dimensi, statistik index, parameter BM25/RRF, dan ringkasan evaluasi.

### 5. Notebook Deliverable

Buka `Tugas3_Semantic_Search.ipynb` dan jalankan berurutan dari atas ke bawah. Notebook memuat verifikasi dataset, encoding/loading embedding, demo Semantic Search Top-5, perbandingan dengan TF-IDF/BM25, demo Hybrid RRF, tabel evaluasi, dan analisis perbedaan hasil. Cocok dijalankan dari folder `tugas3_ir`.

## Metode dan Parameter

- **TF-IDF + cosine:** `tf-weight = 1 + log10(tf)`, `idf = log10(N/df)`, cosine similarity (implementasi Tugas 2).
- **BM25:** `k1 = 1.2`, `b = 0.75`, `idf = ln(1 + (N - df + 0.5)/(df + 0.5))`.
- **Semantic Search:** `intfloat/multilingual-e5-base`, `normalize_embeddings=True`, `max_seq_length=512`, cosine similarity.
- **Hybrid RRF:** `RRF(d) = sum_i 1 / (k + rank_i(d))` dengan `k = 60`, `depth = 50` kandidat teratas per metode (BM25 + semantic).
- **Evaluasi:** K = 5 dan 10; MRR dipotong Top-10; MAP dari seluruh daftar peringkat.

## Hasil Evaluasi Ringkas (16 Query)

| Metode | P@5 | R@5 | P@10 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Cosine | 0,7875 | 0,3839 | 0,6938 | 0,6208 | 0,8229 | 0,7229 |
| BM25 | 0,7875 | 0,3919 | 0,7125 | 0,6436 | 0,8542 | 0,7586 |
| Semantic (E5) | 0,6250 | 0,3096 | 0,5062 | 0,4354 | 0,8646 | 0,5455 |
| Hybrid (RRF) | 0,7875 | 0,3975 | 0,6938 | 0,6299 | **0,9688** | 0,7573 |

Temuan utama:

- Metode klasik (BM25) lebih kuat pada 12 query lama yang bersifat kata kunci dengan ground truth leksikal.
- Semantic Search unggul pada 4 query parafrase: `pembunuhan satu keluarga` (AP 0,83 vs BM25 0,23), `kejahatan di dunia maya` (0,34 vs 0,20), `polisi menembak rekan sendiri` (0,65 vs 0,37), dan `pencurian sepeda motor` (0,69 vs 0,61).
- Hybrid RRF mencapai MRR tertinggi (0,9688) dan P@5 setara BM25 (0,7875), dengan MAP hampir menyamai BM25 (0,7573 vs 0,7586).
- Keterbatasan: ground truth Tugas 2 bias leksikal; 123 dari 250 dokumen melebihi 512 token sehingga bagian akhir terpotong saat embedding; skor cosine E5 cenderung rapat pada query satu kata. Detail lengkap ada di `evaluation/summary.md` dan notebook.

## Catatan Implementasi

- Dokumen embedding memakai teks alami `title + ". " + content_clean`; metode klasik memakai `tokens_text` hasil stemming/stopword removal seperti Tugas 2.
- Query klasik menjalani `preprocess_query` yang sama dengan Tugas 2; query semantic memakai teks asli dengan prefix `query: `.
- Jika query klasik tidak menghasilkan token (misalnya query berisi stopword), metode klasik mengembalikan hasil kosong, sedangkan semantic search tetap dapat mencari.
- Sistem menghitung kedekatan representasi vektor; sistem tidak "memahami" makna seperti manusia.
- Salinan `src/` dan `data/` dari Tugas 2 sengaja tidak diubah agar perbandingan adil dan dapat direproduksi.
