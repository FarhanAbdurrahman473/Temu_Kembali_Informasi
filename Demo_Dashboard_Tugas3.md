# Demo Langsung Dashboard — Tugas 3 Semantic Search

**Tanpa slide PowerPoint.** Pembicara hanya membuka browser yang menjalankan `streamlit run app.py` di folder `tugas3_ir` dan menampilkan fitur satu per satu.

**Waktu total:** 7 menit  
**Persiapan sebelum demo:** jalankan dari folder `tugas3_ir`:
```powershell
..\venv\Scripts\Activate.ps1
..\venv\Scripts\streamlit.exe run app.py
```
Buka `http://localhost:8501`. Pastikan cache embedding sudah ada (`embeddings/doc_embeddings.npy`).

---

## Menit 0:00–0:30 — Pengantar (layar utama dashboard)

**Apa yang diucapkan:**
> "Ini adalah prototipe Tugas 3 Temu Kembali Informasi: sistem pencarian semantik untuk 250 berita kriminal Antara News. Tidak hanya mencari kata yang sama, mencari dokumen yang maknanya relevan dengan query."

**Apa yang ditampilkan di layar:**
- Judul halaman: `Semantic Search Berita Kriminal`
- Sidebar: Model Embedding `intfloat/multilingual-e5-base`, dimensi 768, max 512 token, Koleksi 250 dokumen.

---

## Menit 0:30–1:30 — Menulis query pertama (Semantic Search)

**Aksi di dashboard:**
1. Pastikan metode terpilih: **Semantic Search (E5)**.
2. Ketik query: `kejahatan di dunia maya`
3. Tekan **Cari**.

**Apa yang diucapkan:**
> "Saya mencari 'kejahatan di dunia maya'. Dokumen di koleksi jarang menggunakan kata 'dunia maya'; mereka biasanya bilang 'kejahatan siber', 'ruang digital', atau 'penipuan daring'. Dengan pencarian semantik, dokumen tentang kejahatan digital masih dapat ditemukan meski kosakatanya berbeda."

**Apa yang ditunjukkan:**
- Hasil Top-5 dengan peringkat, judul, doc_id, URL, dan skor cosine.
- Cuplikan berupa **kalimat paling mirip** di dalam dokumen, bukan potongan awal acak.
- Klik expander "Lihat teks dokumen" pada satu hasil untuk menampilkan isi lengkap.

---

## Menit 1:30–2:30 — Query parafrase kedua

**Aksi di dashboard:**
1. Ganti query: `pembunuhan satu keluarga`
2. Tekan **Cari**.

**Apa yang diucapkan:**
> "Query kedua: 'pembunuhan satu keluarga'. Sistem menampilkan dokumen yang secara topik membahas pembunuhan seluruh keluarga, meski dokumen tersebut tidak selalu menggunakan kata-kata yang identik dengan query."

**Apa yang ditunjukkan:**
- Hasil Top-5 semantic, soroti dokumen dengan judul yang mengandung "pembunuhan satu keluarga" (mis. D140, D173).
- Bandingkan secara lisan: jika dicari dengan cara kata kunci murni, banyak dokumen ini bisa terlewat karena vocabnya berbeda.

---

## Menit 2:30–3:30 — Bandingkan semua metode (tab perbandingan)

**Aksi di dashboard:**
1. Di sidebar, ubah metode menjadi **Bandingkan semua metode**.
2. Ketik query: `polisi menembak rekan sendiri` (atau pilih tombol contoh).
3. Tekan **Cari**.
4. Lihat 4 tab: TF-IDF + Cosine, BM25, Semantic Search (E5), Hybrid (RRF BM25 + Semantic).

**Apa yang diucapkan:**
> "Saya membandingkan empat metode sekaligus pada query yang sama. TF-IDF dan BM25 mencari kecocokan kata, Semantic mencari kemiripan vektor, dan Hybrid menggabungkan keduanya dengan Reciprocal Rank Fusion."

**Apa yang ditunjukkan:**
- Perbedaan urutan dan dokumen yang muncul di setiap tab.
- Skor berbeda per metode (cosine vs BM25 vs RRF), jangan dibandingkan nilai mentah, bandingkan urutan dan relevansi.

---

## Menit 3:30–4:30 — Hasil evaluasi (sidebar)

**Aksi di dashboard:**
1. Di sidebar, buka expander **Ringkasan evaluasi (16 query)**.
2. Tampilkan tabel: method, p_at_5, r_at_5, p_at_10, r_at_10, mrr, map.

**Apa yang diucapkan:**
> "Sistem telah dievaluasi pada 16 query dengan ground truth yang sama untuk semua metode. Dari tabel ini: metode klasik (TF-IDF dan BM25) unggul pada query kata kunci, Semantic Search lebih baik menangkap query parafrase, dan Hybrid Search mendapatkan MRR tertinggi sebesar 0,9688."

**Tabel yang ditampilkan (contoh isi):**
| Metode | P@5 | MRR | MAP |
|---|---:|---:|---:|
| TF-IDF + Cosine | 0,7875 | 0,8229 | 0,7229 |
| BM25 | 0,7875 | 0,8542 | 0,7586 |
| Semantic Search | 0,6250 | 0,8646 | 0,5455 |
| Hybrid (RRF) | 0,7875 | 0,9688 | 0,7573 |

---

## Menit 4:30–5:30 — Hybrid Search dalam praktik

**Aksi di dashboard:**
1. Pilih metode **Hybrid (RRF BM25 + Semantic)**.
2. Ketik query: `pencurian sepeda motor`
3. Tekan **Cari**.

**Apa yang diucapkan:**
> "Ini adalah pengayaan Tugas 3: Hybrid Search dengan RRF. Sistem menggabungkan kelebihan BM25 (kata kunci) dan Semantic Search (makna). Untuk query ini, dokumen tentang pencurian motor muncul di peringkat atas dari kedua sisi, sehingga digabung menjadi satu peringkat terbaik."

**Apa yang ditunjukkan:**
- Hasil hybrid dengan skor RRF.
- Jelaskan singkat: `RRF(d) = 1 / (60 + rank_bm25) + 1 / (60 + rank_semantic)`.

---

## Menit 5:30–7:00 — Kesimpulan + cara menjalankan (layar utama + terminal)

**Aksi di dashboard:**
1. Kembali ke metode **Semantic Search**.
2. Cari satu query terakhir bebas, mis. `narkoba` atau `curanmor`.
3. Tunjukkan hasil Top-5.
4. Buka terminal di sebelah layar (opsional), tampilkan perintah:
   ```powershell
   ..\venv\Scripts\python.exe app.py --query "kejahatan di dunia maya" --method semantic --top-k 5
   ```

**Apa yang diucapkan (penutup):**
> "Demikian demonstrasi Tugas 3. Sistem ini tidak memahami makna seperti manusia; hanya menghitung kedekatan representasi vektor melalui cosine similarity. Semua kode, notebook, dan hasil evaluasi tersedia di folder tugas3_ir. Untuk menjalankannya sendiri, cukup aktifkan venv, jalankan `streamlit run app.py`, dan buka localhost:8501. Terima kasih."

---

**Catatan teknis saat demo:**
- Jika hasil tidak muncul, pastikan `embeddings/doc_embeddings.npy` sudah ada; jika belum, jalankan `..\venv\Scripts\python.exe -m src.semantic_search --build`.
- Jika query tidak menghasilkan token klasik (metode TF-IDF/BM25), tampilkan peringatan; Semantic Search tetap bisa mencari karena menggunakan teks asli.
- Skor cosine dan skor BM25/RRF punya skala berbeda; jangan bilang "skor ini lebih besar dari itu".
