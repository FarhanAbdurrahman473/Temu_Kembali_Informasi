# Tutorial Upload ke GitHub & Publish ke Streamlit Community Cloud

**Proyek:** Tugas 3 Temu Kembali Informasi — Semantic Search Berita Kriminal  
**Folder proyek:** `C:\Users\farha\Downloads\Temu-kembali-informasi\tugas3_ir`  
**Hasil akhir:** URL publik `https://<nama-aplikasi>.streamlit.app` yang bisa dibuka siapa saja tanpa login.

---

## Ringkasan Alur

```
Folder lokal tugas3_ir
        │  upload / git push
        ▼
Repository GitHub (Public): https://github.com/<username>/tugas3-ir-semantic-search
        │  connect di share.streamlit.io
        ▼
Streamlit Community Cloud
        │
        ▼
URL publik: https://<nama-aplikasi>.streamlit.app
```

Ada dua cara mengunggah ke GitHub:
- **Cara A (paling mudah, tanpa install apa pun):** upload lewat browser di situs GitHub.
- **Cara B (opsional, jika Git sudah terpasang):** lewat perintah `git` di PowerShell.

Setelah file ada di GitHub, langkah publish ke Streamlit Cloud sama untuk kedua cara.

---

## A. Checklist Sebelum Mulai

### A1. Yang harus ada
- Akun GitHub (daftar gratis di https://github.com/signup jika belum punya).
- Folder proyek `C:\Users\farha\Downloads\Temu-kembali-informasi\tugas3_ir`.
- File `.gitignore` sudah dibuat di dalam folder tersebut.
- `requirements.txt` sudah diatur memakai PyTorch CPU untuk Linux (agar build di Streamlit Cloud tidak mengunduh paket CUDA berukuran ±2 GB).

### A2. File yang WAJIB ikut terunggah

| File / folder | Fungsi |
|---|---|
| `app.py` | File utama aplikasi Streamlit (harus berada di root repo) |
| `requirements.txt` | Daftar dependensi yang dipasang Streamlit Cloud |
| `src/` | Kode retrieval: preprocessing, TF-IDF, BM25, semantic, hybrid, search engine |
| `data/dataset_preprocessed.csv` | Dataset 250 dokumen + `content_clean` untuk cuplikan |
| `index/inverted_index.json` | Inverted index untuk TF-IDF dan BM25 |
| `embeddings/doc_embeddings.npy` | Cache embedding 250 dokumen (768 dimensi) |
| `embeddings/doc_ids.json` | Urutan `doc_id` sesuai baris embedding |
| `embeddings/embedding_meta.json` | Metadata model (harus cocok dengan model) |
| `evaluation/summary.csv` | Tabel ringkasan evaluasi di sidebar aplikasi |
| `evaluation/queries.csv` | Query evaluasi (opsional, untuk dokumentasi) |
| `README.md`, notebook, file `.md` | Dokumentasi dan deliverable (opsional tetapi disarankan) |

### A3. File yang TIDAK boleh ikut terunggah
- Folder `venv/` atau `.venv/` (ukuran besar, tidak dipakai Streamlit Cloud).
- Folder `__pycache__/` dan file `*.pyc`.
- Folder `.git/` (hanya untuk repo lokal; jangan di-drag ke browser).
- Folder `.ipynb_checkpoints/`.
- File `.streamlit/secrets.toml` atau `.env` berisi kredensial.

Semua pengecualian di atas sudah tercantum di `.gitignore`.

### A4. Ukuran proyek
Total isi `tugas3_ir` kurang dari 10 MB dan jumlah filenya sekitar 30-an. Batas upload web GitHub adalah 100 file dan 25 MB per file, jadi proyek ini aman diunggah lewat browser.

---

## B. Cara A — Upload ke GitHub Lewat Browser (Tanpa Git)

> Ikuti urutan tombol di bawah ini. Posisi tombol dijelaskan berdasarkan tampilan situs GitHub berbahasa Inggris (default).

### B1. Login ke GitHub
1. Buka https://github.com di browser (Chrome/Edge/Firefox).
2. Klik tombol **Sign in** di pojok kanan atas.
3. Masukkan username/email dan password, lalu klik **Sign in**.
4. Jika belum punya akun, klik **Sign up** di kanan atas dan ikuti proses pendaftaran sampai selesai.

### B2. Buat repository baru
1. Setelah login, lihat pojok kanan atas halaman GitHub. Klik ikon **`+`** (di sebelah kiri ikon lonceng notifikasi dan foto profil).
2. Pada menu yang muncul, klik **New repository**.
3. Di halaman **Create a new repository**, isi:
   - **Repository name:** `tugas3-ir-semantic-search` (huruf kecil dan tanda hubung, tanpa spasi).
   - **Description (optional):** `Tugas 3 Temu Kembali Informasi - Semantic Search Berita Kriminal`.
   - **Visibility:** pilih **Public** (wajib untuk Streamlit Community Cloud gratis).
   - Biarkan **Add a README file**, **Add .gitignore**, dan **Choose a license** dalam keadaan **tidak dicentang**.
4. Klik tombol hijau **Create repository** di bagian bawah halaman.
5. Anda akan masuk ke halaman repository yang masih kosong.

### B3. Buka halaman upload file
1. Di halaman repository kosong, pada bagian atas ada kotak **Quick setup — if you've done this kind of thing before**.
2. Di bawahnya ada kalimat: *"Get started by creating a new file or uploading an existing file."*
3. Klik tautan biru **uploading an existing file**.
4. Alternatif cepat: langsung buka alamat berikut di browser (ganti `<username>` dengan username GitHub Anda):
   ```
   https://github.com/<username>/tugas3-ir-semantic-search/upload/main
   ```

### B4. Pilih dan seret file dari File Explorer
1. Buka File Explorer Windows: tekan **Win + E**.
2. Di kolom alamat (address bar) atas, ketik lalu tekan Enter:
   ```
   C:\Users\farha\Downloads\Temu-kembali-informasi\tugas3_ir
   ```
3. Aktifkan tampilan file tersembunyi agar `.gitignore` terlihat:
   - Windows 11: klik menu **View** di toolbar atas → arahkan ke **Show** → klik/centang **Hidden items**.
   - Windows 10: klik tab **View** di kiri atas → centang **Hidden items**.
4. Klik di area kosong File Explorer, lalu tekan **Ctrl + A** untuk memilih semua isi folder:
   - file: `app.py`, `requirements.txt`, `.gitignore`, `README.md`, `Tugas3_Semantic_Search.ipynb`, `Script_Presentasi_Tugas3.md`, `Demo_Dashboard_Tugas3.md`, `Tutorial_Upload_GitHub_dan_Publish_Streamlit.md`
   - folder: `src`, `data`, `index`, `embeddings`, `evaluation`
   - Pastikan tidak ada folder `venv`, `.venv`, `__pycache__`, atau `.git` yang terpilih.
5. Seret (drag) semua file/folder yang sudah dipilih ke kotak putus-putus di browser bertuliskan **Drag files here to add them to your repository**.
6. Tunggu sampai semua file selesai terunggah dan muncul di daftar. Proses ini bisa memakan waktu beberapa detik sampai satu menit.

**Penting soal struktur folder:**
- Pastikan `app.py` muncul langsung di root repo (bukan di dalam subfolder `tugas3_ir/app.py`).
- Jika Anda tidak sengaja menyeret folder `tugas3_ir` utuh sehingga menjadi `tugas3_ir/app.py`, aplikasi masih bisa dijalankan asalkan semua subfolder ikut terunggah. Saat deploy nanti, isi **Main file path** dengan `tugas3_ir/app.py`.
- Jika `.gitignore` tidak ikut terunggah (kadang browser tidak menyertakan file tersembunyi), lanjutkan dulu ke B5, lalu tambahkan `.gitignore` secara manual dengan langkah di B6.

### B5. Commit upload
1. Gulir ke bagian bawah halaman upload ke kotak **Commit changes**.
2. Di kolom **Commit message**, ketik:
   ```
   Upload proyek Tugas 3 IR: Semantic Search Berita Kriminal
   ```
3. Biarkan pilihan **Commit directly to the main branch** tetap terpilih.
4. Klik tombol hijau **Commit changes**.
5. Jika muncul jendela konfirmasi, klik **Commit changes** sekali lagi.
6. Tunggu sampai halaman repository selesai memuat dan semua file muncul.

### B6. Jika `.gitignore` belum ada di repo
1. Di halaman repository, klik tombol **Add file** (di kanan atas daftar file, sebelah tombol hijau **Code**).
2. Pilih **Create new file**.
3. Di kolom nama file (bagian atas editor), ketik:
   ```
   .gitignore
   ```
4. Salin seluruh isi file `.gitignore` dari folder lokal ke area editor.
5. Klik tombol hijau **Commit changes** di kanan atas editor.
6. Jika muncul konfirmasi, klik **Commit changes** lagi.

### B7. Verifikasi hasil upload
1. Refresh halaman repository.
2. Pastikan file berikut terlihat di halaman utama repo:
   - `app.py`
   - `requirements.txt`
   - `.gitignore`
   - `README.md`
   - folder `src`, `data`, `index`, `embeddings`, `evaluation`
3. Klik folder `embeddings` → pastikan ada `doc_embeddings.npy`, `doc_ids.json`, dan `embedding_meta.json`.
4. Klik folder `data` → pastikan ada `dataset_preprocessed.csv`.
5. Klik folder `index` → pastikan ada `inverted_index.json`.
6. Buka `requirements.txt` → pastikan baris `--extra-index-url https://download.pytorch.org/whl/cpu` dan `torch==2.16.0+cpu; sys_platform == "linux"` ada.

Selesai untuk upload GitHub. Lanjut ke **Bagian D** untuk publish ke Streamlit.

---

## C. Cara B — Upload ke GitHub Lewat Git (Opsional)

Gunakan cara ini jika Git sudah terpasang di komputer dan Anda lebih suka perintah terminal. Jika belum yakin, lewati bagian ini dan gunakan Cara A.

### C1. Buat repository kosong di GitHub
Lakukan langkah **B2** saja (buat repository kosong tanpa centang apa pun), tetapi jangan lakukan B3–B5. Catat URL repository:
```
https://github.com/<username>/tugas3-ir-semantic-search.git
```

### C2. Buka PowerShell di folder proyek
```powershell
cd "C:\Users\farha\Downloads\Temu-kembali-informasi\tugas3_ir"
```

### C3. Inisialisasi repo dan unggah
Jalankan perintah berikut satu per satu:
```powershell
git init
git add .
git status
```
Periksa output `git status`: pastikan hanya file proyek yang masuk daftar hijau, **tidak ada** `venv/`, `__pycache__/`, atau `.streamlit/secrets.toml`. Lalu lanjutkan:
```powershell
git commit -m "Tugas 3 IR: Semantic Search Berita Kriminal"
git branch -M main
git remote add origin https://github.com/<username>/tugas3-ir-semantic-search.git
git push -u origin main
```

### C4. Login saat push
1. Saat `git push` pertama kali, jendela **Git Credential Manager** atau browser akan terbuka.
2. Klik **Sign in with your browser** (atau **Sign in to GitHub**).
3. Login ke GitHub, lalu klik tombol hijau **Authorize** / **Authorize git-credential-manager**.
4. Kembali ke PowerShell dan tunggu sampai muncul pesan seperti `branch 'main' -> 'main'`.
5. Buka halaman repository di GitHub dan refresh untuk memastikan semua file terunggah.

**Catatan penting:**
- Folder induk `C:\Users\farha` di komputer ini juga merupakan repository Git. Karena itu selalu jalankan perintah `git` dari dalam folder `tugas3_ir` setelah `git init` di langkah C3, jangan dari folder induk.
- Jika muncul error `Author identity unknown`, atur identitas Git sekali saja:
  ```powershell
  git config --global user.name "Nama Anda"
  git config --global user.email "email@anda.com"
  ```
- Jika muncul error `remote origin already exists`, ganti URL remote:
  ```powershell
  git remote set-url origin https://github.com/<username>/tugas3-ir-semantic-search.git
  ```
- Jika muncul error `Updates were rejected` (biasanya karena repo di GitHub sudah berisi README), jalankan:
  ```powershell
  git pull --rebase origin main
  git push -u origin main
  ```

---

## D. Publish ke Streamlit Community Cloud

> Pastikan langkah upload GitHub pada Bagian B atau C sudah selesai dan repository sudah berisi `app.py` di root.

### D1. Login ke Streamlit Community Cloud
1. Buka https://share.streamlit.io di browser.
2. Klik tombol **Continue with GitHub** (atau **Sign in with GitHub**) di tengah/kanan atas halaman.
3. Login ke akun GitHub Anda.
4. Klik tombol hijau **Authorize streamlit** untuk memberi izin Streamlit mengakses akun GitHub Anda.
5. Jika diminta memilih akses repository, pilih **All repositories** atau **Only select repositories** lalu pilih `tugas3-ir-semantic-search`, kemudian klik **Install & Authorize** / **Save**.
6. Anda akan masuk ke halaman workspace Streamlit Cloud yang berisi daftar aplikasi dan tombol **Create app**.

### D2. Klik Create app
1. Di pojok kanan atas halaman workspace https://share.streamlit.io, klik tombol **Create app**.
2. Jika muncul pertanyaan **Do you already have an app?**, klik **Yup, I have an app**.
3. Akan muncul formulir **Deploy a public app from GitHub**.

### D3. Isi formulir Deploy a public app from GitHub
Isi kolom-kolom berikut dari atas ke bawah:

1. **GitHub repository**
   - Klik dropdown **Select repository** / kolom repository.
   - Pilih `<username>/tugas3-ir-semantic-search`.
   - Jika repository tidak muncul di daftar, klik tautan **Paste GitHub URL** di bawah kolom, lalu tempel:
     ```
     https://github.com/<username>/tugas3-ir-semantic-search
     ```
2. **Branch**
   - Klik dropdown **Branch** → pilih `main`.
3. **Main file path**
   - Ketik `app.py` (jika `app.py` adalah file utama di root repo).
   - Jika seluruh folder `tugas3_ir` terunggah bersarang, isi `tugas3_ir/app.py`.
   - Jika muncul saran di dropdown, klik `app.py`.
4. **App URL (optional)**
   - Isi subdomain unik, misalnya:
     ```
     tugas3-ir-namadepananda
     ```
   - URL lengkap akan menjadi `https://tugas3-ir-namadepananda.streamlit.app`.
   - Jika nama sudah dipakai orang lain, tambahkan angka di belakang (mis. `tugas3-ir-namadepananda-01`).
   - Boleh juga dikosongkan; Streamlit akan membuat URL otomatis dari nama repo.

### D4. Atur Advanced settings (Python 3.12)
1. Klik tautan **Advanced settings** yang ada di bawah kolom App URL.
2. Pada jendela yang terbuka:
   - **Python version**: klik dropdown, lalu pilih **3.12**. (Penting: wheel CPU PyTorch yang dipin di `requirements.txt` menargetkan Python 3.12.)
   - **Secrets**: biarkan kosong (aplikasi ini tidak memakai API key/token rahasia).
3. Klik tombol **Save** di kanan bawah jendela Advanced settings.

### D5. Klik Deploy
1. Klik tombol biru **Deploy!** di kanan bawah formulir.
2. Halaman akan menampilkan status **Your app is in the oven** / **Preparing your app...**.
3. Tunggu proses build pertama. Estimasi waktu:
   - Instalasi dependensi (`requirements.txt`, termasuk torch CPU + sentence-transformers): sekitar **5–15 menit** tergantung antrean server.
   - Saat pertama kali aplikasi dibuka, sistem mengunduh model `intfloat/multilingual-e5-base` (±1,1 GB) dari Hugging Face saat query pertama dijalankan; proses ini bisa memakan **1–3 menit** dan hanya sekali per sesi server.

### D6. Pantau log build
1. Di kanan bawah halaman aplikasi yang sedang deploy, klik tombol **Manage app** (bila belum terlihat, tunggu beberapa detik).
2. Panel log akan terbuka di sisi kanan; klik **Logs** jika belum tampil.
3. Tanda deploy berhasil antara lain:
   - Log menunjukkan `Installing collected packages...` selesai tanpa error.
   - Muncul baris yang menjalankan Streamlit (`streamlit run app.py`).
   - Halaman utama **Semantic Search Berita Kriminal** muncul di browser.
4. Jika build gagal, lihat pesan error di panel log dan cocokkan dengan bagian **Troubleshooting** di bawah.

### D7. Uji aplikasi yang sudah online
1. Setelah halaman muncul, salin URL dari address bar, contoh:
   ```
   https://tugas3-ir-namadepananda.streamlit.app
   ```
2. Buka URL tersebut di jendela **Incognito/Private** browser untuk memastikan bisa diakses publik tanpa login.
3. Uji fitur:
   - Pastikan judul **Semantic Search Berita Kriminal** tampil.
   - Di sidebar kiri, pastikan dropdown **Metode retrieval** ada di posisi **Semantic Search (E5)**.
   - Ketik query `kejahatan di dunia maya` di kotak **Masukkan query**, lalu klik tombol **Cari**.
   - Tunggu proses pertama (unduh model); hasil Top-5 harus muncul lengkap dengan judul, `doc_id`, URL, skor cosine, dan cuplikan kalimat.
   - Buka expander **Lihat teks dokumen** pada salah satu hasil.
   - Di sidebar, ubah **Metode retrieval** menjadi **Bandingkan semua metode**, lalu cari query `pembunuhan satu keluarga`; pastikan muncul 4 tab: TF-IDF + Cosine, BM25, Semantic Search (E5), Hybrid (RRF BM25 + Semantic).
   - Klik expander **Ringkasan evaluasi (16 query)** di sidebar; pastikan tabel evaluasi tampil.

### D8. Tambahkan link demo ke README (opsional)
1. Di halaman repository GitHub, klik file `README.md`.
2. Klik ikon pensil (**Edit this file**) di kanan atas isi file.
3. Tambahkan di bagian atas atau bawah:
   ```markdown
   ## Demo Online

   https://tugas3-ir-namadepananda.streamlit.app
   ```
4. Klik tombol hijau **Commit changes**, lalu **Commit changes** lagi bila muncul konfirmasi.

---

## E. Cara Memperbarui / Redeploy Aplikasi

Setiap kali Anda mengubah kode di GitHub, Streamlit Cloud otomatis melakukan deploy ulang.

### E1. Update lewat browser GitHub
- **Mengubah file:** buka file di repo → klik ikon pensil (**Edit this file**) → ubah → klik **Commit changes**.
- **Menambah/mengganti file:** tombol **Add file** (kanan atas daftar file) → **Upload files** → seret file → **Commit changes**.

### E2. Update lewat Git
```powershell
cd "C:\Users\farha\Downloads\Temu-kembali-informasi\tugas3_ir"
git add .
git commit -m "Update aplikasi"
git push
```

### E3. Reboot manual jika diperlukan
1. Buka aplikasi Anda di browser.
2. Klik tombol **Manage app** di pojok kanan bawah.
3. Klik menu tiga titik (**⋮**) di panel Manage app, lalu pilih **Reboot app** (atau **Reboot**).
4. Alternatif: di halaman workspace https://share.streamlit.io, cari kartu aplikasi Anda → klik ikon tiga titik (**⋮**) di kanan → pilih **Reboot**.
5. Untuk perubahan `requirements.txt`, tunggu proses install ulang selesai; perubahan kode biasa biasanya langsung terlihat setelah refresh.

**Catatan versi Python:** versi Python yang dipilih saat deploy tidak dapat diubah di tempat. Jika salah pilih Python, hapus aplikasi (workspace → tiga titik **⋮** → **Delete app**), lalu deploy ulang dengan Python 3.12.

---

## F. Troubleshooting (Masalah Umum)

| Gejala | Penyebab | Solusi |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Main file path salah atau `app.py` berada di subfolder yang tidak sesuai | Pastikan **Main file path** di Streamlit Cloud sesuai lokasi `app.py`. Jika file ada di `tugas3_ir/app.py`, isi `tugas3_ir/app.py`. Paling aman: pastikan `app.py` dan folder `src/` berada di root repo. |
| Muncul pesan `Cache embedding belum tersedia...` | Folder `embeddings/` belum terunggah atau file tidak lengkap | Unggah `embeddings/doc_embeddings.npy`, `embeddings/doc_ids.json`, `embeddings/embedding_meta.json` dengan path yang sama. |
| Build gagal saat instalasi `torch` atau tertahan lama di `Your app is in the oven` | `requirements.txt` belum memakai torch CPU, atau Python bukan 3.12 | Pastikan `requirements.txt` memuat `--extra-index-url https://download.pytorch.org/whl/cpu` dan `torch==2.16.0+cpu; sys_platform == "linux"`. Pastikan Python version 3.12. Hapus dan deploy ulang bila Python sudah terlanjur salah. |
| Halaman error `This app has gone over its resource limits` atau `Oh no.` | Model E5-base membutuhkan memori sekitar 1,9 GB saat dimuat; batas gratis Streamlit Cloud berkisar 690 MB–2,7 GB | Klik **Manage app** → **Reboot app** untuk mengosongkan memori. Tutup tab aplikasi lain yang tidak dipakai. Jika tetap terjadi, ajukan permintaan peningkatan resource untuk keperluan edukasi melalui halaman docs Streamlit *Manage your app* (bagian *Good for the world*), atau gunakan hosting alternatif dengan RAM lebih besar seperti Hugging Face Spaces. |
| Query pertama lama sekali / spinner berputar lama | Model `intfloat/multilingual-e5-base` (±1,1 GB) sedang diunduh dari Hugging Face pada sesi server baru | Tunggu 1–3 menit dan jangan klik Stop/refresh berulang. Cek log di **Manage app** untuk memastikan proses berjalan. Setelah model ter-cache di sesi tersebut, query berikutnya cepat. |
| `Tidak ada dokumen yang cocok` saat memakai TF-IDF/BM25 | Query tidak punya token yang cocok setelah stopword removal/stemming | Gunakan kata kunci lain, atau pilih **Semantic Search (E5)** yang tetap bisa mencari meskipun token klasik kosong. |
| File `.gitignore` tidak terlihat di GitHub | File tersembunyi tidak ikut terpilih saat drag-and-drop | Buat manual: **Add file** → **Create new file** → nama `.gitignore` → tempel isi → **Commit changes**. |
| GitHub menolak upload karena file > 25 MB atau > 100 file | Folder `venv/` atau `.git/` ikut terunggah | Hapus file tersebut dari repo (atau mulai ulang upload hanya dari isi folder `tugas3_ir` tanpa `venv`/`.git`). Proyek ini seharusnya < 10 MB. |
| `git push` ditolak (`rejected` / `non-fast-forward`) | Repo GitHub sudah memiliki commit (mis. README) | Jalankan `git pull --rebase origin main`, selesaikan konflik bila ada, lalu `git push -u origin main`. |
| Peringatan `use_container_width is deprecated` | Streamlit versi baru mengganti parameter tersebut | Tidak berbahaya; kode `app.py` sudah memakai `width="stretch"`. |
| Repository tidak muncul di daftar Streamlit Cloud | Izin akses GitHub untuk Streamlit belum mencakup repo tersebut | Di formulir deploy klik **Paste GitHub URL** dan tempel URL repo, atau atur akses aplikasi Streamlit di https://github.com/settings/connections/applications. |

---

## G. Checklist Akhir Sebelum Dikumpulkan

- [ ] Repository GitHub berstatus **Public** dan bisa dibuka di jendela Incognito.
- [ ] Di root repo terlihat `app.py` dan `requirements.txt`.
- [ ] Folder `src/`, `data/`, `index/`, `embeddings/`, `evaluation/` lengkap.
- [ ] URL Streamlit (`https://<nama-aplikasi>.streamlit.app`) terbuka tanpa login.
- [ ] Query `kejahatan di dunia maya` menampilkan hasil Semantic Search.
- [ ] Menu **Bandingkan semua metode** menampilkan 4 tab metode.
- [ ] Expander **Ringkasan evaluasi (16 query)** di sidebar menampilkan tabel.
- [ ] Link demo sudah dicantumkan di README/laporan dan siap dikumpulkan.
