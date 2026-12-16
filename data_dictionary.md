# Data Dictionary

## Dataset

- **Nama:** Predict Students' Dropout and Academic Success
- **Sumber:** UCI Machine Learning Repository, dataset ID 697
- **URL:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- **Ukuran yang diharapkan:** sekitar 4.400 baris dan 37 kolom (36 fitur dan 1 target)
- **Unit observasi:** satu mahasiswa
- **Target asli (`Target`):** `Dropout`, `Enrolled`, atau `Graduate`
- **Catatan:** kolom fitur yang berupa kode kategori adalah label kategori yang dikodekan angka, bukan besaran kontinu. Arti kode resmi rinci mengikuti metadata UCI.

## Kolom

| Kolom | Makna / tipe umum |
|---|---|
| `Marital status` | Status perkawinan (kategori berkode) |
| `Application mode` | Jalur atau mode pendaftaran (kategori berkode) |
| `Application order` | Urutan pilihan program studi (ordinal) |
| `Course` | Program studi (kategori berkode) |
| `Daytime/evening attendance` | Jenis jadwal kuliah (kategori biner) |
| `Previous qualification` | Jenis kualifikasi pendidikan sebelumnya (kategori berkode) |
| `Previous qualification (grade)` | Nilai kualifikasi sebelumnya (numerik) |
| `Nacionality` | Kewarganegaraan (kategori berkode; ejaan mengikuti sumber) |
| `Mother's qualification` | Kualifikasi pendidikan ibu (kategori berkode) |
| `Father's qualification` | Kualifikasi pendidikan ayah (kategori berkode) |
| `Mother's occupation` | Pekerjaan ibu (kategori berkode) |
| `Father's occupation` | Pekerjaan ayah (kategori berkode) |
| `Admission grade` | Nilai penerimaan (numerik) |
| `Displaced` | Mahasiswa pindahan (biner) |
| `Educational special needs` | Kebutuhan pendidikan khusus (biner) |
| `Debtor` | Status memiliki tunggakan (biner) |
| `Tuition fees up to date` | Status pembayaran biaya kuliah terkini (biner) |
| `Gender` | Jenis kelamin (kategori biner berkode) |
| `Scholarship holder` | Status penerima beasiswa (biner) |
| `Age at enrollment` | Usia saat mendaftar (numerik) |
| `International` | Mahasiswa internasional (biner) |
| `Curricular units 1st sem (credited)` | SKS yang diakui pada semester pertama (jumlah) |
| `Curricular units 1st sem (enrolled)` | Jumlah unit yang diambil pada semester pertama |
| `Curricular units 1st sem (evaluations)` | Jumlah evaluasi pada semester pertama |
| `Curricular units 1st sem (approved)` | Unit lulus pada semester pertama |
| `Curricular units 1st sem (grade)` | Nilai rata-rata semester pertama |
| `Curricular units 1st sem (without evaluations)` | Unit tanpa evaluasi pada semester pertama |
| `Curricular units 2nd sem (credited)` | SKS yang diakui pada semester kedua (jumlah) |
| `Curricular units 2nd sem (enrolled)` | Jumlah unit yang diambil pada semester kedua |
| `Curricular units 2nd sem (evaluations)` | Jumlah evaluasi pada semester kedua |
| `Curricular units 2nd sem (approved)` | Unit lulus pada semester kedua |
| `Curricular units 2nd sem (grade)` | Nilai rata-rata semester kedua |
| `Curricular units 2nd sem (without evaluations)` | Unit tanpa evaluasi pada semester kedua |
| `Unemployment rate` | Tingkat pengangguran pada konteks periode terkait (numerik) |
| `Inflation rate` | Tingkat inflasi pada konteks periode terkait (numerik) |
| `GDP` | Produk domestik bruto pada konteks periode terkait (numerik) |
| `Target` | Status akhir: `Dropout`, `Enrolled`, atau `Graduate` (target) |

## Penggunaan untuk proyek

- `Target` adalah label yang diprediksi. Kolom ini harus dipisahkan dari fitur sebelum encoding, normalisasi, pembagian data, dan pelatihan agar tidak terjadi data leakage.
- Kolom berkode kategori perlu diperlakukan sebagai kategori saat preprocessing; kolom numerik kontinu dapat dinormalisasi. Aturan final dan pemeriksaan missing value akan dicatat pada tahap preprocessing.
- Simpan salinan data mentah yang diunduh di `data/` dan jangan mengubahnya secara manual.
