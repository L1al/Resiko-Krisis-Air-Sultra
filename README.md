# 💧 Sistem Peringatan Dini Krisis Air Bersih Sulawesi Tenggara

Proyek Final (UAS) Mata Kuliah Kecerdasan Buatan (EEA63032).
**Penulis:** Muhammad Hilal Andrian (E1E125059)  
**Program Studi:** Teknik Informatika, Universitas Halu Oleo.

## 📌 Deskripsi Proyek
Proyek ini membangun sebuah sistem cerdas hibrida untuk memprediksi tingkat risiko krisis air bersih di 17 Kabupaten/Kota di Sulawesi Tenggara. Sistem ini mengintegrasikan dua pendekatan AI:
1. **Machine Learning (LDA & QDA):** Memprediksi kategori bahaya kekeringan (Tinggi/Sedang/Rendah) untuk bulan berikutnya berdasarkan data cuaca historis harian.
2. **Sistem Pakar (Forward Chaining & Certainty Factor):** Menggabungkan hasil prediksi cuaca dengan data kerentanan wilayah (BPS) menggunakan 10 aturan (R1-R10) untuk menghasilkan tingkat risiko akhir beserta nilai keyakinannya.

Aplikasi ini diimplementasikan dalam bentuk *dashboard* interaktif menggunakan **Streamlit**.

## 🚀 Live Demo
Aplikasi dapat diakses secara langsung melalui tautan berikut:
👉 **[[DEMO]](https://resiko-krisisair-sultra.streamlit.app/
)**

## 📂 Struktur Repositori
- `data/`: Berisi dataset mentah (Data Cuaca Open-Meteo & Data Kerentanan BPS).
- `models/`: Berisi model yang sudah dilatih (`.joblib`) dan artefak aturan CF (`.json`), serta hasil prediksi akhir (`.csv`).
- `src/`: Skrip tambahan untuk pembersihan dan pra-pemrosesan data mentah.
- `train_model.py`: Skrip utama untuk melatih model ML, melakukan validasi silang, dan menjalankan logika Forward Chaining.
- `app.py`: Kode untuk antarmuka web interaktif Streamlit.
- `requirements.txt`: Daftar *library* Python yang dibutuhkan.

## 🛠️ Cara Menjalankan Secara Lokal
Jika Anda ingin menjalankan proyek ini di komputer lokal, ikuti langkah berikut:

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/L1al/Resiko-Krisis-Air-Sultra.git

   python -m venv .venv

Buat dan aktifkan Virtual Environment:

      # Windows:
      .\.venv\Scripts\activate
      # Mac/Linux:
      source .venv/bin/activate

Install dependensi:

      pip install -r requirements.txt

Jalankan Aplikasi Streamlit:

      python -m streamlit run app.py

Hasil Evaluasi Model

    LDA: Akurasi 63.37% | Macro F1-Score 0.5729

    QDA: Akurasi 65.24% | Macro F1-Score 0.6055

    Validasi Silang (TimeSeriesSplit 5-Fold): Model terbukti stabil dengan standar deviasi yang sangat kecil, dan berhasil mengalahkan Baseline Persistensi (61.23%).

    
   🤖 Pernyataan Penggunaan AI (AI Usage Statement)

    Sesuai dengan ketentuan Integritas Akademik pada Panduan Proyek Final:

    Alat AI yang digunakan: ChatGPT / Gemini.

    Bagian yang dibantu: Pembuatan boilerplate kode Python untuk integrasi Streamlit, debugging error library di Windows, dan penyusunan struktur dokumen.

    Cara memeriksa hasil: Seluruh logika Machine Learning, aturan Forward Chaining, dan Certainty Factor ditinjau dan dimodifikasi secara mandiri oleh penulis. Angka dan metrik evaluasi (Akurasi, F1-Score, CF) diverifikasi kesesuaiannya dengan output komputasi asli.

    Alat bantu kecerdasan buatan (AI) dimanfaatkan untuk membantu penyusunan struktur tulisan dan optimasi kode program, sementara pengolahan data, pengujian model, dan peninjauan isi paper dilakukan sepenuhnya oleh penulis.
