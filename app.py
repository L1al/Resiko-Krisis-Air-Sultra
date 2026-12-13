import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
import os
import altair as alt

from train_model import hitung_risiko

st.set_page_config(page_title="Sistem Peringatan Dini Krisis Air Sultra", layout="wide", page_icon="💧")

st.title("💧 Sistem Peringatan Dini Krisis Air Bersih Sultra")
st.markdown("Aplikasi ini menggunakan **Machine Learning (LDA/QDA)** dan **Sistem Pakar (Forward Chaining & Certainty Factor)** untuk memprediksi risiko krisis air di 17 Kabupaten/Kota Sulawesi Tenggara.")


@st.cache_resource
def load_models():
    return joblib.load(os.path.join('models', 'model_final_uas.joblib'))


try:
    model_data = load_models()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan Anda sudah menjalankan train_model.py. Error: {e}")
    st.stop()

nama_model = model_data['model_pakar']
model_ml = model_data['models'][nama_model]
fitur_cols = model_data['features']
klim_tabel = model_data['klim_tabel']
kerentanan_map = model_data['kerentanan']

tab1, tab2, tab3 = st.tabs(["📊 Hasil Prediksi", "🔍 Simulasi Prediksi Baru", "📈 Evaluasi Model (LDA vs QDA)"])

with tab1:
    st.header("Hasil Prediksi Risiko Bulan Depan Berdasarkan Data Terbaru")

    csv_path = os.path.join('models', 'Laporan_Risiko_Sultra.csv')
    if os.path.exists(csv_path):
        df_hasil = pd.read_csv(csv_path)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Wilayah", len(df_hasil))
        col2.metric("Wilayah Risiko Tinggi", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Tinggi']))
        col3.metric("Wilayah Risiko Sedang", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Sedang']))
        col4.metric("Wilayah Risiko Rendah", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Rendah']))

        st.markdown("---")
        st.dataframe(df_hasil, use_container_width=True)
        st.caption("Kelas bahaya kekeringan: Tinggi = curah hujan rendah. Probabilitas ML di bawah 50% bersifat indikatif.")

        st.subheader("Grafik Jumlah Wilayah Berdasarkan Tingkat Risiko")
        df_chart = df_hasil['Risiko Akhir'].value_counts().reset_index()
        df_chart.columns = ['Kategori Risiko', 'Jumlah Wilayah']

        chart = alt.Chart(df_chart).mark_bar().encode(
            x=alt.X('Kategori Risiko', sort=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi'], axis=alt.Axis(labelAngle=0)),
            y='Jumlah Wilayah',
            color=alt.Color('Kategori Risiko', scale=alt.Scale(domain=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi'], range=['#2ecc71', '#f1c40f', '#e74c3c']))
        ).properties(height=400)
        st.altair_chart(chart, use_container_width=True)
    else:
        st.warning("File Laporan_Risiko_Sultra.csv belum dibuat. Jalankan train_model.py terlebih dahulu.")

with tab2:
    st.header("Simulasi Prediksi (Input Data Baru)")
    st.write("Masukkan kondisi cuaca bulan ini untuk memprediksi kondisi **bulan depan** dan melihat hasil inferensi AI & Sistem Pakar secara *real-time*.")

    daftar_wilayah = sorted(klim_tabel.keys())
    wilayah = st.selectbox("Wilayah:", daftar_wilayah)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Data Cuaca (Input ML)")
        suhu = st.number_input("Suhu Rata-rata (°C):", min_value=20.0, max_value=40.0, value=30.0)
        hujan = st.number_input("Curah Hujan Bulan Ini (mm):", min_value=0.0, max_value=1000.0, value=50.0)
        et0 = st.number_input("Penguapan Bulan Ini (ET0 mm):", min_value=0.0, max_value=300.0, value=120.0)
        bulan = st.slider("Bulan (1-12):", min_value=1, max_value=12, value=11)

    with col2:
        st.subheader("Data Kerentanan (Input BPS)")
        opsi = ["Rendah", "Sedang", "Tinggi"]
        default_rentan = kerentanan_map.get(wilayah, "Sedang")
        kerentanan = st.selectbox("Status Kerentanan Wilayah:", opsi, index=opsi.index(default_rentan))
        hujan_3bln = st.number_input("Total Hujan 3 Bulan Terakhir (mm):", min_value=0.0, max_value=2000.0, value=150.0)

    klim_w = klim_tabel[wilayah]
    bulan_next = bulan % 12 + 1
    klim_now, klim_next = klim_w[bulan], klim_w[bulan_next]
    st.caption(f"Rata-rata historis hujan {wilayah}: bulan ini {klim_now:.0f} mm, bulan depan {klim_next:.0f} mm "
               f"(dihitung dari data latih 2020-2024).")

    if st.button("Jalankan Inferensi AI", type="primary"):
        input_df = pd.DataFrame([{
            'curah_hujan_mm': hujan, 'suhu_rata_c': suhu, 'suhu_maks_c': suhu + 2,
            'suhu_min_c': suhu - 2, 'et0_mm': et0,
            'sin_bulan': np.sin(2 * np.pi * bulan / 12), 'cos_bulan': np.cos(2 * np.pi * bulan / 12),
            'hujan_3bln': hujan_3bln,
            'anomali_hujan': hujan - klim_now, 'klim_hujan_bulan_depan': klim_next,
        }])[fitur_cols]

        proba = model_ml.predict_proba(input_df)[0]
        kelas = list(model_ml.classes_)
        pred_ml = kelas[int(np.argmax(proba))]
        prob_ml = float(proba.max())

        hasil, cf_final, log_rule = hitung_risiko(pred_ml, prob_ml, kerentanan, hujan_3bln)

        st.success("✅ Prediksi Berhasil!")
        res1, res2 = st.columns(2)
        res1.metric("Tingkat Risiko Akhir", hasil)
        res2.metric("Tingkat Keyakinan (CF)", f"{cf_final*100:.2f}%")

        sebaran = ", ".join(f"{k}: {p*100:.1f}%" for k, p in zip(kelas, proba))
        st.info(f"**Analisis Sistem:**\n"
                f"* Model {nama_model} memprediksi bahaya kekeringan bulan depan: **{pred_ml}** (Probabilitas: {prob_ml*100:.2f}%)\n"
                f"* Sebaran probabilitas: {sebaran}\n"
                f"* Forward Chaining memproses dengan **{log_rule}** berdasarkan kerentanan wilayah **{kerentanan}**.")
        st.caption("Simulasi ini memakai suhu maks/min perkiraan (suhu rata-rata ±2°C).")

with tab3:
    st.header("Perbandingan Performa Machine Learning")
    st.write("Evaluasi membandingkan LDA dan QDA dalam memprediksi bahaya kekeringan bulan depan (Tinggi/Sedang/Rendah) pada data uji 2025-2026.")

    json_metrik_path = os.path.join('models', 'metrik_evaluasi.json')
    if os.path.exists(json_metrik_path):
        with open(json_metrik_path, 'r') as f:
            metrik = json.load(f)

        labels = ["Rendah", "Sedang", "Tinggi"]
        col1, col2 = st.columns(2)
        for col, nama, judul in [(col1, 'LDA', 'Linear Discriminant Analysis (LDA)'),
                                 (col2, 'QDA', 'Quadratic Discriminant Analysis (QDA)')]:
            with col:
                st.subheader(judul)
                st.metric("Akurasi (Test)", f"{metrik[nama]['Accuracy']*100:.2f}%")
                st.metric("Macro F1-Score", f"{metrik[nama]['Macro_F1']:.4f}")
                df_report = pd.DataFrame(metrik[nama]['Report']).transpose()
                df_report = df_report.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
                st.dataframe(df_report[['precision', 'recall', 'f1-score', 'support']].style.format("{:.3f}"))
                st.caption("Confusion matrix (baris = aktual, kolom = prediksi)")
                st.dataframe(pd.DataFrame(metrik[nama]['Confusion'], index=labels, columns=labels))

        if 'Baseline' in metrik:
            st.subheader("Perbandingan dengan Baseline (akurasi data uji)")
            st.dataframe(pd.DataFrame({'Akurasi': {k: f"{v*100:.2f}%" for k, v in metrik['Baseline'].items()}}))
        if 'McNemar' in metrik:
            p = metrik['McNemar']['p_value']
            st.info(f"Kesimpulan: selisih LDA dan QDA {'signifikan' if p < 0.05 else 'belum terbukti signifikan'} "
                    f"(uji McNemar p = {p:.3f}). Kedua model hanya sedikit di atas baseline persistensi, "
                    f"sehingga nilai tambah sistem terletak pada integrasi kerentanan wilayah dan Certainty Factor.")
    else:
        st.warning("File metrik evaluasi belum dibuat. Jalankan train_model.py terlebih dahulu.")
