import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
import os
import altair as alt

from train_model import hitung_risiko

# 1. Konfigurasi Halaman (Menggunakan layout centered agar tidak melar)
st.set_page_config(
    page_title="Sistem Peringatan Dini Krisis Air Sultra", 
    layout="centered", 
    page_icon="💧"
)

st.title("💧 Sistem Peringatan Dini Krisis Air Bersih Sultra")
st.markdown("Aplikasi ini menggunakan **Machine Learning (LDA/QDA)** dan **Sistem Pakar (Forward Chaining & Certainty Factor)** untuk memprediksi risiko krisis air di 17 Kabupaten/Kota Sulawesi Tenggara.")

# Load Model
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

# Membuat 3 Tab
tab1, tab2, tab3 = st.tabs(["📊 Hasil Prediksi", "🔍 Simulasi Prediksi Baru", "📈 Evaluasi Model"])

# --- TAB 1: HASIL PREDIKSI ---
with tab1:
    st.header("Hasil Prediksi Risiko Bulan Depan")
    st.write("Berdasarkan data cuaca historis terbaru dan data kerentanan wilayah BPS.")

    csv_path = os.path.join('models', 'Laporan_Risiko_Sultra.csv')
    if os.path.exists(csv_path):
        df_hasil = pd.read_csv(csv_path)

        # Metrik Utama
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Wilayah", len(df_hasil))
        col2.metric("Risiko Tinggi", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Tinggi']), delta_color="inverse")
        col3.metric("Risiko Sedang", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Sedang']))
        col4.metric("Risiko Rendah", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Rendah']))

        st.markdown("---")
        
        # Tabel
        st.dataframe(df_hasil, use_container_width=True, hide_index=True)
        st.caption("Kelas bahaya kekeringan: Tinggi = curah hujan rendah. Probabilitas ML di bawah 50% bersifat indikatif.")

        # Grafik Batang Altair
        st.subheader("Distribusi Tingkat Risiko")
        df_chart = df_hasil['Risiko Akhir'].value_counts().reset_index()
        df_chart.columns = ['Kategori Risiko', 'Jumlah Wilayah']

        chart = alt.Chart(df_chart).mark_bar().encode(
            x=alt.X('Kategori Risiko', sort=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi'], axis=alt.Axis(labelAngle=0)),
            y='Jumlah Wilayah',
            color=alt.Color('Kategori Risiko', scale=alt.Scale(
                domain=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi'], 
                range=['#2ecc71', '#f1c40f', '#e74c3c']
            ))
        ).properties(height=350)
        
        st.altair_chart(chart, use_container_width=True)
    else:
        st.warning("File Laporan_Risiko_Sultra.csv belum dibuat. Jalankan train_model.py terlebih dahulu.")

# --- TAB 2: SIMULASI PREDIKSI ---
with tab2:
    st.header("Simulasi Prediksi (Data Baru)")
    st.write("Masukkan kondisi cuaca bulan ini untuk melihat hasil inferensi AI & Sistem Pakar secara *real-time*.")

    daftar_wilayah = sorted(klim_tabel.keys())
    
    # Membungkus input dalam st.form agar tidak refresh setiap geser slider
    with st.form("form_simulasi"):
        wilayah = st.selectbox("Pilih Wilayah:", daftar_wilayah)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Cuaca (Input ML)")
            suhu = st.number_input("Suhu Rata-rata (°C):", min_value=20.0, max_value=40.0, value=30.0, step=0.5)
            hujan = st.number_input("Curah Hujan Bulan Ini (mm):", min_value=0.0, max_value=1000.0, value=50.0, step=10.0)
            et0 = st.number_input("Penguapan (ET0 mm):", min_value=0.0, max_value=300.0, value=120.0, step=5.0)
            bulan = st.slider("Bulan (1-12):", min_value=1, max_value=12, value=11)

        with col2:
            st.subheader("Kerentanan (Input BPS)")
            opsi = ["Rendah", "Sedang", "Tinggi"]
            default_rentan = kerentanan_map.get(wilayah, "Sedang")
            kerentanan = st.selectbox("Status Kerentanan:", opsi, index=opsi.index(default_rentan))
            hujan_3bln = st.number_input("Total Hujan 3 Bulan Terakhir (mm):", min_value=0.0, max_value=2000.0, value=150.0, step=10.0)

        # Tombol Submit di dalam form
        submit = st.form_submit_button("🚀 Jalankan Inferensi AI", type="primary", use_container_width=True)

    if submit:
        klim_w = klim_tabel[wilayah]
        bulan_next = bulan % 12 + 1
        klim_now, klim_next = klim_w[bulan], klim_w[bulan_next]

        # Siapkan Data
        input_df = pd.DataFrame([{
            'curah_hujan_mm': hujan, 'suhu_rata_c': suhu, 'suhu_maks_c': suhu + 2,
            'suhu_min_c': suhu - 2, 'et0_mm': et0,
            'sin_bulan': np.sin(2 * np.pi * bulan / 12), 'cos_bulan': np.cos(2 * np.pi * bulan / 12),
            'hujan_3bln': hujan_3bln,
            'anomali_hujan': hujan - klim_now, 'klim_hujan_bulan_depan': klim_next,
        }])[fitur_cols]

        # Prediksi ML
        proba = model_ml.predict_proba(input_df)[0]
        kelas = list(model_ml.classes_)
        pred_ml = kelas[int(np.argmax(proba))]
        prob_ml = float(proba.max())

        # Inferensi Sistem Pakar
        hasil, cf_final, log_rule = hitung_risiko(pred_ml, prob_ml, kerentanan, hujan_3bln)

        st.success("✅ Prediksi Berhasil Dihitung!")
        
        res1, res2 = st.columns(2)
        res1.metric("Tingkat Risiko Akhir", hasil)
        res2.metric("Tingkat Keyakinan (CF)", f"{cf_final*100:.2f}%")

        sebaran = ", ".join(f"{k}: {p*100:.1f}%" for k, p in zip(kelas, proba))
        
        st.info(f"**Analisis Sistem:**\n"
                f"* Model {nama_model} memprediksi bahaya bulan depan: **{pred_ml}** (Probabilitas: {prob_ml*100:.2f}%)\n"
                f"* Sebaran probabilitas: {sebaran}\n"
                f"* Forward Chaining memproses dengan **{log_rule}** berdasarkan kerentanan **{kerentanan}**.")
        
        st.caption(f"Catatan: Rata-rata historis hujan {wilayah} pada bulan ini adalah {klim_now:.0f} mm.")

# --- TAB 3: EVALUASI MODEL ---
with tab3:
    st.header("Perbandingan Performa Machine Learning")
    st.write("Evaluasi membandingkan LDA dan QDA dalam memprediksi bahaya kekeringan pada data uji 2025-2026.")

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
                # Menampilkan Metrik Utama
                m1, m2 = st.columns(2)
                m1.metric("Akurasi (Test)", f"{metrik[nama]['Accuracy']*100:.2f}%")
                m2.metric("Macro F1-Score", f"{metrik[nama]['Macro_F1']:.4f}")
                
                # Tabel Classification Report
                st.markdown("**Classification Report**")
                df_report = pd.DataFrame(metrik[nama]['Report']).transpose()
                df_report = df_report.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
                st.dataframe(df_report[['precision', 'recall', 'f1-score', 'support']].style.format("{:.3f}"), use_container_width=True)
                
                # Tabel Confusion Matrix
                st.markdown("**Confusion Matrix** *(Baris=Aktual, Kolom=Prediksi)*")
                st.dataframe(pd.DataFrame(metrik[nama]['Confusion'], index=labels, columns=labels), use_container_width=True)

        st.markdown("---")
        
        # Tampilan Baseline & McNemar yang lebih rapi (Tanpa kotak info panjang)
        st.subheader("Analisis Baseline & Uji Signifikansi")
        
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if 'Baseline' in metrik:
                df_base = pd.DataFrame({'Akurasi': {k: f"{v*100:.2f}%" for k, v in metrik['Baseline'].items()}})
                st.dataframe(df_base, use_container_width=True)
                
        with col_b2:
            if 'McNemar' in metrik:
                p = metrik['McNemar']['p_value']
                status = "Signifikan" if p < 0.05 else "Tidak Signifikan"
                st.metric("Uji McNemar (p-value)", f"{p:.3f}", help="Jika p > 0.05, perbedaan performa LDA dan QDA tidak terbukti signifikan secara statistik.")
                st.caption(f"Status: Perbedaan performa **{status}**.")
                
    else:
        st.warning("File metrik evaluasi belum dibuat. Jalankan train_model.py terlebih dahulu.")
