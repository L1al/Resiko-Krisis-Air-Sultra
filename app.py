import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
import os
import altair as alt

from train_model import hitung_risiko

# 1. Konfigurasi Halaman (Tetap wide, namun sidebar akan membuat area utama lebih fokus)
st.set_page_config(
    page_title="Sistem Peringatan Dini Krisis Air Sultra", 
    layout="wide", 
    page_icon="💧"
)

# --- SIDEBAR NAVIGASI ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3126/3126647.png", width=80) # Ikon opsional
    st.title("Menu Navigasi")
    menu = st.radio(
        "Pilih Halaman:",
        ["📊 Hasil Prediksi", "🔍 Simulasi Prediksi", "📈 Evaluasi Model"]
    )
    st.markdown("---")
    st.caption("Proyek Final (UAS) Kecerdasan Buatan - Universitas Halu Oleo")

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

# Judul Utama
st.title("💧 Sistem Peringatan Dini Krisis Air Bersih Sultra")
st.markdown("Aplikasi ini menggunakan **Machine Learning (LDA/QDA)** dan **Sistem Pakar (Forward Chaining & Certainty Factor)** untuk memprediksi risiko krisis air di 17 Kabupaten/Kota Sulawesi Tenggara.")
st.markdown("---")

# ==========================================
# HALAMAN 1: HASIL PREDIKSI
# ==========================================
if menu == "📊 Hasil Prediksi":
    st.header("Hasil Prediksi Risiko Bulan Depan")
    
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
        st.subheader("Tabel Prediksi 17 Kabupaten/Kota")
        st.dataframe(df_hasil, hide_index=True)
        
        st.markdown("---")
        
        # Diagram Dampingan
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Probabilitas Prediksi ML")
            df_prob = df_hasil[['Wilayah', 'P(Rendah)', 'P(Sedang)', 'P(Tinggi)']].copy()
            for col in ['P(Rendah)', 'P(Sedang)', 'P(Tinggi)']:
                df_prob[col] = df_prob[col].astype(str).str.replace('%', '').astype(float)
                
            df_prob_melted = df_prob.melt('Wilayah', var_name='Kelas', value_name='Probabilitas')
            
            chart_prob = alt.Chart(df_prob_melted).mark_bar().encode(
                x=alt.X('Wilayah', sort=None, axis=alt.Axis(labelAngle=-45)),
                y=alt.Y('Probabilitas', title='Probabilitas (%)'),
                color=alt.Color('Kelas', scale=alt.Scale(
                    domain=['P(Rendah)', 'P(Sedang)', 'P(Tinggi)'], 
                    range=['#2ecc71', '#f1c40f', '#e74c3c']
                )),
                tooltip=['Wilayah', 'Kelas', 'Probabilitas']
            ).properties(height=350)
            st.altair_chart(chart_prob, use_container_width=True)

        with col_chart2:
            st.subheader("Tren Historis Curah Hujan (Kendari)")
            try:
                df_raw = pd.read_csv('data/iklim_harian.csv')
                df_raw['tanggal'] = pd.to_datetime(df_raw['tanggal'])
                df_tren = df_raw[df_raw['wilayah'].str.contains('Kendari', case=False)].copy()
                df_tren = df_tren.set_index('tanggal').resample('ME')['curah_hujan_mm'].sum().reset_index()
                
                st.line_chart(df_tren.set_index('tanggal')['curah_hujan_mm'], color="#3498db", height=350)
                st.caption("Terlihat tren penurunan curah hujan yang drastis pada periode El Nino.")
            except Exception as e:
                st.warning(f"Grafik historis tidak dapat dimuat: {e}")

    else:
        st.warning("File Laporan_Risiko_Sultra.csv belum dibuat. Jalankan train_model.py terlebih dahulu.")

# ==========================================
# HALAMAN 2: SIMULASI PREDIKSI
# ==========================================
elif menu == "🔍 Simulasi Prediksi":
    st.header("Simulasi Prediksi (Data Baru)")
    
    # Pilihan Mode (Mudah vs Manual)
    mode = st.radio("Pilih Mode Simulasi:", ["Mode Mudah", "Mode Manual"], horizontal=True)
    st.markdown("---")

    daftar_wilayah = sorted(klim_tabel.keys())
    
    # Daftar nama bulan
    daftar_bulan = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", 
                    "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
    
    with st.form("form_simulasi"):
        col_wil, col_bulan = st.columns(2)
        with col_wil:
            wilayah = st.selectbox("Pilih Wilayah:", daftar_wilayah)
        with col_bulan:
            # Menggunakan Selectbox untuk Bulan (Default: November / index 10)
            bulan_pilihan = st.selectbox("Pilih Bulan:", daftar_bulan, index=10)
            # Mengubah nama bulan kembali menjadi angka (1-12) untuk diproses model
            bulan = daftar_bulan.index(bulan_pilihan) + 1

        # Tampilan Berdasarkan Mode
        if mode == "Mode Mudah":
            st.subheader("Pilih Kondisi Cuaca Bulan Ini")
            st.caption("Sistem akan otomatis menyesuaikan parameter teknis (seperti penguapan dan akumulasi hujan) di balik layar.")
            
            kondisi = st.selectbox("Bagaimana kondisi cuaca di wilayah Anda bulan ini?", 
                                   ["Normal (Biasa Saja)", "Sangat Panas & Kering (Kemarau)", "Sering Hujan Lebat"])
            
            # Logika Auto-Fill untuk Orang Awam
            if "Sangat Panas" in kondisi:
                suhu, hujan, et0, hujan_3bln = 35.0, 10.0, 180.0, 50.0
            elif "Sering Hujan" in kondisi:
                suhu, hujan, et0, hujan_3bln = 27.0, 400.0, 80.0, 800.0
            else: # Normal
                suhu, hujan, et0, hujan_3bln = 30.0, 150.0, 120.0, 400.0
                
            st.info(f"**Parameter Sistem:** Suhu: {suhu}°C | Hujan: {hujan} mm | Penguapan: {et0} mm")
            kerentanan = kerentanan_map.get(wilayah, "Sedang")

        else: # Mode Manual
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Cuaca (Input ML)")
                suhu = st.number_input("Suhu Rata-rata (°C):", min_value=20.0, max_value=40.0, value=30.0, step=0.5)
                hujan = st.number_input("Curah Hujan Bulan Ini (mm):", min_value=0.0, max_value=1000.0, value=50.0, step=10.0)
                et0 = st.number_input("Penguapan (ET0 mm):", min_value=0.0, max_value=300.0, value=120.0, step=5.0)

            with col2:
                st.subheader("Kerentanan (Input BPS)")
                opsi = ["Rendah", "Sedang", "Tinggi"]
                default_rentan = kerentanan_map.get(wilayah, "Sedang")
                kerentanan = st.selectbox("Status Kerentanan:", opsi, index=opsi.index(default_rentan))
                hujan_3bln = st.number_input("Total Hujan 3 Bulan Terakhir (mm):", min_value=0.0, max_value=2000.0, value=150.0, step=10.0)

        submit = st.form_submit_button("🚀 Jalankan Inferensi AI", type="primary", use_container_width=True)

    if submit:
        klim_w = klim_tabel[wilayah]
        bulan_next = bulan % 12 + 1
        # Karena bulan dari index 0-11, kita kurangi 1 untuk akses list klim_w
        klim_now, klim_next = klim_w[bulan-1], klim_w[bulan_next-1]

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

        st.success("✅ Prediksi Berhasil Dihitung!")
        
        res1, res2 = st.columns(2)
        res1.metric("Tingkat Risiko Akhir", hasil)
        res2.metric("Tingkat Keyakinan (CF)", f"{cf_final*100:.2f}%")

        sebaran = ", ".join(f"{k}: {p*100:.1f}%" for k, p in zip(kelas, proba))
        st.info(f"**Analisis Sistem:**\n"
                f"* Model {nama_model} memprediksi bahaya bulan depan: **{pred_ml}** (Probabilitas: {prob_ml*100:.2f}%)\n"
                f"* Sebaran probabilitas: {sebaran}\n"
                f"* Forward Chaining memproses dengan **{log_rule}** berdasarkan kerentanan **{kerentanan}**.")

# ==========================================
# HALAMAN 3: EVALUASI MODEL
# ==========================================
elif menu == "📈 Evaluasi Model":
    st.header("Perbandingan Performa Machine Learning")
    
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
                m1, m2 = st.columns(2)
                m1.metric("Akurasi", f"{metrik[nama]['Accuracy']*100:.2f}%")
                m2.metric("Macro F1", f"{metrik[nama]['Macro_F1']:.4f}")
                
                st.markdown("**Classification Report**")
                df_report = pd.DataFrame(metrik[nama]['Report']).transpose()
                df_report = df_report.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
                # Menghapus use_container_width agar tabel lebih compact
                st.dataframe(df_report[['precision', 'recall', 'f1-score', 'support']].style.format("{:.3f}"))
                
                st.markdown("**Confusion Matrix Heatmap**")
                cm_df = pd.DataFrame(metrik[nama]['Confusion'], index=labels, columns=labels)
                # Menghapus use_container_width agar heatmap lebih compact
                st.dataframe(cm_df.style.background_gradient(cmap='Blues' if nama=='LDA' else 'Oranges'))

        st.markdown("---")
        st.subheader("Analisis Baseline & Uji McNemar")
        
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if 'Baseline' in metrik:
                st.markdown("**Perbandingan dengan Baseline**")
                df_base = pd.DataFrame({'Akurasi': {k: f"{v*100:.2f}%" for k, v in metrik['Baseline'].items()}})
                st.dataframe(df_base)
                
        with col_b2:
            if 'McNemar' in metrik:
                st.markdown("**Uji Signifikansi (McNemar)**")
                p = metrik['McNemar']['p_value']
                status = "Signifikan" if p < 0.05 else "Tidak Signifikan"
                st.metric("p-value", f"{p:.3f}")
                st.caption(f"Status: Perbedaan performa **{status}** (karena p > 0.05).")
                
    else:
        st.warning("File metrik evaluasi belum dibuat. Jalankan train_model.py terlebih dahulu.")
