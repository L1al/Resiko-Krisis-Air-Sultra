import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
import os
import altair as alt

from train_model import hitung_risiko

# 1. Konfigurasi Halaman (Menggunakan Centered agar tidak melar)
st.set_page_config(
    page_title="Sistem Peringatan Dini Krisis Air Sultra", 
    layout="centered", 
    page_icon="💧"
)

# --- SIDEBAR NAVIGASI ---
with st.sidebar:
    st.title("💧 Menu Navigasi")
    menu = st.radio(
        "Pilih Halaman:",
        ["📊 Hasil Prediksi", "🔍 Simulasi Prediksi", "📈 Evaluasi Model"]
    )
    st.markdown("---")
    st.caption("Proyek Final (UAS) Kecerdasan Buatan")
    st.caption("Muhammad Hilal Andrian (E1E125059)")
    st.caption("Teknik Informatika UHO")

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

# ==========================================
# HALAMAN 1: HASIL PREDIKSI
# ==========================================
if menu == "📊 Hasil Prediksi":
    st.header("Hasil Prediksi Risiko")
    st.write("Tabel di bawah menunjukkan prediksi risiko krisis air untuk bulan depan berdasarkan data historis.")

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
    else:
        st.warning("File Laporan_Risiko_Sultra.csv belum dibuat.")

# ==========================================
# HALAMAN 2: SIMULASI PREDIKSI
# ==========================================
elif menu == "🔍 Simulasi Prediksi":
    st.header("Simulasi Prediksi (Data Baru)")
    st.write("Uji coba sistem dengan memasukkan parameter cuaca secara *real-time*.")
    
    mode = st.radio("Pilih Mode Simulasi:", ["Mode Mudah (Awam)", "Mode Manual (Analis)"], horizontal=True)
    st.markdown("---")

    daftar_wilayah = sorted(klim_tabel.keys())
    daftar_bulan = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", 
                    "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
    
    with st.form("form_simulasi"):
        col_wil, col_bulan = st.columns(2)
        with col_wil:
            wilayah = st.selectbox("Pilih Wilayah:", daftar_wilayah)
        with col_bulan:
            bulan_pilihan = st.selectbox("Pilih Bulan:", daftar_bulan, index=10)
            bulan = daftar_bulan.index(bulan_pilihan) + 1

        if mode == "Mode Mudah (Awam)":
            st.subheader("Kondisi Cuaca Bulan Ini")
            kondisi = st.selectbox("Bagaimana kondisi cuaca di wilayah Anda?", 
                                   ["Normal (Biasa Saja)", "Sangat Panas & Kering (Kemarau)", "Sering Hujan Lebat"])
            
            if "Sangat Panas" in kondisi:
                suhu, hujan, et0, hujan_3bln = 35.0, 10.0, 180.0, 50.0
            elif "Sering Hujan" in kondisi:
                suhu, hujan, et0, hujan_3bln = 27.0, 400.0, 80.0, 800.0
            else:
                suhu, hujan, et0, hujan_3bln = 30.0, 150.0, 120.0, 400.0
                
            st.info(f"**Parameter Sistem:** Suhu: {suhu}°C | Hujan: {hujan} mm | Penguapan: {et0} mm")
            kerentanan = kerentanan_map.get(wilayah, "Sedang")

        else:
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
        klim_now, klim_next = klim_w[bulan], klim_w[bulan_next]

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
        
        # --- GRAFIK 1: Perbandingan Akurasi & F1 Macro ---
        st.subheader("1. Perbandingan Metrik Uji Akhir")
        chart_data = pd.DataFrame({
            'Metrik': ['Akurasi', 'F1 Macro'] * 2,
            'Model': ['LDA']*2 + ['QDA']*2,
            'Skor (%)': [
                metrik['LDA']['Accuracy'] * 100,
                metrik['LDA']['Macro_F1'] * 100,
                metrik['QDA']['Accuracy'] * 100,
                metrik['QDA']['Macro_F1'] * 100,
            ]
        })

        chart_uji = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X('Metrik', sort=['Akurasi', 'F1 Macro'], axis=alt.Axis(labelAngle=0)),
            y=alt.Y('Skor (%)', title='Persentase (%)', scale=alt.Scale(domain=[0, 100])),
            color=alt.Color('Model', scale=alt.Scale(domain=['LDA', 'QDA'], range=['#1f77b4', '#ff7f0e'])),
            xOffset='Model',
            tooltip=['Model', 'Metrik', alt.Tooltip('Skor (%)', format='.2f')]
        ).properties(height=300, title="Akurasi dan F1-Score pada Data Uji")

        st.altair_chart(chart_uji, use_container_width=True)
        
        st.markdown("---")

        # --- GRAFIK 2: Validasi Silang (Mean ± Std Error Bar) ---
        st.subheader("2. Uji Stabilitas Model (5-Fold TimeSeries CV)")
        st.write("Grafik ini menunjukkan rata-rata F1-Score beserta standar deviasinya. Semakin pendek garis error, semakin stabil model tersebut.")
        
        cv_data = pd.DataFrame({
            'Model': ['LDA', 'QDA'],
            'Mean_F1': [metrik['CrossValidation']['LDA']['Mean_F1'], metrik['CrossValidation']['QDA']['Mean_F1']],
            'Std_F1': [metrik['CrossValidation']['LDA']['Std_F1'], metrik['CrossValidation']['QDA']['Std_F1']]
        })

        # Grafik Batang Rata-rata
        base = alt.Chart(cv_data).encode(x=alt.X('Model', axis=alt.Axis(labelAngle=0)))
        bars = base.mark_bar(size=80).encode(
            y=alt.Y('Mean_F1', title='Macro F1-Score', scale=alt.Scale(domain=[0, 1])),
            color=alt.Color('Model', scale=alt.Scale(domain=['LDA', 'QDA'], range=['#1f77b4', '#ff7f0e']))
        )
        
        # Garis Error (Standar Deviasi)
        error_bars = base.mark_errorbar(extent='stdev', size=10, thickness=2).encode(
            y='Mean_F1',
            yError='Std_F1'
        )

        st.altair_chart((bars + error_bars).properties(height=350, title="Rata-rata F1-Score ± Standar Deviasi (Validasi Silang)"), use_container_width=True)
        
        st.markdown("---")

        # --- TABEL CONFUSION MATRIX ---
        st.subheader("3. Confusion Matrix")
        col1, col2 = st.columns(2)
        
        for col, nama, judul in [(col1, 'LDA', 'Linear Discriminant Analysis (LDA)'),
                                 (col2, 'QDA', 'Quadratic Discriminant Analysis (QDA)')]:
            with col:
                st.write(f"**{judul}**")
                cm_df = pd.DataFrame(metrik[nama]['Confusion'], index=labels, columns=labels)
                st.dataframe(cm_df.style.background_gradient(cmap='Blues' if nama=='LDA' else 'Oranges'))

        st.markdown("---")
        
        # --- RINGKASAN BASELINE & MCNEMAR ---
        st.subheader("4. Ringkasan Uji Statistik")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if 'Baseline' in metrik:
                st.write(f"**Baseline Persistensi:** {metrik['Baseline']['Persistensi']*100:.2f}%")
                st.write(f"**Baseline Mayoritas:** {metrik['Baseline']['Mayoritas']*100:.2f}%")
        with col_b2:
            if 'McNemar' in metrik:
                p = metrik['McNemar']['p_value']
                st.write(f"**Uji McNemar (p-value):** {p:.3f}")
                if p > 0.05:
                    st.caption("Kesimpulan: Perbedaan LDA dan QDA **tidak signifikan** (p > 0.05).")
                else:
                    st.caption("Kesimpulan: Perbedaan LDA dan QDA **signifikan** (p < 0.05).")
                
    else:
        st.warning("File metrik evaluasi belum dibuat. Jalankan train_model.py terlebih dahulu.")
