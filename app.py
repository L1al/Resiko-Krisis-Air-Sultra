import streamlit as st
import pandas as pd
import joblib
import json
import numpy as np
import os
import altair as alt

# 1. Konfigurasi Halaman Web
st.set_page_config(page_title="Sistem Peringatan Dini Krisis Air Sultra", layout="wide", page_icon="💧")

st.title("💧 Sistem Peringatan Dini Krisis Air Bersih Sultra")
st.markdown("Aplikasi ini menggunakan **Machine Learning (LDA)** dan **Sistem Pakar (Forward Chaining & Certainty Factor)** untuk memprediksi risiko krisis air di 17 Kabupaten/Kota Sulawesi Tenggara.")

# 2. Load Model dan Artefak
@st.cache_resource
def load_models():
    model_path = os.path.join('models', 'model_final_uas.joblib')
    json_path = os.path.join('models', 'artefak_sultra.json')
    
    model_data = joblib.load(model_path)
    with open(json_path, 'r') as f:
        artefak = json.load(f)
    return model_data['models']['LDA'], model_data['features'], artefak

try:
    lda_model, fitur_cols, artefak = load_models()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan Anda sudah menjalankan train_model.py. Error: {e}")
    st.stop()

# 3. Tampilan Tab
tab1, tab2, tab3 = st.tabs(["📊 Hasil Prediksi", "🔍 Simulasi Prediksi Baru", "📈 Evaluasi Model (LDA vs QDA)"])

# --- TAB 1: HASIL PREDIKSI ---
with tab1:
    st.header("Hasil Prediksi Risiko Berdasarkan Data Historis")
    
    csv_path = os.path.join('models', 'Laporan_Risiko_Sultra.csv')
    if os.path.exists(csv_path):
        df_hasil = pd.read_csv(csv_path)
        
        # Metrik Utama
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Wilayah", len(df_hasil))
        col2.metric("Wilayah Risiko Tinggi", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Tinggi']))
        col3.metric("Wilayah Risiko Sedang", len(df_hasil[df_hasil['Risiko Akhir'] == 'Risiko Sedang']))
        
        st.markdown("---")
        
        # Tampilkan Tabel
        st.dataframe(df_hasil, use_container_width=True)
        
               # Grafik Distribusi (Menggunakan Altair agar teks horizontal)
        st.subheader("Grafik Jumlah Wilayah Berdasarkan Tingkat Risiko")
        
        # Menyiapkan data untuk grafik
        df_chart = df_hasil['Risiko Akhir'].value_counts().reset_index()
        df_chart.columns = ['Kategori Risiko', 'Jumlah Wilayah']
        
        # Membuat grafik batang dengan teks horizontal (labelAngle=0)
        chart = alt.Chart(df_chart).mark_bar().encode(
            x=alt.X('Kategori Risiko', sort=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi'], axis=alt.Axis(labelAngle=0)),
            y='Jumlah Wilayah',
            color=alt.Color('Kategori Risiko', scale=alt.Scale(domain=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi'], range=['#2ecc71', '#f1c40f', '#e74c3c']))
        ).properties(height=400)
        
        st.altair_chart(chart, use_container_width=True)
    else:
        st.warning("File Laporan_Risiko_Sultra.csv belum dibuat. Jalankan train_model.py terlebih dahulu.")

# --- TAB 2: SIMULASI INPUT BARU ---
with tab2:
    st.header("Simulasi Prediksi (Input Data Baru)")
    st.write("Masukkan kondisi cuaca dan kerentanan wilayah untuk melihat hasil inferensi AI & Sistem Pakar secara *real-time*.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Data Cuaca (Input ML)")
        suhu = st.number_input("Suhu Rata-rata (°C):", min_value=20.0, max_value=40.0, value=30.0)
        hujan = st.number_input("Curah Hujan Bulanan (mm):", min_value=0.0, max_value=1000.0, value=50.0)
        et0 = st.number_input("Penguapan (ET0 mm):", min_value=0.0, max_value=10.0, value=4.0)
        bulan = st.slider("Bulan (1-12):", min_value=1, max_value=12, value=8)

    with col2:
        st.subheader("Data Kerentanan (Input BPS)")
        kerentanan = st.selectbox("Status Kerentanan Wilayah:", ["Rendah", "Sedang", "Tinggi"])
        hujan_3bln = st.number_input("Total Hujan 3 Bulan Terakhir (mm):", min_value=0.0, max_value=2000.0, value=150.0)
    
    if st.button("Jalankan Inferensi AI", type="primary"):
        # 1. Siapkan Input ML
        cf_bps = 0.9 if kerentanan == 'Tinggi' else (0.6 if kerentanan == 'Sedang' else 0.3)
        sin_bulan = np.sin(2 * np.pi * bulan / 12)
        cos_bulan = np.cos(2 * np.pi * bulan / 12)
        
        # Data dummy untuk fitur yang tidak diinput manual
        input_df = pd.DataFrame([{
            'curah_hujan_mm': hujan, 'suhu_rata_c': suhu, 'suhu_maks_c': suhu + 2,
            'suhu_min_c': suhu - 2, 'et0_mm': et0, 'sin_bulan': sin_bulan, 
            'cos_bulan': cos_bulan, 'hujan_3bln': hujan_3bln, 'cf_kerentanan': cf_bps
        }])
        
        # 2. Prediksi ML
        pred_ml = lda_model.predict(input_df[fitur_cols])[0]
        prob_ml = lda_model.predict_proba(input_df[fitur_cols])[0].max()
        
        # 3. Forward Chaining & CF
        aturan_cf = artefak['aturan_cf']
        key_aturan = f"{pred_ml}|{kerentanan}"
        
        if key_aturan in aturan_cf:
            kesimpulan_r1, cf_pakar_r1 = aturan_cf[key_aturan]
            cf_r1 = cf_pakar_r1 * min(prob_ml, cf_bps)
            
            kesimpulan_r2, cf_r2 = "", 0.0
            if hujan_3bln < 100 and kerentanan == "Tinggi":
                kesimpulan_r2 = "Risiko Tinggi"
                cf_r2 = 0.85 * 0.9
                
            # Gabungkan CF
            if kesimpulan_r1 == kesimpulan_r2 and cf_r2 > 0:
                cf_final = cf_r1 + cf_r2 * (1 - cf_r1)
                log_rule = "Gabungan R1 & R2"
                hasil = kesimpulan_r1
            elif cf_r2 > cf_r1:
                cf_final, log_rule, hasil = cf_r2, "Hanya R2", kesimpulan_r2
            else:
                cf_final, log_rule, hasil = cf_r1, "Hanya R1", kesimpulan_r1

            # Tampilkan Hasil
            st.success("✅ Prediksi Berhasil!")
            
            res1, res2 = st.columns(2)
            res1.metric("Tingkat Risiko Akhir", hasil)
            res2.metric("Tingkat Keyakinan (CF)", f"{cf_final*100:.2f}%")
            
            st.info(f"**Analisis Sistem:**\n"
                    f"* Model ML memprediksi cuaca: **{pred_ml}** (Probabilitas: {prob_ml*100:.2f}%)\n"
                    f"* Forward Chaining memproses dengan **{log_rule}** berdasarkan status kerentanan wilayah.")
        else:
            st.error("Kombinasi aturan tidak ditemukan di Rule Base.")

# --- TAB 3: EVALUASI MODEL ---
with tab3:
    st.header("Perbandingan Performa Machine Learning")
    st.write("Evaluasi dilakukan untuk membandingkan algoritma LDA dan QDA dalam memprediksi tingkat bahaya cuaca (Tinggi/Sedang/Rendah).")
    
    json_metrik_path = os.path.join('models', 'metrik_evaluasi.json')
    if os.path.exists(json_metrik_path):
        with open(json_metrik_path, 'r') as f:
            metrik = json.load(f)
            
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Linear Discriminant Analysis (LDA)")
            st.metric("Akurasi (Test)", f"{metrik['LDA']['Accuracy']*100:.2f}%")
            st.metric("Macro F1-Score", f"{metrik['LDA']['Macro_F1']:.4f}")
            
            # Tabel Classification Report LDA
            df_report_lda = pd.DataFrame(metrik['LDA']['Report']).transpose()
            df_report_lda = df_report_lda.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
            st.dataframe(df_report_lda[['precision', 'recall', 'f1-score', 'support']].style.format("{:.3f}"))
            
        with col2:
            st.subheader("Quadratic Discriminant Analysis (QDA)")
            st.metric("Akurasi (Test)", f"{metrik['QDA']['Accuracy']*100:.2f}%")
            st.metric("Macro F1-Score", f"{metrik['QDA']['Macro_F1']:.4f}")
            
            # Tabel Classification Report QDA
            df_report_qda = pd.DataFrame(metrik['QDA']['Report']).transpose()
            df_report_qda = df_report_qda.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
            st.dataframe(df_report_qda[['precision', 'recall', 'f1-score', 'support']].style.format("{:.3f}"))
            
        st.info("Kesimpulan: Berdasarkan evaluasi, LDA menunjukkan performa yang lebih stabil dan akurasi yang sedikit lebih tinggi dibandingkan QDA dalam mengklasifikasikan kondisi cuaca ekstrem.")
        
    else:
        st.warning("File metrik evaluasi belum dibuat. Jalankan train_model.py terlebih dahulu.")
