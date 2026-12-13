import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

def main():
    print("=== 1. MEMUAT DATA ===")
    # Pastikan file CSV ada di dalam folder 'data/'
    df = pd.read_csv("data/iklim_harian.csv")
    rentan = pd.read_csv("data/kerentanan_air_wilayah_sultra.csv")

    def norm_wil(x):
        return str(x).strip().title().replace("Kabupaten ", "Kabupaten ").replace("Kota ", "Kota ")

    df['wilayah'] = df['wilayah'].apply(norm_wil)
    rentan['wilayah'] = rentan['wilayah'].apply(norm_wil)

    rentan['wilayah'] = rentan['wilayah'].apply(norm_wil)

    # --- TAMBAHKAN BLOK KODE INI ---
    # Otomatis membuat kolom status_kerentanan jika belum ada di CSV
    if 'status_kerentanan' not in rentan.columns:
        kolom_skor = 'skor_kerentanan' if 'skor_kerentanan' in rentan.columns else 'cf_kerentanan'
        q33, q67 = np.percentile(rentan[kolom_skor].dropna(), [33.3333, 66.6667])
        rentan['status_kerentanan'] = np.select(
            [rentan[kolom_skor] <= q33, rentan[kolom_skor] <= q67],
            ["Rendah", "Sedang"], default="Tinggi"
        )
    # --------------------------------

    print("=== 2. PRA-PEMROSESAN & REKAYASA FITUR ===")

    print("=== 2. PRA-PEMROSESAN & REKAYASA FITUR ===")
    df['tanggal'] = pd.to_datetime(df['tanggal'])
    df['periode'] = df['tanggal'].dt.to_period('M').astype(str)
    data_bulanan = df.groupby(['wilayah', 'periode']).agg({
        'curah_hujan_mm': 'sum', 'suhu_rata_c': 'mean', 'suhu_maks_c': 'max',
        'suhu_min_c': 'min', 'et0_mm': 'sum', 'durasi_sinar_matahari_detik': 'sum'
    }).reset_index()

    # Fitur Musiman & Historis
    data_bulanan['bulan'] = pd.to_datetime(data_bulanan['periode']).dt.month
    data_bulanan['sin_bulan'] = np.sin(2 * np.pi * data_bulanan['bulan'] / 12)
    data_bulanan['cos_bulan'] = np.cos(2 * np.pi * data_bulanan['bulan'] / 12)
    data_bulanan['hujan_3bln'] = data_bulanan.groupby('wilayah')['curah_hujan_mm'].transform(lambda x: x.rolling(3, min_periods=1).sum())

    # Label Target
    q33, q67 = np.percentile(data_bulanan['curah_hujan_mm'].dropna(), [33.33, 66.67])
    data_bulanan['bahaya'] = np.select(
        [data_bulanan['curah_hujan_mm'] <= q33, data_bulanan['curah_hujan_mm'] <= q67],
        ["Tinggi", "Sedang"], default="Rendah"
    )

    def map_cf(status):
        return 0.9 if status == 'Tinggi' else (0.6 if status == 'Sedang' else 0.3)

    rentan['cf_kerentanan'] = rentan['status_kerentanan'].apply(map_cf)

    def map_cf(status):
        return 0.9 if status == 'Tinggi' else (0.6 if status == 'Sedang' else 0.3)

    rentan['cf_kerentanan'] = rentan['status_kerentanan'].apply(map_cf)

    # --- TAMBAHKAN BLOK KODE INI (Proksi Kabupaten Buton) ---
    if 'Kabupaten Buton' not in rentan['wilayah'].values:
        sub_buton_names = ['Kabupaten Buton Selatan', 'Kabupaten Buton Tengah', 'Kabupaten Buton Utara']
        sub_df = rentan[rentan['wilayah'].isin(sub_buton_names)]
        
        if not sub_df.empty:
            avg_cf = sub_df['cf_kerentanan'].mean()
            if avg_cf <= 0.45:
                status_b, cf_b = 'Rendah', 0.3
            elif avg_cf <= 0.75:
                status_b, cf_b = 'Sedang', 0.6
            else:
                status_b, cf_b = 'Tinggi', 0.9
                
            # Tambahkan data proksi ke dataframe rentan
            rentan = pd.concat([rentan, pd.DataFrame([{'wilayah': 'Kabupaten Buton', 'status_kerentanan': status_b, 'cf_kerentanan': cf_b}])], ignore_index=True)
            print(f"Info: Data 'Kabupaten Buton' dibuat menggunakan proksi (Status: {status_b})")
    # --------------------------------------------------------

    data_final = pd.merge(data_bulanan, rentan[['wilayah', 'status_kerentanan', 'cf_kerentanan']], on='wilayah').dropna()

    data_final = pd.merge(data_bulanan, rentan[['wilayah', 'status_kerentanan', 'cf_kerentanan']], on='wilayah').dropna()

    data_final['target_t1'] = data_final.groupby('wilayah')['bahaya'].shift(-1)
    data_ml = data_final.dropna(subset=['target_t1']).copy()

    print("=== 3. PELATIHAN MODEL MACHINE LEARNING ===")
    fitur_cols = ['curah_hujan_mm', 'suhu_rata_c', 'suhu_maks_c', 'suhu_min_c', 'et0_mm', 'sin_bulan', 'cos_bulan', 'hujan_3bln', 'cf_kerentanan']
    X = data_ml[fitur_cols]
    y = data_ml['target_t1']

    tr_mask = data_ml['periode'] < '2025-01'
    X_train, y_train = X[tr_mask], y[tr_mask]
    X_test, y_test = X[~tr_mask], y[~tr_mask]

    lda = Pipeline([('sc', StandardScaler()), ('clf', LinearDiscriminantAnalysis())]).fit(X_train, y_train)
    qda = Pipeline([('sc', StandardScaler()), ('clf', QuadraticDiscriminantAnalysis(reg_param=0.1))]).fit(X_train, y_train)

    print("\n--- LDA Report ---")
    print(classification_report(y_test, lda.predict(X_test)))
    print("--- QDA Report ---")
    print(classification_report(y_test, qda.predict(X_test)))

        # --- TAMBAHAN UNTUK MENYIMPAN METRIK KE JSON ---
    pred_lda = lda.predict(X_test)
    pred_qda = qda.predict(X_test)
    
    metrik_evaluasi = {
        "LDA": {
            "Accuracy": float(accuracy_score(y_test, pred_lda)),
            "Macro_F1": float(f1_score(y_test, pred_lda, average='macro')),
            "Report": classification_report(y_test, pred_lda, output_dict=True)
        },
        "QDA": {
            "Accuracy": float(accuracy_score(y_test, pred_qda)),
            "Macro_F1": float(f1_score(y_test, pred_qda, average='macro')),
            "Report": classification_report(y_test, pred_qda, output_dict=True)
        }
    }
    
    with open("models/metrik_evaluasi.json", "w") as f:
        json.dump(metrik_evaluasi, f, indent=4)
    # ------------------------------------------------

    # Simpan Model dan Artefak (Aturan CF)
    os.makedirs("models", exist_ok=True)
    joblib.dump({'models': {'LDA': lda, 'QDA': qda}, 'features': fitur_cols}, "models/model_final_uas.joblib")
    
    aturan_cf = {
        ("Rendah", "Rendah"): ("Risiko Rendah", 0.9), ("Rendah", "Sedang"): ("Risiko Rendah", 0.7),
        ("Rendah", "Tinggi"): ("Risiko Sedang", 0.7), ("Sedang", "Rendah"): ("Risiko Rendah", 0.6),
        ("Sedang", "Sedang"): ("Risiko Sedang", 0.7), ("Sedang", "Tinggi"): ("Risiko Tinggi", 0.8),
        ("Tinggi", "Rendah"): ("Risiko Sedang", 0.6), ("Tinggi", "Sedang"): ("Risiko Tinggi", 0.8), 
        ("Tinggi", "Tinggi"): ("Risiko Tinggi", 0.9),
    }
    # Convert tuple keys to string for JSON serialization
    aturan_cf_str = {f"{k[0]}|{k[1]}": v for k, v in aturan_cf.items()}
    
    with open("models/artefak_sultra.json", "w") as f:
        json.dump({"aturan_cf": aturan_cf_str}, f, indent=4)

    print("\n=== 4. SISTEM PAKAR: PREDIKSI BULAN TERAKHIR ===")
    data_terbaru = data_final.sort_values('periode').groupby('wilayah').tail(1)
    hasil_akhir = []

    for index, row in data_terbaru.iterrows():
        prob_lda = lda.predict_proba([row[fitur_cols]])[0].max()
        
        # Forward Chaining
        kesimpulan_r1, cf_pakar_r1 = aturan_cf[(row['bahaya'], row['status_kerentanan'])]
        cf_r1 = cf_pakar_r1 * min(prob_lda, row['cf_kerentanan'])
        
        kesimpulan_r2, cf_r2 = "", 0.0
        if row['hujan_3bln'] < 100 and row['status_kerentanan'] == "Tinggi":
            kesimpulan_r2 = "Risiko Tinggi"
            cf_r2 = 0.85 * 0.9
            
        if kesimpulan_r1 == kesimpulan_r2 and cf_r2 > 0:
            cf_final = cf_r1 + cf_r2 * (1 - cf_r1) 
            log = "Gabungan R1 & R2"
            risiko_akhir = kesimpulan_r1
        elif cf_r2 > cf_r1:
            cf_final = cf_r2
            log = "Hanya R2"
            risiko_akhir = kesimpulan_r2
        else:
            cf_final = cf_r1
            log = "Hanya R1"
            risiko_akhir = kesimpulan_r1

        hasil_akhir.append({
            'Wilayah': row['wilayah'],
            'Prediksi Cuaca ML': row['bahaya'],
            'Kerentanan BPS': row['status_kerentanan'],
            'Risiko Akhir': risiko_akhir,
            'CF Akhir': f"{cf_final*100:.2f}%",
            'Logika': log
        })

    df_hasil = pd.DataFrame(hasil_akhir)
    df_hasil.to_csv("models/Laporan_Risiko_Sultra.csv", index=False)
    print(df_hasil.to_string(index=False))
    print("\nFile 'model_final_uas.joblib' dan 'artefak_sultra.json' berhasil disimpan di folder 'models/'.")

if __name__ == "__main__":
    main()
