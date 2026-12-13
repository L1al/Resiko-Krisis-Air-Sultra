import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit

BATAS_LATIH = '2025-01'
MODEL_PAKAR = 'LDA'
KELAS = ["Rendah", "Sedang", "Tinggi"]

ATURAN_CF = {
    ("Rendah", "Rendah"): ("Risiko Rendah", 0.9),
    ("Rendah", "Sedang"): ("Risiko Rendah", 0.7),
    ("Rendah", "Tinggi"): ("Risiko Sedang", 0.7),
    ("Sedang", "Rendah"): ("Risiko Rendah", 0.6),
    ("Sedang", "Sedang"): ("Risiko Sedang", 0.7),
    ("Sedang", "Tinggi"): ("Risiko Tinggi", 0.8),
    ("Tinggi", "Rendah"): ("Risiko Sedang", 0.6),
    ("Tinggi", "Sedang"): ("Risiko Tinggi", 0.8),
    ("Tinggi", "Tinggi"): ("Risiko Tinggi", 0.9),
}
R10_AMBANG_HUJAN = 100
R10_CF = 0.85 * 0.9

def hitung_risiko(cuaca, prob_ml, kerentanan, hujan_3bln):
    kes1, cf_pakar = ATURAN_CF[(cuaca, kerentanan)]
    cf1 = cf_pakar * prob_ml

    kes2, cf2 = "", 0.0
    if hujan_3bln < R10_AMBANG_HUJAN and kerentanan == "Tinggi":
        kes2, cf2 = "Risiko Tinggi", R10_CF

    if cf2 > 0 and kes1 == kes2:
        return kes1, cf1 + cf2 * (1 - cf1), "Gabungan R1-R9 & R10"
    if cf2 > cf1:
        return kes2, cf2, "Hanya R10 (CF lebih besar)"
    return kes1, cf1, "Hanya R1-R9"

def norm_wil(x):
    return str(x).strip().title()

def map_cf(status):
    return 0.9 if status == 'Tinggi' else (0.6 if status == 'Sedang' else 0.3)

def tambah_fitur_klimatologi(df, S, N):
    df = df.copy()
    now = pd.MultiIndex.from_arrays([df['wilayah'], df['bulan']], names=['wilayah', 'bulan'])
    nxt = pd.MultiIndex.from_arrays([df['wilayah'], df['bulan'] % 12 + 1], names=['wilayah', 'bulan'])
    s_now, n_now = S.reindex(now).to_numpy(float), N.reindex(now).to_numpy(float)
    s_nxt, n_nxt = S.reindex(nxt).to_numpy(float), N.reindex(nxt).to_numpy(float)

    in_now = (df['periode'] < BATAS_LATIH).to_numpy()
    in_nxt = (df['periode_next'].fillna('9999-99') < BATAS_LATIH).to_numpy()
    s_now = np.where(in_now, s_now - df['curah_hujan_mm'].to_numpy(), s_now)
    n_now = np.where(in_now, n_now - 1, n_now)
    s_nxt = np.where(in_nxt, s_nxt - df['hujan_next'].fillna(0).to_numpy(), s_nxt)
    n_nxt = np.where(in_nxt, n_nxt - 1, n_nxt)

    df['anomali_hujan'] = df['curah_hujan_mm'] - s_now / n_now
    df['klim_hujan_bulan_depan'] = s_nxt / n_nxt
    return df

def main():
    os.makedirs("models", exist_ok=True)

    print("=== 1. MEMUAT DATA ===")
    df = pd.read_csv("data/iklim_harian.csv")
    rentan = pd.read_csv("data/kerentanan_air_wilayah_sultra.csv")
    df['wilayah'] = df['wilayah'].apply(norm_wil)
    rentan['wilayah'] = rentan['wilayah'].apply(norm_wil)

    if 'status_kerentanan' not in rentan.columns:
        kolom_skor = 'skor_kerentanan' if 'skor_kerentanan' in rentan.columns else 'cf_kerentanan'
        q33, q67 = np.percentile(rentan[kolom_skor].dropna(), [33.3333, 66.6667])
        rentan['status_kerentanan'] = np.select(
            [rentan[kolom_skor] <= q33, rentan[kolom_skor] <= q67],
            ["Rendah", "Sedang"], default="Tinggi")
    rentan['cf_kerentanan'] = rentan['status_kerentanan'].apply(map_cf)

    if 'Kabupaten Buton' not in rentan['wilayah'].values:
        sub = rentan[rentan['wilayah'].isin(
            ['Kabupaten Buton Selatan', 'Kabupaten Buton Tengah', 'Kabupaten Buton Utara'])]
        if not sub.empty:
            avg_cf = sub['cf_kerentanan'].mean()
            status_b = 'Rendah' if avg_cf <= 0.45 else ('Sedang' if avg_cf <= 0.75 else 'Tinggi')
            rentan = pd.concat([rentan, pd.DataFrame([{
                'wilayah': 'Kabupaten Buton', 'status_kerentanan': status_b,
                'cf_kerentanan': map_cf(status_b)}])], ignore_index=True)
            print(f"Info: Kabupaten Buton memakai proksi (status: {status_b})")

    print("=== 2. PRA-PEMROSESAN & REKAYASA FITUR ===")
    try:
        df['tanggal'] = pd.to_datetime(df['tanggal'], format='%m/%d/%Y')
    except ValueError:
        df['tanggal'] = pd.to_datetime(df['tanggal'])
    df['periode'] = df['tanggal'].dt.to_period('M').astype(str)

    jml_hari = df.groupby(['wilayah', 'periode'])['tanggal'].transform('count')
    parsial = jml_hari != df['tanggal'].dt.days_in_month
    if parsial.any():
        print("Bulan parsial dibuang:", sorted(df.loc[parsial, 'periode'].unique()))
    df = df[~parsial]

    bulanan = df.groupby(['wilayah', 'periode']).agg({
        'curah_hujan_mm': 'sum', 'suhu_rata_c': 'mean', 'suhu_maks_c': 'max',
        'suhu_min_c': 'min', 'et0_mm': 'sum'
    }).reset_index().sort_values(['wilayah', 'periode']).reset_index(drop=True)

    bulanan['bulan'] = pd.to_datetime(bulanan['periode']).dt.month
    bulanan['sin_bulan'] = np.sin(2 * np.pi * bulanan['bulan'] / 12)
    bulanan['cos_bulan'] = np.cos(2 * np.pi * bulanan['bulan'] / 12)
    bulanan['hujan_3bln'] = bulanan.groupby('wilayah')['curah_hujan_mm'] \
        .transform(lambda x: x.rolling(3).sum())

    latih = bulanan['periode'] < BATAS_LATIH
    q33, q67 = np.percentile(bulanan.loc[latih, 'curah_hujan_mm'], [33.33, 66.67])
    print(f"Ambang kelas hujan (mm/bulan): q33={q33:.1f}, q67={q67:.1f}")
    bulanan['bahaya'] = np.select(
        [bulanan['curah_hujan_mm'] <= q33, bulanan['curah_hujan_mm'] <= q67],
        ["Tinggi", "Sedang"], default="Rendah")

    grp = bulanan[latih].groupby(['wilayah', 'bulan'])['curah_hujan_mm']
    S, N = grp.sum(), grp.count()

    data_final = pd.merge(bulanan, rentan[['wilayah', 'status_kerentanan', 'cf_kerentanan']],
                          on='wilayah').dropna()
    print("Jumlah wilayah setelah merge:", data_final['wilayah'].nunique(), "(harus 17)")
    tdk_cocok = set(bulanan['wilayah']) - set(rentan['wilayah'])
    if tdk_cocok:
        print("PERINGATAN, nama wilayah tidak cocok dengan data BPS:", tdk_cocok)

    data_final = data_final.sort_values(['wilayah', 'periode']).reset_index(drop=True)
    g = data_final.groupby('wilayah')
    data_final['target_t1'] = g['bahaya'].shift(-1)
    data_final['hujan_next'] = g['curah_hujan_mm'].shift(-1)
    data_final['periode_next'] = g['periode'].shift(-1)
    data_final = tambah_fitur_klimatologi(data_final, S, N)
    data_ml = data_final.dropna(subset=['target_t1']).copy()

    print("=== 3. PELATIHAN MODEL ===")
    fitur_ml = ['curah_hujan_mm', 'suhu_rata_c', 'suhu_maks_c', 'suhu_min_c', 'et0_mm',
                'sin_bulan', 'cos_bulan', 'hujan_3bln', 'anomali_hujan', 'klim_hujan_bulan_depan']
    tr = data_ml['periode'] < BATAS_LATIH
    X_train, y_train = data_ml.loc[tr, fitur_ml], data_ml.loc[tr, 'target_t1']
    X_test, y_test = data_ml.loc[~tr, fitur_ml], data_ml.loc[~tr, 'target_t1']
    print("Distribusi latih:\n", y_train.value_counts())
    print("Distribusi uji:\n", y_test.value_counts())

    # --- VALIDASI SILANG (CROSS-VALIDATION) ---
    tr_df = data_ml[tr].sort_values(['periode', 'wilayah']).reset_index(drop=True)
    cv_results = {}
    print("\n--- Hasil Validasi Silang (TimeSeriesSplit 5-Fold) ---")
    
    for nama, clf in [("LDA", LinearDiscriminantAnalysis()), ("QDA", QuadraticDiscriminantAnalysis(reg_param=0.1))]:
        skor = []
        for i, v in TimeSeriesSplit(n_splits=5).split(tr_df):
            m = Pipeline([('sc', StandardScaler()), ('clf', clf)]).fit(tr_df.loc[i, fitur_ml], tr_df.loc[i, 'target_t1'])
            skor.append(f1_score(tr_df.loc[v, 'target_t1'], m.predict(tr_df.loc[v, fitur_ml]), average='macro'))
        
        mean_f1 = float(np.mean(skor))
        std_f1 = float(np.std(skor))
        cv_results[nama] = {"Mean_F1": mean_f1, "Std_F1": std_f1}
        print(f"{nama} CV Macro F1: {mean_f1:.4f} ± {std_f1:.4f}")
    # ------------------------------------------

    # Melatih model final menggunakan seluruh data latih
    lda = Pipeline([('sc', StandardScaler()), ('clf', LinearDiscriminantAnalysis())]).fit(X_train, y_train)
    qda = Pipeline([('sc', StandardScaler()), ('clf', QuadraticDiscriminantAnalysis(reg_param=0.1))]).fit(X_train, y_train)
    pred_lda, pred_qda = lda.predict(X_test), qda.predict(X_test)

    pred_persis = data_ml.loc[~tr, 'bahaya']
    data_ml['bulan_target'] = data_ml['bulan'] % 12 + 1
    klim = data_ml[tr].groupby('bulan_target')['target_t1'].agg(lambda s: s.mode().iloc[0])
    pred_klim = data_ml.loc[~tr, 'bulan_target'].map(klim)
    baseline = {
        "Mayoritas": float(accuracy_score(y_test, np.repeat(y_train.mode().iloc[0], len(y_test)))),
        "Persistensi": float(accuracy_score(y_test, pred_persis)),
        "Klimatologi": float(accuracy_score(y_test[pred_klim.notna()], pred_klim.dropna())),
    }
    print("\n--- BASELINE (akurasi uji) ---", {k: round(v, 4) for k, v in baseline.items()})

    for nama, p in [("LDA", pred_lda), ("QDA", pred_qda)]:
        print(f"\n--- {nama} ---")
        print(classification_report(y_test, p))
        print("Confusion matrix (baris=aktual, kolom=prediksi) urutan", KELAS)
        print(confusion_matrix(y_test, p, labels=KELAS))

    ben_l, ben_q = (pred_lda == y_test.to_numpy()), (pred_qda == y_test.to_numpy())
    b, c = int((ben_l & ~ben_q).sum()), int((~ben_l & ben_q).sum())
    p_mc = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c > 0 else 1.0
    print(f"\nMcNemar LDA vs QDA: LDA-benar-QDA-salah={b}, QDA-benar-LDA-salah={c}, p={p_mc:.3f}")

    metrik = {
        nama: {"Accuracy": float(accuracy_score(y_test, p)),
               "Macro_F1": float(f1_score(y_test, p, average='macro')),
               "Report": classification_report(y_test, p, output_dict=True),
               "Confusion": confusion_matrix(y_test, p, labels=KELAS).tolist()}
        for nama, p in [("LDA", pred_lda), ("QDA", pred_qda)]
    }
    metrik["Baseline"] = baseline
    metrik["McNemar"] = {"lda_benar_qda_salah": b, "qda_benar_lda_salah": c, "p_value": p_mc}
    metrik["CrossValidation"] = cv_results # Simpan hasil CV ke JSON
    
    with open("models/metrik_evaluasi.json", "w") as f:
        json.dump(metrik, f, indent=4)

    klim_tabel = {w: {int(m): float(v) for m, v in row.dropna().items()}
                  for w, row in (S / N).unstack('bulan').iterrows()}
    joblib.dump({'models': {'LDA': lda, 'QDA': qda}, 'features': fitur_ml,
                 'model_pakar': MODEL_PAKAR, 'ambang_hujan': [float(q33), float(q67)],
                 'klim_tabel': klim_tabel,
                 'kerentanan': rentan.set_index('wilayah')['status_kerentanan'].to_dict()},
                "models/model_final_uas.joblib")

    print("\n=== 4. SISTEM PAKAR: PREDIKSI BULAN DEPAN ===")
    model = {'LDA': lda, 'QDA': qda}[MODEL_PAKAR]
    terbaru = data_final.groupby('wilayah').tail(1)
    pred = model.predict(terbaru[fitur_ml])
    proba = model.predict_proba(terbaru[fitur_ml])
    idx = {k: i for i, k in enumerate(model.classes_)}

    hasil = []
    for (_, row), cuaca, pr in zip(terbaru.iterrows(), pred, proba):
        risiko, cf, log = hitung_risiko(cuaca, pr[idx[cuaca]], row['status_kerentanan'], row['hujan_3bln'])
        hasil.append({
            'Wilayah': row['wilayah'], 'Periode Data': row['periode'],
            'Bahaya Kekeringan ML (bulan depan)': cuaca,
            'P(Rendah)': f"{pr[idx['Rendah']]*100:.1f}%", 'P(Sedang)': f"{pr[idx['Sedang']]*100:.1f}%",
            'P(Tinggi)': f"{pr[idx['Tinggi']]*100:.1f}%",
            'Kerentanan BPS': row['status_kerentanan'],
            'Risiko Akhir': risiko, 'CF Akhir': f"{cf*100:.2f}%", 'Logika': log})

    df_hasil = pd.DataFrame(hasil)
    df_hasil.to_csv("models/Laporan_Risiko_Sultra.csv", index=False)
    print(df_hasil.to_string(index=False))

if __name__ == "__main__":
    main()
