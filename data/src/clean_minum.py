import pandas as pd

PETA_WILAYAH = {
    "Buton": "Kabupaten Buton",
    "Muna": "Kabupaten Muna",
    "Konawe": "Kabupaten Konawe",
    "Kolaka": "Kabupaten Kolaka",
    "Konawe Selatan": "Kabupaten Konawe Selatan",
    "Bombana": "Kabupaten Bombana",
    "Wakatobi": "Kabupaten Wakatobi",
    "Kolaka Utara": "Kabupaten Kolaka Utara",
    "Buton Utara": "Kabupaten Buton Utara",
    "Konawe Utara": "Kabupaten Konawe Utara",
    "Kolaka Timur": "Kabupaten Kolaka Timur",
    "Konawe Kepulauan": "Kabupaten Konawe Kepulauan",
    "Muna Barat": "Kabupaten Muna Barat",
    "Buton Tengah": "Kabupaten Buton Tengah",
    "Buton Selatan": "Kabupaten Buton Selatan",
    "Kendari": "Kota Kendari",
    "Baubau": "Kota Baubau",
}

df20 = pd.read_csv(
    "Persentase Rumah Tangga menurut Kabupaten_Kota dan Sumber Air Minum, 2020.csv",
    skiprows=2,
)
df20 = df20.rename(columns={df20.columns[0]: "wilayah_raw"})
df20 = df20[df20["wilayah_raw"].isin(PETA_WILAYAH.keys())].copy()
df20["wilayah"] = df20["wilayah_raw"].map(PETA_WILAYAH)

kol_rentan_2020 = [
    "Sumur tak terlindung",
    "Mata air tak terlindung",
    "Air permukaan",
    "Air hujan",
]
for c in kol_rentan_2020:
    df20[c] = pd.to_numeric(df20[c].replace("-", "0"), errors="coerce").fillna(0.0)
df20["sumber_rentan_2020"] = df20[kol_rentan_2020].sum(axis=1)

df21 = pd.read_csv(
    "Persentase Rumah Tangga menurut Kabupaten_Kota, Sumber Air Minum Bersih, dan Akses Air Minum Layak, 2021.csv",
    skiprows=6,
).iloc[:, :3]
df21.columns = ["wilayah_raw", "bersih_2021", "layak_2021"]
df21["wilayah_raw"] = df21["wilayah_raw"].astype(str).str.strip()
df21 = df21[df21["wilayah_raw"].isin(PETA_WILAYAH.keys())].copy()
df21["wilayah"] = df21["wilayah_raw"].map(PETA_WILAYAH)
for c in ["bersih_2021", "layak_2021"]:
    df21[c] = pd.to_numeric(df21[c].str.replace(",", "."), errors="coerce")

df22 = pd.read_csv(
    "Persentase Rumah Tangga menurut Kabupaten Kota, Sumber Air Minum Bersih, dan Akses Air Minum Layak, 2022.csv",
    skiprows=2,
).iloc[:, :3]
df22.columns = ["wilayah_raw", "bersih_2022", "layak_2022"]
df22["wilayah_raw"] = df22["wilayah_raw"].astype(str).str.strip()
df22 = df22[df22["wilayah_raw"].isin(PETA_WILAYAH.keys())].copy()
df22["wilayah"] = df22["wilayah_raw"].map(PETA_WILAYAH)
for c in ["bersih_2022", "layak_2022"]:
    df22[c] = pd.to_numeric(df22[c].str.replace(",", "."), errors="coerce")

rekap = (
    df20[["wilayah", "sumber_rentan_2020", "Air hujan"]]
    .merge(df21[["wilayah", "bersih_2021", "layak_2021"]], on="wilayah")
    .merge(df22[["wilayah", "bersih_2022", "layak_2022"]], on="wilayah")
)
rekap["rata_layak_21_22"] = rekap[["layak_2021", "layak_2022"]].mean(axis=1)
rekap["defisit_layak_21_22"] = 100.0 - rekap["rata_layak_21_22"]
rekap["skor_kerentanan"] = 0.5 * rekap["defisit_layak_21_22"] + 0.5 * rekap["sumber_rentan_2020"]

rekap.to_csv("kerentanan_air_wilayah_sultra.csv", index=False)