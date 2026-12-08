from pathlib import Path
import sys
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from common import get_project_dirs, update_kamus_data

WILAYAH_MAP = {
    0: "Kota Kendari",
    1: "Kabupaten Konawe Selatan",
    2: "Kabupaten Konawe",
    3: "Kabupaten Konawe Utara",
    4: "Kabupaten Konawe Kepulauan",
    5: "Kabupaten Kolaka",
    6: "Kabupaten Kolaka Utara",
    7: "Kabupaten Kolaka Timur",
    8: "Kabupaten Bombana",
    9: "Kabupaten Muna",
    10: "Kabupaten Muna Barat",
    11: "Kabupaten Buton",
    12: "Kabupaten Buton Utara",
    13: "Kabupaten Buton Tengah",
    14: "Kabupaten Buton Selatan",
    15: "Kota Baubau",
    16: "Kabupaten Wakatobi",
}

COL_RENAME = {
    "time": "tanggal",
    "temperature_2m_mean (°C)": "suhu_rata_c",
    "temperature_2m_max (°C)": "suhu_maks_c",
    "temperature_2m_min (°C)": "suhu_min_c",
    "precipitation_sum (mm)": "curah_hujan_mm",
    "precipitation_hours (h)": "durasi_hujan_jam",
    "et0_fao_evapotranspiration (mm)": "et0_mm",
    "shortwave_radiation_sum (MJ/m²)": "radiasi_gelombang_pendek_mj_m2",
    "sunshine_duration (s)": "durasi_sinar_matahari_detik",
    "wind_speed_10m_max (m/s)": "angin_maks_ms",
}


def find_header_row(file_path: Path) -> int:
  with file_path.open("r", encoding="utf-8", errors="replace") as f:
    for idx, line in enumerate(f):
      if line.startswith("location_id,time,"):
        return idx
  raise ValueError(f"Header tabel observasi tidak ditemukan pada {file_path.name}")


def clean_open_meteo_file(file_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
  header_idx = find_header_row(file_path)
  df_daily = pd.read_csv(file_path, skiprows=header_idx)

  df_daily["wilayah"] = df_daily["location_id"].map(WILAYAH_MAP)
  if df_daily["wilayah"].isna().any():
    unknown_ids = df_daily.loc[df_daily["wilayah"].isna(), "location_id"].unique().tolist()
    raise ValueError(f"Ada location_id tidak dikenal: {unknown_ids}")

  df_daily = df_daily.drop(columns=["location_id"]).rename(columns=COL_RENAME)
  df_daily["tanggal"] = pd.to_datetime(df_daily["tanggal"], errors="coerce")
  df_daily["tahun"] = df_daily["tanggal"].dt.year.astype(int)

  ordered_cols = ["wilayah", "tahun", "tanggal"] + [v for v in COL_RENAME.values() if v != "tanggal"]
  df_daily = df_daily[ordered_cols].drop_duplicates(subset=["wilayah", "tanggal"]).sort_values(["wilayah", "tanggal"]).reset_index(drop=True)

  df_annual = df_daily.groupby(["wilayah", "tahun"], as_index=False).agg(
      meteo_jumlah_hari=("tanggal", "count"),
      meteo_curah_hujan_total_mm=("curah_hujan_mm", "sum"),
      meteo_curah_hujan_rata_harian_mm=("curah_hujan_mm", "mean"),
      meteo_durasi_hujan_total_jam=("durasi_hujan_jam", "sum"),
      meteo_et0_total_mm=("et0_mm", "sum"),
      meteo_et0_rata_harian_mm=("et0_mm", "mean"),
      meteo_suhu_rata_c=("suhu_rata_c", "mean"),
      meteo_suhu_maks_c=("suhu_maks_c", "max"),
      meteo_suhu_min_c=("suhu_min_c", "min"),
      meteo_radiasi_total_mj_m2=("radiasi_gelombang_pendek_mj_m2", "sum"),
      meteo_durasi_sinar_matahari_total_jam=("durasi_sinar_matahari_detik", lambda s: s.sum() / 3600.0),
      meteo_angin_maks_ms=("angin_maks_ms", "max"),
  )

  round_cols = [c for c in df_annual.columns if c not in ["wilayah", "tahun", "meteo_jumlah_hari"]]
  df_annual[round_cols] = df_annual[round_cols].round(2)
  return df_daily, df_annual


def main():
  _, raw_dir, out_dir = get_project_dirs()
  candidates = list(raw_dir.rglob("open-meteo-*.csv"))
  if not candidates:
    raise FileNotFoundError(f"File open-meteo-*.csv tidak ditemukan di {raw_dir}")

  target_file = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
  df_daily, df_annual = clean_open_meteo_file(target_file)

  df_daily.to_csv(out_dir / "meteo_harian_sultra_bersih.csv", index=False)
  df_annual.to_csv(out_dir / "meteo_tahunan_sultra_bersih.csv", index=False)

  kamus_entries = [
      {
          "nama_kolom": "meteo_jumlah_hari",
          "satuan": "hari",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "metadata_kelengkapan",
          "cara_hitung": "Jumlah hari observasi valid per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_curah_hujan_total_mm",
          "satuan": "mm/tahun",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Total akumulasi curah hujan harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_curah_hujan_rata_harian_mm",
          "satuan": "mm/hari",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Rata-rata curah hujan harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_durasi_hujan_total_jam",
          "satuan": "jam/tahun",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Total durasi hujan harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_et0_total_mm",
          "satuan": "mm/tahun",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Total akumulasi evapotranspirasi referensi FAO per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_et0_rata_harian_mm",
          "satuan": "mm/hari",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Rata-rata evapotranspirasi referensi FAO harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_suhu_rata_c",
          "satuan": "°C",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Rata-rata suhu udara 2m harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_suhu_maks_c",
          "satuan": "°C",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Nilai maksimum suhu udara 2m harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_suhu_min_c",
          "satuan": "°C",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Nilai minimum suhu udara 2m harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_radiasi_total_mj_m2",
          "satuan": "MJ/m²",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Total radiasi gelombang pendek harian per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_durasi_sinar_matahari_total_jam",
          "satuan": "jam/tahun",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Total durasi penyinaran matahari (dikonversi dari detik ke jam) per wilayah dan tahun",
      },
      {
          "nama_kolom": "meteo_angin_maks_ms",
          "satuan": "m/s",
          "sumber": f"Open-Meteo ({target_file.name})",
          "peran": "fitur_utama",
          "cara_hitung": "Kecepatan angin maksimum 10m harian per wilayah dan tahun",
      },
  ]
  update_kamus_data(out_dir, kamus_entries)

  print("File sumber:", target_file.name)
  print("Jumlah wilayah:", df_annual["wilayah"].nunique())
  print("Baris harian:", len(df_daily), "| Baris tahunan:", len(df_annual))


if __name__ == "__main__":
  main()