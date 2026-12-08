from pathlib import Path
import re
import pandas as pd

base_dir = Path(__file__).resolve().parent.parent
raw_suhu = base_dir / "raw" / "suhu"
out_dir = base_dir / "processed"
out_dir.mkdir(parents=True, exist_ok=True)

BULAN_MAP = {
    "januari": 1, "january": 1,
    "februari": 2, "february": 2,
    "maret": 3, "march": 3,
    "april": 4,
    "mei": 5, "may": 5,
    "juni": 6, "june": 6,
    "juli": 7, "july": 7,
    "agustus": 8, "august": 8,
    "september": 9,
    "oktober": 10, "october": 10,
    "november": 11,
    "desember": 12, "december": 12,
}


def read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
  for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
    try:
      return pd.read_csv(path, encoding=enc, **kwargs)
    except UnicodeDecodeError:
      continue
  return pd.read_csv(path, encoding="latin1", **kwargs)


def clean_num(val):
  if pd.isna(val):
    return None
  s = str(val).strip()
  if s in ("", "-", "–", "—", "NA", "N/A", "null", "None"):
    return None
  s = s.replace(",", ".")
  try:
    return float(s)
  except ValueError:
    return None


def clean_text(val):
  if pd.isna(val):
    return ""
  s = str(val).replace("\n", " ").strip()
  return re.sub(r"\s+", " ", s)


def parse_bulan(val):
  if pd.isna(val):
    return None
  raw_b = clean_text(val).lower()
  if not raw_b:
    return None
  parts = re.split(r"[/\-]", raw_b)
  for p in parts:
    p = p.strip()
    if p in BULAN_MAP:
      return BULAN_MAP[p]
  return None


def normalize_metrik(label: str):
  s = clean_text(label).lower()
  if "min" in s:
    return "suhu_min_c"
  if "max" in s:
    return "suhu_max_c"
  if "rata" in s or "average" in s or "mean" in s:
    return "suhu_rata_c"
  return None


def normalize_station(name: str) -> str:
  s = clean_text(name).lower()
  if not s:
    return ""
  s = s.replace("statiun", "stasiun").replace("station", "stasiun")
  s = s.replace("meritim", "maritim")
  s = s.replace("beto ambari", "betoambari")
  s = s.replace("bau bau", "baubau").replace("bau-bau", "baubau")
  s = s.replace("sangla ni bandara", "sangia ni bandera")
  s = s.replace("sulawesi tenggara", "")
  s = s.replace("sulawesi", "")
  s = re.sub(r"\s+", " ", s).strip()

  if "kendari" in s:
    return "Stasiun Meteorologi Maritim Kendari"
  if "betoambari" in s or "baubau" in s:
    return "Stasiun Meteorologi Betoambari Baubau"
  if "konawe selatan" in s:
    return "Stasiun Klimatologi Konawe Selatan"
  if "kolaka" in s or "sangia" in s:
    return "Stasiun Meteorologi Sangia Ni Bandera Kolaka"
  return clean_text(name)


def parse_file_suhu(file_path: Path) -> pd.DataFrame:
  m_year = re.search(r"(20\d{2})", file_path.name)
  tahun = int(m_year.group(1)) if m_year else None

  df_raw = read_csv_auto(file_path, header=None)

  bulan_col_idx = None
  data_start_idx = None
  for r_idx in range(len(df_raw)):
    for c_idx in range(min(3, df_raw.shape[1])):
      b_num = parse_bulan(df_raw.iat[r_idx, c_idx])
      if b_num == 1:
        bulan_col_idx = c_idx
        data_start_idx = r_idx
        break
    if data_start_idx is not None:
      break

  if data_start_idx is None or bulan_col_idx is None:
    raise ValueError(f"Tidak menemukan baris data bulan pada {file_path.name}")

  metrik_row_idx = None
  for r_idx in range(data_start_idx - 1, -1, -1):
    row_vals = [clean_text(x) for x in df_raw.iloc[r_idx]]
    if any(normalize_metrik(x) is not None for x in row_vals):
      metrik_row_idx = r_idx
      break

  if metrik_row_idx is None:
    raise ValueError(f"Tidak menemukan baris metrik pada {file_path.name}")

  station_row_idx = None
  for r_idx in range(metrik_row_idx - 1, -1, -1):
    row_vals = [clean_text(x) for x in df_raw.iloc[r_idx]]
    joined = " ".join(row_vals).lower()
    if any("stasiun" in x.lower() or "station" in x.lower() for x in row_vals):
      station_row_idx = r_idx
      break
    if "suhu" not in joined and "bulan" not in joined and "month" not in joined and any(row_vals):
      station_row_idx = r_idx
      break

  stations = [""] * df_raw.shape[1]
  if station_row_idx is not None:
    cur_station = ""
    for c_idx in range(df_raw.shape[1]):
      val = clean_text(df_raw.iat[station_row_idx, c_idx])
      if val and val.lower() not in ("bulan", "month", "unnamed: 0"):
        cur_station = normalize_station(val)
      stations[c_idx] = cur_station

  rows = []
  for r_idx in range(data_start_idx, len(df_raw)):
    bulan_num = parse_bulan(df_raw.iat[r_idx, bulan_col_idx])
    if bulan_num is None:
      continue

    for c_idx in range(df_raw.shape[1]):
      if c_idx == bulan_col_idx:
        continue
      metrik = normalize_metrik(df_raw.iat[metrik_row_idx, c_idx])
      if metrik is None:
        continue
      stasiun = stations[c_idx] if stations[c_idx] else f"kolom_{c_idx}"
      nilai = clean_num(df_raw.iat[r_idx, c_idx])
      if nilai is not None:
        rows.append({
            "stasiun": stasiun,
            "tahun": tahun,
            "bulan": bulan_num,
            "metrik": metrik,
            "nilai": nilai,
            "sumber_file": file_path.name,
        })

  return pd.DataFrame(rows)


files_suhu = sorted(raw_suhu.glob("*.csv"))
df_long = pd.concat([parse_file_suhu(f) for f in files_suhu], ignore_index=True)

df_wide = (
    df_long.pivot_table(
        index=["stasiun", "tahun", "bulan", "sumber_file"],
        columns="metrik",
        values="nilai",
        aggfunc="first",
    )
    .reset_index()
)

out_long = out_dir / "suhu_long.csv"
out_wide = out_dir / "suhu_wide.csv"
df_long.to_csv(out_long, index=False)
df_wide.to_csv(out_wide, index=False)

print("Selesai! Tersimpan:", out_long.name, "dan", out_wide.name)
print("Total baris long:", len(df_long), "| Total baris wide:", len(df_wide))
print("\nKelengkapan kolom pada suhu_wide:")
print(df_wide.notna().sum())
print("\nDaftar stasiun:")
for s in sorted(df_wide["stasiun"].unique()):
  print(" -", s)