from pathlib import Path
import re
import pandas as pd

WILAYAH_MAP = {
    "buton": "Kabupaten Buton",
    "kabupaten buton": "Kabupaten Buton",
    "muna": "Kabupaten Muna",
    "kabupaten muna": "Kabupaten Muna",
    "konawe": "Kabupaten Konawe",
    "kabupaten konawe": "Kabupaten Konawe",
    "kolaka": "Kabupaten Kolaka",
    "kabupaten kolaka": "Kabupaten Kolaka",
    "konawe selatan": "Kabupaten Konawe Selatan",
    "kabupaten konawe selatan": "Kabupaten Konawe Selatan",
    "bombana": "Kabupaten Bombana",
    "kabupaten bombana": "Kabupaten Bombana",
    "wakatobi": "Kabupaten Wakatobi",
    "kabupaten wakatobi": "Kabupaten Wakatobi",
    "kolaka utara": "Kabupaten Kolaka Utara",
    "kabupaten kolaka utara": "Kabupaten Kolaka Utara",
    "buton utara": "Kabupaten Buton Utara",
    "kabupaten buton utara": "Kabupaten Buton Utara",
    "konawe utara": "Kabupaten Konawe Utara",
    "kabupaten konawe utara": "Kabupaten Konawe Utara",
    "kolaka timur": "Kabupaten Kolaka Timur",
    "kabupaten kolaka timur": "Kabupaten Kolaka Timur",
    "konawe kepulauan": "Kabupaten Konawe Kepulauan",
    "kabupaten konawe kepulauan": "Kabupaten Konawe Kepulauan",
    "muna barat": "Kabupaten Muna Barat",
    "kabupaten muna barat": "Kabupaten Muna Barat",
    "buton tengah": "Kabupaten Buton Tengah",
    "kabupaten buton tengah": "Kabupaten Buton Tengah",
    "buton selatan": "Kabupaten Buton Selatan",
    "kabupaten buton selatan": "Kabupaten Buton Selatan",
    "kendari": "Kota Kendari",
    "kota kendari": "Kota Kendari",
    "baubau": "Kota Baubau",
    "bau-bau": "Kota Baubau",
    "bau bau": "Kota Baubau",
    "kota baubau": "Kota Baubau",
    "kota bau-bau": "Kota Baubau",
    "kota bau bau": "Kota Baubau",
}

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


def get_project_dirs() -> tuple[Path, Path, Path]:
  base_dir = Path(__file__).resolve().parent.parent
  raw_dir = base_dir / "raw"
  out_dir = base_dir / "processed"
  out_dir.mkdir(parents=True, exist_ok=True)
  return base_dir, raw_dir, out_dir


def read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
  for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
    try:
      return pd.read_csv(path, encoding=enc, **kwargs)
    except UnicodeDecodeError:
      continue
  return pd.read_csv(path, encoding="latin1", **kwargs)


def read_excel_sheets(path: Path) -> dict[str, pd.DataFrame]:
  xls = pd.ExcelFile(path)
  return {name: xls.parse(name, header=None) for name in xls.sheet_names}


def clean_text(val) -> str:
  if pd.isna(val):
    return ""
  s = str(val).replace("\n", " ").strip()
  return re.sub(r"\s+", " ", s)


def to_snake_case(val: str) -> str:
  s = clean_text(val).lower()
  s = re.sub(r"[^a-z0-9]+", "_", s)
  return s.strip("_")


def normalize_wilayah(val):
  s = clean_text(val).lower()
  if not s:
    return None
  s = re.sub(r"^kab\.?\s+", "kabupaten ", s)
  s = re.sub(r"\s+", " ", s).strip()
  return WILAYAH_MAP.get(s)


def clean_num(val):
  if pd.isna(val):
    return None
  s = str(val).strip()
  if s.lower() in ("", "-", "–", "—", "na", "n/a", "null", "none"):
    return None
  if "," in s and "." not in s:
    parts = s.split(",")
    if len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit():
      s = s.replace(",", "")
    else:
      s = s.replace(",", ".")
  elif "," in s and "." in s:
    s = s.replace(",", "")
  try:
    num = float(s)
    return int(num) if num.is_integer() else num
  except ValueError:
    return None


def parse_bulan(val):
  if pd.isna(val):
    return None
  raw_b = clean_text(val).lower()
  if not raw_b:
    return None
  for part in re.split(r"[/\-]", raw_b):
    p = part.strip()
    if p in BULAN_MAP:
      return BULAN_MAP[p]
  return None


def export_master_wilayah(out_dir: Path) -> Path:
  master_list = sorted(set(WILAYAH_MAP.values()))
  df_master = pd.DataFrame({
      "id_wilayah": range(1, len(master_list) + 1),
      "wilayah": master_list,
  })
  target = out_dir / "master_wilayah.csv"
  df_master.to_csv(target, index=False)
  return target


def update_kamus_data(out_dir: Path, entries: list[dict]):
  kamus_path = out_dir / "kamus_data.csv"
  df_new = pd.DataFrame(entries)
  if kamus_path.exists():
    df_old = pd.read_csv(kamus_path)
    df_all = pd.concat([df_old, df_new], ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["nama_kolom"], keep="last")
  else:
    df_all = df_new
  df_all.to_csv(kamus_path, index=False)