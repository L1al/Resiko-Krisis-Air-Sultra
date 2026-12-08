from pathlib import Path
import pandas as pd

base_dir = Path(__file__).resolve().parent.parent  # mengarah ke ...\Ai 2\data
raw_dir = base_dir / "raw"

# Ambil semua file CSV dan Excel secara rekursif (termasuk di dalam subfolder)
patterns = ["*.csv", "*.CSV", "*.xlsx", "*.XLSX", "*.xls", "*.XLS"]
files = []
for pat in patterns:
  files.extend(raw_dir.rglob(pat))

# Urutkan dan hindari duplikat jika ada
files = sorted(set(files))

for file_path in files:
  print("\n" + "=" * 70)
  print("FILE:", file_path.relative_to(raw_dir))
  try:
    if file_path.suffix.lower() == ".csv":
      with open(file_path, "r", encoding="utf-8", errors="replace") as fp:
        for _ in range(6):
          line = fp.readline()
          if not line:
            break
          print(" ", line.strip()[:150])
    else:
      df_xl = pd.read_excel(file_path)
      print("  Kolom Excel:", list(df_xl.columns[:8]))
      print(df_xl.head(2))
  except Exception as e:
    print("  Gagal baca:", e)