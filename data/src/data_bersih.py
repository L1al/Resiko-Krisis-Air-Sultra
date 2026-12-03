from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")
files = sorted(raw_dir.glob("*.csv")) + sorted(raw_dir.glob("*.xlsx")) + sorted(raw_dir.glob("*.xls"))

print(f"Ditemukan {len(files)} file:")
for f in files:
    print("-", f.name)

# Intip 10 baris pertama dan 5 baris terakhir dari file pertama sebagai contoh
if files:
    sample_path = files[0]
    print(f"\n=== Contoh isi: {sample_path.name} ===")
    if sample_path.suffix.lower() == ".csv":
        df_sample = pd.read_csv(sample_path, header=None)
    else:
        df_sample = pd.read_excel(sample_path, header=None)
    print(df_sample.head(10))
    print(df_sample.tail(5))
