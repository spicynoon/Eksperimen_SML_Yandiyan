import os
import pandas as pd

OUT_PATH = "./Adult Inconme (UCI)/adult_income_combined.csv"

assert os.path.exists(OUT_PATH), f"Output belum ada: {OUT_PATH}. Jalankan automate_Yandiyan.py dulu."
df = pd.read_csv(OUT_PATH)

print("Shape:", df.shape)
print("Kolom:", list(df.columns))
print("Target counts:\n", df["income"].value_counts(dropna=False))
print("\nSplit counts:\n", df["split"].value_counts(dropna=False))
print("\nMissing total:", int(df.isna().sum().sum()))
print("\nHead:\n", df.head())