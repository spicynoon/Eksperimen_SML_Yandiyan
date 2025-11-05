import os
import json
import argparse
from typing import Dict, List

import numpy as np
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# =========================
# Konfigurasi & Arg Parser
# =========================
RAW_COLS = [
    "age","workclass","fnlwgt","education","education_num","marital_status",
    "occupation","relationship","race","sex","capital_gain","capital_loss",
    "hours_per_week","native_country","income"
]

RAW_DIR_CANDIDATES = [
    "./Adult Income (UCI)",
    "../Adult Income (UCI)",
]

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="./Adult Income (UCI)",
                    help="Folder RAW (adult.data, adult.test, adult.names)")
    ap.add_argument("--out-dir", type=str, default="./preprocessing/dataset_preprocessing",
                    help="Folder keluaran untuk combined & artefak siap latih")
    ap.add_argument("--val-size", type=float, default=0.2, help="Proporsi validation split dari TRAIN")
    ap.add_argument("--rare-threshold", type=float, default=0.01, help="Ambang rare category (proporsi, default 1%)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop-duplicates", action="store_true", help="Drop duplikat saat membuat combined dari RAW")
    return ap.parse_args()


# =========================
# Utilitas RAW / Combined
# =========================
def _folder_has_raw(d: str) -> bool:
    return all(os.path.exists(os.path.join(d, f)) for f in ["adult.data","adult.test","adult.names"])

def _resolve_data_dir(preferred: str) -> str:
    if _folder_has_raw(preferred):
        return preferred
    for cand in RAW_DIR_CANDIDATES:
        if _folder_has_raw(cand):
            print(f"[WARN] RAW tidak ditemukan di {preferred}. Pakai fallback: {cand}")
            return cand
    tried = [preferred] + RAW_DIR_CANDIDATES
    raise FileNotFoundError("Folder RAW tidak ditemukan. Sudah dicoba:\n - " + "\n - ".join(tried))

def _build_combined_from_raw(raw_dir: str, drop_duplicates: bool) -> pd.DataFrame:
    train = pd.read_csv(os.path.join(raw_dir, "adult.data"), header=None, names=RAW_COLS,
                        na_values="?", skipinitialspace=True)
    test  = pd.read_csv(os.path.join(raw_dir, "adult.test"), header=None, names=RAW_COLS,
                        na_values="?", skipinitialspace=True, skiprows=1)
    if test["income"].dtype == "object":
        test["income"] = test["income"].str.replace(".", "", regex=False).str.strip()

    train["split"]="train"
    test["split"]="test"
    df = pd.concat([train, test], ignore_index=True)

    # Trim spasi pada kolom object
    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"[INFO] Drop duplicates: {before} -> {len(df)}")

    return df


# =========================
# Transformer Kustom
# =========================
class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """
    Menggabungkan kategori langka (<min_freq) menjadi 'Other'.
    Catatan: tidak mengubah nama kolom, hanya nilai kategorinya.
    """
    def __init__(self, min_freq: float = 0.01):
        self.min_freq = float(min_freq)
        self.frequent_maps_: Dict[str, set] = {}
        self._cols: List[str] = None

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self._cols = list(X.columns)
        for c in X.columns:
            vc = X[c].value_counts(normalize=True)
            self.frequent_maps_[c] = set(vc[vc >= self.min_freq].index.tolist())
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in X.columns:
            freq = self.frequent_maps_.get(c, set())
            X[c] = X[c].where(X[c].isin(freq), "Other")
        return X

    # agar kompatibel dengan get_feature_names_out di ColumnTransformer
    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self._cols, dtype=object)


def log1p_capital_cols(X_df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(X_df).copy()
    for c in ["capital_gain","capital_loss"]:
        if c in X.columns:
            X[c] = np.log1p(X[c].astype(float))
    return X


# =========================
# Main Preprocess Routine
# =========================
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    combined_path = os.path.join(args.out_dir, "adult_income_combined.csv")
    if os.path.exists(combined_path):
        print("[INFO] Pakai combined CSV:", combined_path)
        df = pd.read_csv(combined_path)
        if "split" not in df.columns:
            raise ValueError("combined csv harus memiliki kolom 'split'")
    else:
        raw_dir = _resolve_data_dir(args.data_dir)
        print("[INFO] Bangun combined dari RAW:", raw_dir)
        df = _build_combined_from_raw(raw_dir, drop_duplicates=args.drop_duplicates)
        df.to_csv(combined_path, index=False)
        print("[SAVED] combined CSV ->", os.path.abspath(combined_path))

    # --------- Preprocessing siap latih ----------
    # 1) Drop kolom tidak dipakai
    DROP_COLS = ["fnlwgt"]
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # 2) Split oleh 'split'
    df_train = df[df["split"]=="train"].drop(columns=["split"]).reset_index(drop=True)
    df_test  = df[df["split"]=="test"].drop(columns=["split"]).reset_index(drop=True)

    target = "income"
    y_train_full = (df_train[target]==">50K").astype(int); X_train_full=df_train.drop(columns=[target])
    y_test = (df_test[target]==">50K").astype(int); X_test=df_test.drop(columns=[target])

    # 3) Stratified train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=args.val_size, random_state=args.seed, stratify=y_train_full
    )

    # 4) Kolom
    num_cols = ["age","education_num","capital_gain","capital_loss","hours_per_week"]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    # 5) Build pipeline
    cat_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")
    rare = RareCategoryGrouper(min_freq=args.rare_threshold)

    # OHE kompatibel multi-versi sklearn
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    num_log = FunctionTransformer(log1p_capital_cols, feature_names_out="one-to-one")
    scaler = StandardScaler()

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("log1p", num_log), ("scaler", scaler)]), num_cols),
            ("cat", Pipeline([("imputer", cat_imputer), ("rare", rare), ("ohe", ohe)]), cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    pipe = Pipeline([("preprocess", pre)])

    # 6) Fit & transform
    pipe.fit(X_train, y_train)
    X_train_t = pipe.transform(X_train)
    X_val_t   = pipe.transform(X_val)
    X_test_t  = pipe.transform(X_test)

    # 7) Simpan arrays & labels
    np.savez(os.path.join(args.out_dir, "X_train.npz"), X=X_train_t)
    np.savez(os.path.join(args.out_dir, "X_val.npz"),   X=X_val_t)
    np.savez(os.path.join(args.out_dir, "X_test.npz"),  X=X_test_t)

    pd.DataFrame({"y": y_train.values}).to_csv(os.path.join(args.out_dir, "y_train.csv"), index=False)
    pd.DataFrame({"y": y_val.values}).to_csv(os.path.join(args.out_dir, "y_val.csv"), index=False)
    pd.DataFrame({"y": y_test.values}).to_csv(os.path.join(args.out_dir, "y_test.csv"), index=False)

    # 8) Simpan pipeline (pickle-safe, tanpa lambda)
    joblib.dump(pipe, os.path.join(args.out_dir, "pipeline.joblib"))

    # 9) Simpan feature names (coba dari ColumnTransformer; fallback manual)
    try:
        feat_names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    except Exception:
        # manual build
        num_features = [f"num__{c}" for c in num_cols]
        ohe_step = pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["ohe"]
        cat_features = [f"cat__{c}" for c in ohe_step.get_feature_names_out(cat_cols)]
        feat_names = num_features + cat_features

    with open(os.path.join(args.out_dir, "feature_names.json"), "w") as f:
        json.dump(feat_names, f, indent=2)

    # 10) Ringkasan
    summary = {
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "rare_threshold": float(args.rare_threshold),
        "drop_cols": [c for c in DROP_COLS if c in RAW_COLS],
        "target_positive_train": int(y_train.sum()),
        "target_rate_train": float(y_train.mean()),
        "combined_path": os.path.abspath(combined_path),
        "out_dir": os.path.abspath(args.out_dir),
        "seed": int(args.seed),
    }
    with open(os.path.join(args.out_dir, "preproc_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n== DONE ==")
    print("Saved to:", os.path.abspath(args.out_dir))
    print("Feature dim:", len(feat_names))
    print("Train/Val/Test:", summary["n_train"], summary["n_val"], summary["n_test"])


if __name__ == "__main__":
    main()