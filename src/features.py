"""Подготовка признаков. Используется и при обучении, и в API, чтобы они не расходились."""
import numpy as np
import pandas as pd

NUMERIC = ["BEDS", "BATH", "PROPERTYSQFT", "LATITUDE", "LONGITUDE"]
CATEGORICAL = ["TYPE", "BROKERTITLE", "LOCALITY", "SUBLOCALITY"]
# Поля, которые клиент присылает в API (PRICE здесь нет: это целевая переменная)
RAW_INPUT = NUMERIC + CATEGORICAL + ["STATE"]
FEATURES = NUMERIC + CATEGORICAL + ["ZIP", "LOG_SQFT", "SQFT_PER_BED", "BATH_PER_BED"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.reindex(columns=RAW_INPUT).copy()
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    for col in CATEGORICAL:
        out[col] = out[col].fillna("unknown").astype(str).str.strip()
    # STATE выглядит как "New York, NY 10022": информативна только индексная часть
    out["ZIP"] = out["STATE"].astype(str).str.extract(r"(\d{5})", expand=False).fillna("unknown")
    # цена растёт с площадью нелинейно: логарифм помогает линейной модели
    out["LOG_SQFT"] = np.log(out["PROPERTYSQFT"].clip(lower=1))
    beds = out["BEDS"].clip(lower=1)
    out["SQFT_PER_BED"] = out["PROPERTYSQFT"] / beds
    out["BATH_PER_BED"] = out["BATH"] / beds
    return out[FEATURES].replace([np.inf, -np.inf], np.nan)


def load_dataset(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(RAW_INPUT + ["PRICE"]) - set(df.columns)
    if missing:
        raise ValueError(f"В файле нет колонок: {sorted(missing)}")
    df = df.drop_duplicates()
    df["PRICE"] = pd.to_numeric(df["PRICE"], errors="coerce")
    return df[df["PRICE"] > 0].reset_index(drop=True)
