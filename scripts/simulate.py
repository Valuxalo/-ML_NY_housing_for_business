"""Прогоняет тестовый период через API: запрос -> предсказание -> фактическая цена."""
import argparse
from pathlib import Path

import pandas as pd
import requests

from src import features

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:5000")
parser.add_argument("--limit", type=int)
args = parser.parse_args()

df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "test_period.csv")
if args.limit:
    df = df.head(args.limit)

session, sent, skipped = requests.Session(), 0, 0
for user_id, row in enumerate(df.to_dict("records"), start=1):
    payload = {k: (None if pd.isna(row[k]) else row[k]) for k in features.RAW_INPUT}
    r = session.post(f"{args.url}/predict", json={"user_id": user_id, "features": payload}, timeout=30)
    if r.status_code == 400:  # строка с пропусками в числовых полях
        skipped += 1
        continue
    r.raise_for_status()
    session.post(f"{args.url}/feedback", timeout=30,
                 json={"request_id": r.json()["request_id"], "actual_price": row["PRICE"]}
                 ).raise_for_status()
    sent += 1
print(f"Отправлено: {sent}, пропущено: {skipped}")
