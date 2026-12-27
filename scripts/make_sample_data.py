"""СИНТЕТИЧЕСКИЕ данные со схемой New York Housing Market - только для проверки кода."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 5000
areas = {  # район: (широта, долгота, цена за кв. фут, zip)
    "Manhattan": (40.78, -73.97, 1500, "10022"),
    "Brooklyn": (40.65, -73.95, 800, "11201"),
    "Queens": (40.73, -73.80, 600, "11375"),
    "The Bronx": (40.85, -73.87, 400, "10463"),
    "Staten Island": (40.58, -74.15, 420, "10301"),
}
types = {"Condo for sale": 1.1, "Co-op for sale": 0.7, "House for sale": 1.0,
         "Townhouse for sale": 1.2, "Multi-family home for sale": 0.9}

area = rng.choice(list(areas), n)
kind = rng.choice(list(types), n)
broker = rng.choice([f"Brokered by Agency {i}" for i in range(60)], n)
sqft = np.clip(rng.lognormal(7.3, 0.5, n), 300, 12000).round()
beds = np.clip(np.round(sqft / 550 + rng.normal(0, 1, n)), 1, 12)
bath = np.clip(np.round(beds * 0.7 + rng.normal(0, 0.8, n)), 1, 10)
price = np.array([areas[a][2] * types[k] for a, k in zip(area, kind)])
price = (price * sqft * (1 + 0.04 * bath) * rng.lognormal(0, 0.35, n)).round()
state = [f"New York, NY {areas[a][3]}" for a in area]
address = [f"{i} Sample St" for i in range(n)]

df = pd.DataFrame({
    "BROKERTITLE": broker, "TYPE": kind, "PRICE": price, "BEDS": beds, "BATH": bath,
    "PROPERTYSQFT": sqft, "ADDRESS": address, "STATE": state, "MAIN_ADDRESS": address,
    "ADMINISTRATIVE_AREA_LEVEL_2": "United States", "LOCALITY": "New York",
    "SUBLOCALITY": area, "STREET_NAME": "Sample St", "LONG_NAME": "Sample St",
    "FORMATTED_ADDRESS": address,
    "LATITUDE": [areas[a][0] for a in area] + rng.normal(0, 0.03, n),
    "LONGITUDE": [areas[a][1] for a in area] + rng.normal(0, 0.03, n),
})
out = Path(__file__).resolve().parents[1] / "data" / "sample.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Записано {len(df)} строк в {out}")
