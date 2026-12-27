import sqlite3

import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

from src import config

db = sqlite3.connect(config.LOG_DB)
log = pd.read_sql("SELECT * FROM requests WHERE status='ok' ORDER BY ts", db)
db.close()

# новый прогон simulate начинается там, где user_id перестаёт расти
uid = pd.to_numeric(log["user_id"], errors="coerce")
log["run"] = (uid <= uid.shift()).cumsum()

for _, g in log[log["actual"].notna()].groupby("run"):
    # пропускаем ручные запросы и прогоны, где A и B - одна модель
    if len(g) < 100 or g["variant"].nunique() < 2 or g["model_version"].nunique() < 2:
        continue
    g = g.assign(ape=(g["prediction"] - g["actual"]).abs() / g["actual"])
    a, b = g[g["variant"] == "A"], g[g["variant"] == "B"]

    # T-тест Уэлча: различаются ли СРЕДНИЕ относительные ошибки
    t = ttest_ind(a["ape"], b["ape"], equal_var=False)

    # Chi-square: различаются ли ДОЛИ прогнозов с ошибкой до 20%
    good = [(d["ape"] <= 0.2).sum() for d in (a, b)]
    table = [[good[0], len(a) - good[0]], [good[1], len(b) - good[1]]]
    chi2, p = chi2_contingency(table)[:2]

    print(f"\nПрогон: A={len(a)}, B={len(b)} запросов")
    print(f"  T-тест: средняя ошибка A={a['ape'].mean():.1%}, B={b['ape'].mean():.1%}, "
          f"t={t.statistic:.2f}, p={t.pvalue:.4g}")
    print(f"  Chi-square: ошибка до 20% A={good[0]/len(a):.1%}, B={good[1]/len(b):.1%}, "
          f"chi2={chi2:.2f}, p={p:.4g}")