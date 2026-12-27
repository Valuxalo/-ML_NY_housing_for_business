"""SQLite: лог всех запросов и настройки трафика (общие для всех процессов API)."""
import json
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    user_id TEXT,
    variant TEXT,
    model_version TEXT,
    features TEXT,
    prediction REAL,
    latency_ms REAL,
    status TEXT NOT NULL,
    error TEXT,
    actual REAL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Storage:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:  # commit / rollback
                yield db
        finally:
            db.close()

    def log(self, **row):
        cols = ", ".join(row)  # имена колонок задаются только в коде
        marks = ", ".join("?" * len(row))
        with self._connect() as db:
            db.execute(f"INSERT INTO requests ({cols}) VALUES ({marks})", list(row.values()))

    def set_actual(self, request_id, actual_price):
        with self._connect() as db:
            cur = db.execute(
                "UPDATE requests SET actual=? WHERE request_id=? AND status='ok'",
                (actual_price, request_id),
            )
        return actual_price if cur.rowcount else None

    def get_setting(self, key, default):
        with self._connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key, value):
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value)))
