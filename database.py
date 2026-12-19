import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

DB_PATH = Path(__file__).resolve().parent / "phishguard.db"


@contextmanager
def connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                prediction TEXT NOT NULL,
                phishing_probability REAL NOT NULL,
                legitimate_probability REAL NOT NULL,
                scanned_at TEXT NOT NULL
            )
        """)


def save_scan(result):
    with connect() as db:
        db.execute("""
            INSERT INTO scans (
                url, prediction, phishing_probability,
                legitimate_probability, scanned_at
            ) VALUES (?, ?, ?, ?, ?)
        """, (
            result["url"],
            result["prediction"],
            result["phishing_probability"],
            result["legitimate_probability"],
            datetime.now(timezone.utc).isoformat()
        ))


def get_scans():
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM scans ORDER BY id DESC"
        ).fetchall()

        return [dict(row) for row in rows]
