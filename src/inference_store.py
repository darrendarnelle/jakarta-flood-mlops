
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent

DB_PATH = Path(
    os.getenv(
        "INFERENCE_DB_PATH",
        str(ROOT_DIR / "data" / "monitoring" / "inference_logs.db"),
    )
)


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DB_PATH,
        timeout=30,
        isolation_level=None,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=30000")

    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS inference_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                request_date TEXT NOT NULL,
                station_name TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL,
                features_json TEXT NOT NULL,
                processed_at TEXT
            )
        """)


def log_inference(
    request_date: str,
    station_name: str,
    prediction: int,
    probability: float | None,
    features: dict[str, Any],
):
    initialize_database()

    safe_features = {
        str(key): float(value)
        for key, value in features.items()
    }

    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO inference_logs (
                created_at,
                request_date,
                station_name,
                prediction,
                probability,
                features_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                request_date,
                station_name,
                int(prediction),
                float(probability) if probability is not None else None,
                json.dumps(safe_features),
            ),
        )

        return cursor.lastrowid


def get_unprocessed_count() -> int:
    initialize_database()

    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM inference_logs
            WHERE processed_at IS NULL
            """
        ).fetchone()

    return int(row["total"])


def get_unprocessed_inferences():
    initialize_database()

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                created_at,
                request_date,
                station_name,
                prediction,
                probability,
                features_json
            FROM inference_logs
            WHERE processed_at IS NULL
            ORDER BY id ASC
            """
        ).fetchall()

    records = []

    for row in rows:
        record = dict(row)
        record["features"] = json.loads(
            record.pop("features_json")
        )
        records.append(record)

    return records


def mark_inferences_processed(inference_ids: list[int]):
    if not inference_ids:
        return

    initialize_database()

    processed_at = datetime.now(timezone.utc).isoformat()

    placeholders = ",".join(
        "?" for _ in inference_ids
    )

    with get_connection() as connection:
        connection.execute(
            f"""
            UPDATE inference_logs
            SET processed_at = ?
            WHERE id IN ({placeholders})
            AND processed_at IS NULL
            """,
            [processed_at, *inference_ids],
        )


if __name__ == "__main__":
    initialize_database()
    print("Inference database initialized:", DB_PATH)
