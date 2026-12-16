"""SQLite inspection history and summary access."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "inspection_log.db"


class InspectionLog:
    def __init__(self, db_path: str | Path = DEFAULT_LOG_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    method TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    defect_count INTEGER NOT NULL,
                    defect_types TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def log_inspection(
        self,
        filename: str,
        method: str,
        verdict: str,
        defect_count: int,
        defect_types: dict[str, int] | None = None,
        timestamp: str | None = None,
    ) -> None:
        if defect_count < 0:
            raise ValueError("defect_count cannot be negative.")
        logged_at = timestamp or datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO inspections
                    (timestamp, filename, method, verdict, defect_count, defect_types)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    logged_at,
                    filename,
                    method,
                    verdict,
                    defect_count,
                    json.dumps(defect_types or {}, sort_keys=True),
                ),
            )

    def read_inspections(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT timestamp, filename, method, verdict, defect_count, defect_types
                FROM inspections ORDER BY timestamp, id
                """
            ).fetchall()
        return [
            {
                "timestamp": row[0],
                "filename": row[1],
                "method": row[2],
                "verdict": row[3],
                "defect_count": row[4],
                "defect_types": json.loads(row[5]),
            }
            for row in rows
        ]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.read_inspections())
