from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class MatchStore:
    def __init__(self, db_path: str | Path = "data/matches.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def save_report(self, job_title: str, company: str, score: int, report: dict[str, Any]) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO match_reports(job_title, company, score, report_json)
                VALUES (?, ?, ?, ?)
                """,
                (job_title, company, score, json.dumps(report, ensure_ascii=False)),
            )
            return int(cursor.lastrowid)

    def list_reports(self, limit: int = 20) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, job_title, company, score, created_at
                FROM match_reports
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": row[0],
                "job_title": row[1],
                "company": row[2],
                "score": row[3],
                "created_at": row[4],
            }
            for row in rows
        ]

    def get_report(self, report_id: int) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT report_json FROM match_reports WHERE id = ?",
                (report_id,),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS match_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_title TEXT NOT NULL,
                    company TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

