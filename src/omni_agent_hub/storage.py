"""SQLite persistence layer for task dispatch history and agent health snapshots."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from .config import DEFAULT_DB_PATH
from .models import AgentHealth, DispatchResult


class TaskStore:
    """Thread-safe SQLite store for dispatch results and health snapshots."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_created_at
                ON tasks (created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS health_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    version TEXT,
                    active_transport TEXT,
                    checked_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_health_agent_id
                ON health_snapshots (agent_id, id DESC)
                """
            )

    def save_dispatch(self, result: DispatchResult) -> None:
        payload_json = result.model_dump_json()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tasks (
                    task_id, prompt, mode, success, summary,
                    duration_ms, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.task_id,
                    result.prompt,
                    result.mode.value,
                    1 if result.success else 0,
                    result.summary,
                    result.duration_ms,
                    result.created_at,
                    payload_json,
                ),
            )

    def get_dispatch(self, task_id: str) -> Optional[DispatchResult]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if not row:
            return None
        return DispatchResult.model_validate_json(row["payload_json"])

    def list_dispatches(self, limit: int = 30) -> List[DispatchResult]:
        safe_limit = max(1, int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM tasks
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        results: List[DispatchResult] = []
        for row in rows:
            try:
                results.append(DispatchResult.model_validate_json(row["payload_json"]))
            except Exception:
                continue
        return results

    def save_health(self, health_list: List[AgentHealth]) -> None:
        if not health_list:
            return
        rows = [
            (
                h.agent_id,
                h.status.value,
                h.version,
                h.active_transport.value if h.active_transport else None,
                h.checked_at,
                h.model_dump_json(),
            )
            for h in health_list
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO health_snapshots (
                    agent_id, status, version, active_transport,
                    checked_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_latest_health(self) -> Dict[str, AgentHealth]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.agent_id, h.payload_json
                FROM health_snapshots h
                INNER JOIN (
                    SELECT agent_id, MAX(id) AS max_id
                    FROM health_snapshots
                    GROUP BY agent_id
                ) latest
                ON h.id = latest.max_id
                """
            ).fetchall()
        latest_map: Dict[str, AgentHealth] = {}
        for row in rows:
            try:
                health = AgentHealth.model_validate_json(row["payload_json"])
                latest_map[health.agent_id] = health
            except Exception:
                continue
        return latest_map
