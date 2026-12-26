"""SQLite persistence layer for sessions, task dispatch history, and agent health snapshots."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from .config import DEFAULT_DB_PATH
from .models import (
    AgentHealth,
    DispatchResult,
    ExecutionMode,
    SessionDetail,
    SessionSummary,
    WorkflowTemplate,
    utc_now_iso,
)


class TaskStore:
    """Thread-safe SQLite store for sessions, dispatch results, and health snapshots."""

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
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    cwd TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
                ON sessions (updated_at DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT,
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
            # Smooth schema migration for existing DBs created before session_id existed
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(tasks)").fetchall()
            }
            if "session_id" not in cols:
                conn.execute("ALTER TABLE tasks ADD COLUMN session_id TEXT")

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_created_at
                ON tasks (created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_session_id
                ON tasks (session_id, created_at ASC)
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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_templates (
                    template_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    # --- Sessions CRUD ---

    def create_session(
        self,
        title: Optional[str] = None,
        cwd: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> SessionSummary:
        sid = session_id or f"sess-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        clean_title = (title or "").strip() or "新会话"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, title, cwd, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, clean_title, cwd, now, now),
            )
        return self.get_session_summary(sid) or SessionSummary(
            session_id=sid,
            title=clean_title,
            cwd=cwd,
            task_count=0,
            created_at=now,
            updated_at=now,
        )

    def get_session_summary(self, session_id: str) -> Optional[SessionSummary]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.session_id, s.title, s.cwd, s.created_at, s.updated_at,
                       COUNT(t.task_id) AS task_count
                FROM sessions s
                LEFT JOIN tasks t ON t.session_id = s.session_id
                WHERE s.session_id = ?
                GROUP BY s.session_id
                """,
                (session_id,),
            ).fetchone()
        if not row:
            return None
        return SessionSummary(
            session_id=row["session_id"],
            title=row["title"],
            cwd=row["cwd"],
            task_count=int(row["task_count"] or 0),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_sessions(self, limit: int = 50) -> List[SessionSummary]:
        safe_limit = max(1, int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.cwd, s.created_at, s.updated_at,
                       COUNT(t.task_id) AS task_count
                FROM sessions s
                LEFT JOIN tasks t ON t.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [
            SessionSummary(
                session_id=r["session_id"],
                title=r["title"],
                cwd=r["cwd"],
                task_count=int(r["task_count"] or 0),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def update_session(
        self,
        session_id: str,
        title: Optional[str] = None,
        cwd: Optional[str] = None,
    ) -> Optional[SessionSummary]:
        existing = self.get_session_summary(session_id)
        if existing is None:
            return None
        new_title = title.strip() if (title is not None and title.strip()) else existing.title
        new_cwd = cwd if cwd is not None else existing.cwd
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, cwd = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (new_title, new_cwd, now, session_id),
            )
        return self.get_session_summary(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM tasks WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    def get_session_detail(self, session_id: str) -> Optional[SessionDetail]:
        summary = self.get_session_summary(session_id)
        if summary is None:
            return None
        dispatches = self.list_session_dispatches(session_id)
        return SessionDetail(session=summary, dispatches=dispatches)

    def list_session_dispatches(self, session_id: str, limit: int = 100) -> List[DispatchResult]:
        safe_limit = max(1, int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM tasks
                WHERE session_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (session_id, safe_limit),
            ).fetchall()
        items: List[DispatchResult] = []
        for row in rows:
            try:
                items.append(DispatchResult.model_validate_json(row["payload_json"]))
            except Exception:
                continue
        return items

    # --- Tasks CRUD ---

    def save_dispatch(self, result: DispatchResult, auto_title_prompt: Optional[str] = None) -> None:
        payload_json = result.model_dump_json()
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            if result.session_id:
                row = conn.execute(
                    "SELECT title FROM sessions WHERE session_id = ?",
                    (result.session_id,),
                ).fetchone()
                raw_title = (auto_title_prompt or result.prompt or "").strip().replace("\n", " ")
                derived_title = (raw_title[:36] + "…") if len(raw_title) > 36 else (raw_title or "新会话")
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO sessions (session_id, title, cwd, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (result.session_id, derived_title, None, now, now),
                    )
                else:
                    if row["title"] in ("新会话", "New Session", ""):
                        conn.execute(
                            "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                            (derived_title, now, result.session_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                            (now, result.session_id),
                        )

            conn.execute(
                """
                INSERT OR REPLACE INTO tasks (
                    task_id, session_id, prompt, mode, success, summary,
                    duration_ms, created_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.task_id,
                    result.session_id,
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

    def delete_dispatch(self, task_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE task_id = ?", (task_id,))
            return cur.rowcount > 0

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

    # --- Health Snapshots ---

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

    # --- Workflow Templates CRUD ---

    def save_template(self, tpl: WorkflowTemplate) -> WorkflowTemplate:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workflow_templates (template_id, name, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (tpl.template_id, tpl.name, tpl.created_at, tpl.model_dump_json()),
            )
        return tpl

    def list_templates(self) -> List[WorkflowTemplate]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM workflow_templates ORDER BY created_at DESC"
            ).fetchall()
        custom: List[WorkflowTemplate] = []
        for row in rows:
            try:
                custom.append(WorkflowTemplate.model_validate_json(row["payload_json"]))
            except Exception:
                continue
        return custom + _BUILTIN_TEMPLATES

    def delete_template(self, template_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM workflow_templates WHERE template_id = ?",
                (template_id,),
            )
            return cur.rowcount > 0


_BUILTIN_TEMPLATES: List[WorkflowTemplate] = [
    WorkflowTemplate(
        template_id="builtin-arch-code-doc",
        name="全流程：架构 → 编码 → 中文文档",
        description="反重力设计方案，Codex 实现代码，豆包撰写中文使用文档",
        mode=ExecutionMode.PIPELINE,
        prompt="设计并实现一个支持并发限流与重试机制的 Python HTTP 客户端模块，最后输出简洁的中文使用指南。",
        target_agents=["antigravity", "codex", "doubao"],
        is_builtin=True,
    ),
    WorkflowTemplate(
        template_id="builtin-commander-team",
        name="总控指挥官：自动拆解并统筹交付",
        description="由 Antigravity 担任总控，自动拆解子任务分派给团队成员，最后统一验收汇总",
        mode=ExecutionMode.DELEGATE,
        prompt="请调研当前项目结构，给出性能优化方案、核心重构代码以及一份面向团队的评审说明。",
        commander_agent="antigravity",
        commander_synthesize=True,
        is_builtin=True,
    ),
    WorkflowTemplate(
        template_id="builtin-code-review-dual",
        name="双引擎代码审查对比",
        description="同时由 Codex 与 OpenCode 并行审查同一段代码或需求，交叉发现潜在 Bug",
        mode=ExecutionMode.BROADCAST,
        prompt="请审查当前工作目录最近的改动，列出潜在 Bug、边界条件风险与可落地的重构建议。",
        target_agents=["codex", "opencode"],
        is_builtin=True,
    ),
    WorkflowTemplate(
        template_id="builtin-brainstorm-all",
        name="全员头脑风暴（统一发放）",
        description="向所有可用 Agent 同步发放同一指令，横向对比不同模型的思路与创意",
        mode=ExecutionMode.BROADCAST,
        prompt="围绕「本地多 Agent 协同工作台」给出 5 个最具差异化的杀手级功能构想，每条附实现路径。",
        target_agents=[],
        is_builtin=True,
    ),
]
