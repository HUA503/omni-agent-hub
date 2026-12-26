"""FastAPI server, SSE streaming, sessions, settings & REST API for Omni Agent Hub."""

from __future__ import annotations

import asyncio
import json
import os
import string
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from . import __version__
from .adapters import AdapterExecutor
from .adapters.desktop_uia_adapter import focus_or_launch_desktop_app
from .config import AgentRegistry, SettingsManager
from .discovery import list_agent_models, list_agent_threads, list_running_desktop_windows
from .doctor import Doctor
from .models import (
    AgentHealth,
    AgentSpec,
    DesktopBindRequest,
    DispatchResult,
    HealthStatus,
    SessionCreateRequest,
    SessionDetail,
    SessionSummary,
    SessionUpdateRequest,
    SettingsUpdateRequest,
    TaskRequest,
    TransportConfig,
    TransportKind,
    WorkflowTemplate,
    WorkflowTemplateCreateRequest,
)
from .orchestrator import Orchestrator
from .storage import TaskStore

STATIC_DIR = Path(__file__).parent / "static"


class AgentToggleRequest(BaseModel):
    enabled: Optional[bool] = None


class PreferDesktopRequest(BaseModel):
    prefer_desktop: bool


class AgentModelUpdateRequest(BaseModel):
    default_model: str = ""


def _enrich_agent(
    reg: AgentRegistry,
    spec: AgentSpec,
    health: Optional[AgentHealth] = None,
) -> Dict[str, Any]:
    resolved_health = health or AgentHealth(
        agent_id=spec.id,
        agent_name=spec.name,
        status=HealthStatus.UNKNOWN,
    )
    enabled_transports = spec.sorted_transports()
    payload = spec.model_dump(mode="json")
    payload["health"] = resolved_health.model_dump(mode="json")
    payload["is_builtin"] = reg.is_builtin(spec.id)
    payload["has_user_override"] = reg.has_user_override(spec.id)
    payload["prefers_desktop"] = bool(
        enabled_transports and enabled_transports[0].kind == TransportKind.DESKTOP_UIA
    )
    return payload


def _list_available_drives() -> List[str]:
    if os.name == "nt":
        drives: List[str] = []
        for letter in string.ascii_uppercase:
            drive_root = Path(f"{letter}:\\")
            try:
                if drive_root.exists():
                    drives.append(f"{letter}:\\")
            except OSError:
                continue
        return drives
    return ["/"]


def create_app(
    registry: Optional[AgentRegistry] = None,
    executor: Optional[AdapterExecutor] = None,
    store: Optional[TaskStore] = None,
    settings_manager: Optional[SettingsManager] = None,
) -> FastAPI:
    """Create and configure the Omni Agent Hub FastAPI application."""
    reg = registry or AgentRegistry()
    exe = executor or AdapterExecutor()
    st = store or TaskStore()
    sm = settings_manager or SettingsManager()
    doctor = Doctor(reg, exe, st)
    orchestrator = Orchestrator(reg, exe, st)

    app = FastAPI(
        title="Omni Agent Hub",
        version=__version__,
        description="Update-resilient multi-agent orchestration hub for local & cloud AI agents.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.registry = reg
    app.state.executor = exe
    app.state.store = st
    app.state.settings_manager = sm
    app.state.doctor = doctor
    app.state.orchestrator = orchestrator

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Web UI asset index.html not found.")
        return HTMLResponse(
            content=index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    def api_health() -> Dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "default_cwd": os.environ.get("OMNI_DEFAULT_CWD", ""),
        }

    # --- Agents Management ---

    @app.get("/api/agents")
    async def api_list_agents(
        probe: bool = Query(default=False, description="Run live doctor probe before returning."),
        include_disabled: bool = Query(default=True, description="Include disabled agents."),
    ) -> List[Dict[str, Any]]:
        specs = reg.list_agents(include_disabled=include_disabled)
        if probe:
            probed = await doctor.run(include_disabled=include_disabled)
            orchestrator.invalidate_health_cache()
            health_map: Dict[str, AgentHealth] = {h.agent_id: h for h in probed}
        else:
            health_map = st.get_latest_health()

        return [_enrich_agent(reg, spec, health_map.get(spec.id)) for spec in specs]

    @app.post("/api/agents")
    def api_upsert_agent(spec: AgentSpec) -> Dict[str, Any]:
        saved = reg.upsert_user_agent(spec)
        orchestrator.invalidate_health_cache()
        health = st.get_latest_health().get(saved.id)
        return _enrich_agent(reg, saved, health)

    @app.delete("/api/agents/{agent_id}")
    def api_delete_agent(agent_id: str) -> Dict[str, Any]:
        deleted = reg.delete_user_agent(agent_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        orchestrator.invalidate_health_cache()
        return {"deleted": True, "agent_id": agent_id}

    @app.post("/api/agents/{agent_id}/probe")
    async def api_probe_agent(agent_id: str) -> Dict[str, Any]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        health = await exe.probe_agent(spec)
        st.save_health([health])
        orchestrator.invalidate_health_cache()
        return health.model_dump(mode="json")

    @app.post("/api/agents/{agent_id}/toggle")
    def api_toggle_agent(
        agent_id: str,
        req: Optional[AgentToggleRequest] = Body(default=None),
    ) -> Dict[str, Any]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        updated = spec.model_copy(deep=True)
        if req is None or req.enabled is None:
            updated.enabled = not updated.enabled
        else:
            updated.enabled = bool(req.enabled)
        saved = reg.upsert_user_agent(updated)
        orchestrator.invalidate_health_cache()
        health = st.get_latest_health().get(saved.id)
        return _enrich_agent(reg, saved, health)

    @app.post("/api/agents/{agent_id}/prefer-desktop")
    async def api_prefer_desktop(
        agent_id: str,
        req: PreferDesktopRequest,
    ) -> Dict[str, Any]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        updated = spec.model_copy(deep=True)
        uia_transports = [
            t for t in updated.transports if t.kind == TransportKind.DESKTOP_UIA
        ]
        if not uia_transports:
            raise HTTPException(
                status_code=400,
                detail=f"Agent '{agent_id}' does not configure a desktop_uia transport.",
            )

        for transport in updated.transports:
            if transport.kind == TransportKind.DESKTOP_UIA:
                transport.priority = 5 if req.prefer_desktop else 40
                if req.prefer_desktop:
                    transport.enabled = True
            else:
                if transport.priority < 10:
                    transport.priority = 10

        saved = reg.upsert_user_agent(updated)
        health = await exe.probe_agent(saved)
        st.save_health([health])
        orchestrator.invalidate_health_cache()
        return _enrich_agent(reg, saved, health)

    @app.post("/api/doctor")
    async def api_doctor() -> Dict[str, Any]:
        health_list = await doctor.run(include_disabled=True)
        orchestrator.invalidate_health_cache()
        summary = doctor.summarize(health_list)
        return {
            "summary": summary,
            "agents": [h.model_dump(mode="json") for h in health_list],
        }

    # --- Sessions CRUD ---

    @app.get("/api/sessions")
    def api_list_sessions(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> List[Dict[str, Any]]:
        return [s.model_dump(mode="json") for s in st.list_sessions(limit=limit)]

    @app.post("/api/sessions", response_model=SessionSummary)
    def api_create_session(
        req: Optional[SessionCreateRequest] = Body(default=None),
    ) -> SessionSummary:
        title = req.title if req else None
        cwd = req.cwd if req else None
        return st.create_session(title=title, cwd=cwd)

    @app.get("/api/sessions/{session_id}", response_model=SessionDetail)
    def api_get_session(session_id: str) -> SessionDetail:
        detail = st.get_session_detail(session_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return detail

    @app.patch("/api/sessions/{session_id}", response_model=SessionSummary)
    def api_update_session(
        session_id: str,
        req: SessionUpdateRequest,
    ) -> SessionSummary:
        updated = st.update_session(session_id, title=req.title, cwd=req.cwd)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return updated

    @app.delete("/api/sessions/{session_id}")
    def api_delete_session(session_id: str) -> Dict[str, Any]:
        deleted = st.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}

    # --- Dispatch, SSE Streaming & Cancel ---

    @app.post("/api/dispatch", response_model=DispatchResult)
    async def api_dispatch(request: TaskRequest) -> DispatchResult:
        if not request.prompt or not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        return await orchestrator.dispatch(request)

    @app.post("/api/dispatch/stream")
    async def api_dispatch_stream(request: TaskRequest) -> StreamingResponse:
        if not request.prompt or not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")

        task_id = f"task-{uuid.uuid4().hex[:10]}"
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        terminal_types = {"dispatch_completed", "dispatch_cancelled", "dispatch_error"}
        seen_terminal = False

        async def _on_event(evt: Dict[str, Any]) -> None:
            nonlocal seen_terminal
            if evt.get("type") in terminal_types:
                seen_terminal = True
            await queue.put(evt)

        async def _runner() -> None:
            try:
                await orchestrator.dispatch(
                    request,
                    on_event=_on_event,
                    task_id=task_id,
                )
            except asyncio.CancelledError:
                if not seen_terminal:
                    await _on_event({"type": "dispatch_cancelled", "task_id": task_id})
            except Exception as exc:
                if not seen_terminal:
                    await _on_event(
                        {
                            "type": "dispatch_error",
                            "task_id": task_id,
                            "error": str(exc),
                        }
                    )
            finally:
                if not seen_terminal:
                    await _on_event(
                        {
                            "type": "dispatch_error",
                            "task_id": task_id,
                            "error": "Dispatch finished without terminal event.",
                        }
                    )

        bg_task = asyncio.create_task(_runner())
        orchestrator.register_task(task_id, bg_task)

        async def _event_generator() -> AsyncIterator[str]:
            try:
                while True:
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue

                    yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    if evt.get("type") in terminal_types:
                        break
            except (asyncio.CancelledError, GeneratorExit):
                # Client disconnected; exit generator cleanly without crashing server
                return

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/dispatch/{task_id}/cancel")
    def api_cancel_dispatch(task_id: str) -> Dict[str, Any]:
        ok = orchestrator.cancel_task(task_id)
        return {"cancelled": ok, "task_id": task_id}

    # --- History ---

    @app.get("/api/history")
    def api_history(
        limit: int = Query(default=30, ge=1, le=200),
    ) -> List[Dict[str, Any]]:
        dispatches = st.list_dispatches(limit=limit)
        return [d.model_dump(mode="json") for d in dispatches]

    @app.get("/api/history/{task_id}", response_model=DispatchResult)
    def api_history_detail(task_id: str) -> DispatchResult:
        dispatch = st.get_dispatch(task_id)
        if dispatch is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return dispatch

    @app.delete("/api/history/{task_id}")
    def api_delete_history(task_id: str) -> Dict[str, Any]:
        deleted = st.delete_dispatch(task_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return {"deleted": True, "task_id": task_id}

    # --- Desktop Window Discovery & 1-Click Binding ---

    @app.get("/api/desktop/windows")
    async def api_list_desktop_windows() -> List[Dict[str, Any]]:
        windows = await list_running_desktop_windows(reg)
        return [w.model_dump(mode="json") for w in windows]

    @app.post("/api/desktop/bind")
    async def api_bind_desktop_window(req: DesktopBindRequest) -> Dict[str, Any]:
        import re as _re

        clean_id = _re.sub(r"[^a-z0-9_-]+", "-", req.id.strip().lower()).strip("-")
        if not clean_id:
            raise HTTPException(status_code=400, detail="Invalid agent id.")

        title_pattern = req.window_title_pattern or f".*{_re.escape(req.process_name)}.*"
        transport = TransportConfig(
            kind=TransportKind.DESKTOP_UIA,
            priority=10,
            enabled=True,
            app_name=req.process_name,
            window_title_pattern=title_pattern,
            exe_paths=[req.exe_path] if req.exe_path else [],
            timeout_seconds=90,
            extra={
                "auto_launch": True,
                "read_reply": True,
                "reply_wait_seconds": 25,
                "launch_args": ["--force-renderer-accessibility"],
            },
        )
        existing = reg.get(clean_id)
        if existing:
            others = [t for t in existing.transports if t.kind != TransportKind.DESKTOP_UIA]
            spec = existing.model_copy(
                update={
                    "name": req.name or existing.name,
                    "enabled": True,
                    "transports": [transport, *others],
                }
            )
        else:
            aliases = list(dict.fromkeys([clean_id, req.name, req.process_name, *req.aliases]))
            spec = AgentSpec(
                id=clean_id,
                name=req.name or req.process_name,
                aliases=[a for a in aliases if a],
                description=f"已绑定的本机桌面端 Agent ({req.process_name})",
                enabled=True,
                capabilities=req.capabilities or ["desktop", "qa", "writing"],
                keywords=req.keywords or [clean_id, req.name, req.process_name],
                priority=25,
                transports=[transport],
            )

        saved = reg.upsert_user_agent(spec)
        orchestrator.invalidate_health_cache()
        health = await exe.probe_agent(saved)
        st.save_health([health])
        return _enrich_agent(reg, saved, health)

    # --- Per-Agent Model Selection & Native Thread History ---

    @app.get("/api/agents/{agent_id}/models")
    async def api_agent_models(agent_id: str) -> Dict[str, Any]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        return await list_agent_models(spec)

    @app.post("/api/agents/{agent_id}/model")
    def api_set_agent_default_model(agent_id: str, body: AgentModelUpdateRequest) -> Dict[str, Any]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        new_model = body.default_model.strip()
        avail = list(spec.available_models)
        if new_model and new_model not in avail:
            avail.insert(0, new_model)
        updated = spec.model_copy(update={"default_model": new_model, "available_models": avail})
        saved = reg.upsert_user_agent(updated)
        health = st.get_latest_health().get(saved.id)
        return _enrich_agent(reg, saved, health)

    @app.get("/api/agents/{agent_id}/threads")
    async def api_agent_threads(
        agent_id: str,
        limit: int = Query(default=20, ge=1, le=60),
    ) -> List[Dict[str, Any]]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        threads = await list_agent_threads(spec, st, limit=limit)
        return [t.model_dump(mode="json") for t in threads]

    @app.post("/api/agents/{agent_id}/focus")
    async def api_focus_desktop_agent(agent_id: str) -> Dict[str, Any]:
        spec = reg.get(agent_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        desktop_t = next((t for t in spec.transports if t.kind == TransportKind.DESKTOP_UIA), None)
        if desktop_t is None:
            raise HTTPException(status_code=400, detail=f"Agent '{agent_id}' has no desktop_uia transport.")
        return await focus_or_launch_desktop_app(spec, desktop_t)

    # --- Workflow Templates ---

    @app.get("/api/templates")
    def api_list_templates() -> List[Dict[str, Any]]:
        return [t.model_dump(mode="json") for t in st.list_templates()]

    @app.post("/api/templates")
    def api_create_template(req: WorkflowTemplateCreateRequest) -> Dict[str, Any]:
        tpl = WorkflowTemplate(
            template_id=f"tpl-{uuid.uuid4().hex[:10]}",
            name=req.name.strip() or "自定义工作流",
            description=req.description.strip(),
            mode=req.mode,
            prompt=req.prompt,
            target_agents=req.target_agents,
            commander_agent=req.commander_agent,
            commander_synthesize=req.commander_synthesize,
            agent_models=req.agent_models,
            is_builtin=False,
        )
        saved = st.save_template(tpl)
        return saved.model_dump(mode="json")

    @app.delete("/api/templates/{template_id}")
    def api_delete_template(template_id: str) -> Dict[str, Any]:
        deleted = st.delete_template(template_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Template '{template_id}' not found.")
        return {"deleted": True, "template_id": template_id}

    # --- Settings & Folder Browser ---

    @app.get("/api/settings")
    def api_list_settings() -> Dict[str, Any]:
        return {"items": [i.model_dump(mode="json") for i in sm.list_settings()]}

    @app.put("/api/settings")
    def api_update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
        items = sm.update_settings(req.values)
        orchestrator.invalidate_health_cache()
        return {"items": [i.model_dump(mode="json") for i in items]}

    @app.get("/api/fs/dirs")
    def api_list_dirs(
        path: Optional[str] = Query(default=None, description="Directory path to browse."),
    ) -> Dict[str, Any]:
        drives = _list_available_drives()
        explicit_path = bool(path and path.strip())

        if explicit_path:
            raw_target = path.strip()  # type: ignore[union-attr]
            if os.name == "nt" and len(raw_target) == 2 and raw_target[1] == ":":
                raw_target = raw_target + "\\"
            try:
                target = Path(raw_target).expanduser().resolve()
            except OSError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid path '{raw_target}': {exc}")
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Directory not found: {raw_target}")
            if target.is_file():
                target = target.parent
        else:
            default_raw = (os.environ.get("OMNI_DEFAULT_CWD") or "").strip()
            candidate = Path(default_raw).expanduser() if default_raw else Path.home()
            try:
                resolved = candidate.resolve()
                target = resolved if resolved.is_dir() else Path.home().resolve()
            except OSError:
                target = Path.home().resolve()

        skip_names = {"system volume information"}
        subdirs: List[Path] = []
        try:
            for entry in target.iterdir():
                name = entry.name
                if not name or name.startswith(".") or name.startswith("$"):
                    continue
                if name.lower() in skip_names:
                    continue
                try:
                    if entry.is_dir():
                        subdirs.append(entry)
                except (PermissionError, OSError):
                    continue
        except (PermissionError, OSError):
            subdirs = []

        subdirs.sort(key=lambda p: p.name.lower())
        capped = subdirs[:150]
        parent_str = str(target.parent) if target.parent != target else None

        return {
            "current": str(target),
            "parent": parent_str,
            "drives": drives,
            "dirs": [{"name": d.name, "path": str(d)} for d in capped],
        }

    return app


app = create_app()
