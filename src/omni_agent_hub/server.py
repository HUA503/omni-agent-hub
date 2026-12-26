"""FastAPI server & REST API for Omni Agent Hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from . import __version__
from .adapters import AdapterExecutor
from .config import AgentRegistry
from .doctor import Doctor
from .models import (
    AgentHealth,
    AgentSpec,
    DispatchResult,
    HealthStatus,
    TaskRequest,
)
from .orchestrator import Orchestrator
from .storage import TaskStore

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    registry: Optional[AgentRegistry] = None,
    executor: Optional[AdapterExecutor] = None,
    store: Optional[TaskStore] = None,
) -> FastAPI:
    """Create and configure the Omni Agent Hub FastAPI application."""
    reg = registry or AgentRegistry()
    exe = executor or AdapterExecutor()
    st = store or TaskStore()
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
    app.state.doctor = doctor
    app.state.orchestrator = orchestrator

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Web UI asset index.html not found.")
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def api_health() -> Dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/agents")
    async def api_list_agents(
        probe: bool = Query(default=False, description="Run live doctor probe before returning."),
        include_disabled: bool = Query(default=False, description="Include disabled agents."),
    ) -> List[Dict[str, Any]]:
        specs = reg.list_agents(include_disabled=include_disabled)
        if probe:
            probed = await doctor.run()
            health_map: Dict[str, AgentHealth] = {h.agent_id: h for h in probed}
        else:
            health_map = st.get_latest_health()

        items: List[Dict[str, Any]] = []
        for spec in specs:
            health = health_map.get(spec.id) or AgentHealth(
                agent_id=spec.id,
                agent_name=spec.name,
                status=HealthStatus.UNKNOWN,
            )
            payload = spec.model_dump(mode="json")
            payload["health"] = health.model_dump(mode="json")
            items.append(payload)
        return items

    @app.post("/api/agents")
    def api_upsert_agent(spec: AgentSpec) -> Dict[str, Any]:
        saved = reg.upsert_user_agent(spec)
        return saved.model_dump(mode="json")

    @app.delete("/api/agents/{agent_id}")
    def api_delete_agent(agent_id: str) -> Dict[str, Any]:
        deleted = reg.delete_user_agent(agent_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
        return {"deleted": True, "agent_id": agent_id}

    @app.post("/api/doctor")
    async def api_doctor() -> Dict[str, Any]:
        health_list = await doctor.run()
        summary = doctor.summarize(health_list)
        return {
            "summary": summary,
            "agents": [h.model_dump(mode="json") for h in health_list],
        }

    @app.post("/api/dispatch", response_model=DispatchResult)
    async def api_dispatch(request: TaskRequest) -> DispatchResult:
        if not request.prompt or not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        return await orchestrator.dispatch(request)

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

    return app


app = create_app()
