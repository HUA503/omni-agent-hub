"""Shared Pydantic data models for Omni Agent Hub."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TransportKind(str, Enum):
    ACP = "acp"
    ANTIGRAVITY_HTTP = "antigravity_http"
    CLI = "cli"
    OPENAI_API = "openai_api"
    DESKTOP_UIA = "desktop_uia"


class ExecutionMode(str, Enum):
    AUTO = "auto"
    DIRECT = "direct"
    BROADCAST = "broadcast"
    PIPELINE = "pipeline"
    DELEGATE = "delegate"


class HealthStatus(str, Enum):
    READY = "ready"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class TransportConfig(BaseModel):
    """Configuration for a single invocation channel of an agent."""

    kind: TransportKind
    priority: int = 10
    enabled: bool = True

    # CLI / ACP fields
    command: Optional[str] = None
    fallback_commands: List[str] = Field(default_factory=list)
    args: List[str] = Field(default_factory=list)
    subcommand: Optional[str] = None
    prompt_mode: str = "stdin"  # "stdin" | "arg" | "flag"
    prompt_flag: Optional[str] = None
    version_args: List[str] = Field(default_factory=lambda: ["--version"])
    help_args: List[str] = Field(default_factory=lambda: ["--help"])
    optional_flags: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Map of capability token (searched in --help) -> CLI flags to inject if supported.",
    )
    json_output_flag: Optional[str] = None
    output_file_flag: Optional[str] = None
    cwd_flag: Optional[str] = None
    model_flag: Optional[str] = None
    resume_subcommand: Optional[str] = None
    session_flag: Optional[str] = None
    timeout_seconds: int = 180

    # HTTP / OpenAI-compatible API fields
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    model: Optional[str] = None
    model_env: Optional[str] = None
    headers: Dict[str, str] = Field(default_factory=dict)

    # Desktop UI Automation / Web fields
    app_name: Optional[str] = None
    exe_paths: List[str] = Field(default_factory=list)
    window_title_pattern: Optional[str] = None
    web_url: Optional[str] = None

    # Arbitrary adapter-specific options
    extra: Dict[str, Any] = Field(default_factory=dict)


class AgentSpec(BaseModel):
    """Declarative specification of an agent and its fallback transports."""

    id: str
    name: str
    aliases: List[str] = Field(default_factory=list)
    description: str = ""
    enabled: bool = True
    capabilities: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    available_models: List[str] = Field(default_factory=list)
    default_model: Optional[str] = None
    priority: int = 50
    transports: List[TransportConfig] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def sorted_transports(self) -> List[TransportConfig]:
        return sorted(
            [t for t in self.transports if t.enabled],
            key=lambda t: t.priority,
        )


class TransportProbe(BaseModel):
    kind: TransportKind
    available: bool
    version: Optional[str] = None
    resolved_target: Optional[str] = None
    detected_flags: List[str] = Field(default_factory=list)
    message: str = ""


class AgentHealth(BaseModel):
    agent_id: str
    agent_name: str
    status: HealthStatus = HealthStatus.UNKNOWN
    active_transport: Optional[TransportKind] = None
    version: Optional[str] = None
    transports: List[TransportProbe] = Field(default_factory=list)
    hints: List[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=utc_now_iso)


class TaskRequest(BaseModel):
    prompt: str
    mode: ExecutionMode = ExecutionMode.AUTO
    target_agents: List[str] = Field(default_factory=list)
    commander_agent: Optional[str] = None
    commander_synthesize: bool = True
    agent_models: Dict[str, str] = Field(default_factory=dict)
    agent_threads: Dict[str, str] = Field(default_factory=dict)
    session_id: Optional[str] = None
    use_session_context: bool = True
    cwd: Optional[str] = None
    timeout_seconds: int = 180
    allow_fallback: bool = True
    decompose: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SubTask(BaseModel):
    id: str
    title: str
    prompt: str
    assigned_agent: str
    reason: str = ""
    depends_on: List[str] = Field(default_factory=list)


class RouteDecision(BaseModel):
    mode: ExecutionMode
    selected_agents: List[str] = Field(default_factory=list)
    subtasks: List[SubTask] = Field(default_factory=list)
    reasoning: str = ""
    router_type: str = "heuristic"  # "heuristic" | "mention" | "llm"


class AgentRunResult(BaseModel):
    agent_id: str
    agent_name: str
    subtask_id: Optional[str] = None
    transport_used: Optional[TransportKind] = None
    success: bool
    output: str = ""
    error: Optional[str] = None
    duration_ms: int = 0
    fallback_attempts: List[str] = Field(default_factory=list)
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)


class DispatchResult(BaseModel):
    task_id: str
    session_id: Optional[str] = None
    prompt: str
    mode: ExecutionMode
    route: RouteDecision
    results: List[AgentRunResult] = Field(default_factory=list)
    summary: str = ""
    success: bool = False
    created_at: str = Field(default_factory=utc_now_iso)
    duration_ms: int = 0


class SessionSummary(BaseModel):
    session_id: str
    title: str
    cwd: Optional[str] = None
    task_count: int = 0
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class SessionCreateRequest(BaseModel):
    title: Optional[str] = None
    cwd: Optional[str] = None


class SessionUpdateRequest(BaseModel):
    title: Optional[str] = None
    cwd: Optional[str] = None


class SessionDetail(BaseModel):
    session: SessionSummary
    dispatches: List[DispatchResult] = Field(default_factory=list)


class SettingItem(BaseModel):
    key: str
    label: str
    description: str = ""
    is_secret: bool = False
    is_set: bool = False
    value_preview: str = ""


class SettingsUpdateRequest(BaseModel):
    values: Dict[str, Optional[str]] = Field(default_factory=dict)


class AgentThread(BaseModel):
    """A native or Omni-Hub historical conversation belonging to a specific agent."""

    thread_id: str
    title: str
    source: str = "omni_hub"  # "codex_native" | "antigravity_native" | "opencode_native" | "omni_hub"
    updated_at: Optional[str] = None
    cwd: Optional[str] = None
    resumable: bool = True
    preview: str = ""


class DesktopWindowInfo(BaseModel):
    """A currently open Windows desktop application window."""

    pid: int
    process_name: str
    window_title: str
    exe_path: Optional[str] = None
    bound_agent_id: Optional[str] = None
    is_ai_candidate: bool = False


class DesktopBindRequest(BaseModel):
    id: str
    name: str
    process_name: str
    window_title_pattern: Optional[str] = None
    exe_path: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)


class WorkflowTemplate(BaseModel):
    """Reusable multi-agent workflow / prompt preset."""

    template_id: str
    name: str
    description: str = ""
    mode: ExecutionMode = ExecutionMode.AUTO
    prompt: str
    target_agents: List[str] = Field(default_factory=list)
    commander_agent: Optional[str] = None
    commander_synthesize: bool = True
    agent_models: Dict[str, str] = Field(default_factory=dict)
    is_builtin: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class WorkflowTemplateCreateRequest(BaseModel):
    name: str
    description: str = ""
    mode: ExecutionMode = ExecutionMode.AUTO
    prompt: str
    target_agents: List[str] = Field(default_factory=list)
    commander_agent: Optional[str] = None
    commander_synthesize: bool = True
    agent_models: Dict[str, str] = Field(default_factory=dict)


