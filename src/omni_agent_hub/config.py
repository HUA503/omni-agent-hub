"""Configuration, declarative agent registry, and Web settings manager."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

from .models import AgentSpec, SettingItem


DEFAULT_CONFIG_DIR = Path.home() / ".omni-agent-hub"
DEFAULT_USER_AGENTS_FILE = DEFAULT_CONFIG_DIR / "agents.yaml"
DEFAULT_USER_ENV_FILE = DEFAULT_CONFIG_DIR / ".env"
DEFAULT_DB_PATH = DEFAULT_CONFIG_DIR / "history.db"
BUILTIN_AGENTS_FILE = Path(__file__).parent / "default_agents.yaml"


KNOWN_SETTINGS_SCHEMA: List[Tuple[str, str, str, bool]] = [
    ("ARK_API_KEY", "豆包 / 火山方舟 API Key", "配置后豆包优先使用高速无头 API，不受桌面窗口焦点影响", True),
    ("DOUBAO_MODEL", "豆包模型名称 / Endpoint ID", "例如 doubao-1-5-pro-32k-250115 或火山推理接入点 ep-xxxx", False),
    ("DEEPSEEK_API_KEY", "DeepSeek API Key", "配置后自动激活 DeepSeek 智能体", True),
    ("KIMI_API_KEY", "Kimi (Moonshot) API Key", "用于 Kimi OpenAI 兼容接口", True),
    ("OPENAI_API_KEY", "OpenAI API Key", "用于 OpenAI 云端接口或兼容服务", True),
    ("OMNI_ROUTER_API_KEY", "LLM 智能路由器 API Key", "可选：启用大模型自动任务拆解与路由（未设置则使用毫秒级本地启发式路由）", True),
    ("OMNI_ROUTER_BASE_URL", "LLM 智能路由器 Base URL", "默认 https://api.openai.com/v1，也可填火山方舟或 DeepSeek 地址", False),
    ("OMNI_ROUTER_MODEL", "LLM 智能路由器模型", "默认 gpt-4o-mini", False),
    ("OMNI_DEFAULT_CWD", "默认工作目录 (Default CWD)", "本地编程 Agent（Codex / OpenCode 等）默认执行目录", False),
]


def load_env_file(env_path: Optional[Path] = None, override: bool = False) -> None:
    """Lightweight .env loader without external dependencies."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", DEFAULT_USER_ENV_FILE]
    for candidate in candidates:
        if candidate and candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and (override or key not in os.environ):
                    os.environ[key] = value


def _mask_secret(val: str) -> str:
    if not val:
        return ""
    if len(val) <= 8:
        return "*" * len(val)
    return f"{val[:4]}{'*' * min(12, len(val) - 8)}{val[-4:]}"


class SettingsManager:
    """Reads and persists Web-configurable environment settings to ~/.omni-agent-hub/.env."""

    def __init__(self, env_path: Path = DEFAULT_USER_ENV_FILE) -> None:
        self.env_path = Path(env_path)
        load_env_file(self.env_path, override=False)

    def _read_file_kv(self) -> Dict[str, str]:
        data: Dict[str, str] = {}
        if not self.env_path.is_file():
            return data
        for raw_line in self.env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip().strip('"').strip("'")
        return data

    def list_settings(self) -> List[SettingItem]:
        file_kv = self._read_file_kv()
        items: List[SettingItem] = []
        for key, label, desc, is_secret in KNOWN_SETTINGS_SCHEMA:
            val = os.environ.get(key) or file_kv.get(key, "")
            is_set = bool(val)
            preview = _mask_secret(val) if is_secret else val
            items.append(
                SettingItem(
                    key=key,
                    label=label,
                    description=desc,
                    is_secret=is_secret,
                    is_set=is_set,
                    value_preview=preview,
                )
            )
        return items

    def update_settings(self, updates: Dict[str, Optional[str]]) -> List[SettingItem]:
        current = self._read_file_kv()
        for raw_key, raw_val in updates.items():
            key = raw_key.strip()
            if not key:
                continue
            if raw_val is None or raw_val.strip() == "":
                current.pop(key, None)
                os.environ.pop(key, None)
            else:
                clean_val = raw_val.strip()
                current[key] = clean_val
                os.environ[key] = clean_val

        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Managed by Omni Agent Hub Web Console"]
        for k, v in current.items():
            escaped = v.replace('"', '\\"')
            lines.append(f'{k}="{escaped}"')
        self.env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.list_settings()


class AgentRegistry:
    """Manages built-in + user-defined agents with hot-reload & persistence."""

    def __init__(
        self,
        builtin_path: Path = BUILTIN_AGENTS_FILE,
        user_path: Path = DEFAULT_USER_AGENTS_FILE,
    ) -> None:
        self.builtin_path = builtin_path
        self.user_path = user_path
        self._agents: Dict[str, AgentSpec] = {}
        self._builtin_ids: Set[str] = set()
        self._user_ids: Set[str] = set()
        self.reload()

    def reload(self) -> None:
        load_env_file()
        merged: Dict[str, AgentSpec] = {}
        builtin_ids: Set[str] = set()
        user_ids: Set[str] = set()

        if self.builtin_path.is_file():
            for spec in self._read_yaml(self.builtin_path):
                merged[spec.id] = spec
                builtin_ids.add(spec.id)

        if self.user_path.is_file():
            for spec in self._read_yaml(self.user_path):
                merged[spec.id] = spec
                user_ids.add(spec.id)

        self._agents = merged
        self._builtin_ids = builtin_ids
        self._user_ids = user_ids

    @staticmethod
    def _read_yaml(path: Path) -> List[AgentSpec]:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items = raw.get("agents", []) if isinstance(raw, dict) else []
        return [AgentSpec.model_validate(item) for item in items]

    def is_builtin(self, agent_id: str) -> bool:
        return agent_id in self._builtin_ids

    def has_user_override(self, agent_id: str) -> bool:
        return agent_id in self._user_ids

    def list_agents(self, include_disabled: bool = False) -> List[AgentSpec]:
        agents = list(self._agents.values())
        if not include_disabled:
            agents = [a for a in agents if a.enabled]
        return sorted(agents, key=lambda a: (a.priority, a.id))

    def get(self, identifier: str) -> Optional[AgentSpec]:
        key = identifier.strip().lower()
        if key in self._agents:
            return self._agents[key]
        for spec in self._agents.values():
            if spec.name.lower() == key or any(alias.lower() == key for alias in spec.aliases):
                return spec
        return None

    def upsert_user_agent(self, spec: AgentSpec) -> AgentSpec:
        self._agents[spec.id] = spec
        self._user_ids.add(spec.id)
        self._save_user_override(spec)
        return spec

    def delete_user_agent(self, agent_id: str) -> bool:
        if agent_id not in self._agents:
            return False
        user_specs = self._read_yaml(self.user_path) if self.user_path.is_file() else []
        remaining = [s for s in user_specs if s.id != agent_id]
        self._write_user_yaml(remaining)
        self.reload()
        return True

    def _save_user_override(self, spec: AgentSpec) -> None:
        existing = self._read_yaml(self.user_path) if self.user_path.is_file() else []
        by_id = {s.id: s for s in existing}
        by_id[spec.id] = spec
        self._write_user_yaml(list(by_id.values()))

    def _write_user_yaml(self, specs: List[AgentSpec]) -> None:
        self.user_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"agents": [s.model_dump(mode="json") for s in specs]}
        self.user_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
