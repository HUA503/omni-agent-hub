"""Configuration & declarative agent registry loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .models import AgentSpec


DEFAULT_CONFIG_DIR = Path.home() / ".omni-agent-hub"
DEFAULT_USER_AGENTS_FILE = DEFAULT_CONFIG_DIR / "agents.yaml"
DEFAULT_DB_PATH = DEFAULT_CONFIG_DIR / "history.db"
BUILTIN_AGENTS_FILE = Path(__file__).parent / "default_agents.yaml"


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Lightweight .env loader without external dependencies."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", DEFAULT_CONFIG_DIR / ".env"]
    for candidate in candidates:
        if candidate and candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value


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
        self.reload()

    def reload(self) -> None:
        load_env_file()
        merged: Dict[str, AgentSpec] = {}

        if self.builtin_path.is_file():
            for spec in self._read_yaml(self.builtin_path):
                merged[spec.id] = spec

        if self.user_path.is_file():
            for spec in self._read_yaml(self.user_path):
                merged[spec.id] = spec

        self._agents = merged

    @staticmethod
    def _read_yaml(path: Path) -> List[AgentSpec]:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items = raw.get("agents", []) if isinstance(raw, dict) else []
        return [AgentSpec.model_validate(item) for item in items]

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
