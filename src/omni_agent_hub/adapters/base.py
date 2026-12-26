"""Base adapter interface and multi-transport executor with automatic fallback."""

from __future__ import annotations

import asyncio
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from ..models import (
    AgentHealth,
    AgentRunResult,
    AgentSpec,
    HealthStatus,
    TransportConfig,
    TransportKind,
    TransportProbe,
)


class AdapterError(Exception):
    """Raised when a transport invocation fails."""

    def __init__(self, message: str, recoverable: bool = True) -> None:
        super().__init__(message)
        self.recoverable = recoverable


class BaseAdapter(ABC):
    """Abstract base class for all agent transport adapters."""

    kind: TransportKind

    @abstractmethod
    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        """Check whether this transport is available and return capability metadata."""

    @abstractmethod
    async def invoke(
        self,
        spec: AgentSpec,
        transport: TransportConfig,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Invoke the agent via this transport.

        Returns:
            A tuple of ``(output_text, raw_metadata)``.
        Raises:
            AdapterError: If invocation fails.
        """


class AdapterExecutor:
    """Dispatches health probes and agent invocations across fallback transport chains."""

    def __init__(self) -> None:
        from .acp_adapter import ACPAdapter
        from .antigravity_adapter import AntigravityHTTPAdapter
        from .cli_adapter import CLIAdapter
        from .desktop_uia_adapter import DesktopUIAAdapter
        from .openai_adapter import OpenAIAPIAdapter

        self._adapters: Dict[TransportKind, BaseAdapter] = {}
        for adapter in (
            CLIAdapter(),
            ACPAdapter(),
            AntigravityHTTPAdapter(),
            OpenAIAPIAdapter(),
            DesktopUIAAdapter(),
        ):
            self.register(adapter)

    def register(self, adapter: BaseAdapter) -> None:
        self._adapters[adapter.kind] = adapter

    def get_adapter(self, kind: TransportKind) -> Optional[BaseAdapter]:
        return self._adapters.get(kind)

    async def probe_agent(self, spec: AgentSpec) -> AgentHealth:
        """Probe every enabled transport for an agent and compute overall health."""
        transports = spec.sorted_transports()
        if not transports:
            return AgentHealth(
                agent_id=spec.id,
                agent_name=spec.name,
                status=HealthStatus.UNAVAILABLE,
                hints=[f"Agent '{spec.name}' has no enabled transports configured."],
            )

        async def _safe_probe(transport: TransportConfig) -> TransportProbe:
            adapter = self._adapters.get(transport.kind)
            if adapter is None:
                return TransportProbe(
                    kind=transport.kind,
                    available=False,
                    message=f"No adapter registered for transport '{transport.kind.value}'.",
                )
            try:
                return await adapter.probe(spec, transport)
            except Exception as exc:  # noqa: BLE001
                return TransportProbe(
                    kind=transport.kind,
                    available=False,
                    message=f"Probe error: {exc}",
                )

        probes = list(await asyncio.gather(*(_safe_probe(t) for t in transports)))

        active_index: Optional[int] = None
        for idx, probe in enumerate(probes):
            if probe.available:
                active_index = idx
                break

        if active_index is None:
            status = HealthStatus.UNAVAILABLE
            active_transport = None
            version = next((p.version for p in probes if p.version), None)
        elif active_index == 0:
            status = HealthStatus.READY
            active_transport = probes[0].kind
            version = probes[0].version
        else:
            status = HealthStatus.DEGRADED
            active_transport = probes[active_index].kind
            version = probes[active_index].version or next(
                (p.version for p in probes if p.version), None
            )

        hints = self._build_hints(spec, transports, probes, status)

        return AgentHealth(
            agent_id=spec.id,
            agent_name=spec.name,
            status=status,
            active_transport=active_transport,
            version=version,
            transports=probes,
            hints=hints,
        )

    async def probe_all(self, specs: List[AgentSpec]) -> List[AgentHealth]:
        """Probe all agent specifications concurrently."""
        if not specs:
            return []
        return list(await asyncio.gather(*(self.probe_agent(spec) for spec in specs)))

    async def run_agent(
        self,
        spec: AgentSpec,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
        subtask_id: Optional[str] = None,
        allow_fallback: bool = True,
        model: Optional[str] = None,
        thread_id: Optional[str] = None,
        on_chunk: Optional[Any] = None,
    ) -> AgentRunResult:
        """Execute a prompt against an agent, automatically falling back across transports."""
        started = time.perf_counter()
        transports = spec.sorted_transports()
        fallback_attempts: List[str] = []

        if not transports:
            return AgentRunResult(
                agent_id=spec.id,
                agent_name=spec.name,
                subtask_id=subtask_id,
                success=False,
                error=f"Agent '{spec.name}' has no enabled transports.",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        last_error = "All transports failed."

        for transport in transports:
            adapter = self._adapters.get(transport.kind)
            if adapter is None:
                msg = f"No adapter registered for '{transport.kind.value}'"
                fallback_attempts.append(f"{transport.kind.value}: {msg}")
                last_error = msg
                if not allow_fallback:
                    break
                continue

            effective_timeout = timeout if timeout is not None else transport.timeout_seconds
            try:
                import inspect as _inspect

                sig = _inspect.signature(adapter.invoke)
                extra_kwargs: Dict[str, Any] = {}
                if "model" in sig.parameters:
                    extra_kwargs["model"] = model
                if "thread_id" in sig.parameters:
                    extra_kwargs["thread_id"] = thread_id
                if "on_chunk" in sig.parameters:
                    extra_kwargs["on_chunk"] = on_chunk

                output, raw_meta = await adapter.invoke(
                    spec=spec,
                    transport=transport,
                    prompt=prompt,
                    cwd=cwd,
                    timeout=effective_timeout,
                    **extra_kwargs,
                )
                return AgentRunResult(
                    agent_id=spec.id,
                    agent_name=spec.name,
                    subtask_id=subtask_id,
                    transport_used=transport.kind,
                    success=True,
                    output=output,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    fallback_attempts=fallback_attempts,
                    raw_metadata=raw_meta,
                )
            except AdapterError as exc:
                last_error = str(exc)
                fallback_attempts.append(f"{transport.kind.value}: {last_error}")
                if not allow_fallback or not exc.recoverable:
                    break
            except asyncio.TimeoutError:
                last_error = f"Timed out after {effective_timeout}s"
                fallback_attempts.append(f"{transport.kind.value}: {last_error}")
                if not allow_fallback:
                    break
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
                fallback_attempts.append(f"{transport.kind.value}: {last_error}")
                if not allow_fallback:
                    break

        return AgentRunResult(
            agent_id=spec.id,
            agent_name=spec.name,
            subtask_id=subtask_id,
            success=False,
            error=last_error,
            duration_ms=int((time.perf_counter() - started) * 1000),
            fallback_attempts=fallback_attempts,
        )

    @staticmethod
    def _build_hints(
        spec: AgentSpec,
        transports: List[TransportConfig],
        probes: List[TransportProbe],
        status: HealthStatus,
    ) -> List[str]:
        if status == HealthStatus.READY:
            return []

        hints: List[str] = []
        for transport, probe in zip(transports, probes):
            if probe.available:
                if transport.kind == TransportKind.DESKTOP_UIA:
                    hints.append(
                        f"当前仅桌面 GUI 回退通道可用；建议配置 API Key 以获得更稳定的无头调用体验。"
                    )
                continue

            if transport.kind == TransportKind.OPENAI_API:
                require_key = transport.extra.get("require_api_key", True) is not False
                if require_key and transport.api_key_env and not os.environ.get(transport.api_key_env):
                    hints.append(
                        f"请设置环境变量 {transport.api_key_env}（或在 ~/.omni-agent-hub/.env 中配置）以启用 {spec.name} API 模式 / Set {transport.api_key_env} to enable API access."
                    )
                elif not require_key:
                    hints.append(
                        f"请确认本地服务 {transport.base_url} 已启动（如运行 `ollama serve`）/ Ensure local server at {transport.base_url} is running."
                    )
            elif transport.kind == TransportKind.ACP:
                cmd = transport.command or spec.id
                hints.append(
                    f"请安装 `{cmd}` 并确保其在 PATH 中，以启用 ACP 协议直连 / Install `{cmd}` and add it to PATH for ACP."
                )
            elif transport.kind == TransportKind.ANTIGRAVITY_HTTP:
                hints.append(
                    "在 Antigravity 环境内运行（自动提供 ANTIGRAVITY_LS_ADDRESS 与 ANTIGRAVITY_CSRF_TOKEN）即可启用本地 HTTP 通道 / Run inside Antigravity to enable local HTTP transport."
                )
            elif transport.kind == TransportKind.CLI:
                cmd = transport.command or spec.id
                hints.append(
                    f"请安装 `{cmd}` CLI 并加入系统 PATH / Install `{cmd}` CLI and ensure it is on PATH."
                )
            elif transport.kind == TransportKind.DESKTOP_UIA:
                app = transport.app_name or spec.name
                hints.append(
                    f"可安装或打开 {app} 桌面端作为回退通道 / Install or launch the {app} desktop app as a fallback."
                )

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_hints: List[str] = []
        for hint in hints:
            if hint not in seen:
                seen.add(hint)
                unique_hints.append(hint)
        return unique_hints
