"""Health diagnostics and update-resilience reporting for configured agents."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .adapters import AdapterExecutor
from .config import AgentRegistry
from .models import AgentHealth, HealthStatus
from .storage import TaskStore


class Doctor:
    """Probes all configured agents, persists snapshots, and summarizes system health."""

    def __init__(
        self,
        registry: AgentRegistry,
        executor: AdapterExecutor,
        store: Optional[TaskStore] = None,
    ) -> None:
        self.registry = registry
        self.executor = executor
        self.store = store

    async def run(self, include_disabled: bool = False) -> List[AgentHealth]:
        """Probe configured agents, persist the snapshot if store is configured, and return results."""
        specs = self.registry.list_agents(include_disabled=include_disabled)
        health_list = await self.executor.probe_all(specs)
        if self.store is not None:
            try:
                self.store.save_health(health_list)
            except Exception:
                pass
        return health_list

    def summarize(self, health_list: List[AgentHealth]) -> Dict[str, Any]:
        """Return counts, actionable recommendations, and update-resilience status."""
        ready = sum(1 for h in health_list if h.status == HealthStatus.READY)
        degraded = sum(1 for h in health_list if h.status == HealthStatus.DEGRADED)
        unavailable = sum(1 for h in health_list if h.status == HealthStatus.UNAVAILABLE)
        unknown = sum(1 for h in health_list if h.status == HealthStatus.UNKNOWN)
        total = len(health_list)

        recommendations: List[str] = []
        if total == 0:
            recommendations.append("No agents are enabled in the registry. Check agents.yaml.")
        elif ready == 0 and degraded == 0:
            recommendations.append(
                "No agents are currently ready. Install a local CLI (e.g. codex, agy, opencode) "
                "or configure an API key (e.g. ARK_API_KEY, DEEPSEEK_API_KEY)."
            )

        multi_transport_agents: List[str] = []
        single_transport_agents: List[str] = []
        redundant_ready_agents: List[str] = []

        for h in health_list:
            spec = self.registry.get(h.agent_id)
            enabled_transports = spec.sorted_transports() if spec else []
            if len(enabled_transports) >= 2:
                multi_transport_agents.append(h.agent_id)
            else:
                single_transport_agents.append(h.agent_id)

            avail_transports = [t for t in h.transports if t.available]
            if len(avail_transports) >= 2:
                redundant_ready_agents.append(h.agent_id)

            if h.status in (HealthStatus.UNAVAILABLE, HealthStatus.DEGRADED):
                if h.hints:
                    recommendations.append(f"{h.agent_name} ({h.agent_id}): {h.hints[0]}")
                else:
                    recommendations.append(
                        f"{h.agent_name} ({h.agent_id}) is {h.status.value}; verify its CLI/API configuration."
                    )

        if ready >= 2 and redundant_ready_agents:
            resilience_level = "high"
            resilience_note = (
                f"{ready} ready agent(s) with multi-transport fallback verified on: "
                f"{', '.join(redundant_ready_agents)}."
            )
        elif ready >= 2 or (ready >= 1 and multi_transport_agents):
            resilience_level = "medium"
            resilience_note = (
                f"{ready} ready agent(s); cross-agent fallback is active and "
                f"{len(multi_transport_agents)} agent(s) define multi-transport chains."
            )
        else:
            resilience_level = "low"
            resilience_note = (
                "Limited redundancy: enable at least 2 healthy agents or configure fallback transports."
            )

        return {
            "counts": {
                "ready": ready,
                "degraded": degraded,
                "unavailable": unavailable,
                "unknown": unknown,
                "total": total,
            },
            "ready": ready,
            "degraded": degraded,
            "unavailable": unavailable,
            "unknown": unknown,
            "total": total,
            "recommendations": recommendations,
            "update_resilience": {
                "level": resilience_level,
                "note": resilience_note,
                "multi_transport_agents": multi_transport_agents,
                "single_transport_agents": single_transport_agents,
                "redundant_ready_agents": redundant_ready_agents,
            },
        }
