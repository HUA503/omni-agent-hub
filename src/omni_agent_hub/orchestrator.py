"""Multi-agent orchestration engine with DAG scheduling, context injection, and resilient fallback."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from .adapters import AdapterExecutor
from .config import AgentRegistry
from .models import (
    AgentHealth,
    AgentRunResult,
    DispatchResult,
    ExecutionMode,
    HealthStatus,
    RouteDecision,
    SubTask,
    TaskRequest,
)
from .router import TaskRouter
from .storage import TaskStore


class Orchestrator:
    """Coordinates routing, parallel/sequential DAG execution, fallback re-routing, and persistence."""

    def __init__(
        self,
        registry: Optional[AgentRegistry] = None,
        executor: Optional[AdapterExecutor] = None,
        store: Optional[TaskStore] = None,
        router: Optional[TaskRouter] = None,
        health_ttl_seconds: float = 60.0,
    ) -> None:
        self.registry = registry or AgentRegistry()
        self.executor = executor or AdapterExecutor()
        self.store = store or TaskStore()
        self.router = router or TaskRouter(self.registry)
        self.health_ttl_seconds = health_ttl_seconds

        self._health_cache: Dict[str, AgentHealth] = {}
        self._health_cache_ts: float = 0.0
        self._health_lock = asyncio.Lock()

    async def get_health_map(self, force_refresh: bool = False) -> Dict[str, AgentHealth]:
        """Return cached agent health map or run a fresh probe_all when cache is expired."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._health_cache
            and (now - self._health_cache_ts) < self.health_ttl_seconds
        ):
            return dict(self._health_cache)

        async with self._health_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._health_cache
                and (now - self._health_cache_ts) < self.health_ttl_seconds
            ):
                return dict(self._health_cache)

            specs = self.registry.list_agents(include_disabled=False)
            health_list = await self.executor.probe_all(specs)
            self._health_cache = {h.agent_id: h for h in health_list}
            self._health_cache_ts = time.monotonic()
            try:
                self.store.save_health(health_list)
            except Exception:
                pass
            return dict(self._health_cache)

    def invalidate_health_cache(self) -> None:
        self._health_cache_ts = 0.0

    async def dispatch(
        self,
        request: TaskRequest,
        health_map: Optional[Dict[str, AgentHealth]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> DispatchResult:
        """Route and execute a TaskRequest end-to-end, persisting the DispatchResult."""
        started = time.monotonic()
        task_id = f"task-{uuid.uuid4().hex[:10]}"

        await self._emit(
            on_event,
            {
                "type": "dispatch_started",
                "task_id": task_id,
                "prompt": request.prompt,
                "mode": request.mode.value,
            },
        )

        resolved_health = health_map if health_map is not None else await self.get_health_map()
        route = await asyncio.to_thread(self.router.route, request, resolved_health)

        await self._emit(
            on_event,
            {
                "type": "route_decided",
                "task_id": task_id,
                "route": route.model_dump(mode="json"),
            },
        )

        results_by_subtask = await self._execute_dag(
            task_id=task_id,
            request=request,
            route=route,
            health_map=resolved_health,
            on_event=on_event,
        )

        ordered_results: List[AgentRunResult] = [
            results_by_subtask[st.id]
            for st in route.subtasks
            if st.id in results_by_subtask
        ]

        if not ordered_results:
            overall_success = False
        elif route.mode == ExecutionMode.BROADCAST:
            overall_success = any(r.success for r in ordered_results)
        else:
            overall_success = all(r.success for r in ordered_results)

        summary = self._synthesize_summary(route, ordered_results)
        duration_ms = int((time.monotonic() - started) * 1000)

        dispatch_result = DispatchResult(
            task_id=task_id,
            prompt=request.prompt,
            mode=route.mode,
            route=route,
            results=ordered_results,
            summary=summary,
            success=overall_success,
            duration_ms=duration_ms,
        )

        try:
            self.store.save_dispatch(dispatch_result)
        except Exception:
            pass

        await self._emit(
            on_event,
            {
                "type": "dispatch_completed",
                "task_id": task_id,
                "success": dispatch_result.success,
                "duration_ms": dispatch_result.duration_ms,
            },
        )

        return dispatch_result

    async def _execute_dag(
        self,
        task_id: str,
        request: TaskRequest,
        route: RouteDecision,
        health_map: Dict[str, AgentHealth],
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
    ) -> Dict[str, AgentRunResult]:
        pending: Dict[str, SubTask] = {st.id: st for st in route.subtasks}
        completed: Dict[str, AgentRunResult] = {}

        while pending:
            ready = [
                st
                for st in pending.values()
                if all(dep not in pending for dep in st.depends_on)
            ]
            if not ready:
                # Cycle safeguard: run all remaining subtasks in parallel
                ready = list(pending.values())

            coros = [
                self._run_subtask_with_fallback(
                    task_id=task_id,
                    subtask=st,
                    request=request,
                    completed=completed,
                    health_map=health_map,
                    on_event=on_event,
                )
                for st in ready
            ]
            wave_results = await asyncio.gather(*coros)
            for st, res in zip(ready, wave_results):
                completed[st.id] = res
                pending.pop(st.id, None)

        return completed

    async def _run_subtask_with_fallback(
        self,
        task_id: str,
        subtask: SubTask,
        request: TaskRequest,
        completed: Dict[str, AgentRunResult],
        health_map: Dict[str, AgentHealth],
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
    ) -> AgentRunResult:
        effective_prompt = self._build_subtask_prompt(subtask, completed)
        spec = self.registry.get(subtask.assigned_agent)

        if spec is None:
            return AgentRunResult(
                agent_id=subtask.assigned_agent,
                agent_name=subtask.assigned_agent,
                subtask_id=subtask.id,
                success=False,
                error=f"Agent '{subtask.assigned_agent}' not found in registry.",
            )

        await self._emit(
            on_event,
            {
                "type": "subtask_started",
                "task_id": task_id,
                "subtask_id": subtask.id,
                "title": subtask.title,
                "agent_id": spec.id,
                "agent_name": spec.name,
            },
        )

        primary_result = await self._invoke_agent(
            spec_id=spec.id,
            prompt=effective_prompt,
            cwd=request.cwd,
            timeout=request.timeout_seconds,
            subtask_id=subtask.id,
        )

        if primary_result.success or not request.allow_fallback:
            await self._emit(
                on_event,
                {
                    "type": "subtask_finished",
                    "task_id": task_id,
                    "subtask_id": subtask.id,
                    "agent_id": primary_result.agent_id,
                    "success": primary_result.success,
                    "duration_ms": primary_result.duration_ms,
                },
            )
            return primary_result

        # Resilient fallback re-routing
        tried: Set[str] = {spec.id}
        fallback_log: List[str] = list(primary_result.fallback_attempts)
        fallback_log.append(
            f"primary:{spec.id} failed ({primary_result.error or 'unknown error'})"
        )

        ranked_fallbacks = self.router.rank_agents(
            subtask.prompt,
            health_map=health_map,
            exclude=tried,
        )
        # Prefer healthy/degraded/unknown agents over unavailable ones
        candidates = [
            cand
            for cand in ranked_fallbacks
            if not health_map.get(cand.id)
            or health_map[cand.id].status != HealthStatus.UNAVAILABLE
        ]

        final_result = primary_result
        for cand in candidates[:2]:
            tried.add(cand.id)
            await self._emit(
                on_event,
                {
                    "type": "subtask_fallback",
                    "task_id": task_id,
                    "subtask_id": subtask.id,
                    "from_agent": final_result.agent_id,
                    "to_agent": cand.id,
                    "reason": final_result.error or "agent execution failed",
                },
            )

            attempt = await self._invoke_agent(
                spec_id=cand.id,
                prompt=effective_prompt,
                cwd=request.cwd,
                timeout=request.timeout_seconds,
                subtask_id=subtask.id,
            )
            fallback_log.extend(attempt.fallback_attempts)

            if attempt.success:
                fallback_log.append(f"fallback:{cand.id} succeeded")
                attempt.fallback_attempts = fallback_log
                final_result = attempt
                break

            fallback_log.append(
                f"fallback:{cand.id} failed ({attempt.error or 'unknown error'})"
            )
            final_result = attempt

        final_result.fallback_attempts = fallback_log
        await self._emit(
            on_event,
            {
                "type": "subtask_finished",
                "task_id": task_id,
                "subtask_id": subtask.id,
                "agent_id": final_result.agent_id,
                "success": final_result.success,
                "duration_ms": final_result.duration_ms,
                "fallback_attempts": final_result.fallback_attempts,
            },
        )
        return final_result

    async def _invoke_agent(
        self,
        spec_id: str,
        prompt: str,
        cwd: Optional[str],
        timeout: Optional[int],
        subtask_id: Optional[str],
    ) -> AgentRunResult:
        spec = self.registry.get(spec_id)
        if spec is None:
            return AgentRunResult(
                agent_id=spec_id,
                agent_name=spec_id,
                subtask_id=subtask_id,
                success=False,
                error=f"Agent '{spec_id}' not found in registry.",
            )
        try:
            return await self.executor.run_agent(
                spec=spec,
                prompt=prompt,
                cwd=cwd,
                timeout=timeout,
                subtask_id=subtask_id,
            )
        except Exception as exc:
            return AgentRunResult(
                agent_id=spec.id,
                agent_name=spec.name,
                subtask_id=subtask_id,
                success=False,
                error=f"Unexpected executor error: {exc}",
            )

    @staticmethod
    def _build_subtask_prompt(
        subtask: SubTask,
        completed: Dict[str, AgentRunResult],
    ) -> str:
        if not subtask.depends_on:
            return subtask.prompt

        context_blocks: List[str] = []
        for dep_id in subtask.depends_on:
            dep_res = completed.get(dep_id)
            if dep_res is None:
                continue
            body = dep_res.output.strip() if dep_res.success else f"[Failed: {dep_res.error}]"
            if len(body) > 12000:
                body = body[:12000] + "\n...[truncated]"
            context_blocks.append(
                f"### Context from `{dep_id}` ({dep_res.agent_name})\n{body}"
            )

        if not context_blocks:
            return subtask.prompt

        joined = "\n\n".join(context_blocks)
        return (
            "以下是前置步骤的产出结果，请在此基础上继续完成当前任务：\n\n"
            f"{joined}\n\n"
            "---\n"
            f"### 当前任务 ({subtask.title})\n"
            f"{subtask.prompt}"
        )

    @staticmethod
    def _synthesize_summary(
        route: RouteDecision,
        results: Sequence[AgentRunResult],
    ) -> str:
        if not results:
            return "No subtasks were executed."

        subtask_map = {st.id: st for st in route.subtasks}

        if len(results) == 1:
            res = results[0]
            if res.success:
                note = ""
                if res.fallback_attempts:
                    note = f"\n\n> Fallback trace: {' -> '.join(res.fallback_attempts)}"
                return f"{res.output.strip()}{note}".strip()
            return (
                f"**{res.agent_name} (`{res.agent_id}`) failed:** "
                f"{res.error or 'Unknown error'}"
            )

        sections: List[str] = []
        succeeded = sum(1 for r in results if r.success)
        sections.append(
            f"## Multi-Agent Summary ({succeeded}/{len(results)} succeeded, mode: `{route.mode.value}`)"
        )

        for res in results:
            st = subtask_map.get(res.subtask_id or "")
            title = st.title if st else (res.subtask_id or res.agent_id)
            status_tag = "OK" if res.success else "FAILED"
            transport = res.transport_used.value if res.transport_used else "n/a"
            header = (
                f"### [{status_tag}] {title} — {res.agent_name} "
                f"(`{res.agent_id}`, transport: `{transport}`, {res.duration_ms}ms)"
            )
            body = res.output.strip() if res.success else f"Error: {res.error or 'Unknown error'}"
            if res.fallback_attempts:
                body += f"\n\n> Fallback trace: {' -> '.join(res.fallback_attempts)}"
            sections.append(f"{header}\n\n{body}")

        return "\n\n".join(sections)

    @staticmethod
    async def _emit(
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
        event: Dict[str, Any],
    ) -> None:
        if on_event is None:
            return
        try:
            res = on_event(event)
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass
