"""Multi-agent orchestration engine with DAG scheduling, session memory, cancellation, and resilient fallback."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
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
        self._active_tasks: Dict[str, asyncio.Task[Any]] = {}

    def register_task(self, task_id: str, task: asyncio.Task[Any]) -> None:
        """Pre-register an asyncio.Task for cancellation tracking before dispatch begins."""
        self._active_tasks[task_id] = task

    def cancel_task(self, task_id: str) -> bool:
        """Cancel an active in-flight dispatch task by task_id."""
        task = self._active_tasks.get(task_id)
        if task is not None and not task.done():
            task.cancel()
            return True
        return False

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

    def _resolve_effective_cwd(self, request: TaskRequest) -> Optional[str]:
        """Resolve working directory from request.cwd -> session.cwd -> OMNI_DEFAULT_CWD."""
        cwd = (request.cwd or "").strip() or None
        if not cwd and request.session_id:
            try:
                session = self.store.get_session_summary(request.session_id)
                if session and session.cwd:
                    cwd = session.cwd.strip() or None
            except Exception:
                pass
        if not cwd:
            env_cwd = (os.environ.get("OMNI_DEFAULT_CWD") or "").strip()
            cwd = env_cwd or None
        return cwd

    def _build_session_context(self, request: TaskRequest, max_chars: int = 4000) -> str:
        """Build a compact multi-turn session context block from the last 3 turns."""
        if not request.session_id or not request.use_session_context:
            return ""
        try:
            # Fetch recent dispatches in the session and keep the last 3 turns
            dispatches = self.store.list_session_dispatches(request.session_id, limit=50)
        except Exception:
            return ""

        recent = dispatches[-3:]
        if not recent:
            return ""

        per_turn_budget = max(800, (max_chars - 120) // len(recent))
        user_budget = max(250, int(per_turn_budget * 0.35))
        reply_budget = max(450, per_turn_budget - user_budget)

        turn_blocks: List[str] = []
        for idx, item in enumerate(recent, 1):
            user_text = (item.prompt or "").strip()
            if len(user_text) > user_budget:
                user_text = user_text[:user_budget] + "…"

            reply_text = (item.summary or "").strip()
            if not reply_text and item.results:
                reply_text = "\n".join(
                    f"[{r.agent_name}]: {(r.output or r.error or '').strip()}"
                    for r in item.results
                ).strip()
            if len(reply_text) > reply_budget:
                reply_text = reply_text[:reply_budget] + "…"

            turn_blocks.append(f"[Turn {idx}]\nUser: {user_text}\nAssistant: {reply_text}")

        joined = "\n\n".join(turn_blocks)
        if len(joined) > max_chars:
            joined = joined[-max_chars:]
        return f"### 会话历史上下文 (Recent Session Context)\n{joined}"

    async def dispatch(
        self,
        request: TaskRequest,
        health_map: Optional[Dict[str, AgentHealth]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        task_id: Optional[str] = None,
    ) -> DispatchResult:
        """Route and execute a TaskRequest end-to-end, persisting the DispatchResult."""
        started = time.monotonic()
        resolved_task_id = task_id or f"task-{uuid.uuid4().hex[:10]}"
        current_task = asyncio.current_task()
        if current_task is not None:
            self._active_tasks[resolved_task_id] = current_task

        effective_cwd = self._resolve_effective_cwd(request)
        effective_request = request.model_copy(update={"cwd": effective_cwd})
        session_context = self._build_session_context(effective_request)
        route: Optional[RouteDecision] = None

        try:
            await self._emit(
                on_event,
                {
                    "type": "dispatch_started",
                    "task_id": resolved_task_id,
                    "session_id": request.session_id,
                    "prompt": request.prompt,
                    "mode": request.mode.value,
                    "cwd": effective_cwd,
                },
            )

            resolved_health = (
                health_map if health_map is not None else await self.get_health_map()
            )
            if effective_request.mode == ExecutionMode.DELEGATE:
                route = await self._plan_via_commander(
                    task_id=resolved_task_id,
                    request=effective_request,
                    health_map=resolved_health,
                    on_event=on_event,
                )
            else:
                route = await asyncio.to_thread(
                    self.router.route, effective_request, resolved_health
                )

            await self._emit(
                on_event,
                {
                    "type": "route_decided",
                    "task_id": resolved_task_id,
                    "route": route.model_dump(mode="json"),
                },
            )

            results_by_subtask = await self._execute_dag(
                task_id=resolved_task_id,
                request=effective_request,
                route=route,
                health_map=resolved_health,
                session_context=session_context,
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
                task_id=resolved_task_id,
                session_id=request.session_id,
                prompt=request.prompt,
                mode=route.mode,
                route=route,
                results=ordered_results,
                summary=summary,
                success=overall_success,
                duration_ms=duration_ms,
            )

            try:
                self.store.save_dispatch(dispatch_result, auto_title_prompt=request.prompt)
            except Exception:
                pass

            await self._emit(
                on_event,
                {
                    "type": "dispatch_completed",
                    "task_id": resolved_task_id,
                    "session_id": request.session_id,
                    "success": dispatch_result.success,
                    "duration_ms": dispatch_result.duration_ms,
                    "dispatch": dispatch_result.model_dump(mode="json"),
                },
            )

            return dispatch_result

        except asyncio.CancelledError:
            duration_ms = int((time.monotonic() - started) * 1000)
            fallback_route = route or RouteDecision(
                mode=request.mode,
                selected_agents=list(request.target_agents),
                subtasks=[],
                reasoning="Task cancelled before routing completed.",
                router_type="cancelled",
            )
            cancelled_result = DispatchResult(
                task_id=resolved_task_id,
                session_id=request.session_id,
                prompt=request.prompt,
                mode=fallback_route.mode,
                route=fallback_route,
                results=[],
                summary="任务已取消 (Cancelled).",
                success=False,
                duration_ms=duration_ms,
            )
            await self._emit(
                on_event,
                {
                    "type": "dispatch_cancelled",
                    "task_id": resolved_task_id,
                    "session_id": request.session_id,
                    "duration_ms": duration_ms,
                },
            )
            return cancelled_result
        finally:
            existing = self._active_tasks.get(resolved_task_id)
            if existing is current_task or (existing is not None and existing.done()):
                self._active_tasks.pop(resolved_task_id, None)

    async def _execute_dag(
        self,
        task_id: str,
        request: TaskRequest,
        route: RouteDecision,
        health_map: Dict[str, AgentHealth],
        session_context: str,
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
                    session_context=session_context,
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
        session_context: str,
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
    ) -> AgentRunResult:
        thread_id = request.agent_threads.get(subtask.assigned_agent)
        thread_ctx = self._build_agent_thread_context(subtask.assigned_agent, thread_id)
        combined_ctx = "\n\n".join(c for c in (session_context, thread_ctx) if c)

        effective_prompt = self._build_subtask_prompt(
            subtask,
            completed,
            session_context=combined_ctx,
        )
        spec = self.registry.get(subtask.assigned_agent)

        if spec is None:
            missing_result = AgentRunResult(
                agent_id=subtask.assigned_agent,
                agent_name=subtask.assigned_agent,
                subtask_id=subtask.id,
                success=False,
                error=f"Agent '{subtask.assigned_agent}' not found in registry.",
            )
            await self._emit(
                on_event,
                {
                    "type": "subtask_finished",
                    "task_id": task_id,
                    "subtask_id": subtask.id,
                    "agent_id": missing_result.agent_id,
                    "success": False,
                    "duration_ms": 0,
                    "result": missing_result.model_dump(mode="json"),
                },
            )
            return missing_result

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

        async def _on_chunk(piece: str) -> None:
            await self._emit(
                on_event,
                {
                    "type": "subtask_chunk",
                    "task_id": task_id,
                    "subtask_id": subtask.id,
                    "agent_id": spec.id,
                    "chunk": piece,
                },
            )

        primary_result = await self._invoke_agent(
            spec_id=spec.id,
            prompt=effective_prompt,
            cwd=request.cwd,
            timeout=request.timeout_seconds,
            subtask_id=subtask.id,
            model=request.agent_models.get(spec.id),
            thread_id=thread_id,
            on_chunk=_on_chunk if on_event is not None else None,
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
                    "result": primary_result.model_dump(mode="json"),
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

            async def _on_fb_chunk(piece: str, _cid: str = cand.id) -> None:
                await self._emit(
                    on_event,
                    {
                        "type": "subtask_chunk",
                        "task_id": task_id,
                        "subtask_id": subtask.id,
                        "agent_id": _cid,
                        "chunk": piece,
                    },
                )

            attempt = await self._invoke_agent(
                spec_id=cand.id,
                prompt=effective_prompt,
                cwd=request.cwd,
                timeout=request.timeout_seconds,
                subtask_id=subtask.id,
                model=request.agent_models.get(cand.id),
                thread_id=request.agent_threads.get(cand.id),
                on_chunk=_on_fb_chunk if on_event is not None else None,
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
                "result": final_result.model_dump(mode="json"),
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
        model: Optional[str] = None,
        thread_id: Optional[str] = None,
        on_chunk: Optional[Any] = None,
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
            sig = inspect.signature(self.executor.run_agent)
            extra: Dict[str, Any] = {}
            if "model" in sig.parameters:
                extra["model"] = model
            if "thread_id" in sig.parameters:
                extra["thread_id"] = thread_id
            if "on_chunk" in sig.parameters:
                extra["on_chunk"] = on_chunk
            return await self.executor.run_agent(
                spec=spec,
                prompt=prompt,
                cwd=cwd,
                timeout=timeout,
                subtask_id=subtask_id,
                **extra,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return AgentRunResult(
                agent_id=spec.id,
                agent_name=spec.name,
                subtask_id=subtask_id,
                success=False,
                error=f"Unexpected executor error: {exc}",
            )

    def _build_agent_thread_context(
        self,
        agent_id: str,
        thread_id: Optional[str],
    ) -> str:
        """If the user selected a historical Omni-Hub thread for this agent, inject it as continuation context."""
        if not thread_id or not thread_id.startswith("omni:"):
            return ""
        ref_task_id = thread_id.split(":", 1)[1].strip()
        if not ref_task_id:
            return ""
        try:
            prev = self.store.get_dispatch(ref_task_id)
        except Exception:
            return ""
        if prev is None:
            return ""
        matched = [r for r in prev.results if r.agent_id == agent_id]
        prev_out = (matched[0].output if matched else prev.summary) or ""
        if len(prev_out) > 3500:
            prev_out = prev_out[:3500] + "\n...[truncated]"
        return (
            f"### 续接该 Agent 的历史对话 (Thread {ref_task_id})\n"
            f"历史任务: {prev.prompt}\n"
            f"历史回复:\n{prev_out}"
        )

    async def _plan_via_commander(
        self,
        task_id: str,
        request: TaskRequest,
        health_map: Dict[str, AgentHealth],
        on_event: Optional[Callable[[Dict[str, Any]], Any]],
    ) -> RouteDecision:
        """Ask a designated Commander Agent to decompose and assign subtasks to other agents."""
        enabled_agents = self.registry.list_agents(include_disabled=False)
        commander_spec = self.registry.get(request.commander_agent) if request.commander_agent else None
        if commander_spec is None:
            # Default to highest-priority ready/degraded agent
            ranked = self.router.rank_agents(request.prompt, health_map=health_map)
            commander_spec = ranked[0] if ranked else (enabled_agents[0] if enabled_agents else None)

        if commander_spec is None:
            return self.router.route(request, health_map)

        # Determine worker pool (respect explicit target_agents if provided)
        worker_pool: List[Any] = []
        if request.target_agents:
            for tid in request.target_agents:
                sp = self.registry.get(tid)
                if sp and sp.enabled and sp.id not in {w.id for w in worker_pool}:
                    worker_pool.append(sp)
        if not worker_pool:
            worker_pool = [
                a
                for a in enabled_agents
                if a.id != commander_spec.id
                and (
                    not health_map.get(a.id)
                    or health_map[a.id].status != HealthStatus.UNAVAILABLE
                )
            ]
        if not worker_pool:
            worker_pool = [a for a in enabled_agents if a.id != commander_spec.id] or [commander_spec]

        await self._emit(
            on_event,
            {
                "type": "commander_planning",
                "task_id": task_id,
                "commander_id": commander_spec.id,
                "commander_name": commander_spec.name,
                "worker_pool": [w.id for w in worker_pool],
            },
        )

        roster_lines = [
            f"- id: {w.id} | name: {w.name} | capabilities: {', '.join(w.capabilities)} | desc: {w.description}"
            for w in worker_pool
        ]
        planner_prompt = (
            "你现在担任多智能体团队的【总控指挥官 (Commander)】。\n"
            "请根据用户的目标，将任务拆解为 1~4 个清晰的子任务，并分配给下面最合适的执行 Agent。\n"
            "请严格只输出一个 JSON 对象（不要加多余解释），格式如下：\n"
            '{"reasoning": "分配思路说明", "subtasks": [{"id": "st-1", "title": "简短标题", "assigned_agent": "agent_id", "prompt": "发给该Agent的具体指令", "depends_on": []}]}\n\n'
            "可用执行 Agent 列表：\n"
            + "\n".join(roster_lines)
            + f"\n\n用户目标：\n{request.prompt}"
        )

        plan_res = await self._invoke_agent(
            spec_id=commander_spec.id,
            prompt=planner_prompt,
            cwd=request.cwd,
            timeout=min(request.timeout_seconds, 120),
            subtask_id="commander-plan",
            model=request.agent_models.get(commander_spec.id),
            thread_id=request.agent_threads.get(commander_spec.id),
        )

        parsed_subtasks: List[SubTask] = []
        reasoning = f"由总控 @{commander_spec.id} ({commander_spec.name}) 分配任务。"
        valid_ids = {w.id for w in worker_pool} | {commander_spec.id}

        if plan_res.success and plan_res.output:
            raw_text = plan_res.output.strip()
            json_blob = None
            fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw_text)
            if fence:
                json_blob = fence.group(1)
            else:
                brace = re.search(r"\{[\s\S]*\}", raw_text)
                if brace:
                    json_blob = brace.group(0)
            if json_blob:
                try:
                    data = json.loads(json_blob)
                    if isinstance(data.get("reasoning"), str) and data["reasoning"].strip():
                        reasoning = f"[总控 @{commander_spec.id}] {data['reasoning'].strip()}"
                    for idx, item in enumerate(data.get("subtasks") or [], 1):
                        if not isinstance(item, dict):
                            continue
                        assigned = str(item.get("assigned_agent") or "").strip()
                        sp = self.registry.get(assigned)
                        assigned_id = sp.id if (sp and sp.id in valid_ids) else worker_pool[(idx - 1) % len(worker_pool)].id
                        st_prompt = str(item.get("prompt") or "").strip() or request.prompt
                        st_id = str(item.get("id") or f"st-{idx}").strip()
                        deps = [str(d) for d in (item.get("depends_on") or []) if isinstance(d, str)]
                        parsed_subtasks.append(
                            SubTask(
                                id=st_id,
                                title=str(item.get("title") or f"子任务 {idx}").strip(),
                                prompt=st_prompt,
                                assigned_agent=assigned_id,
                                reason=f"由总控 @{commander_spec.id} 分配",
                                depends_on=deps,
                            )
                        )
                except Exception:
                    parsed_subtasks = []

        # Graceful fallback if commander failed or did not emit valid JSON
        if not parsed_subtasks:
            fallback_targets = [w.id for w in worker_pool[:3]]
            reasoning = (
                f"[总控 @{commander_spec.id}] "
                + ("未能输出标准 JSON 计划，已自动降级为并行分配给团队成员。" if plan_res.success else f"总控规划失败 ({plan_res.error})，已自动降级分配。")
            )
            for idx, wid in enumerate(fallback_targets, 1):
                parsed_subtasks.append(
                    SubTask(
                        id=f"st-{idx}",
                        title=f"成员任务 {idx}",
                        prompt=request.prompt,
                        assigned_agent=wid,
                        reason=f"总控 @{commander_spec.id} 降级分配",
                    )
                )

        # Optional final synthesis step by Commander
        if request.commander_synthesize and parsed_subtasks:
            worker_ids = [st.id for st in parsed_subtasks]
            parsed_subtasks.append(
                SubTask(
                    id="st-synth",
                    title="总控验收与汇总",
                    prompt=(
                        f"请作为总控指挥官，基于以上各执行 Agent 的产出结果，针对用户原始目标「{request.prompt}」"
                        "进行验收、整合与最终汇总输出。"
                    ),
                    assigned_agent=commander_spec.id,
                    reason=f"由总控 @{commander_spec.id} 统一汇总各成员结果",
                    depends_on=worker_ids,
                )
            )

        selected = list(dict.fromkeys(st.assigned_agent for st in parsed_subtasks))
        return RouteDecision(
            mode=ExecutionMode.DELEGATE,
            selected_agents=selected,
            subtasks=parsed_subtasks,
            reasoning=reasoning,
            router_type=f"commander:{commander_spec.id}",
        )

    @staticmethod
    def _build_subtask_prompt(
        subtask: SubTask,
        completed: Dict[str, AgentRunResult],
        session_context: str = "",
    ) -> str:
        context_blocks: List[str] = []
        if subtask.depends_on:
            for dep_id in subtask.depends_on:
                dep_res = completed.get(dep_id)
                if dep_res is None:
                    continue
                body = (
                    dep_res.output.strip()
                    if dep_res.success
                    else f"[Failed: {dep_res.error}]"
                )
                if len(body) > 12000:
                    body = body[:12000] + "\n...[truncated]"
                context_blocks.append(
                    f"### Context from `{dep_id}` ({dep_res.agent_name})\n{body}"
                )

        if not session_context and not context_blocks:
            return subtask.prompt

        sections: List[str] = []
        if session_context:
            sections.append(session_context)
        if context_blocks:
            joined_deps = "\n\n".join(context_blocks)
            sections.append(
                "以下是前置步骤的产出结果，请在此基础上继续完成当前任务：\n\n"
                f"{joined_deps}"
            )

        prefix = "\n\n".join(sections)
        return (
            f"{prefix}\n\n"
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
