"""Intelligent task router supporting @mentions, multi-mode dispatch, LLM & heuristic decomposition."""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import httpx

from .config import AgentRegistry
from .models import (
    AgentHealth,
    AgentSpec,
    ExecutionMode,
    HealthStatus,
    RouteDecision,
    SubTask,
    TaskRequest,
)


_MENTION_RE = re.compile(r"(?<!\w)@([^\s@,，。！？!?:：;；()（）\[\]{}<>\"'`]+)")

_CAPABILITY_CUES: Dict[str, List[str]] = {
    "coding": [
        "代码", "写代码", "编程", "函数", "类", "接口", "api", "脚本", "实现",
        "code", "coding", "implement", "function", "script", "python", "typescript",
        "javascript", "rust", "golang", "java", "sql", "html", "css",
    ],
    "refactor": ["重构", "优化代码", "清理代码", "refactor", "clean up", "rewrite"],
    "debugging": ["bug", "debug", "调试", "报错", "异常", "修复", "崩溃", "error", "traceback", "fix"],
    "code_review": ["review", "代码审查", "审查", "cr", "评审", "检视"],
    "testing": ["测试", "单元测试", "pytest", "unittest", "test", "用例", "覆盖率"],
    "terminal": ["终端", "命令行", "shell", "powershell", "bash", "cli", "git", "docker"],
    "planning": ["规划", "计划", "方案", "路线图", "拆解", "步骤", "plan", "roadmap", "strategy"],
    "architecture": ["架构", "系统设计", "技术选型", "模块设计", "architecture", "system design", "design"],
    "research": ["调研", "研究", "对比", "分析", "资料", "调查", "research", "investigate", "compare"],
    "orchestration": ["编排", "工作流", "自动化", "workflow", "orchestrate", "pipeline"],
    "chinese_writing": ["写作", "文章", "中文", "润色", "改写", "周报", "报告", "演讲稿", "公文", "邮件"],
    "copywriting": ["文案", "标题", "公众号", "小红书", "宣传", "推广", "广告", "slogan", "营销"],
    "translation": ["翻译", "中译英", "英译中", "translate", "translation"],
    "summary": ["总结", "摘要", "概括", "提炼", "归纳", "summarize", "summary", "tldr"],
    "brainstorm": ["头脑风暴", "创意", "点子", "灵感", "brainstorm", "ideas"],
    "reasoning": ["推理", "逻辑", "证明", "推导", "reason", "proof"],
    "math": ["数学", "公式", "算法", "复杂度", "方程", "概率", "math", "algorithm"],
    "offline": ["离线", "本地", "断网", "offline", "local"],
    "privacy": ["隐私", "保密", "脱敏", "敏感", "privacy", "confidential"],
}

_HEALTH_BONUS: Dict[HealthStatus, float] = {
    HealthStatus.READY: 30.0,
    HealthStatus.DEGRADED: 15.0,
    HealthStatus.UNKNOWN: 5.0,
    HealthStatus.UNAVAILABLE: -100.0,
}

_SEQUENTIAL_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"先(?P<first>.+?)(?:，|,|；|;|\s)*(?:再|然后|接着|之后)(?P<second>.+)", re.S),
    re.compile(r"首先(?P<first>.+?)(?:，|,|；|;|\s)*(?:其次|然后|再|接着)(?P<second>.+)", re.S),
    re.compile(r"(?i)first(?:ly)?\s+(?P<first>.+?)[,;.]?\s+(?:then|next|after that|and then)\s+(?P<second>.+)", re.S),
]

_PARALLEL_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"一方面(?P<first>.+?)(?:，|,|；|;|\s)*另一方面(?P<second>.+)", re.S),
    re.compile(r"既要(?P<first>.+?)(?:，|,|；|;|\s)*又要(?P<second>.+)", re.S),
    re.compile(r"(?P<first>.+?)(?:，|,|；|;|\s)*同时(?P<second>.+)", re.S),
    re.compile(r"(?i)(?P<first>.+?)[,;.]?\s+(?:and in parallel|in parallel|at the same time)\s+(?P<second>.+)", re.S),
]

_NUMBERED_ITEM_RE = re.compile(r"(?:^|\n|\s)(?:\d+[.、)）])\s*")


class TaskRouter:
    """Routes incoming tasks to one or more agents using @mentions, LLM, or heuristics."""

    def __init__(self, registry: AgentRegistry, use_llm: bool = True) -> None:
        self.registry = registry
        self.use_llm = use_llm

    def parse_mentions(self, prompt: str) -> Tuple[List[str], str]:
        """Extract @mentions that match known agents and return (agent_ids, cleaned_prompt)."""
        matched_ids: List[str] = []
        seen: Set[str] = set()
        spans_to_remove: List[Tuple[int, int]] = []

        for match in _MENTION_RE.finditer(prompt):
            token = match.group(1)
            spec = self.registry.get(token)
            if spec is not None:
                spans_to_remove.append(match.span())
                if spec.id not in seen:
                    seen.add(spec.id)
                    matched_ids.append(spec.id)

        if not spans_to_remove:
            return [], prompt.strip()

        parts: List[str] = []
        cursor = 0
        for start, end in spans_to_remove:
            parts.append(prompt[cursor:start])
            cursor = end
        parts.append(prompt[cursor:])

        cleaned = "".join(parts)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        cleaned = re.sub(r"^[,，:：;；\s]+", "", cleaned).strip()
        return matched_ids, cleaned or prompt.strip()

    def score_agent(
        self,
        spec: AgentSpec,
        text: str,
        health_map: Optional[Dict[str, AgentHealth]] = None,
    ) -> Tuple[float, List[str]]:
        """Score an agent for a given prompt segment using keywords, capabilities, health, and priority."""
        lower = text.lower()
        score = 0.0
        reasons: List[str] = []

        # Direct name/id/alias reference bonus
        for alias in [spec.id, spec.name, *spec.aliases]:
            alias_l = alias.strip().lower()
            if len(alias_l) >= 2 and alias_l in lower:
                score += 18.0
                reasons.append(f"name/alias:{alias}")
                break

        # Keyword matches
        kw_hits: List[str] = []
        for kw in spec.keywords:
            kw_l = kw.strip().lower()
            if not kw_l:
                continue
            if kw_l.isascii() and kw_l.isalnum():
                if re.search(rf"(?<![a-z0-9_]){re.escape(kw_l)}(?![a-z0-9_])", lower):
                    score += 8.0 + min(len(kw_l), 8) * 0.5
                    kw_hits.append(kw)
            elif kw_l in lower:
                score += 9.0 + min(len(kw_l), 6) * 0.5
                kw_hits.append(kw)
        if kw_hits:
            reasons.append(f"keywords:{','.join(kw_hits[:4])}")

        # Capability affinity
        cap_hits: List[str] = []
        for cap in spec.capabilities:
            cues = _CAPABILITY_CUES.get(cap, [])
            for cue in cues:
                cue_l = cue.lower()
                if cue_l.isascii() and cue_l.isalnum():
                    matched = bool(re.search(rf"(?<![a-z0-9_]){re.escape(cue_l)}(?![a-z0-9_])", lower))
                else:
                    matched = cue_l in lower
                if matched:
                    score += 5.0
                    cap_hits.append(cap)
                    break
        if cap_hits:
            reasons.append(f"capabilities:{','.join(cap_hits[:3])}")

        # Health status bonus / penalty
        status = HealthStatus.UNKNOWN
        if health_map and spec.id in health_map:
            status = health_map[spec.id].status
        score += _HEALTH_BONUS.get(status, 0.0)
        reasons.append(f"health:{status.value}")

        # Priority tie-breaker (lower priority number = higher preference)
        score += (100 - spec.priority) * 0.1
        return score, reasons

    def rank_agents(
        self,
        prompt: str,
        health_map: Optional[Dict[str, AgentHealth]] = None,
        exclude: Optional[Set[str]] = None,
    ) -> List[AgentSpec]:
        """Return enabled agents ordered from best to worst fit for the prompt."""
        excluded = exclude or set()
        candidates = [
            spec for spec in self.registry.list_agents(include_disabled=False)
            if spec.id not in excluded
        ]
        scored = [
            (self.score_agent(spec, prompt, health_map)[0], -spec.priority, spec)
            for spec in candidates
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored]

    def route(
        self,
        request: TaskRequest,
        health_map: Optional[Dict[str, AgentHealth]] = None,
    ) -> RouteDecision:
        """Produce a RouteDecision for the given TaskRequest."""
        enabled_agents = self.registry.list_agents(include_disabled=False)
        if not enabled_agents:
            return RouteDecision(
                mode=request.mode,
                selected_agents=[],
                subtasks=[],
                reasoning="No enabled agents found in registry.",
                router_type="heuristic",
            )

        mention_ids, clean_prompt = self.parse_mentions(request.prompt)
        explicit_ids = self._merge_explicit_targets(request.target_agents, mention_ids)
        from_mention = bool(mention_ids) and not request.target_agents

        # Explicit targets (@mention or request.target_agents)
        if explicit_ids:
            router_type = "mention" if from_mention else "heuristic"
            if request.mode == ExecutionMode.BROADCAST:
                return self._build_broadcast_decision(
                    clean_prompt, explicit_ids, router_type, "Explicit target agents in broadcast mode."
                )
            if request.mode == ExecutionMode.PIPELINE:
                return self._build_pipeline_decision(
                    clean_prompt, explicit_ids, router_type, "Explicit target agents chained in pipeline mode."
                )
            return self._build_direct_decision(
                clean_prompt,
                explicit_ids,
                router_type,
                f"Directed to explicitly specified agent(s): {', '.join(explicit_ids)}.",
            )

        # No explicit targets: handle mode
        if request.mode == ExecutionMode.BROADCAST:
            targets = self._select_available_agent_ids(enabled_agents, health_map)
            return self._build_broadcast_decision(
                clean_prompt,
                targets,
                "heuristic",
                f"Broadcasting to {len(targets)} available agent(s).",
            )

        if request.mode == ExecutionMode.PIPELINE:
            chain = self._build_default_pipeline_chain(clean_prompt, enabled_agents, health_map)
            return self._build_pipeline_decision(
                clean_prompt,
                chain,
                "heuristic",
                f"Auto-selected pipeline chain: {' -> '.join(chain)}.",
            )

        if request.mode == ExecutionMode.DIRECT:
            ranked = self.rank_agents(clean_prompt, health_map)
            chosen = ranked[0]
            _, reasons = self.score_agent(chosen, clean_prompt, health_map)
            return self._build_direct_decision(
                clean_prompt,
                [chosen.id],
                "heuristic",
                f"Direct mode selected {chosen.id} ({'; '.join(reasons)}).",
            )

        # AUTO mode: optional LLM router first, then heuristic fallback
        if self.use_llm and os.environ.get("OMNI_ROUTER_API_KEY"):
            llm_decision = self._try_llm_route(clean_prompt, request.decompose, enabled_agents, health_map)
            if llm_decision is not None:
                return llm_decision

        return self._heuristic_auto_route(clean_prompt, request.decompose, enabled_agents, health_map)

    def _merge_explicit_targets(
        self,
        target_agents: Sequence[str],
        mention_ids: Sequence[str],
    ) -> List[str]:
        merged: List[str] = []
        seen: Set[str] = set()
        for raw in [*target_agents, *mention_ids]:
            spec = self.registry.get(raw)
            if spec is not None and spec.id not in seen:
                seen.add(spec.id)
                merged.append(spec.id)
        return merged

    def _select_available_agent_ids(
        self,
        enabled_agents: Sequence[AgentSpec],
        health_map: Optional[Dict[str, AgentHealth]],
    ) -> List[str]:
        if not health_map:
            return [a.id for a in enabled_agents]
        healthy = [
            a.id for a in enabled_agents
            if health_map.get(a.id) and health_map[a.id].status in (HealthStatus.READY, HealthStatus.DEGRADED)
        ]
        if healthy:
            return healthy
        non_unavail = [
            a.id for a in enabled_agents
            if not health_map.get(a.id) or health_map[a.id].status != HealthStatus.UNAVAILABLE
        ]
        return non_unavail or [a.id for a in enabled_agents]

    def _build_direct_decision(
        self,
        prompt: str,
        agent_ids: Sequence[str],
        router_type: str,
        reasoning: str,
    ) -> RouteDecision:
        subtasks = [
            SubTask(
                id=f"st-{idx}",
                title=f"Execute with {agent_id}" if len(agent_ids) > 1 else "Primary task",
                prompt=prompt,
                assigned_agent=agent_id,
                reason=reasoning,
                depends_on=[],
            )
            for idx, agent_id in enumerate(agent_ids, start=1)
        ]
        return RouteDecision(
            mode=ExecutionMode.DIRECT,
            selected_agents=list(agent_ids),
            subtasks=subtasks,
            reasoning=reasoning,
            router_type=router_type,
        )

    def _build_broadcast_decision(
        self,
        prompt: str,
        agent_ids: Sequence[str],
        router_type: str,
        reasoning: str,
    ) -> RouteDecision:
        subtasks = [
            SubTask(
                id=f"bc-{idx}",
                title=f"Broadcast to {agent_id}",
                prompt=prompt,
                assigned_agent=agent_id,
                reason="Broadcast parallel execution",
                depends_on=[],
            )
            for idx, agent_id in enumerate(agent_ids, start=1)
        ]
        return RouteDecision(
            mode=ExecutionMode.BROADCAST,
            selected_agents=list(agent_ids),
            subtasks=subtasks,
            reasoning=reasoning,
            router_type=router_type,
        )

    def _build_pipeline_decision(
        self,
        prompt: str,
        agent_ids: Sequence[str],
        router_type: str,
        reasoning: str,
    ) -> RouteDecision:
        subtasks: List[SubTask] = []
        total = len(agent_ids)
        for idx, agent_id in enumerate(agent_ids, start=1):
            st_id = f"pipe-{idx}"
            depends_on = [f"pipe-{idx - 1}"] if idx > 1 else []
            if idx == 1:
                step_title = f"Step 1/{total}: Analysis & initial output ({agent_id})"
                step_prompt = prompt
            elif idx == total:
                step_title = f"Step {idx}/{total}: Final refinement & delivery ({agent_id})"
                step_prompt = (
                    f"Based on the previous step's output, complete and refine the final deliverable for:\n{prompt}"
                )
            else:
                step_title = f"Step {idx}/{total}: Implementation & expansion ({agent_id})"
                step_prompt = (
                    f"Build upon the previous step's output to advance the task:\n{prompt}"
                )
            subtasks.append(
                SubTask(
                    id=st_id,
                    title=step_title,
                    prompt=step_prompt,
                    assigned_agent=agent_id,
                    reason=f"Pipeline stage {idx}",
                    depends_on=depends_on,
                )
            )
        return RouteDecision(
            mode=ExecutionMode.PIPELINE,
            selected_agents=list(agent_ids),
            subtasks=subtasks,
            reasoning=reasoning,
            router_type=router_type,
        )

    def _build_default_pipeline_chain(
        self,
        prompt: str,
        enabled_agents: Sequence[AgentSpec],
        health_map: Optional[Dict[str, AgentHealth]],
    ) -> List[str]:
        available_ids = set(self._select_available_agent_ids(enabled_agents, health_map))
        available = [a for a in enabled_agents if a.id in available_ids]
        if len(available) <= 1:
            return [available[0].id] if available else [enabled_agents[0].id]

        def pick_by_caps(caps: Set[str], exclude: Set[str]) -> Optional[AgentSpec]:
            pool = [a for a in available if a.id not in exclude and caps.intersection(a.capabilities)]
            if not pool:
                return None
            pool.sort(key=lambda a: self.score_agent(a, prompt, health_map)[0], reverse=True)
            return pool[0]

        chain: List[str] = []
        used: Set[str] = set()

        # Stage 1: Planning / architecture / research
        planner = pick_by_caps({"planning", "architecture", "research"}, used)
        if planner:
            chain.append(planner.id)
            used.add(planner.id)

        # Stage 2: Coding / implementation
        coder = pick_by_caps({"coding", "refactor", "debugging"}, used)
        if coder:
            chain.append(coder.id)
            used.add(coder.id)

        # If prompt has writing/summary cues and we have a writer, append or prepend
        lower = prompt.lower()
        wants_writing = any(cue in lower for cue in _CAPABILITY_CUES["chinese_writing"] + _CAPABILITY_CUES["copywriting"] + _CAPABILITY_CUES["summary"])
        if wants_writing:
            writer = pick_by_caps({"chinese_writing", "copywriting", "summary"}, used)
            if writer:
                chain.append(writer.id)
                used.add(writer.id)

        if len(chain) < 2:
            ranked = self.rank_agents(prompt, health_map, exclude=used)
            for cand in ranked:
                if cand.id in available_ids:
                    chain.append(cand.id)
                    used.add(cand.id)
                if len(chain) >= 2:
                    break

        return chain[:3]

    def _heuristic_auto_route(
        self,
        prompt: str,
        decompose: bool,
        enabled_agents: Sequence[AgentSpec],
        health_map: Optional[Dict[str, AgentHealth]],
    ) -> RouteDecision:
        if decompose:
            segments, is_sequential = self._detect_multipart(prompt)
            if len(segments) >= 2:
                subtasks: List[SubTask] = []
                selected: List[str] = []
                seen_selected: Set[str] = set()
                for idx, seg in enumerate(segments, start=1):
                    ranked = self.rank_agents(seg, health_map)
                    chosen = ranked[0] if ranked else enabled_agents[0]
                    _, reasons = self.score_agent(chosen, seg, health_map)
                    st_id = f"st-{idx}"
                    deps = [f"st-{idx - 1}"] if (is_sequential and idx > 1) else []
                    subtasks.append(
                        SubTask(
                            id=st_id,
                            title=self._make_subtask_title(seg, idx),
                            prompt=seg,
                            assigned_agent=chosen.id,
                            reason="; ".join(reasons),
                            depends_on=deps,
                        )
                    )
                    if chosen.id not in seen_selected:
                        seen_selected.add(chosen.id)
                        selected.append(chosen.id)

                # Keep decomposition when sequential or spanning multiple distinct agents
                if is_sequential or len(selected) >= 2:
                    kind = "sequential" if is_sequential else "parallel"
                    return RouteDecision(
                        mode=ExecutionMode.AUTO,
                        selected_agents=selected,
                        subtasks=subtasks,
                        reasoning=f"Decomposed multi-part prompt into {len(subtasks)} {kind} subtasks across {', '.join(selected)}.",
                        router_type="heuristic",
                    )

        ranked = self.rank_agents(prompt, health_map)
        chosen = ranked[0] if ranked else enabled_agents[0]
        score, reasons = self.score_agent(chosen, prompt, health_map)
        return RouteDecision(
            mode=ExecutionMode.AUTO,
            selected_agents=[chosen.id],
            subtasks=[
                SubTask(
                    id="st-1",
                    title="Primary task",
                    prompt=prompt,
                    assigned_agent=chosen.id,
                    reason=f"score={score:.1f}; {'; '.join(reasons)}",
                    depends_on=[],
                )
            ],
            reasoning=f"Auto-routed to {chosen.id} (score={score:.1f}; {'; '.join(reasons)}).",
            router_type="heuristic",
        )

    def _detect_multipart(self, prompt: str) -> Tuple[List[str], bool]:
        """Detect sequential or parallel multi-part prompts. Returns (segments, is_sequential)."""
        text = prompt.strip()
        if len(text) < 12:
            return [text], False

        # 1. Explicit sequential connectors
        for pattern in _SEQUENTIAL_PATTERNS:
            m = pattern.search(text)
            if m:
                first = m.group("first").strip(" ，,;；。")
                second = m.group("second").strip(" ，,;；。")
                if len(first) >= 4 and len(second) >= 4:
                    return [first, second], True

        # 2. Explicit parallel connectors
        for pattern in _PARALLEL_PATTERNS:
            m = pattern.search(text)
            if m:
                first = m.group("first").strip(" ，,;；。")
                second = m.group("second").strip(" ，,;；。")
                if len(first) >= 4 and len(second) >= 4:
                    return [first, second], False

        # 3. Numbered lists: 1. ... 2. ...
        numbered_matches = list(_NUMBERED_ITEM_RE.finditer(text))
        if len(numbered_matches) >= 2:
            items: List[str] = []
            for i, m in enumerate(numbered_matches):
                start = m.end()
                end = numbered_matches[i + 1].start() if i + 1 < len(numbered_matches) else len(text)
                seg = text[start:end].strip(" ，,;；\n")
                if len(seg) >= 4:
                    items.append(seg)
            if len(items) >= 2:
                is_seq = any(tok in text.lower() for tok in ("依次", "按顺序", "逐步", "step", "然后", "接着"))
                return items[:5], is_seq

        # 4. Cross-domain conjunction split (e.g. writing + coding in one sentence)
        parts = [p.strip(" ，,;；。") for p in re.split(r"(?:并且|以及|顺便|另外|\band\b|；|;)", text) if p.strip()]
        if len(parts) == 2 and all(len(p) >= 6 for p in parts):
            return parts, False

        return [text], False

    @staticmethod
    def _make_subtask_title(segment: str, idx: int) -> str:
        clean = " ".join(segment.split())
        if len(clean) > 48:
            clean = clean[:45].rstrip() + "..."
        return f"Subtask {idx}: {clean}"

    def _try_llm_route(
        self,
        prompt: str,
        decompose: bool,
        enabled_agents: Sequence[AgentSpec],
        health_map: Optional[Dict[str, AgentHealth]],
    ) -> Optional[RouteDecision]:
        api_key = os.environ.get("OMNI_ROUTER_API_KEY", "").strip()
        if not api_key:
            return None

        base_url = os.environ.get("OMNI_ROUTER_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.environ.get("OMNI_ROUTER_MODEL", "gpt-4o-mini").strip()

        agent_catalog = [
            {
                "id": a.id,
                "name": a.name,
                "description": a.description,
                "capabilities": a.capabilities,
                "keywords": a.keywords[:10],
                "health": health_map[a.id].status.value if (health_map and a.id in health_map) else "unknown",
            }
            for a in enabled_agents
        ]
        valid_ids = {a.id for a in enabled_agents}

        system_prompt = (
            "You are the task router for Omni Agent Hub. "
            "Select the best agent(s) for the user's request and optionally decompose it into subtasks "
            f"(decompose={'true' if decompose else 'false'}). "
            "Prefer agents with health='ready' or 'degraded'; avoid 'unavailable' unless no other fits. "
            "Return ONLY valid JSON matching this schema:\n"
            '{"reasoning": "...", "subtasks": [{"id": "st-1", "title": "...", "prompt": "...", '
            '"assigned_agent": "<agent_id>", "reason": "...", "depends_on": []}]}\n'
            f"Available agents:\n{json.dumps(agent_catalog, ensure_ascii=False)}"
        )

        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
            raw_subtasks = data.get("subtasks")
            if not isinstance(raw_subtasks, list) or not raw_subtasks:
                return None

            subtasks: List[SubTask] = []
            selected: List[str] = []
            seen_ids: Set[str] = set()
            seen_st_ids: Set[str] = set()

            for idx, item in enumerate(raw_subtasks, start=1):
                agent_id = str(item.get("assigned_agent", "")).strip()
                if agent_id not in valid_ids:
                    return None
                st_id = str(item.get("id") or f"st-{idx}").strip()
                if st_id in seen_st_ids:
                    st_id = f"st-{idx}"
                seen_st_ids.add(st_id)
                st_prompt = str(item.get("prompt") or prompt).strip()
                st_title = str(item.get("title") or f"Subtask {idx}").strip()
                st_reason = str(item.get("reason") or "LLM router assignment").strip()
                deps = [str(d).strip() for d in (item.get("depends_on") or []) if str(d).strip()]
                subtasks.append(
                    SubTask(
                        id=st_id,
                        title=st_title,
                        prompt=st_prompt,
                        assigned_agent=agent_id,
                        reason=st_reason,
                        depends_on=deps,
                    )
                )
                if agent_id not in seen_ids:
                    seen_ids.add(agent_id)
                    selected.append(agent_id)

            # Sanitize depends_on to valid prior/existing subtask IDs and reject cycles
            for st in subtasks:
                st.depends_on = [d for d in st.depends_on if d in seen_st_ids and d != st.id]
            if self._has_cycle(subtasks):
                return None

            return RouteDecision(
                mode=ExecutionMode.AUTO,
                selected_agents=selected,
                subtasks=subtasks,
                reasoning=str(data.get("reasoning") or "Routed by LLM router."),
                router_type="llm",
            )
        except Exception:
            return None

    @staticmethod
    def _has_cycle(subtasks: Sequence[SubTask]) -> bool:
        graph = {st.id: list(st.depends_on) for st in subtasks}
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def dfs(node: str) -> bool:
            if node in visiting:
                return True
            if node in visited:
                return False
            visiting.add(node)
            for dep in graph.get(node, []):
                if dfs(dep):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        return any(dfs(st.id) for st in subtasks)
