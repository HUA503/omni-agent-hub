"""Live discovery for running desktop windows, per-agent models, and native agent conversation threads."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .config import AgentRegistry
from .models import AgentSpec, AgentThread, DesktopWindowInfo, TransportKind
from .storage import TaskStore

_AI_WINDOW_HINTS = re.compile(
    r"(?i)(doubao|豆包|codex|antigravity|cursor|trae|kimi|deepseek|claude|chatgpt|openai|"
    r"cherry\s*studio|chatbox|yuanbao|元宝|tongyi|通义|qwen|千问|gemini|windsurf|zed|lm\s*studio|ollama|coze|扣子)"
)

_SYSTEM_PROCESS_IGNORE = {
    "textinputhost",
    "applicationframehost",
    "shellexperiencehost",
    "startmenuexperiencehost",
    "searchhost",
    "systemsettings",
    "taskmgr",
    "lockapp",
}


async def list_running_desktop_windows(registry: AgentRegistry) -> List[DesktopWindowInfo]:
    """Enumerate visible top-level Windows desktop windows for 1-click binding."""
    if sys.platform != "win32":
        return []

    ps_script = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$items = @()
$procs = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle }
foreach ($p in $procs) {
    $exe = ""
    try { $exe = $p.Path } catch {}
    $items += [PSCustomObject]@{
        pid = [int]$p.Id
        process_name = [string]$p.ProcessName
        window_title = [string]$p.MainWindowTitle
        exe_path = [string]$exe
    }
}
if ($items.Count -eq 0) {
    Write-Output "[]"
} else {
    $items | ConvertTo-Json -Compress
}
"""
    try:
        proc = await asyncio.create_subprocess_exec(
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            ps_script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=6.0)
        raw = stdout_b.decode("utf-8", errors="replace").strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
    except Exception:
        return []

    # Map existing desktop transports for bound detection
    agents = registry.list_agents(include_disabled=True)

    def _find_bound_agent(proc_name: str, win_title: str) -> Optional[str]:
        p_low = proc_name.lower()
        for ag in agents:
            for t in ag.transports:
                if t.kind != TransportKind.DESKTOP_UIA:
                    continue
                if t.app_name and t.app_name.lower() == p_low:
                    return ag.id
                if t.window_title_pattern:
                    try:
                        if re.search(t.window_title_pattern, win_title, flags=re.IGNORECASE):
                            return ag.id
                    except re.error:
                        pass
        return None

    results: List[DesktopWindowInfo] = []
    seen_keys: set[tuple[str, str]] = set()
    for item in parsed:
        proc_name = str(item.get("process_name") or "").strip()
        win_title = str(item.get("window_title") or "").strip()
        if not proc_name or not win_title:
            continue
        if proc_name.lower() in _SYSTEM_PROCESS_IGNORE:
            continue
        key = (proc_name.lower(), win_title)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        is_ai = bool(_AI_WINDOW_HINTS.search(proc_name) or _AI_WINDOW_HINTS.search(win_title))
        results.append(
            DesktopWindowInfo(
                pid=int(item.get("pid") or 0),
                process_name=proc_name,
                window_title=win_title,
                exe_path=(str(item.get("exe_path") or "").strip() or None),
                bound_agent_id=_find_bound_agent(proc_name, win_title),
                is_ai_candidate=is_ai,
            )
        )

    # Sort AI candidates first, then already-bound, then alphabetically
    results.sort(key=lambda w: (not w.is_ai_candidate, w.bound_agent_id is None, w.process_name.lower()))
    return results


async def list_agent_models(spec: AgentSpec) -> Dict[str, Any]:
    """Return configured models plus live-discovered models for local OpenAI-compatible APIs."""
    models: List[str] = []
    seen: set[str] = set()

    def _add(m: Optional[str]) -> None:
        if m and m.strip() and m.strip() not in seen:
            seen.add(m.strip())
            models.append(m.strip())

    _add(spec.default_model)
    for m in spec.available_models:
        _add(m)

    for t in spec.sorted_transports():
        if t.model_env:
            _add(os.environ.get(t.model_env))
        _add(t.model)

        # Live /models probe for OpenAI-compatible endpoints (especially Ollama / LM Studio)
        if t.kind == TransportKind.OPENAI_API and t.base_url:
            require_key = t.extra.get("require_api_key", True)
            api_key = os.environ.get(t.api_key_env, "") if t.api_key_env else ""
            if not require_key or api_key:
                try:
                    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                    async with httpx.AsyncClient(timeout=2.5) as client:
                        resp = await client.get(f"{t.base_url.rstrip('/')}/models", headers=headers)
                        if resp.status_code == 200:
                            data = resp.json()
                            for entry in (data.get("data") or [])[:25]:
                                if isinstance(entry, dict) and entry.get("id"):
                                    _add(str(entry["id"]))
                except Exception:
                    pass

    default_model = spec.default_model
    if not default_model:
        for t in spec.sorted_transports():
            if t.model_env and os.environ.get(t.model_env):
                default_model = os.environ.get(t.model_env)
                break
            if t.model:
                default_model = t.model
                break

    return {
        "agent_id": spec.id,
        "default_model": default_model or "",
        "models": models,
    }


def _discover_codex_native_threads(limit: int = 15) -> List[AgentThread]:
    """Scan ~/.codex/sessions/**/*.jsonl for real Codex Desktop & CLI threads."""
    threads: List[AgentThread] = [
        AgentThread(
            thread_id="__last__",
            title="继续最近一次 Codex 对话 (--last)",
            source="codex_native",
            resumable=True,
            preview="使用 codex exec resume --last 衔接最近一次对话",
        )
    ]
    codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    sessions_dir = codex_home / "sessions"
    if not sessions_dir.is_dir():
        return threads

    try:
        files = sorted(
            sessions_dir.rglob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]
    except OSError:
        return threads

    for fpath in files:
        sid = ""
        cwd = None
        ts = None
        originator = ""
        user_preview = ""
        try:
            with fpath.open("r", encoding="utf-8", errors="replace") as fh:
                for idx, raw_line in enumerate(fh):
                    if idx > 40:
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    etype = obj.get("type")
                    payload = obj.get("payload") or {}
                    if etype == "session_meta" and isinstance(payload, dict):
                        sid = str(payload.get("session_id") or payload.get("id") or "").strip()
                        cwd = payload.get("cwd")
                        ts = payload.get("timestamp") or obj.get("timestamp")
                        originator = str(payload.get("originator") or "")
                    elif not user_preview and etype in ("response_item", "event_msg", "message"):
                        # Try to extract first user text snippet
                        role = payload.get("role") if isinstance(payload, dict) else None
                        if role == "user":
                            content = payload.get("content")
                            if isinstance(content, str):
                                user_preview = content.strip()
                            elif isinstance(content, list):
                                for part in content:
                                    if isinstance(part, dict) and part.get("text"):
                                        txt = str(part["text"]).strip()
                                        if txt and not txt.startswith("<"):
                                            user_preview = txt
                                            break
        except OSError:
            continue

        if not sid:
            # Fallback to UUID at end of filename
            m = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F-]{27})$", fpath.stem)
            sid = m.group(1) if m else fpath.stem

        label_base = user_preview.replace("\n", " ")[:48] if user_preview else fpath.stem
        prefix = f"[{originator}] " if originator else ""
        threads.append(
            AgentThread(
                thread_id=sid,
                title=f"{prefix}{label_base}",
                source="codex_native",
                updated_at=str(ts) if ts else None,
                cwd=str(cwd) if cwd else None,
                resumable=True,
                preview=user_preview[:160],
            )
        )
    return threads


async def _discover_antigravity_native_threads(limit: int = 15) -> List[AgentThread]:
    """Query local Antigravity ConversationService/ListConversations for real conversations."""
    address = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
    csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
    if not address or not csrf:
        return []

    url = f"http://{address}/product.v1.ConversationService/ListConversations"
    headers = {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
        "x-antigravity-csrf-token": csrf,
    }
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(url, headers=headers, json={"pageSize": limit, "includeArchived": False})
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    threads: List[AgentThread] = []
    for conv in data.get("conversations") or []:
        cid = str(conv.get("id") or "").strip()
        if not cid:
            continue
        ann = conv.get("annotations") or {}
        st = conv.get("state") or {}
        title = str(ann.get("title") or st.get("summary") or f"Conversation {cid[:8]}").strip()
        threads.append(
            AgentThread(
                thread_id=cid,
                title=title,
                source="antigravity_native",
                updated_at=st.get("updateTime"),
                resumable=True,
                preview=str(st.get("summary") or "")[:160],
            )
        )
    return threads


async def list_agent_threads(
    spec: AgentSpec,
    store: TaskStore,
    limit: int = 20,
) -> List[AgentThread]:
    """Aggregate native history threads (Codex/Antigravity/OpenCode) + Omni Hub per-agent history."""
    threads: List[AgentThread] = []

    if spec.id == "codex":
        threads.extend(await asyncio.to_thread(_discover_codex_native_threads, limit))
    elif spec.id == "antigravity":
        threads.extend(await _discover_antigravity_native_threads(limit))
    elif spec.id == "opencode":
        threads.append(
            AgentThread(
                thread_id="__continue__",
                title="继续最近一次 OpenCode 对话 (--continue)",
                source="opencode_native",
                resumable=True,
                preview="使用 opencode run --continue 衔接上次会话",
            )
        )

    # Append Omni Agent Hub historical runs for this specific agent (works for Doubao, Desktop & API agents too!)
    seen_ids = {t.thread_id for t in threads}
    for disp in store.list_dispatches(limit=50):
        matched = [r for r in disp.results if r.agent_id == spec.id]
        if not matched:
            continue
        tid = f"omni:{disp.task_id}"
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        clean_prompt = disp.prompt.replace("\n", " ").strip()
        title = (clean_prompt[:46] + "…") if len(clean_prompt) > 46 else clean_prompt
        preview = (matched[0].output or matched[0].error or "")[:160]
        threads.append(
            AgentThread(
                thread_id=tid,
                title=f"[Hub] {title}",
                source="omni_hub",
                updated_at=disp.created_at,
                resumable=True,
                preview=preview,
            )
        )
        if len(threads) >= limit + 5:
            break

    return threads
