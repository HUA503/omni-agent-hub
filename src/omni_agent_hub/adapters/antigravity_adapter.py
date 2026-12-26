"""Antigravity local Connect HTTP+JSON ConversationService adapter."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..models import AgentSpec, TransportConfig, TransportKind, TransportProbe
from .base import AdapterError, BaseAdapter


def _extract_text_from_transcript_record(record: Any) -> Optional[str]:
    """Best-effort extraction of assistant text from a transcript.jsonl line."""
    if not isinstance(record, dict):
        return None

    role = str(
        record.get("role")
        or record.get("author")
        or record.get("sender")
        or record.get("type")
        or ""
    ).lower()

    # Check nested message container if present
    message = record.get("message")
    if isinstance(message, dict):
        nested_role = str(message.get("role") or role).lower()
        if nested_role in ("assistant", "model", "agent"):
            text = _extract_content_text(message.get("content") or message.get("parts") or message.get("text"))
            if text:
                return text

    if role in ("assistant", "model", "agent", "assistant_message", "model_response"):
        text = _extract_content_text(
            record.get("content")
            or record.get("parts")
            or record.get("text")
            or record.get("response")
        )
        if text:
            return text

    return None


def _extract_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"].strip()
        if "parts" in content:
            return _extract_content_text(content["parts"])
        if "content" in content:
            return _extract_content_text(content["content"])
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                # Skip thought-only blocks
                if item.get("thought") is True:
                    continue
                t = item.get("text")
                if isinstance(t, str) and t.strip():
                    parts.append(t)
        return "\n".join(parts).strip()
    return ""


def _read_latest_transcript_reply(conv_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Read the latest assistant text from Antigravity's local transcript.jsonl if available."""
    transcript_path = (
        Path.home()
        / ".gemini"
        / "antigravity"
        / "brain"
        / conv_id
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    if not transcript_path.is_file():
        return None, None

    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, str(transcript_path)

    for raw_line in reversed(lines):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = _extract_text_from_transcript_record(record)
        if text:
            return text, str(transcript_path)

    return None, str(transcript_path)


class AntigravityHTTPAdapter(BaseAdapter):
    """Adapter for Antigravity's local Connect HTTP+JSON ConversationService."""

    kind = TransportKind.ANTIGRAVITY_HTTP

    @staticmethod
    def _get_connection() -> Tuple[Optional[str], Optional[str]]:
        address = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        token = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        return (address or None), (token or None)

    @staticmethod
    def _endpoint(address: str, method: str) -> str:
        base = address if address.startswith(("http://", "https://")) else f"http://{address}"
        return f"{base.rstrip('/')}/product.v1.ConversationService/{method}"

    @staticmethod
    def _headers(token: str) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": token,
        }

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        address, token = self._get_connection()
        if not address or not token:
            return TransportProbe(
                kind=self.kind,
                available=False,
                message="ANTIGRAVITY_LS_ADDRESS or ANTIGRAVITY_CSRF_TOKEN not set.",
            )

        url = self._endpoint(address, "ListConversations")
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    url,
                    headers=self._headers(token),
                    json={"pageSize": 1},
                )
            if resp.status_code == 200:
                return TransportProbe(
                    kind=self.kind,
                    available=True,
                    resolved_target=address,
                    message="Antigravity local ConversationService reachable.",
                )
            return TransportProbe(
                kind=self.kind,
                available=False,
                resolved_target=address,
                message=f"ConversationService returned HTTP {resp.status_code}.",
            )
        except Exception as exc:  # noqa: BLE001
            return TransportProbe(
                kind=self.kind,
                available=False,
                resolved_target=address,
                message=f"Cannot reach ConversationService: {exc}",
            )

    async def invoke(
        self,
        spec: AgentSpec,
        transport: TransportConfig,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
        model: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        address, token = self._get_connection()
        if not address or not token:
            raise AdapterError(
                "ANTIGRAVITY_LS_ADDRESS and ANTIGRAVITY_CSRF_TOKEN are required for Antigravity HTTP transport.",
                recoverable=True,
            )

        effective_timeout = float(timeout if timeout is not None else transport.timeout_seconds)
        poll_interval = float(transport.extra.get("poll_interval_seconds", 2.0))
        resolved_model = (model or spec.default_model or str(transport.extra.get("default_model", "flash"))).strip()
        headers = self._headers(token)

        title_snippet = " ".join(prompt.strip().split())[:48] or "Task"
        create_payload: Dict[str, Any] = {
            "title": f"Omni Hub: {title_snippet}",
            "model": resolved_model,
            "tags": ["omni-agent-hub"],
            "prompt": [{"text": prompt}],
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                create_resp = await client.post(
                    self._endpoint(address, "CreateConversation"),
                    headers=headers,
                    json=create_payload,
                )
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(
                    f"Antigravity CreateConversation request failed: {exc}",
                    recoverable=True,
                ) from exc

            if create_resp.status_code >= 400:
                raise AdapterError(
                    f"Antigravity CreateConversation HTTP {create_resp.status_code}: {create_resp.text[:400]}",
                    recoverable=True,
                )

            create_data = create_resp.json()
            conv_id = (
                create_data.get("conversationId")
                or create_data.get("id")
                or (create_data.get("conversation") or {}).get("id")
            )
            if not conv_id:
                raise AdapterError(
                    f"Antigravity CreateConversation returned no conversationId: {create_data}",
                    recoverable=True,
                )

            # Poll GetConversation until RUN_STATE_IDLE or timeout
            loop = asyncio.get_running_loop()
            deadline = loop.time() + effective_timeout
            last_state: Dict[str, Any] = {}
            run_state = "RUN_STATE_RUNNING"

            while loop.time() < deadline:
                await asyncio.sleep(min(poll_interval, max(0.2, deadline - loop.time())))
                try:
                    get_resp = await client.post(
                        self._endpoint(address, "GetConversation"),
                        headers=headers,
                        json={"conversationId": conv_id},
                    )
                    if get_resp.status_code == 200:
                        last_state = get_resp.json()
                        state_obj = last_state.get("state") or last_state.get("conversation", {}).get("state") or {}
                        run_state = str(
                            state_obj.get("runState")
                            or last_state.get("runState")
                            or ""
                        )
                        if run_state == "RUN_STATE_IDLE":
                            break
                except Exception:  # noqa: BLE001
                    # Transient polling error; continue until deadline
                    continue
            else:
                raise AdapterError(
                    f"Antigravity conversation '{conv_id}' timed out after {int(effective_timeout)}s (last state: {run_state}).",
                    recoverable=True,
                )

        transcript_text, transcript_path = _read_latest_transcript_reply(str(conv_id))
        summary = (
            last_state.get("summary")
            or (last_state.get("conversation") or {}).get("summary")
            or ""
        )

        output = transcript_text or summary or f"Antigravity conversation {conv_id} completed ({run_state})."
        metadata: Dict[str, Any] = {
            "conversation_id": conv_id,
            "model": model,
            "run_state": run_state,
            "transcript_path": transcript_path,
            "summary": summary,
        }
        return output, metadata
