"""OpenAI-compatible HTTP API adapter (Volcengine Ark/Doubao, DeepSeek, Kimi, Ollama, OpenAI)."""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..models import AgentSpec, TransportConfig, TransportKind, TransportProbe
from .base import AdapterError, BaseAdapter


class OpenAIAPIAdapter(BaseAdapter):
    """Adapter for any OpenAI-compatible ``/chat/completions`` HTTP endpoint."""

    kind = TransportKind.OPENAI_API

    @staticmethod
    def _requires_api_key(transport: TransportConfig) -> bool:
        return transport.extra.get("require_api_key", True) is not False

    @staticmethod
    def _resolve_api_key(transport: TransportConfig) -> Optional[str]:
        if not transport.api_key_env:
            return None
        val = os.environ.get(transport.api_key_env, "").strip()
        return val or None

    @staticmethod
    def _resolve_model(transport: TransportConfig) -> str:
        if transport.model_env:
            env_model = os.environ.get(transport.model_env, "").strip()
            if env_model:
                return env_model
        return (transport.model or "").strip()

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        if not transport.base_url:
            return TransportProbe(
                kind=self.kind,
                available=False,
                message="base_url is not configured.",
            )

        base_url = transport.base_url.rstrip("/")
        model = self._resolve_model(transport)
        requires_key = self._requires_api_key(transport)
        api_key = self._resolve_api_key(transport)

        if requires_key:
            if not api_key:
                env_name = transport.api_key_env or "API_KEY"
                return TransportProbe(
                    kind=self.kind,
                    available=False,
                    version=model or None,
                    resolved_target=base_url,
                    message=f"Environment variable {env_name} is not set.",
                )
            return TransportProbe(
                kind=self.kind,
                available=True,
                version=model or None,
                resolved_target=base_url,
                message=f"API key configured ({transport.api_key_env}), model={model or 'default'}",
            )

        # Local / keyless OpenAI-compatible server (e.g., Ollama): ping /models with short timeout
        models_url = f"{base_url}/models"
        headers: Dict[str, str] = dict(transport.headers)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(models_url, headers=headers)
            if resp.status_code == 200:
                detected_models: List[str] = []
                try:
                    data = resp.json()
                    for item in data.get("data", [])[:5]:
                        if isinstance(item, dict) and item.get("id"):
                            detected_models.append(str(item["id"]))
                except Exception:  # noqa: BLE001
                    pass
                return TransportProbe(
                    kind=self.kind,
                    available=True,
                    version=model or (detected_models[0] if detected_models else None),
                    resolved_target=base_url,
                    detected_flags=detected_models,
                    message=f"Local OpenAI-compatible server reachable ({len(detected_models)} models listed).",
                )
            return TransportProbe(
                kind=self.kind,
                available=False,
                resolved_target=base_url,
                message=f"Server responded with HTTP {resp.status_code} on /models.",
            )
        except Exception as exc:  # noqa: BLE001
            return TransportProbe(
                kind=self.kind,
                available=False,
                resolved_target=base_url,
                message=f"Local server unreachable at {base_url}: {exc}",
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
        on_chunk: Optional[Any] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if not transport.base_url:
            raise AdapterError("OpenAI-compatible transport missing base_url.", recoverable=True)

        requires_key = self._requires_api_key(transport)
        api_key = self._resolve_api_key(transport)
        if requires_key and not api_key:
            raise AdapterError(
                f"Missing API key in environment variable '{transport.api_key_env}'.",
                recoverable=True,
            )

        resolved_model = (model or self._resolve_model(transport) or spec.default_model or "").strip()
        if not resolved_model:
            raise AdapterError("No model specified for OpenAI-compatible transport.", recoverable=True)

        url = f"{transport.base_url.rstrip('/')}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json", **transport.headers}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages: List[Dict[str, str]] = []
        system_prompt = transport.extra.get("system_prompt")
        if system_prompt:
            messages.append({"role": "system", "content": str(system_prompt)})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
        }
        if "temperature" in transport.extra:
            payload["temperature"] = transport.extra["temperature"]
        if "max_tokens" in transport.extra:
            payload["max_tokens"] = transport.extra["max_tokens"]

        effective_timeout = float(timeout if timeout is not None else transport.timeout_seconds)

        if on_chunk is not None:
            stream_payload = {**payload, "stream": True}
            chunks: List[str] = []
            finish_reason: Optional[str] = None
            streamed_model = resolved_model
            try:
                async with httpx.AsyncClient(timeout=effective_timeout) as client:
                    async with client.stream("POST", url, headers=headers, json=stream_payload) as resp:
                        if resp.status_code >= 400:
                            err_text = (await resp.aread()).decode("utf-8", errors="replace")
                            raise AdapterError(f"API HTTP {resp.status_code}: {err_text[:500]}", recoverable=True)
                        async for raw_line in resp.aiter_lines():
                            line = raw_line.strip()
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                evt = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            if evt.get("model"):
                                streamed_model = str(evt["model"])
                            choices = evt.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            piece = delta.get("content") or delta.get("reasoning_content") or ""
                            if piece:
                                chunks.append(str(piece))
                                try:
                                    res = on_chunk(str(piece))
                                    if inspect.isawaitable(res):
                                        await res
                                except Exception:
                                    pass
                            if choices[0].get("finish_reason"):
                                finish_reason = choices[0].get("finish_reason")
            except AdapterError:
                raise
            except httpx.TimeoutException as exc:
                raise AdapterError(
                    f"API stream to {url} timed out after {int(effective_timeout)}s.",
                    recoverable=True,
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(f"API stream failed: {exc}", recoverable=True) from exc

            return "".join(chunks).strip(), {
                "model": streamed_model,
                "base_url": transport.base_url,
                "streamed": True,
                "finish_reason": finish_reason,
            }

        try:
            async with httpx.AsyncClient(timeout=effective_timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise AdapterError(
                f"API request to {url} timed out after {int(effective_timeout)}s.",
                recoverable=True,
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"API request failed: {exc}", recoverable=True) from exc

        if resp.status_code >= 400:
            raise AdapterError(
                f"API HTTP {resp.status_code}: {resp.text[:500]}",
                recoverable=True,
            )

        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"Invalid JSON response from API: {exc}", recoverable=True) from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices, list):
            raise AdapterError(f"API returned no choices: {data}", recoverable=True)

        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("text")
            )
        output = str(content).strip()

        metadata: Dict[str, Any] = {
            "model": data.get("model", resolved_model),
            "base_url": transport.base_url,
            "usage": data.get("usage") or {},
            "finish_reason": choices[0].get("finish_reason"),
        }
        return output, metadata
