"""Agent Client Protocol (ACP) JSON-RPC 2.0 over stdio adapter."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..models import AgentSpec, TransportConfig, TransportKind, TransportProbe
from .base import AdapterError, BaseAdapter
from .cli_adapter import build_exec_argv, resolve_executable, run_subprocess_capture


def _extract_text_from_content(content: Any) -> str:
    """Extract plain text from ACP content blocks (dict, list, or str)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return _extract_text_from_content(content["content"])
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            part = _extract_text_from_content(item)
            if part:
                parts.append(part)
        return "".join(parts)
    return ""


def _extract_notification_text(msg: Dict[str, Any]) -> str:
    """Extract streamed assistant text from an ACP JSON-RPC notification."""
    method = msg.get("method", "")
    params = msg.get("params")
    if not isinstance(params, dict):
        return ""

    if method == "session/update":
        update = params.get("update")
        if not isinstance(update, dict):
            return ""
        update_type = str(update.get("sessionUpdate") or update.get("type") or "")
        # Ignore internal thought chunks when collecting final assistant output
        if "thought" in update_type.lower():
            return ""
        if "agent_message" in update_type.lower() or "message" in update_type.lower():
            return _extract_text_from_content(update.get("content") or update.get("text"))
        if "text" in update and isinstance(update["text"], str):
            return update["text"]
        return ""

    # Fallback for non-standard ACP notification shapes
    if "content" in params:
        return _extract_text_from_content(params["content"])
    if isinstance(params.get("text"), str):
        return params["text"]
    return ""


class ACPAdapter(BaseAdapter):
    """Adapter communicating with ACP-compatible agents over stdio JSON-RPC 2.0."""

    kind = TransportKind.ACP

    async def _send_rpc(
        self,
        proc: asyncio.subprocess.Process,
        payload: Dict[str, Any],
    ) -> None:
        if proc.stdin is None:
            raise AdapterError("ACP subprocess stdin is not available.", recoverable=True)
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        proc.stdin.write(line.encode("utf-8"))
        await proc.stdin.drain()

    async def _wait_for_response(
        self,
        proc: asyncio.subprocess.Process,
        request_id: int,
        timeout: float,
        collected_chunks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if proc.stdout is None:
            raise AdapterError("ACP subprocess stdout is not available.", recoverable=True)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError()

            raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
            if not raw_line:
                stderr_text = ""
                if proc.stderr is not None:
                    try:
                        stderr_bytes = await asyncio.wait_for(proc.stderr.read(), timeout=1.0)
                        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                    except Exception:  # noqa: BLE001
                        pass
                raise AdapterError(
                    f"ACP process closed stdout unexpectedly. {stderr_text[:400]}".strip(),
                    recoverable=True,
                )

            text_line = raw_line.decode("utf-8", errors="replace").strip()
            if not text_line:
                continue

            try:
                msg = json.loads(text_line)
            except json.JSONDecodeError:
                # Ignore non-JSON log lines emitted on stdout
                continue

            if not isinstance(msg, dict):
                continue

            if msg.get("id") == request_id and ("result" in msg or "error" in msg):
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise AdapterError(f"ACP RPC error: {err_msg}", recoverable=True)
                result = msg.get("result")
                return result if isinstance(result, dict) else {"value": result}

            if collected_chunks is not None and "method" in msg:
                chunk = _extract_notification_text(msg)
                if chunk:
                    collected_chunks.append(chunk)

    async def _terminate_proc(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:  # noqa: BLE001
                    pass

    async def _probe_handshake(self, exe: str, args: List[str], timeout: float = 5.0) -> bool:
        argv = build_exec_argv(exe, args)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await self._send_rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {},
                        "clientInfo": {"name": "omni-agent-hub", "version": "0.1.0"},
                    },
                },
            )
            await self._wait_for_response(proc, request_id=1, timeout=timeout)
            return True
        except Exception:  # noqa: BLE001
            return False
        finally:
            await self._terminate_proc(proc)

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        exe = resolve_executable(transport.command, transport.fallback_commands)
        if not exe:
            tried = ", ".join(c for c in [transport.command, *transport.fallback_commands] if c)
            return TransportProbe(
                kind=self.kind,
                available=False,
                message=f"ACP executable not found ({tried}).",
            )

        version: Optional[str] = None
        if transport.version_args:
            try:
                _, stdout, stderr = await run_subprocess_capture(
                    exe,
                    transport.version_args,
                    timeout=8.0,
                )
                raw = stdout or stderr
                if raw:
                    version = raw.splitlines()[0].strip()[:120]
            except Exception:  # noqa: BLE001
                pass

        # Fast check: does --help mention acp?
        help_mentions_acp = False
        try:
            _, h_out, h_err = await run_subprocess_capture(
                exe,
                transport.help_args or ["--help"],
                timeout=8.0,
            )
            help_text = f"{h_out}\n{h_err}".lower()
            help_mentions_acp = "acp" in help_text
        except Exception:  # noqa: BLE001
            pass

        if help_mentions_acp:
            return TransportProbe(
                kind=self.kind,
                available=True,
                version=version,
                resolved_target=exe,
                detected_flags=["acp"],
                message=f"ACP ready ({Path(exe).name})",
            )

        # Fallback: attempt short initialize handshake
        handshake_ok = await self._probe_handshake(exe, list(transport.args), timeout=5.0)
        if handshake_ok:
            return TransportProbe(
                kind=self.kind,
                available=True,
                version=version,
                resolved_target=exe,
                detected_flags=["acp", "initialize"],
                message=f"ACP handshake verified ({Path(exe).name})",
            )

        return TransportProbe(
            kind=self.kind,
            available=False,
            version=version,
            resolved_target=exe,
            message=f"Executable '{Path(exe).name}' found, but ACP subcommand/handshake unavailable.",
        )

    async def invoke(
        self,
        spec: AgentSpec,
        transport: TransportConfig,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        exe = resolve_executable(transport.command, transport.fallback_commands)
        if not exe:
            raise AdapterError(
                f"ACP executable '{transport.command}' not found on PATH.",
                recoverable=True,
            )

        effective_timeout = float(timeout if timeout is not None else transport.timeout_seconds)
        argv = build_exec_argv(exe, list(transport.args))
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")

        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd or None,
            env=env,
        )

        chunks: List[str] = []
        try:
            # 1. initialize
            await self._send_rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {},
                        "clientInfo": {"name": "omni-agent-hub", "version": "0.1.0"},
                    },
                },
            )
            init_result = await self._wait_for_response(
                proc, request_id=1, timeout=min(15.0, effective_timeout)
            )

            # 2. session/new
            await self._send_rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {
                        "cwd": cwd or os.getcwd(),
                        "mcpServers": [],
                    },
                },
            )
            session_result = await self._wait_for_response(
                proc, request_id=2, timeout=min(15.0, effective_timeout)
            )
            session_id = (
                session_result.get("sessionId")
                or session_result.get("session_id")
                or session_result.get("id")
            )
            if not session_id:
                raise AdapterError(
                    f"ACP session/new did not return a sessionId: {session_result}",
                    recoverable=True,
                )

            # 3. session/prompt
            await self._send_rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": session_id,
                        "prompt": [{"type": "text", "text": prompt}],
                    },
                },
            )
            prompt_result = await self._wait_for_response(
                proc,
                request_id=3,
                timeout=effective_timeout,
                collected_chunks=chunks,
            )

            output = "".join(chunks).strip()
            if not output:
                output = _extract_text_from_content(
                    prompt_result.get("content")
                    or prompt_result.get("output")
                    or prompt_result.get("text")
                ).strip()

            metadata: Dict[str, Any] = {
                "executable": exe,
                "session_id": session_id,
                "stop_reason": prompt_result.get("stopReason"),
                "agent_info": init_result.get("agentInfo"),
            }
            return output, metadata
        except asyncio.TimeoutError as exc:
            raise AdapterError(
                f"ACP invocation timed out after {int(effective_timeout)}s.",
                recoverable=True,
            ) from exc
        finally:
            await self._terminate_proc(proc)
