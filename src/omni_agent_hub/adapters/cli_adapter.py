"""CLI transport adapter with Windows-safe executable resolution and help-based flag probing."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..models import AgentSpec, TransportConfig, TransportKind, TransportProbe
from .base import AdapterError, BaseAdapter

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
HELP_CACHE_TTL_SECONDS = 300.0

# Cache: (resolved_exe_path, help_args_tuple) -> (timestamp, help_text)
_HELP_CACHE: Dict[Tuple[str, Tuple[str, ...]], Tuple[float, str]] = {}


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape sequences."""
    return ANSI_ESCAPE_RE.sub("", text)


def _windows_search_dirs() -> List[Path]:
    dirs: List[Path] = []
    seen: set[str] = set()

    raw_paths = os.environ.get("PATH", "").split(os.pathsep)
    appdata = os.environ.get("APPDATA")
    localappdata = os.environ.get("LOCALAPPDATA")
    if appdata:
        raw_paths.append(str(Path(appdata) / "npm"))
    if localappdata:
        raw_paths.append(str(Path(localappdata) / "Microsoft" / "WindowsApps"))

    for entry in raw_paths:
        cleaned = entry.strip().strip('"')
        if not cleaned:
            continue
        norm = os.path.normcase(os.path.normpath(cleaned))
        if norm in seen:
            continue
        seen.add(norm)
        path_obj = Path(cleaned)
        if path_obj.is_dir():
            dirs.append(path_obj)
    return dirs


def resolve_executable(
    command: Optional[str],
    fallback_commands: Sequence[str] = (),
) -> Optional[str]:
    """Resolve an executable path safely across platforms.

    On Windows, prefers ``.exe`` / ``.cmd`` / ``.bat`` over ``.ps1`` so PowerShell
    ExecutionPolicy restrictions do not break CLI execution.
    """
    candidates: List[str] = []
    for item in [command, *fallback_commands]:
        if item and item not in candidates:
            candidates.append(item)

    if not candidates:
        return None

    if sys.platform != "win32":
        for cand in candidates:
            expanded = os.path.expandvars(os.path.expanduser(cand))
            if Path(expanded).is_file():
                return str(Path(expanded).resolve())
            found = shutil.which(expanded)
            if found:
                return found
        return None

    # Windows resolution: prefer .exe/.cmd/.bat/.com over .ps1
    search_dirs = _windows_search_dirs()
    preferred_exts = (".exe", ".cmd", ".bat", ".com")
    ps1_fallback: Optional[str] = None

    for cand in candidates:
        expanded = os.path.expandvars(os.path.expanduser(cand))
        cand_path = Path(expanded)

        # Direct path provided
        if cand_path.parent != Path(".") or cand_path.is_absolute():
            if cand_path.is_file():
                if cand_path.suffix.lower() == ".ps1":
                    sibling = _find_non_ps1_sibling(cand_path)
                    if sibling:
                        return sibling
                    ps1_fallback = ps1_fallback or str(cand_path)
                else:
                    return str(cand_path)
            if not cand_path.suffix:
                for ext in preferred_exts:
                    with_ext = cand_path.with_suffix(ext)
                    if with_ext.is_file():
                        return str(with_ext)
                with_ps1 = cand_path.with_suffix(".ps1")
                if with_ps1.is_file():
                    ps1_fallback = ps1_fallback or str(with_ps1)
            continue

        has_ext = bool(cand_path.suffix)
        for directory in search_dirs:
            if has_ext:
                probe_path = directory / cand
                if probe_path.is_file():
                    if probe_path.suffix.lower() == ".ps1":
                        sibling = _find_non_ps1_sibling(probe_path)
                        if sibling:
                            return sibling
                        ps1_fallback = ps1_fallback or str(probe_path)
                    else:
                        return str(probe_path)
            else:
                for ext in preferred_exts:
                    probe_path = directory / f"{cand}{ext}"
                    if probe_path.is_file():
                        return str(probe_path)
                ps1_path = directory / f"{cand}.ps1"
                if ps1_path.is_file() and ps1_fallback is None:
                    ps1_fallback = str(ps1_path)

        # Fallback to shutil.which
        which_found = shutil.which(cand)
        if which_found:
            which_path = Path(which_found)
            if which_path.suffix.lower() == ".ps1":
                sibling = _find_non_ps1_sibling(which_path)
                if sibling:
                    return sibling
                ps1_fallback = ps1_fallback or which_found
            else:
                return which_found

    return ps1_fallback


def _find_non_ps1_sibling(ps1_path: Path) -> Optional[str]:
    for ext in (".exe", ".cmd", ".bat", ".com"):
        sibling = ps1_path.with_suffix(ext)
        if sibling.is_file():
            return str(sibling)
    return None


def build_exec_argv(executable: str, args: Sequence[str]) -> List[str]:
    """Build argv suitable for ``asyncio.create_subprocess_exec`` on Windows & POSIX."""
    if sys.platform == "win32":
        lower = executable.lower()
        if lower.endswith(".ps1"):
            return [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                executable,
                *args,
            ]
        if lower.endswith((".cmd", ".bat")):
            return ["cmd.exe", "/c", executable, *args]
    return [executable, *args]


async def run_subprocess_capture(
    executable: str,
    args: Sequence[str],
    *,
    stdin_text: Optional[str] = None,
    cwd: Optional[str] = None,
    timeout: float = 15.0,
    on_chunk: Optional[Any] = None,
) -> Tuple[int, str, str]:
    """Run a subprocess asynchronously and return ``(returncode, stdout, stderr)``.

    When ``on_chunk`` is provided, streams stdout lines in real time while still capturing full output.
    """
    import inspect as _inspect

    argv = build_exec_argv(executable, args)
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("NO_COLOR", "1")

    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd or None,
        env=env,
    )

    input_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
    if on_chunk is None:
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=input_bytes),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001
                pass
            raise

        stdout = strip_ansi(stdout_b.decode("utf-8", errors="replace")).strip()
        stderr = strip_ansi(stderr_b.decode("utf-8", errors="replace")).strip()
        return proc.returncode or 0, stdout, stderr

    # Streaming mode: write stdin then read stdout/stderr concurrently
    if input_bytes is not None and proc.stdin is not None:
        try:
            proc.stdin.write(input_bytes)
            await proc.stdin.drain()
            proc.stdin.close()
        except Exception:
            pass

    stdout_lines: List[str] = []
    stderr_lines: List[str] = []

    async def _pump_stdout() -> None:
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            text = strip_ansi(raw.decode("utf-8", errors="replace"))
            stdout_lines.append(text)
            if text.strip():
                try:
                    res = on_chunk(text)
                    if _inspect.isawaitable(res):
                        await res
                except Exception:
                    pass

    async def _pump_stderr() -> None:
        assert proc.stderr is not None
        while True:
            raw = await proc.stderr.readline()
            if not raw:
                break
            stderr_lines.append(strip_ansi(raw.decode("utf-8", errors="replace")))

    try:
        await asyncio.wait_for(
            asyncio.gather(_pump_stdout(), _pump_stderr(), proc.wait()),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await proc.wait()
        except Exception:  # noqa: BLE001
            pass
        raise

    return proc.returncode or 0, "".join(stdout_lines).strip(), "".join(stderr_lines).strip()


class CLIAdapter(BaseAdapter):
    """Adapter for local CLI coding/agent tools with help-driven capability discovery."""

    kind = TransportKind.CLI

    async def _get_help_text(
        self,
        executable: str,
        help_args: Sequence[str],
        timeout: float = 10.0,
    ) -> str:
        cache_key = (executable, tuple(help_args))
        now = time.monotonic()
        cached = _HELP_CACHE.get(cache_key)
        if cached and (now - cached[0]) < HELP_CACHE_TTL_SECONDS:
            return cached[1]

        try:
            _, stdout, stderr = await run_subprocess_capture(
                executable,
                list(help_args),
                timeout=timeout,
            )
            help_text = stdout or stderr
        except Exception:  # noqa: BLE001
            help_text = ""

        _HELP_CACHE[cache_key] = (now, help_text)
        return help_text

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        exe = resolve_executable(transport.command, transport.fallback_commands)
        if not exe:
            tried = ", ".join(c for c in [transport.command, *transport.fallback_commands] if c)
            return TransportProbe(
                kind=self.kind,
                available=False,
                message=f"Executable not found ({tried}).",
            )

        version: Optional[str] = None
        if transport.version_args:
            try:
                rc, stdout, stderr = await run_subprocess_capture(
                    exe,
                    transport.version_args,
                    timeout=10.0,
                )
                raw = stdout or stderr
                if raw:
                    version = raw.splitlines()[0].strip()[:120]
                if rc != 0 and not version:
                    return TransportProbe(
                        kind=self.kind,
                        available=False,
                        resolved_target=exe,
                        message=f"Version check failed with exit code {rc}.",
                    )
            except asyncio.TimeoutError:
                return TransportProbe(
                    kind=self.kind,
                    available=False,
                    resolved_target=exe,
                    message="Version check timed out.",
                )
            except Exception as exc:  # noqa: BLE001
                return TransportProbe(
                    kind=self.kind,
                    available=False,
                    resolved_target=exe,
                    message=f"Failed to run executable: {exc}",
                )

        detected_flags: List[str] = []
        if transport.optional_flags and transport.help_args:
            help_text = await self._get_help_text(exe, transport.help_args)
            for token in transport.optional_flags:
                if token in help_text:
                    detected_flags.append(token)

        return TransportProbe(
            kind=self.kind,
            available=True,
            version=version,
            resolved_target=exe,
            detected_flags=detected_flags,
            message=f"CLI ready ({Path(exe).name})",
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
        exe = resolve_executable(transport.command, transport.fallback_commands)
        if not exe:
            raise AdapterError(
                f"CLI executable '{transport.command}' not found on PATH.",
                recoverable=True,
            )

        effective_timeout = float(timeout if timeout is not None else transport.timeout_seconds)
        resuming_via_subcommand = bool(
            thread_id and not thread_id.startswith("omni:") and transport.resume_subcommand
        )
        effective_help_args = list(transport.help_args)
        if resuming_via_subcommand and transport.subcommand and transport.resume_subcommand:
            effective_help_args = [transport.subcommand, transport.resume_subcommand, "--help"]

        help_text = ""
        if effective_help_args and (
            transport.optional_flags
            or transport.output_file_flag
            or transport.cwd_flag
            or transport.json_output_flag
            or transport.model_flag
            or resuming_via_subcommand
        ):
            help_text = await self._get_help_text(exe, effective_help_args)

        cmd_args: List[str] = list(transport.args)
        if transport.subcommand:
            cmd_args.append(transport.subcommand)
        if resuming_via_subcommand and transport.resume_subcommand:
            cmd_args.append(transport.resume_subcommand)

        # Session flag for CLIs that use `-s <id>` / `--continue` (e.g. opencode)
        if thread_id and not thread_id.startswith("omni:") and not resuming_via_subcommand and transport.session_flag:
            if thread_id == "__continue__":
                cmd_args.append("--continue")
            else:
                cmd_args.extend([transport.session_flag, thread_id])

        injected_flags: List[str] = []
        for token, flags in transport.optional_flags.items():
            if resuming_via_subcommand and token in ("--ephemeral", "--sandbox", "--color"):
                continue
            if token in help_text:
                cmd_args.extend(flags)
                injected_flags.append(token)

        if resuming_via_subcommand and thread_id == "__last__":
            if "--all" in help_text:
                cmd_args.append("--all")
                injected_flags.append("--all")
            cmd_args.append("--last")

        effective_model = (model or spec.default_model or "").strip()
        if effective_model and transport.model_flag:
            if not help_text or transport.model_flag in help_text:
                cmd_args.extend([transport.model_flag, effective_model])
                injected_flags.append(transport.model_flag)

        if transport.json_output_flag:
            if not help_text or transport.json_output_flag in help_text:
                cmd_args.append(transport.json_output_flag)

        if transport.cwd_flag and cwd and not resuming_via_subcommand:
            if not help_text or transport.cwd_flag in help_text:
                cmd_args.extend([transport.cwd_flag, cwd])

        temp_output_path: Optional[Path] = None
        if transport.output_file_flag:
            if not help_text or transport.output_file_flag in help_text:
                fd, tmp_name = tempfile.mkstemp(prefix="omni_hub_out_", suffix=".txt")
                os.close(fd)
                temp_output_path = Path(tmp_name)
                cmd_args.extend([transport.output_file_flag, str(temp_output_path)])

        # Positional [SESSION_ID] goes AFTER [OPTIONS] for `codex exec resume [OPTIONS] [SESSION_ID] [PROMPT]`
        if resuming_via_subcommand and thread_id and thread_id != "__last__":
            cmd_args.append(thread_id)

        stdin_text: Optional[str] = None
        prompt_mode = (transport.prompt_mode or "stdin").lower()
        if prompt_mode == "stdin":
            stdin_text = prompt
        elif prompt_mode == "flag":
            flag = transport.prompt_flag or "-p"
            cmd_args.extend([flag, prompt])
        elif prompt_mode == "arg":
            cmd_args.append(prompt)
        else:
            stdin_text = prompt

        try:
            rc, stdout, stderr = await run_subprocess_capture(
                exe,
                cmd_args,
                stdin_text=stdin_text,
                cwd=cwd,
                timeout=effective_timeout,
                on_chunk=on_chunk,
            )
        except asyncio.TimeoutError as exc:
            if temp_output_path and temp_output_path.exists():
                temp_output_path.unlink(missing_ok=True)
            raise AdapterError(
                f"CLI '{Path(exe).name}' timed out after {int(effective_timeout)}s.",
                recoverable=True,
            ) from exc
        except Exception as exc:  # noqa: BLE001
            if temp_output_path and temp_output_path.exists():
                temp_output_path.unlink(missing_ok=True)
            raise AdapterError(
                f"Failed to execute CLI '{Path(exe).name}': {exc}",
                recoverable=True,
            ) from exc

        file_output = ""
        try:
            if temp_output_path and temp_output_path.is_file():
                raw_file = temp_output_path.read_text(encoding="utf-8", errors="replace")
                file_output = strip_ansi(raw_file).strip()
        finally:
            if temp_output_path and temp_output_path.exists():
                temp_output_path.unlink(missing_ok=True)

        output = file_output or stdout
        if rc != 0 and not output:
            detail = stderr or stdout or f"exit code {rc}"
            raise AdapterError(
                f"CLI '{Path(exe).name}' exited with code {rc}: {detail[:500]}",
                recoverable=True,
            )

        metadata: Dict[str, Any] = {
            "executable": exe,
            "args": cmd_args,
            "returncode": rc,
            "injected_flags": injected_flags,
            "used_output_file": bool(file_output),
        }
        if stderr:
            metadata["stderr"] = stderr[:1000]

        return output, metadata
