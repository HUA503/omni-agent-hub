"""Windows Desktop UI Automation (UIA) fallback adapter for GUI desktop agents."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..models import AgentSpec, TransportConfig, TransportKind, TransportProbe
from .base import AdapterError, BaseAdapter


def _discover_desktop_exe(transport: TransportConfig) -> Optional[str]:
    """Search configured exe_paths and common Windows install directories."""
    candidates: List[str] = list(transport.exe_paths)

    app_name = (transport.app_name or "").strip()
    if app_name:
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        appdata = os.environ.get("APPDATA", "")
        if local_appdata:
            candidates.extend(
                [
                    str(Path(local_appdata) / app_name / f"{app_name}.exe"),
                    str(Path(local_appdata) / app_name / "Application" / f"{app_name}.exe"),
                    str(Path(local_appdata) / "Programs" / app_name / f"{app_name}.exe"),
                ]
            )
        if appdata:
            candidates.append(str(Path(appdata) / app_name / f"{app_name}.exe"))

    for raw in candidates:
        expanded = os.path.expandvars(raw)
        path_obj = Path(expanded)
        if path_obj.is_file():
            return str(path_obj)

    # Also check if app install directory itself exists (e.g. %LOCALAPPDATA%\Doubao)
    if app_name:
        for env_var in ("LOCALAPPDATA", "APPDATA"):
            base = os.environ.get(env_var)
            if base:
                app_dir = Path(base) / app_name
                if app_dir.is_dir():
                    for exe in app_dir.rglob("*.exe"):
                        if exe.stem.lower() == app_name.lower():
                            return str(exe)
                    return str(app_dir)

    return None


async def _find_running_window(app_name: Optional[str], title_pattern: Optional[str]) -> Optional[str]:
    """Check via PowerShell Get-Process whether a matching desktop window is running."""
    if sys.platform != "win32":
        return None

    ps_script = r"""
$ErrorActionPreference = 'SilentlyContinue'
$appName = $env:OMNI_UIA_APP
$pattern = $env:OMNI_UIA_PATTERN
$procs = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 }
foreach ($p in $procs) {
    $title = [string]$p.MainWindowTitle
    $name = [string]$p.ProcessName
    if ($pattern -and $title -match $pattern) {
        Write-Output "$name|$title"
        exit 0
    }
    if ($appName -and $name -ieq $appName) {
        Write-Output "$name|$title"
        exit 0
    }
}
"""
    env = os.environ.copy()
    env["OMNI_UIA_APP"] = app_name or ""
    env["OMNI_UIA_PATTERN"] = title_pattern or ""

    try:
        proc = await asyncio.create_subprocess_exec(
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            ps_script,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        line = stdout_b.decode("utf-8", errors="replace").strip().splitlines()
        if line and line[0].strip():
            return line[0].strip()
    except Exception:  # noqa: BLE001
        return None
    return None


class DesktopUIAAdapter(BaseAdapter):
    """Windows .NET UIAutomationClient fallback adapter for desktop GUI agents (e.g. Doubao)."""

    kind = TransportKind.DESKTOP_UIA

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        if sys.platform != "win32":
            return TransportProbe(
                kind=self.kind,
                available=False,
                message="Desktop UIA fallback is only supported on Windows.",
            )

        exe_path = _discover_desktop_exe(transport)
        running = await _find_running_window(transport.app_name, transport.window_title_pattern)

        if running:
            return TransportProbe(
                kind=self.kind,
                available=True,
                resolved_target=exe_path or running,
                detected_flags=["running_window"],
                message=f"Desktop app running ({running}) — GUI fallback transport.",
            )

        if exe_path:
            return TransportProbe(
                kind=self.kind,
                available=True,
                resolved_target=exe_path,
                detected_flags=["installed"],
                message=f"Desktop app installed at {exe_path} (GUI fallback; launch app before invoking or configure API key).",
            )

        return TransportProbe(
            kind=self.kind,
            available=False,
            message=f"Desktop app '{transport.app_name or spec.name}' not found or not running.",
        )

    async def invoke(
        self,
        spec: AgentSpec,
        transport: TransportConfig,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if sys.platform != "win32":
            raise AdapterError(
                "Desktop UIA adapter is only supported on Windows.",
                recoverable=True,
            )

        api_hint = self._api_fallback_hint(spec)
        running = await _find_running_window(transport.app_name, transport.window_title_pattern)
        if not running:
            exe_path = _discover_desktop_exe(transport)
            launch_tip = f"请先打开 {exe_path}" if exe_path else f"请先安装并打开 {transport.app_name or spec.name} 桌面端"
            raise AdapterError(
                f"{spec.name} 桌面窗口未运行，无法执行 UIA 自动化。{launch_tip}，{api_hint}",
                recoverable=True,
            )

        ps_script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Windows.Forms

$pattern = $env:OMNI_UIA_PATTERN
$appName = $env:OMNI_UIA_APP
$promptText = $env:OMNI_UIA_PROMPT

$root = [System.Windows.Automation.AutomationElement]::RootElement
$winCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Window
)
$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $winCond)

$targetWin = $null
foreach ($w in $windows) {
    $name = [string]$w.Current.Name
    if (($pattern -and $name -match $pattern) -or ($appName -and $name -like "*$appName*")) {
        $targetWin = $w
        break
    }
}

if (-not $targetWin) {
    Write-Error "WINDOW_NOT_FOUND"
    exit 2
}

try {
    $wp = $targetWin.GetCurrentPattern([System.Windows.Automation.WindowPattern]::Pattern)
    if ($wp.Current.WindowVisualState -eq [System.Windows.Automation.WindowVisualState]::Minimized) {
        $wp.SetWindowVisualState([System.Windows.Automation.WindowVisualState]::Normal)
    }
} catch {}

$targetWin.SetFocus()
Start-Sleep -Milliseconds 300

# Locate an editable input control inside the window
$editCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Edit
)
$inputEl = $targetWin.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $editCond)
if (-not $inputEl) {
    $docCond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Document
    )
    $inputEl = $targetWin.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $docCond)
}

if (-not $inputEl) {
    Write-Error "INPUT_CONTROL_NOT_FOUND"
    exit 3
}

$inputEl.SetFocus()
Start-Sleep -Milliseconds 200
Set-Clipboard -Value $promptText
[System.Windows.Forms.SendKeys]::SendWait('^v')
Start-Sleep -Milliseconds 200
[System.Windows.Forms.SendKeys]::SendWait('{ENTER}')

Write-Output ("SENT_TO:" + $targetWin.Current.Name)
"""
        env = os.environ.copy()
        env["OMNI_UIA_PATTERN"] = transport.window_title_pattern or ""
        env["OMNI_UIA_APP"] = transport.app_name or spec.name
        env["OMNI_UIA_PROMPT"] = prompt

        effective_timeout = float(min(timeout or transport.timeout_seconds, 30))
        try:
            proc = await asyncio.create_subprocess_exec(
                "powershell",
                "-NoProfile",
                "-STA",
                "-NonInteractive",
                "-Command",
                ps_script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=effective_timeout,
            )
        except asyncio.TimeoutError as exc:
            raise AdapterError(
                f"Desktop UIA automation timed out after {int(effective_timeout)}s. {api_hint}",
                recoverable=True,
            ) from exc

        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()

        if proc.returncode != 0:
            raise AdapterError(
                f"Desktop UIA automation could not drive '{transport.app_name or spec.name}' "
                f"(exit {proc.returncode}: {stderr[:300]}). {api_hint}",
                recoverable=True,
            )

        window_title = stdout.replace("SENT_TO:", "", 1).strip() or running
        output = (
            f"[Desktop UIA] 已将提示词发送到桌面窗口「{window_title}」。"
            f"由于桌面端回复无法稳定无头读取，请在桌面端查看完整回复，{api_hint}"
        )
        return output, {
            "window": window_title,
            "mode": "desktop_uia",
            "web_url": transport.web_url,
        }

    @staticmethod
    def _api_fallback_hint(spec: AgentSpec) -> str:
        for t in spec.transports:
            if t.kind == TransportKind.OPENAI_API and t.api_key_env:
                return f"或配置环境变量 {t.api_key_env} 启用稳定的 API 模式。"
        return "或配置对应的 API 模式以获得完整无头响应。"
