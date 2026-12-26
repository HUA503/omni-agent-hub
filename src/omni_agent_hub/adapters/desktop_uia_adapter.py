"""Windows Desktop UI Automation (UIA) adapter for GUI desktop agents.

Supports:
- Automatic executable discovery via configured paths, Windows Registry (HKCU/HKLM Uninstall),
  and common %LOCALAPPDATA% / %APPDATA% directories (resilient to custom install drives and updates).
- Optional auto-launch with Chromium/Electron `--force-renderer-accessibility` so chat DOM text
  is exposed to UI Automation.
- Smart chat input detection (skips top search bars, prefers the bottom-most/widest Edit/Document).
- Clipboard preservation & restoration.
- Before/after UIA text-tree diffing with stabilization polling to read back the desktop reply.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..models import AgentSpec, TransportConfig, TransportKind, TransportProbe
from .base import AdapterError, BaseAdapter

if sys.platform == "win32":
    import winreg  # type: ignore[import-not-found]
else:  # pragma: no cover
    winreg = None


def _clean_registry_path(raw: str) -> Optional[Path]:
    """Extract a clean Path from a Windows Registry DisplayIcon / InstallLocation string."""
    if not raw:
        return None
    cleaned = raw.strip().strip('"')
    # Strip trailing icon index like ",0"
    if "," in cleaned and not Path(cleaned).exists():
        cleaned = cleaned.rsplit(",", 1)[0].strip().strip('"')
    if not cleaned:
        return None
    return Path(os.path.expandvars(cleaned))


def _discover_exe_from_registry(search_terms: List[str], app_name: str) -> Optional[str]:
    """Scan HKCU/HKLM Uninstall registry keys to locate an installed desktop app .exe."""
    if sys.platform != "win32" or winreg is None:
        return None

    lowered_terms = [t.lower() for t in search_terms if t and len(t) >= 2]
    if not lowered_terms:
        return None

    uninstall_subkeys = [
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
    ]

    for hive, subkey_path in uninstall_subkeys:
        try:
            root_key = winreg.OpenKey(hive, subkey_path)
        except OSError:
            continue

        try:
            subkey_count = winreg.QueryInfoKey(root_key)[0]
            for idx in range(subkey_count):
                try:
                    name = winreg.EnumKey(root_key, idx)
                    with winreg.OpenKey(root_key, name) as item_key:
                        display_name = ""
                        install_loc = ""
                        display_icon = ""
                        try:
                            display_name = str(winreg.QueryValueEx(item_key, "DisplayName")[0])
                        except OSError:
                            pass
                        if not display_name:
                            continue
                        dn_lower = display_name.lower()
                        if not any(term in dn_lower for term in lowered_terms):
                            continue

                        try:
                            install_loc = str(winreg.QueryValueEx(item_key, "InstallLocation")[0])
                        except OSError:
                            pass
                        try:
                            display_icon = str(winreg.QueryValueEx(item_key, "DisplayIcon")[0])
                        except OSError:
                            pass

                        # 1. Direct .exe from DisplayIcon
                        icon_path = _clean_registry_path(display_icon)
                        if icon_path:
                            if icon_path.is_file() and icon_path.suffix.lower() == ".exe":
                                return str(icon_path)
                            # e.g., D:\ai\Doubao\icon.ico -> look for D:\ai\Doubao\Doubao.exe
                            if icon_path.parent.is_dir():
                                candidate = _pick_best_exe_in_dir(icon_path.parent, app_name)
                                if candidate:
                                    return candidate

                        # 2. Search InstallLocation
                        loc_path = _clean_registry_path(install_loc)
                        if loc_path and loc_path.is_dir():
                            candidate = _pick_best_exe_in_dir(loc_path, app_name)
                            if candidate:
                                return candidate
                except OSError:
                    continue
        finally:
            winreg.CloseKey(root_key)

    return None


def _pick_best_exe_in_dir(directory: Path, app_name: str) -> Optional[str]:
    """Find the main launcher executable inside an installation directory."""
    if not directory.is_dir():
        return None
    target_stem = app_name.lower().strip()
    # Direct match in root dir
    if target_stem:
        direct = directory / f"{app_name}.exe"
        if direct.is_file():
            return str(direct)
    exes = [
        p
        for p in directory.glob("*.exe")
        if not any(skip in p.stem.lower() for skip in ("uninstall", "update", "setup", "elevate", "crash"))
    ]
    if exes:
        for exe in exes:
            if target_stem and target_stem in exe.stem.lower():
                return str(exe)
        return str(exes[0])
    return None


def _discover_desktop_exe(transport: TransportConfig, spec: Optional[AgentSpec] = None) -> Optional[str]:
    """Search configured exe_paths, Windows Registry, and common Windows install directories."""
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
                    str(Path(local_appdata) / "Programs" / app_name.lower() / f"{app_name}.exe"),
                ]
            )
        if appdata:
            candidates.append(str(Path(appdata) / app_name / f"{app_name}.exe"))

    for raw in candidates:
        expanded = os.path.expandvars(raw)
        path_obj = Path(expanded)
        if path_obj.is_file():
            return str(path_obj)

    # Search Windows Registry (handles custom drives like D:\ai\Doubao\Doubao.exe and auto-updates)
    search_terms: List[str] = []
    if app_name:
        search_terms.append(app_name)
    if spec:
        search_terms.append(spec.name)
        search_terms.extend(spec.aliases)
    reg_exe = _discover_exe_from_registry(search_terms, app_name or (spec.id if spec else ""))
    if reg_exe:
        return reg_exe

    # Fallback: check if app install directory exists under AppData
    if app_name:
        for env_var in ("LOCALAPPDATA", "APPDATA"):
            base = os.environ.get(env_var)
            if base:
                app_dir = Path(base) / app_name
                if app_dir.is_dir():
                    best = _pick_best_exe_in_dir(app_dir, app_name)
                    if best:
                        return best
                    for exe in app_dir.rglob("*.exe"):
                        if exe.stem.lower() == app_name.lower():
                            return str(exe)

    return None


async def _find_running_window(app_name: Optional[str], title_pattern: Optional[str]) -> Optional[str]:
    """Check via PowerShell Get-Process whether a matching desktop window is running."""
    if sys.platform != "win32":
        return None

    ps_script = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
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


async def _launch_desktop_app(
    exe_path: str,
    launch_args: List[str],
    app_name: Optional[str],
    title_pattern: Optional[str],
    wait_seconds: float = 15.0,
) -> Optional[str]:
    """Launch the desktop executable and poll until its window appears."""
    try:
        await asyncio.create_subprocess_exec(
            exe_path,
            *launch_args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return None

    deadline = asyncio.get_running_loop().time() + wait_seconds
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(1.0)
        running = await _find_running_window(app_name, title_pattern)
        if running:
            return running
    return None


class DesktopUIAAdapter(BaseAdapter):
    """Windows .NET UIAutomationClient adapter for desktop GUI agents (Doubao, Codex Desktop, Antigravity, etc.)."""

    kind = TransportKind.DESKTOP_UIA

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        if sys.platform != "win32":
            return TransportProbe(
                kind=self.kind,
                available=False,
                message="Desktop UIA adapter is only supported on Windows.",
            )

        exe_path = _discover_desktop_exe(transport, spec)
        running = await _find_running_window(transport.app_name, transport.window_title_pattern)

        flags: List[str] = []
        if running:
            flags.append("running_window")
        if exe_path:
            flags.append("installed_exe")
        if transport.extra.get("auto_launch", True):
            flags.append("auto_launch")
        if transport.extra.get("read_reply", True):
            flags.append("reply_readback")

        if running:
            return TransportProbe(
                kind=self.kind,
                available=True,
                resolved_target=exe_path or running,
                detected_flags=flags,
                message=f"Desktop app running ({running}) — UIA automation ready.",
            )

        if exe_path:
            return TransportProbe(
                kind=self.kind,
                available=True,
                resolved_target=exe_path,
                detected_flags=flags,
                message=f"Desktop app discovered at {exe_path} (will auto-launch on invoke).",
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
        exe_path = _discover_desktop_exe(transport, spec)
        running = await _find_running_window(transport.app_name, transport.window_title_pattern)
        auto_launched = False

        if not running:
            auto_launch = bool(transport.extra.get("auto_launch", True))
            if auto_launch and exe_path and Path(exe_path).is_file():
                launch_args = list(transport.extra.get("launch_args", []))
                wait_sec = float(transport.extra.get("launch_wait_seconds", 15.0))
                running = await _launch_desktop_app(
                    exe_path,
                    launch_args,
                    transport.app_name,
                    transport.window_title_pattern,
                    wait_seconds=wait_sec,
                )
                auto_launched = running is not None

        if not running:
            launch_tip = f"请先打开 {exe_path}" if exe_path else f"请先安装并打开 {transport.app_name or spec.name} 桌面端"
            raise AdapterError(
                f"{spec.name} 桌面窗口未运行且自动启动未检测到窗口。{launch_tip}，{api_hint}",
                recoverable=True,
            )

        read_reply = bool(transport.extra.get("read_reply", True))
        reply_wait = int(transport.extra.get("reply_wait_seconds", 25))

        ps_script = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName System.Windows.Forms

$pattern = $env:OMNI_UIA_PATTERN
$appName = $env:OMNI_UIA_APP
$promptText = $env:OMNI_UIA_PROMPT
$readReply = ($env:OMNI_UIA_READ_REPLY -eq '1')
$replyWaitSec = [int]$env:OMNI_UIA_REPLY_WAIT

function Get-WindowTexts($win) {
    $texts = New-Object System.Collections.Generic.List[string]
    $textCond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Text
    )
    $els = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $textCond)
    foreach ($el in $els) {
        try {
            $n = [string]$el.Current.Name
            if ($n -and $n.Trim().Length -ge 2) {
                $texts.Add($n.Trim())
            }
        } catch {}
    }
    return $texts
}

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
Start-Sleep -Milliseconds 350

# Collect before-snapshot of visible text nodes
$beforeSet = New-Object 'System.Collections.Generic.HashSet[string]'
if ($readReply) {
    foreach ($t in (Get-WindowTexts $targetWin)) {
        [void]$beforeSet.Add($t)
    }
}

# Locate the best chat input control (skip search bars, pick bottom-most/widest editable control)
$editCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Edit
)
$docCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Document
)
$orCond = New-Object System.Windows.Automation.OrCondition($editCond, $docCond)
$candidates = $targetWin.FindAll([System.Windows.Automation.TreeScope]::Descendants, $orCond)

$bestInput = $null
$bestScore = -1.0
foreach ($c in $candidates) {
    try {
        if (-not $c.Current.IsEnabled -or $c.Current.IsOffscreen) { continue }
        $cname = [string]$c.Current.Name
        if ($cname -match '(?i)(search|搜索|查找|筛选|filter)') { continue }
        $rect = $c.Current.BoundingRectangle
        if ($rect.Width -lt 80 -or $rect.Height -lt 16) { continue }
        # Prefer lower Y (bottom of chat window) and wider input box
        $score = ($rect.Top * 2.0) + ($rect.Width * 0.5)
        if ($c.Current.ControlType -eq [System.Windows.Automation.ControlType]::Edit) {
            $score += 500.0
        }
        if ($score -gt $bestScore) {
            $bestScore = $score
            $bestInput = $c
        }
    } catch {}
}

if (-not $bestInput) {
    Write-Error "INPUT_CONTROL_NOT_FOUND"
    exit 3
}

# Preserve existing clipboard
$prevClip = $null
try { $prevClip = Get-Clipboard -Raw -ErrorAction SilentlyContinue } catch {}

$bestInput.SetFocus()
Start-Sleep -Milliseconds 200
Set-Clipboard -Value $promptText
[System.Windows.Forms.SendKeys]::SendWait('^v')
Start-Sleep -Milliseconds 250
[System.Windows.Forms.SendKeys]::SendWait('{ENTER}')

# Restore previous clipboard
Start-Sleep -Milliseconds 200
if ($null -ne $prevClip) {
    try { Set-Clipboard -Value $prevClip -ErrorAction SilentlyContinue } catch {}
}

$replyText = ""
if ($readReply) {
    $lastJoined = ""
    $stableTicks = 0
    $maxPolls = [Math]::Max(3, [int]($replyWaitSec / 1.5))
    for ($i = 0; $i -lt $maxPolls; $i++) {
        Start-Sleep -Milliseconds 1500
        $after = Get-WindowTexts $targetWin
        $newLines = New-Object System.Collections.Generic.List[string]
        foreach ($line in $after) {
            if (-not $beforeSet.Contains($line) -and $line -ne $promptText.Trim()) {
                $newLines.Add($line)
            }
        }
        $joined = ($newLines -join "`n").Trim()
        if ($joined.Length -gt 0) {
            if ($joined -eq $lastJoined) {
                $stableTicks++
                if ($stableTicks -ge 2) {
                    $replyText = $joined
                    break
                }
            } else {
                $lastJoined = $joined
                $stableTicks = 0
            }
        }
    }
    if (-not $replyText -and $lastJoined) {
        $replyText = $lastJoined
    }
}

$result = @{
    window = [string]$targetWin.Current.Name
    reply = $replyText
} | ConvertTo-Json -Compress
Write-Output ("OMNI_UIA_JSON:" + $result)
"""
        env = os.environ.copy()
        env["OMNI_UIA_PATTERN"] = transport.window_title_pattern or ""
        env["OMNI_UIA_APP"] = transport.app_name or spec.name
        env["OMNI_UIA_PROMPT"] = prompt
        env["OMNI_UIA_READ_REPLY"] = "1" if read_reply else "0"
        env["OMNI_UIA_REPLY_WAIT"] = str(reply_wait)

        effective_timeout = float(max(timeout or transport.timeout_seconds, reply_wait + 15))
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

        window_title = running
        reply_text = ""
        match = re.search(r"OMNI_UIA_JSON:(\{.*\})", stdout, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(1))
                window_title = parsed.get("window") or window_title
                reply_text = (parsed.get("reply") or "").strip()
            except json.JSONDecodeError:
                pass

        if reply_text:
            output = reply_text
        else:
            output = (
                f"[Desktop UIA] 已将提示词发送到桌面窗口「{window_title}」。"
                f"当前应用未向 Windows UIA 暴露回复正文（可在启动参数添加 `--force-renderer-accessibility` 启用回读），"
                f"请在桌面端查看完整回复，{api_hint}"
            )

        return output, {
            "window": window_title,
            "mode": "desktop_uia",
            "exe_path": exe_path,
            "auto_launched": auto_launched,
            "reply_captured": bool(reply_text),
            "web_url": transport.web_url,
        }

    @staticmethod
    def _api_fallback_hint(spec: AgentSpec) -> str:
        for t in spec.transports:
            if t.kind == TransportKind.OPENAI_API and t.api_key_env:
                return f"或配置环境变量 {t.api_key_env} 启用稳定的 API 模式。"
        return "或配置对应的 CLI / API 模式以获得完整无头响应。"


async def focus_or_launch_desktop_app(
    spec: AgentSpec,
    transport: TransportConfig,
) -> Dict[str, Any]:
    """Bring a running desktop agent window to foreground (Win32 SetForegroundWindow) or launch it."""
    if sys.platform != "win32":
        return {"ok": False, "message": "Desktop focus is only supported on Windows."}

    exe_path = _discover_desktop_exe(transport, spec)
    running = await _find_running_window(transport.app_name, transport.window_title_pattern)
    launched = False

    if not running and exe_path and Path(exe_path).is_file():
        launch_args = list(transport.extra.get("launch_args", []))
        running = await _launch_desktop_app(
            exe_path,
            launch_args,
            transport.app_name,
            transport.window_title_pattern,
            wait_seconds=10.0,
        )
        launched = True

    if not running:
        return {
            "ok": False,
            "exe_path": exe_path,
            "message": f"未找到运行中的 {transport.app_name or spec.name} 窗口，且未能自动启动。",
        }

    ps_focus = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Win32Focus {
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
}
"@
$appName = $env:OMNI_UIA_APP
$pattern = $env:OMNI_UIA_PATTERN
$procs = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 }
foreach ($p in $procs) {
    $title = [string]$p.MainWindowTitle
    $name = [string]$p.ProcessName
    if (($pattern -and $title -match $pattern) -or ($appName -and $name -ieq $appName)) {
        [Win32Focus]::ShowWindow($p.MainWindowHandle, 9) | Out-Null
        [Win32Focus]::SetForegroundWindow($p.MainWindowHandle) | Out-Null
        Write-Output "$name|$title"
        exit 0
    }
}
"""
    env = os.environ.copy()
    env["OMNI_UIA_APP"] = transport.app_name or ""
    env["OMNI_UIA_PATTERN"] = transport.window_title_pattern or ""
    try:
        proc = await asyncio.create_subprocess_exec(
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            ps_focus,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        await asyncio.wait_for(proc.communicate(), timeout=5.0)
    except Exception:
        pass

    return {
        "ok": True,
        "window": running,
        "exe_path": exe_path,
        "launched": launched,
        "message": f"已{'启动并' if launched else ''}置顶窗口：{running}",
    }
