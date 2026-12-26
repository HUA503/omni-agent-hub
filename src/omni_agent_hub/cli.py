"""Click + Rich CLI for Omni Agent Hub."""

from __future__ import annotations

import asyncio
import threading
import webbrowser
from typing import List, Optional, Tuple

import click
import uvicorn
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__
from .adapters import AdapterExecutor
from .config import AgentRegistry, DEFAULT_USER_AGENTS_FILE
from .doctor import Doctor
from .models import (
    AgentHealth,
    AgentSpec,
    DispatchResult,
    ExecutionMode,
    HealthStatus,
    TaskRequest,
    TransportConfig,
    TransportKind,
)
from .orchestrator import Orchestrator
from .storage import TaskStore

console = Console()

STATUS_STYLES = {
    HealthStatus.READY: ("READY", "bold green"),
    HealthStatus.DEGRADED: ("DEGRADED", "bold yellow"),
    HealthStatus.UNAVAILABLE: ("UNAVAILABLE", "bold red"),
    HealthStatus.UNKNOWN: ("UNKNOWN", "dim"),
}


def _build_services() -> Tuple[AgentRegistry, AdapterExecutor, TaskStore]:
    return AgentRegistry(), AdapterExecutor(), TaskStore()


def _split_csv(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]


def _render_health_table(health_list: List[AgentHealth], summary: dict) -> None:
    table = Table(
        title="Omni Agent Hub · Doctor 体检报告",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("Agent", style="bold white", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Active Transport", style="magenta", no_wrap=True)
    table.add_column("Version", style="green")
    table.add_column("Repair Hints / Details", style="yellow")

    for h in health_list:
        label, style = STATUS_STYLES.get(h.status, (h.status.value.upper(), "white"))
        transport_str = h.active_transport.value if h.active_transport else "—"
        version_str = h.version or "—"
        hints_str = "\n".join(f"• {hint}" for hint in h.hints) if h.hints else "✓ 正常"
        table.add_row(
            f"{h.agent_name}\n[dim]@{h.agent_id}[/dim]",
            Text(label, style=style),
            transport_str,
            version_str,
            hints_str,
        )

    console.print(table)
    console.print(
        f"[bold green]Ready:[/bold green] {summary.get('ready', 0)}   "
        f"[bold yellow]Degraded:[/bold yellow] {summary.get('degraded', 0)}   "
        f"[bold red]Unavailable:[/bold red] {summary.get('unavailable', 0)}   "
        f"[dim]Total: {summary.get('total', len(health_list))}[/dim]"
    )


def _render_agents_table(specs: List[AgentSpec]) -> None:
    table = Table(
        title="Omni Agent Hub · Registered Agents",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("ID / Name", style="bold white")
    table.add_column("Aliases", style="cyan")
    table.add_column("Capabilities", style="green")
    table.add_column("Transport Chain", style="magenta")

    for spec in specs:
        chain = " → ".join(
            f"{t.kind.value}({t.priority})" for t in spec.sorted_transports()
        ) or "none"
        status_tag = "" if spec.enabled else " [dim](disabled)[/dim]"
        table.add_row(
            f"@{spec.id}{status_tag}\n[dim]{spec.name}[/dim]",
            ", ".join(spec.aliases) or "—",
            ", ".join(spec.capabilities) or "—",
            chain,
        )

    console.print(table)


def _render_dispatch_result(dispatch: DispatchResult) -> None:
    route = dispatch.route
    plan_lines = [
        f"[bold]Mode:[/bold] {dispatch.mode.value}   "
        f"[bold]Router:[/bold] {route.router_type}   "
        f"[bold]Selected:[/bold] {', '.join('@' + a for a in route.selected_agents) or 'none'}   "
        f"[bold]Total:[/bold] {dispatch.duration_ms} ms",
    ]
    if route.reasoning:
        plan_lines.append(f"[bold]Reasoning:[/bold] {route.reasoning}")
    if route.subtasks:
        plan_lines.append("[bold]Subtasks:[/bold]")
        for st in route.subtasks:
            reason_suffix = f" [dim]({st.reason})[/dim]" if st.reason else ""
            plan_lines.append(f"  • [cyan]#{st.id}[/cyan] {st.title} → [bold magenta]@{st.assigned_agent}[/bold magenta]{reason_suffix}")

    console.print(
        Panel(
            "\n".join(plan_lines),
            title=f"Routing Plan · Task {dispatch.task_id[:8]}",
            border_style="bright_blue",
            box=box.ROUNDED,
        )
    )

    for res in dispatch.results:
        transport_label = res.transport_used.value if res.transport_used else "none"
        status_badge = "[bold green]SUCCESS[/bold green]" if res.success else "[bold red]FAILED[/bold red]"
        subtask_tag = f" #{res.subtask_id}" if res.subtask_id else ""
        title = (
            f"{res.agent_name} (@{res.agent_id}){subtask_tag} · "
            f"\\[{transport_label}] · {res.duration_ms} ms · {status_badge}"
        )

        if res.fallback_attempts:
            console.print(
                f"  [yellow]Fallback attempts ({res.agent_id}):[/yellow] "
                + " → ".join(res.fallback_attempts)
            )

        if res.success:
            body = Markdown(res.output or "_(empty output)_")
            border = "green"
        else:
            err_text = res.error or "Unknown execution error"
            if res.output:
                err_text = f"{err_text}\n\n{res.output}"
            body = Text(err_text, style="red")
            border = "red"

        console.print(Panel(body, title=title, border_style=border, box=box.ROUNDED))


@click.group(help="Omni Agent Hub — Update-resilient multi-agent orchestration hub.")
@click.version_option(version=__version__, prog_name="omni-hub")
def main() -> None:
    """CLI entrypoint for omni-hub."""


@main.command()
def doctor() -> None:
    """Probe all configured local & cloud agents and show repair hints."""
    registry, executor, store = _build_services()
    doc = Doctor(registry, executor, store)
    with console.status("[bold cyan]正在体检所有 Agent 通道...[/bold cyan]"):
        health_list = asyncio.run(doc.run())
    summary = doc.summarize(health_list)
    _render_health_table(health_list, summary)


@main.command()
@click.option("--all", "include_disabled", is_flag=True, default=False, help="Include disabled agents.")
def agents(include_disabled: bool) -> None:
    """List all configured agents, capabilities, aliases, and transport chains."""
    registry, _, _ = _build_services()
    specs = registry.list_agents(include_disabled=include_disabled)
    _render_agents_table(specs)


@main.command()
@click.argument("prompt_parts", nargs=-1, required=True)
@click.option(
    "--mode",
    type=click.Choice(["auto", "direct", "broadcast", "pipeline"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Execution mode.",
)
@click.option("--agent", "target_agents", multiple=True, help="Target agent ID or alias (repeatable).")
@click.option("--cwd", default=None, help="Working directory for local coding agents.")
@click.option("--no-decompose", is_flag=True, default=False, help="Disable automatic task decomposition.")
@click.option("--no-fallback", is_flag=True, default=False, help="Disable automatic transport/agent fallback.")
def ask(
    prompt_parts: Tuple[str, ...],
    mode: str,
    target_agents: Tuple[str, ...],
    cwd: Optional[str],
    no_decompose: bool,
    no_fallback: bool,
) -> None:
    """Dispatch a task to one or more agents."""
    prompt = " ".join(prompt_parts).strip()
    registry, executor, store = _build_services()
    orchestrator = Orchestrator(registry, executor, store)

    request = TaskRequest(
        prompt=prompt,
        mode=ExecutionMode(mode.lower()),
        target_agents=list(target_agents),
        cwd=cwd,
        decompose=not no_decompose,
        allow_fallback=not no_fallback,
    )

    with console.status("[bold cyan]正在路由并调度 Agent...[/bold cyan]") as status:
        def _on_event(event: dict) -> None:
            msg = event.get("message") or event.get("event") or ""
            if msg:
                status.update(f"[bold cyan]{msg}[/bold cyan]")

        dispatch = asyncio.run(orchestrator.dispatch(request, on_event=_on_event))

    _render_dispatch_result(dispatch)


@main.command()
@click.option(
    "--mode",
    type=click.Choice(["auto", "direct", "broadcast", "pipeline"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Initial execution mode.",
)
def chat(mode: str) -> None:
    """Interactive multi-agent REPL supporting @mentions and slash commands."""
    registry, executor, store = _build_services()
    doc = Doctor(registry, executor, store)
    orchestrator = Orchestrator(registry, executor, store)
    current_mode = ExecutionMode(mode.lower())

    console.print(
        Panel(
            "[bold]欢迎使用 Omni Agent Hub 交互式多智能体控制台[/bold]\n"
            "• 直接输入任务，支持 [cyan]@codex[/cyan] / [cyan]@反重力[/cyan] / [cyan]@豆包[/cyan] / [cyan]@opencode[/cyan] 点名\n"
            "• 命令: [magenta]/doctor[/magenta] · [magenta]/agents[/magenta] · "
            "[magenta]/mode <auto|direct|broadcast|pipeline>[/magenta] · [magenta]/exit[/magenta]",
            title=f"omni-hub chat v{__version__} · mode={current_mode.value}",
            border_style="cyan",
        )
    )

    while True:
        try:
            raw = console.input(f"[bold cyan]omni({current_mode.value})>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye![/dim]")
            break

        if not raw:
            continue

        if raw in ("/exit", "/quit", "exit", "quit"):
            console.print("[dim]Bye![/dim]")
            break

        if raw == "/doctor":
            with console.status("[bold cyan]正在体检所有 Agent...[/bold cyan]"):
                health_list = asyncio.run(doc.run())
            _render_health_table(health_list, doc.summarize(health_list))
            continue

        if raw == "/agents":
            _render_agents_table(registry.list_agents())
            continue

        if raw.startswith("/mode"):
            parts = raw.split()
            if len(parts) != 2 or parts[1].lower() not in ("auto", "direct", "broadcast", "pipeline"):
                console.print("[yellow]用法: /mode <auto|direct|broadcast|pipeline>[/yellow]")
            else:
                current_mode = ExecutionMode(parts[1].lower())
                console.print(f"[green]已切换执行模式为: {current_mode.value}[/green]")
            continue

        request = TaskRequest(prompt=raw, mode=current_mode)
        with console.status("[bold cyan]正在调度 Agent...[/bold cyan]"):
            dispatch = asyncio.run(orchestrator.dispatch(request))
        _render_dispatch_result(dispatch)


@main.command("add-agent")
@click.option("--id", "agent_id", default=None, help="Unique agent ID (e.g. my-agent).")
@click.option("--name", default=None, help="Display name.")
@click.option("--aliases", default=None, help="Comma-separated aliases.")
@click.option("--description", default="", help="Short description.")
@click.option("--capabilities", default=None, help="Comma-separated capability tags.")
@click.option("--keywords", default=None, help="Comma-separated routing keywords.")
@click.option(
    "--kind",
    type=click.Choice(["cli", "openai_api"], case_sensitive=False),
    default=None,
    help="Transport kind.",
)
@click.option("--command", default=None, help="CLI executable name/path (for kind=cli).")
@click.option("--subcommand", default=None, help="Optional CLI subcommand (for kind=cli).")
@click.option("--prompt-mode", type=click.Choice(["stdin", "arg", "flag"]), default="stdin", show_default=True)
@click.option("--prompt-flag", default=None, help="Prompt flag when prompt-mode=flag (e.g. -p).")
@click.option("--base-url", default=None, help="OpenAI-compatible base URL (for kind=openai_api).")
@click.option("--api-key-env", default=None, help="Environment variable holding the API key.")
@click.option("--model", default=None, help="Model name (for kind=openai_api).")
def add_agent(
    agent_id: Optional[str],
    name: Optional[str],
    aliases: Optional[str],
    description: str,
    capabilities: Optional[str],
    keywords: Optional[str],
    kind: Optional[str],
    command: Optional[str],
    subcommand: Optional[str],
    prompt_mode: str,
    prompt_flag: Optional[str],
    base_url: Optional[str],
    api_key_env: Optional[str],
    model: Optional[str],
) -> None:
    """Register a new CLI or OpenAI-compatible API agent into ~/.omni-agent-hub/agents.yaml."""
    interactive = not (agent_id and name and kind)
    if interactive:
        console.print(Panel("交互式向导：注册新 Agent 到本地配置", border_style="cyan"))

    agent_id = (agent_id or click.prompt("Agent ID (例如 my-agent)")).strip().lower()
    name = (name or click.prompt("显示名称 (例如 My Agent)")).strip()
    if aliases is None and interactive:
        aliases = click.prompt("别名 Aliases (逗号分隔，可留空)", default="", show_default=False)
    if not description and interactive:
        description = click.prompt("简介 Description (可留空)", default="", show_default=False)
    if capabilities is None and interactive:
        capabilities = click.prompt("能力标签 Capabilities (逗号分隔)", default="qa", show_default=True)
    if keywords is None and interactive:
        keywords = click.prompt("路由关键词 Keywords (逗号分隔，可留空)", default="", show_default=False)

    kind_val = (
        kind
        or click.prompt(
            "通道类型 Transport kind",
            type=click.Choice(["cli", "openai_api"], case_sensitive=False),
            default="cli",
        )
    ).lower()

    if kind_val == "cli":
        command = (command or click.prompt("CLI 命令 (例如 claude / codex)")).strip()
        if subcommand is None and interactive:
            subcommand = click.prompt("子命令 Subcommand (可留空)", default="", show_default=False).strip() or None
        if interactive:
            prompt_mode = click.prompt(
                "Prompt 传递方式",
                type=click.Choice(["stdin", "arg", "flag"]),
                default=prompt_mode,
            )
            if prompt_mode == "flag" and not prompt_flag:
                prompt_flag = click.prompt("Prompt Flag (例如 -p)", default="-p")
        transport = TransportConfig(
            kind=TransportKind.CLI,
            priority=10,
            command=command,
            subcommand=subcommand,
            prompt_mode=prompt_mode,
            prompt_flag=prompt_flag,
        )
    else:
        base_url = (base_url or click.prompt("Base URL (例如 https://api.openai.com/v1)")).strip()
        model = (model or click.prompt("Model 名称 (例如 gpt-4o-mini)")).strip()
        if api_key_env is None and interactive:
            api_key_env = click.prompt("API Key 环境变量名 (留空表示免密钥)", default="", show_default=False).strip() or None
        extra = {} if api_key_env else {"require_api_key": False}
        transport = TransportConfig(
            kind=TransportKind.OPENAI_API,
            priority=10,
            base_url=base_url,
            api_key_env=api_key_env,
            model=model,
            extra=extra,
        )

    spec = AgentSpec(
        id=agent_id,
        name=name,
        aliases=_split_csv(aliases),
        description=description,
        capabilities=_split_csv(capabilities),
        keywords=_split_csv(keywords),
        transports=[transport],
    )

    registry, _, _ = _build_services()
    registry.upsert_user_agent(spec)
    console.print(
        f"[bold green]✓ 已保存 Agent @{spec.id} ({spec.name}) 到 {DEFAULT_USER_AGENTS_FILE}[/bold green]"
    )


@main.command()
@click.option("--limit", default=10, show_default=True, type=int, help="Number of recent dispatches to show.")
def history(limit: int) -> None:
    """Show recent task dispatches from local SQLite history."""
    _, _, store = _build_services()
    dispatches = store.list_dispatches(limit=limit)
    if not dispatches:
        console.print("[dim]暂无历史调度记录。[/dim]")
        return

    table = Table(
        title=f"Recent Dispatches (last {len(dispatches)})",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Task ID", style="dim", no_wrap=True)
    table.add_column("Mode", style="magenta", no_wrap=True)
    table.add_column("Agents", style="cyan")
    table.add_column("Status", no_wrap=True)
    table.add_column("Duration", justify="right", no_wrap=True)
    table.add_column("Prompt", overflow="fold")

    for d in dispatches:
        status_text = Text("OK", style="bold green") if d.success else Text("FAIL", style="bold red")
        agents_str = ", ".join(d.route.selected_agents) if d.route else "—"
        prompt_preview = d.prompt if len(d.prompt) <= 72 else d.prompt[:69] + "..."
        table.add_row(
            d.task_id[:8],
            d.mode.value,
            agents_str,
            status_text,
            f"{d.duration_ms} ms",
            prompt_preview,
        )

    console.print(table)


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host.")
@click.option("--port", default=8765, show_default=True, type=int, help="Bind port.")
@click.option(
    "--open/--no-open",
    "open_browser",
    default=False,
    show_default=True,
    help="Open the Web Console in the default browser after startup.",
)
def serve(host: str, port: int, open_browser: bool) -> None:
    """Launch the Omni Agent Hub FastAPI + Web UI server."""
    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{browser_host}:{port}"
    console.print(
        Panel(
            f"[bold green]Omni Agent Hub Web UI & API 已启动[/bold green]\n"
            f"访问地址: [bold cyan]{url}[/bold cyan]\n"
            f"API 文档: [dim]{url}/docs[/dim]",
            title=f"omni-hub serve v{__version__}",
            border_style="green",
        )
    )
    if open_browser:
        timer = threading.Timer(1.0, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    uvicorn.run("omni_agent_hub.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
