"""Comprehensive automated test suite for Omni Agent Hub."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient

from omni_agent_hub.adapters import AdapterError, AdapterExecutor, BaseAdapter
from omni_agent_hub.adapters.cli_adapter import CLIAdapter
from omni_agent_hub.config import AgentRegistry
from omni_agent_hub.doctor import Doctor
from omni_agent_hub.models import (
    AgentHealth,
    AgentRunResult,
    AgentSpec,
    ExecutionMode,
    HealthStatus,
    TaskRequest,
    TransportConfig,
    TransportKind,
    TransportProbe,
)
from omni_agent_hub.orchestrator import Orchestrator
from omni_agent_hub.router import TaskRouter
from omni_agent_hub.server import create_app
from omni_agent_hub.storage import TaskStore


class FakeFailingAdapter(BaseAdapter):
    kind = TransportKind.ACP

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        return TransportProbe(kind=self.kind, available=False, message="primary unavailable")

    async def invoke(
        self,
        spec: AgentSpec,
        transport: TransportConfig,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        raise AdapterError("simulated primary transport failure after agent update")


class FakeWorkingAdapter(BaseAdapter):
    kind = TransportKind.CLI

    async def probe(self, spec: AgentSpec, transport: TransportConfig) -> TransportProbe:
        return TransportProbe(
            kind=self.kind,
            available=True,
            version="2.0.0-test",
            resolved_target="fake-cli",
            detected_flags=["--safe-flag"],
            message="ok",
        )

    async def invoke(
        self,
        spec: AgentSpec,
        transport: TransportConfig,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        return f"[{spec.id}] handled: {prompt}", {"mock": True}


class FakeExecutor(AdapterExecutor):
    """Deterministic executor for orchestrator/router/API tests."""

    def __init__(self, fail_agents: Optional[set[str]] = None) -> None:
        super().__init__()
        self.fail_agents = fail_agents or set()
        self.calls: List[Tuple[str, str]] = []

    async def probe_agent(self, spec: AgentSpec) -> AgentHealth:
        if spec.id in self.fail_agents:
            return AgentHealth(
                agent_id=spec.id,
                agent_name=spec.name,
                status=HealthStatus.DEGRADED,
                active_transport=TransportKind.CLI,
                version="test-1.0",
            )
        return AgentHealth(
            agent_id=spec.id,
            agent_name=spec.name,
            status=HealthStatus.READY,
            active_transport=TransportKind.CLI,
            version="test-1.0",
        )

    async def run_agent(
        self,
        spec: AgentSpec,
        prompt: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
        subtask_id: Optional[str] = None,
    ) -> AgentRunResult:
        self.calls.append((spec.id, prompt))
        if spec.id in self.fail_agents:
            return AgentRunResult(
                agent_id=spec.id,
                agent_name=spec.name,
                subtask_id=subtask_id,
                transport_used=TransportKind.CLI,
                success=False,
                error=f"{spec.id} simulated runtime failure",
                duration_ms=5,
            )
        return AgentRunResult(
            agent_id=spec.id,
            agent_name=spec.name,
            subtask_id=subtask_id,
            transport_used=TransportKind.CLI,
            success=True,
            output=f"[{spec.id}] response to: {prompt}",
            duration_ms=10,
        )


class OmniAgentHubTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.registry = AgentRegistry(user_path=self.tmp_path / "user_agents.yaml")
        self.store = TaskStore(db_path=self.tmp_path / "history.db")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_registry_builtin_and_aliases(self) -> None:
        self.assertIsNotNone(self.registry.get("codex"))
        self.assertIsNotNone(self.registry.get("反重力"))
        self.assertEqual(self.registry.get("反重力").id, "antigravity")
        self.assertEqual(self.registry.get("豆包").id, "doubao")
        self.assertEqual(self.registry.get("opencode").id, "opencode")

    def test_registry_upsert_and_delete_custom_agent(self) -> None:
        custom = AgentSpec(
            id="kimi",
            name="Kimi AI",
            aliases=["月之暗面", "kimi"],
            description="Long context Chinese AI",
            capabilities=["chinese_writing", "summary"],
            keywords=["kimi", "长文本"],
            transports=[
                TransportConfig(
                    kind=TransportKind.OPENAI_API,
                    base_url="https://api.moonshot.cn/v1",
                    api_key_env="KIMI_API_KEY",
                    model="moonshot-v1-8k",
                )
            ],
        )
        self.registry.upsert_user_agent(custom)
        reloaded = AgentRegistry(user_path=self.tmp_path / "user_agents.yaml")
        self.assertIsNotNone(reloaded.get("月之暗面"))
        self.assertTrue(reloaded.delete_user_agent("kimi"))
        self.assertIsNone(reloaded.get("kimi"))

    def test_adapter_transport_fallback_chain(self) -> None:
        executor = AdapterExecutor()
        executor.register(FakeFailingAdapter())
        executor.register(FakeWorkingAdapter())

        spec = AgentSpec(
            id="resilient-agent",
            name="Resilient Agent",
            transports=[
                TransportConfig(kind=TransportKind.ACP, priority=10, command="fake-acp"),
                TransportConfig(kind=TransportKind.CLI, priority=20, command="fake-cli"),
            ],
        )
        health = asyncio.run(executor.probe_agent(spec))
        self.assertEqual(health.status, HealthStatus.DEGRADED)
        self.assertEqual(health.active_transport, TransportKind.CLI)

        run_result = asyncio.run(executor.run_agent(spec, "hello update resilience"))
        self.assertTrue(run_result.success)
        self.assertEqual(run_result.transport_used, TransportKind.CLI)
        self.assertIn("handled: hello update resilience", run_result.output)
        self.assertEqual(len(run_result.fallback_attempts), 1)

    def test_cli_adapter_help_flag_self_adaptation(self) -> None:
        adapter = CLIAdapter()
        transport = TransportConfig(
            kind=TransportKind.CLI,
            command=sys.executable,
            args=["-c", "import sys; print('OK:', sys.argv[1:])"],
            prompt_mode="arg",
            optional_flags={
                "--nonexistent-legacy-flag": ["--nonexistent-legacy-flag"],
            },
        )
        # Python --help does not contain --nonexistent-legacy-flag, so it must NOT be injected!
        spec = AgentSpec(id="py-echo", name="Py Echo", transports=[transport])
        output, meta = asyncio.run(adapter.invoke(spec, transport, "hello"))
        self.assertIn("OK:", output)
        self.assertNotIn("--nonexistent-legacy-flag", output)

    def test_router_mentions_and_heuristic_routing(self) -> None:
        router = TaskRouter(self.registry, use_llm=False)
        health_map = {
            a.id: AgentHealth(agent_id=a.id, agent_name=a.name, status=HealthStatus.READY)
            for a in self.registry.list_agents()
        }

        # Chinese @mention targeting
        decision = router.route(
            TaskRequest(prompt="@豆包 帮我写一篇产品发布公众号文案"), health_map
        )
        self.assertEqual(decision.selected_agents, ["doubao"])
        self.assertEqual(decision.router_type, "mention")

        # Domain auto-routing (coding -> codex)
        decision_code = router.route(
            TaskRequest(prompt="帮我重构这段 Python 代码并修复 bug"), health_map
        )
        self.assertIn("codex", decision_code.selected_agents)

        # Sequential multi-step decomposition
        decision_multi = router.route(
            TaskRequest(prompt="先让豆包写一份中文需求文案，再让codex实现Python代码"),
            health_map,
        )
        self.assertGreaterEqual(len(decision_multi.subtasks), 2)
        self.assertTrue(any(st.depends_on for st in decision_multi.subtasks))

    def test_orchestrator_pipeline_and_fallback(self) -> None:
        # Pipeline execution passes upstream output downstream
        executor = FakeExecutor()
        orchestrator = Orchestrator(self.registry, executor, self.store)
        res = asyncio.run(
            orchestrator.dispatch(
                TaskRequest(
                    prompt="设计并实现一个缓存模块",
                    mode=ExecutionMode.PIPELINE,
                    target_agents=["antigravity", "codex"],
                )
            )
        )
        self.assertTrue(res.success)
        self.assertEqual(len(res.results), 2)
        self.assertEqual(res.results[0].agent_id, "antigravity")
        self.assertEqual(res.results[1].agent_id, "codex")
        # Second call should include output from first agent
        self.assertIn("[antigravity] response to:", executor.calls[1][1])

        # Verify SQLite persistence
        loaded = self.store.get_dispatch(res.task_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.task_id, res.task_id)

        # Agent-level fallback re-routing when primary agent fails
        failing_exec = FakeExecutor(fail_agents={"codex"})
        orch_fallback = Orchestrator(self.registry, failing_exec, self.store)
        res_fb = asyncio.run(
            orch_fallback.dispatch(
                TaskRequest(
                    prompt="@codex 修复登录接口报错",
                    allow_fallback=True,
                )
            )
        )
        self.assertTrue(res_fb.success)
        self.assertNotEqual(res_fb.results[0].agent_id, "codex")
        self.assertTrue(res_fb.results[0].fallback_attempts)

    def test_fastapi_server_endpoints(self) -> None:
        executor = FakeExecutor()
        app = create_app(registry=self.registry, executor=executor, store=self.store)
        client = TestClient(app)

        r_root = client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertIn("Omni Agent Hub", r_root.text)

        r_health = client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_doctor = client.post("/api/doctor")
        self.assertEqual(r_doctor.status_code, 200)
        self.assertGreater(r_doctor.json()["summary"]["total"], 0)

        r_dispatch = client.post(
            "/api/dispatch",
            json={"prompt": "@codex @豆包 对比一下两种方案", "mode": "broadcast"},
        )
        self.assertEqual(r_dispatch.status_code, 200)
        payload = r_dispatch.json()
        self.assertTrue(payload["success"])
        self.assertEqual(len(payload["results"]), 2)

        r_hist = client.get("/api/history")
        self.assertEqual(r_hist.status_code, 200)
        self.assertGreaterEqual(len(r_hist.json()), 1)

    def test_web_first_endpoints_sessions_sse_settings_and_dirs(self) -> None:
        from omni_agent_hub.config import SettingsManager

        executor = FakeExecutor()
        settings_mgr = SettingsManager(env_path=self.tmp_path / ".env")
        app = create_app(
            registry=self.registry,
            executor=executor,
            store=self.store,
            settings_manager=settings_mgr,
        )
        client = TestClient(app)

        # 1. Sessions CRUD
        r_sess = client.post("/api/sessions", json={"title": "Web 测试会话"})
        self.assertEqual(r_sess.status_code, 200)
        sid = r_sess.json()["session_id"]

        # 2. SSE Streaming Dispatch (turn 1)
        with client.stream(
            "POST",
            "/api/dispatch/stream",
            json={
                "prompt": "@codex 写一个 hello 函数",
                "mode": "direct",
                "session_id": sid,
                "use_session_context": True,
            },
        ) as stream_res:
            self.assertEqual(stream_res.status_code, 200)
            body = "".join(stream_res.iter_text())
        self.assertIn("dispatch_started", body)
        self.assertIn("route_decided", body)
        self.assertIn("subtask_finished", body)
        self.assertIn("dispatch_completed", body)

        # 3. Turn 2 verifies multi-turn session context is injected into prompt
        r_turn2 = client.post(
            "/api/dispatch",
            json={
                "prompt": "@codex 给刚才的函数加上类型注解",
                "mode": "direct",
                "session_id": sid,
                "use_session_context": True,
            },
        )
        self.assertEqual(r_turn2.status_code, 200)
        self.assertIn("写一个 hello 函数", executor.calls[-1][1])

        # Verify session detail holds both turns
        r_detail = client.get(f"/api/sessions/{sid}")
        self.assertEqual(r_detail.status_code, 200)
        self.assertEqual(len(r_detail.json()["dispatches"]), 2)

        # 4. Single-agent probe, toggle, and prefer-desktop
        r_probe = client.post("/api/agents/doubao/probe")
        self.assertEqual(r_probe.status_code, 200)
        r_pref = client.post("/api/agents/doubao/prefer-desktop", json={"prefer_desktop": True})
        self.assertEqual(r_pref.status_code, 200)
        self.assertTrue(r_pref.json()["prefers_desktop"])
        r_toggle = client.post("/api/agents/ollama/toggle", json={"enabled": False})
        self.assertEqual(r_toggle.status_code, 200)
        self.assertFalse(r_toggle.json()["enabled"])

        # 5. Settings GET & PUT
        r_set = client.put("/api/settings", json={"values": {"DOUBAO_MODEL": "doubao-pro-test"}})
        self.assertEqual(r_set.status_code, 200)
        items = {i["key"]: i for i in r_set.json()["items"]}
        self.assertEqual(items["DOUBAO_MODEL"]["value_preview"], "doubao-pro-test")

        # 6. Directory picker
        r_dirs = client.get("/api/fs/dirs", params={"path": str(self.tmp_path)})
        self.assertEqual(r_dirs.status_code, 200)
        self.assertEqual(Path(r_dirs.json()["current"]).resolve(), self.tmp_path.resolve())

    def test_commander_delegate_models_threads_and_desktop_bind(self) -> None:
        from omni_agent_hub.config import SettingsManager

        class CommanderFakeExecutor(FakeExecutor):
            async def run_agent(
                self,
                spec: AgentSpec,
                prompt: str,
                cwd: Optional[str] = None,
                timeout: Optional[int] = None,
                subtask_id: Optional[str] = None,
                model: Optional[str] = None,
                thread_id: Optional[str] = None,
            ) -> AgentRunResult:
                self.calls.append((spec.id, f"model={model}|thread={thread_id}|{prompt}"))
                if subtask_id == "commander-plan":
                    plan_json = (
                        '{"reasoning": "分配编码给 codex，文案给 doubao", '
                        '"subtasks": ['
                        '{"id": "st-1", "title": "编写代码", "assigned_agent": "codex", "prompt": "实现模块", "depends_on": []},'
                        '{"id": "st-2", "title": "撰写说明", "assigned_agent": "doubao", "prompt": "写中文文档", "depends_on": ["st-1"]}'
                        ']}'
                    )
                    return AgentRunResult(
                        agent_id=spec.id,
                        agent_name=spec.name,
                        subtask_id=subtask_id,
                        transport_used=TransportKind.CLI,
                        success=True,
                        output=plan_json,
                        duration_ms=8,
                    )
                return AgentRunResult(
                    agent_id=spec.id,
                    agent_name=spec.name,
                    subtask_id=subtask_id,
                    transport_used=TransportKind.CLI,
                    success=True,
                    output=f"[{spec.id}|m={model}|t={thread_id}] done",
                    duration_ms=10,
                )

        executor = CommanderFakeExecutor()
        app = create_app(
            registry=self.registry,
            executor=executor,
            store=self.store,
            settings_manager=SettingsManager(env_path=self.tmp_path / ".env"),
        )
        client = TestClient(app)

        # 1. Commander Delegation mode (antigravity delegates to codex -> doubao, then synthesizes)
        r_del = client.post(
            "/api/dispatch",
            json={
                "prompt": "完成一个模块并输出中文文档",
                "mode": "delegate",
                "commander_agent": "antigravity",
                "commander_synthesize": True,
                "agent_models": {"codex": "o3", "antigravity": "pro"},
                "agent_threads": {"codex": "__last__"},
            },
        )
        self.assertEqual(r_del.status_code, 200)
        data = r_del.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["route"]["router_type"], "commander:antigravity")
        self.assertEqual([r["agent_id"] for r in data["results"]], ["codex", "doubao", "antigravity"])
        self.assertIn("m=o3|t=__last__", data["results"][0]["output"])

        # 2. Per-agent models & persist default model
        r_models = client.get("/api/agents/codex/models")
        self.assertEqual(r_models.status_code, 200)
        self.assertIn("o3", r_models.json()["models"])

        r_set_m = client.post("/api/agents/codex/model", json={"default_model": "o3"})
        self.assertEqual(r_set_m.status_code, 200)
        self.assertEqual(r_set_m.json()["default_model"], "o3")

        # 3. Per-agent threads
        r_threads = client.get("/api/agents/codex/threads")
        self.assertEqual(r_threads.status_code, 200)
        self.assertTrue(any(t["thread_id"] == "__last__" for t in r_threads.json()))

        # 4. Desktop window 1-click bind
        r_bind = client.post(
            "/api/desktop/bind",
            json={
                "id": "kimi-desktop",
                "name": "Kimi 桌面版",
                "process_name": "Kimi",
                "exe_path": "C:\\Apps\\Kimi\\Kimi.exe",
            },
        )
        self.assertEqual(r_bind.status_code, 200)
        self.assertEqual(r_bind.json()["id"], "kimi-desktop")
        self.assertTrue(r_bind.json()["prefers_desktop"])

        # 5. Workflow Templates CRUD
        r_tpls = client.get("/api/templates")
        self.assertEqual(r_tpls.status_code, 200)
        self.assertGreaterEqual(len(r_tpls.json()), 4)

        r_create_tpl = client.post(
            "/api/templates",
            json={
                "name": "测试自定义模板",
                "mode": "delegate",
                "prompt": "测试指令",
                "commander_agent": "antigravity",
                "target_agents": ["codex", "doubao"],
            },
        )
        self.assertEqual(r_create_tpl.status_code, 200)
        tpl_id = r_create_tpl.json()["template_id"]
        r_del_tpl = client.delete(f"/api/templates/{tpl_id}")
        self.assertEqual(r_del_tpl.status_code, 200)


if __name__ == "__main__":
    unittest.main()
