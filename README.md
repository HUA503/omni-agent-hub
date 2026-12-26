# Omni Agent Hub

> **统一、可扩展、抗更新的本地/云端多 Agent 调度中枢**  
> 发一条消息，自动拆解并分配任务给电脑上的 **Codex、Antigravity（反重力）、豆包（Doubao）、OpenCode** 以及任意自定义 Agent。

---

## 核心特性

- **发消息自动分配任务**：支持 **Auto 智能路由与多步骤任务拆解**、**Broadcast 并行对比**、**Pipeline 流水线接力** 以及 **`@agent` 定向点名**（支持中文别名，如 `@反重力`、`@豆包`、`@codex`）。
- **真正调用电脑上的本地 Agent**：
  - **OpenAI Codex**：自适应调用本地 `codex exec`，自动识别版本与支持的 CLI 标志，绕过 Windows PowerShell `.ps1` 执行策略限制。
  - **Antigravity（反重力）**：优先通过标准化 **ACP (Agent Client Protocol)** `agy acp`，自动降级至本地 **Connect HTTP+JSON (`ConversationService`)** 与 CLI。
  - **豆包（Doubao）**：优先通过火山方舟 OpenAI 兼容 API（`ARK_API_KEY`），无 Key 时自动降级至本地 **Windows UI Automation (`Doubao.exe`)** 桌面通道。
  - **OpenCode / Claude Code / Gemini CLI / DeepSeek / Ollama**：开箱即用的内置配置模板，安装对应 CLI 或配置 API Key 后自动激活。
- **专为“适应 Agent 频繁更新”设计**：
  1. **多通道降级链（Multi-Transport Fallback Chain）**：每个 Agent 按稳定性配置多个通道（`ACP -> HTTP API -> 自适应 CLI -> Windows UIA`），主通道因更新失效时自动降级。
  2. **CLI 能力动态探测（Self-Adapting Probing）**：运行前动态探测 `--version` 与 `--help`（带 TTL 缓存），只注入当前版本实际支持的标志，杜绝硬编码参数失效。
  3. **Agent 级失败重路由**：某个 Agent 执行异常或配额耗尽时，可自动将子任务降级给下一个最合适的健康 Agent。
  4. **Doctor 一键体检**：随时运行 `omni-hub doctor` 检测本机所有 Agent 的版本、活跃通道、标志漂移与修复建议。
- **零门槛扩展新 Agent**：通过 `~/.omni-agent-hub/agents.yaml`、`omni-hub add-agent` 向导或 Web UI 弹窗，几秒钟即可接入任意新的 CLI 或 OpenAI 兼容模型，无需修改代码。
- **双端交互**：提供 **Rich 终端 CLI + 交互式 REPL** 以及 **零构建步骤的现代化暗色 Web 控制台**。

---

## 架构总览

```mermaid
flowchart TD
    User["用户消息 (CLI / Web UI / REST API)"] --> Router["TaskRouter 智能路由 & 任务拆解"]
    Router -->|"Auto / @mention / Broadcast / Pipeline"| Orch["Orchestrator DAG 并行/流水线编排引擎"]
    Orch -->|"失败自动重路由"| Orch
    Orch --> Exec["AdapterExecutor 多通道降级执行器"]

    subgraph Transports["抗更新多通道适配层"]
        ACP["ACP (JSON-RPC over stdio)"]
        AGY["Antigravity Connect HTTP API"]
        CLI["自适应 CLI (--help 动态探测)"]
        API["OpenAI 兼容 HTTP API"]
        UIA["Windows UI Automation 桌面兜底"]
    end

    Exec --> ACP & AGY & CLI & API & UIA

    ACP & AGY --> Antigravity["Antigravity (反重力)"]
    CLI --> Codex["Codex CLI / OpenCode / Claude / Gemini"]
    API & UIA --> Doubao["豆包 (Doubao) / DeepSeek / Ollama"]

    Orch --> Store["SQLite 历史与健康快照"]
```

> 关于我们在立项前对 GitHub 上主流开源方案（`awslabs/cli-agent-orchestrator`、Agent Client Protocol、`maestro-orchestrate`、`claude_codex_bridge` 等）的详细对比与选型说明，请参见 [docs/GITHUB_RESEARCH.md](docs/GITHUB_RESEARCH.md)。

---

## 快速开始

### 1. 安装

需要 Python 3.11+：

```bash
git clone https://github.com/HUA503/omni-agent-hub.git
cd omni-agent-hub
pip install -e .
```

### 2. 体检本机 Agent

```bash
omni-hub doctor
```

系统会自动扫描你电脑上已安装的 `codex`、`opencode`、`Antigravity`、`豆包` 等 Agent，显示版本、当前可用通道和配置建议。

### 3. 发消息调度任务

```bash
# 智能自动分配（编码任务自动给 Codex，中文文案给豆包，架构规划给反重力）
omni-hub ask "帮我用 Python 写一个异步限流器并附带单元测试"

# 多步骤自动拆解与接力
omni-hub ask "先让豆包写一份产品更新公告，再让codex生成对应的版本发布脚本"

# @点名定向调用（支持中文别名）
omni-hub ask "@codex 检查当前目录的 git 状态并给出重构建议"

# 并行对比多个 Agent 的回答
omni-hub ask --mode broadcast --agent codex --agent opencode "对比 FastAPI 和 Litestar 的优缺点"

# 启动交互式对话终端
omni-hub chat
```

### 4. 启动可视化 Web 工作台（推荐日常使用）

Windows 下可直接双击项目根目录的 `omni-hub-web.cmd`（会自动启动服务并打开默认浏览器），或手动运行：

```bash
omni-hub serve --port 8765 --open
```

浏览器打开 `http://127.0.0.1:8765` 即可使用三栏式 **Web 调度工作台**：
- **SSE 实时流式调度 & 中途停止**：发消息后实时显示 DAG 路由拓扑、每个 Agent 的实时耗时计时器，先完成的 Agent 立即渲染结果，支持随时点击「停止执行」中断任务。
- **多轮会话与上下文衔接**：左侧独立会话列表（支持新建、搜索、重命名、删除、导出 Markdown），刷新浏览器自动恢复当前对话，多轮追问自动携带最近上下文。
- **可视化流水线 & `@` 点名补全**：在 `并行对比 / 流水线` 模式下可直接点击编排 Agent 顺序；输入框键入 `@` 自动弹出智能体补全菜单。
- **全功能右侧检查器**：单 Agent 独立探测、一键切换「优先桌面客户端 / 优先 CLI·API」、启停开关以及编辑/新增任意 CLI、OpenAI API、ACP 或 Windows 桌面端 Agent。
- **免命令行配置**：直接在浏览器内配置 `ARK_API_KEY`（豆包）等环境变量与密钥，并通过内置目录浏览器选择本地项目工作目录（CWD），支持明暗双主题一键切换。

---

## 如何新增自定义 Agent

### 方式一：Web UI / CLI 向导

- 在 Web UI 左侧栏点击 **`+ 添加 Agent`** 填写表单并保存。
- 或运行命令行向导：

```bash
omni-hub add-agent
```

### 方式二：编辑 `~/.omni-agent-hub/agents.yaml`

```yaml
agents:
  - id: kimi
    name: Kimi AI
    aliases: ["kimi", "月之暗面"]
    description: 擅长超长上下文阅读与中文总结
    capabilities: [summary, chinese_writing]
    keywords: ["kimi", "长文本", "论文总结"]
    transports:
      - kind: openai_api
        priority: 10
        base_url: https://api.moonshot.cn/v1
        api_key_env: KIMI_API_KEY
        model: moonshot-v1-32k
```

---

## 环境变量配置（可选）

复制 `.env.example` 为 `.env` 并按需填写：

- `ARK_API_KEY` / `DOUBAO_MODEL`：启用豆包火山方舟 API 通道（最稳定，推荐）。
- `OMNI_ROUTER_API_KEY` / `OMNI_ROUTER_BASE_URL` / `OMNI_ROUTER_MODEL`：启用 LLM 驱动的高级任务拆解与路由（未配置时自动使用内置零依赖启发式路由器）。
- `DEEPSEEK_API_KEY` / `KIMI_API_KEY`：启用对应云端模型 Agent。

---

## 运行测试

```bash
python -m unittest discover -s tests -v
```

## License

MIT
