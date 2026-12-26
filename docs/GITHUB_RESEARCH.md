# GitHub 现有多 Agent 编排方案调研与选型分析

在设计 **Omni Agent Hub** 之前，我们对 GitHub 上主流的本地/混合多 Agent 调度与编排方案进行了调研，重点评估它们对 **Windows 本地环境、异构 Agent（Codex / Antigravity / 豆包等）以及抗更新能力** 的支持。

## 1. 主流开源方案对比

| 项目 / 协议 | 代表仓库 | 核心原理 | 优势 | 局限性（针对本需求） |
| :--- | :--- | :--- | :--- | :--- |
| **AWS CLI Agent Orchestrator (CAO)** | `awslabs/cli-agent-orchestrator` | 通过 `tmux` 隔离多终端会话，Supervisor 分发任务给 Claude/Codex/Gemini CLI，附带本地 API 和 Web UI | 架构清晰、进程隔离好、支持本地服务与看板 | 强依赖 Linux/macOS 的 `tmux`，Windows 原生支持差；不支持豆包等中文桌面/API Agent |
| **Agent Client Protocol (ACP)** | `agentclientprotocol/registry` | 基于 `stdio` 的标准化 JSON-RPC 协议（`initialize` / `session/new` / `session/prompt`），已被 `agy acp`、Zed、OpenCode 等采用 | **抗更新能力极强**：协议解耦，不依赖易变的 CLI 参数和终端文本解析 | 并非所有 Agent 都已原生支持 ACP（如桌面版豆包或旧版 CLI） |
| **Maestro Orchestrate** | `josstei/maestro-orchestrate` | 面向 Gemini/Claude/Codex/Qwen 的任务分类、角色拆解与并行编排平台 | 角色体系丰富、支持自动拆分与质量门禁 | 偏向纯编程 CLI 生态，缺乏桌面 GUI Agent 与 OpenAI-Compatible API 的统一抽象 |
| **Claude Codex Bridge (CCB)** | `SeemSeam/claude_codex_bridge` | 基于 WezTerm/tmux 多路复用终端，同时操作多个编程 CLI | 可视化直观、适合交互式结对开发 | 偏向人工切换窗口，缺少“发一条消息自动路由并聚合结果”的自动化中枢 |
| **Multiagents Workspace** | `zetbrush/multiagents` | 基于 MCP 协议协同多个编程 Agent 角色 | 协议现代化、上下文共享好 | 配置较重，不支持非 MCP 的本地桌面应用（如豆包） |

## 2. 我们的综合架构决策（Omni Agent Hub）

吸收上述方案的优点，针对 **Windows 本地调用 + 异构 Agent（Codex / 反重力 / 豆包 / OpenCode 等）+ 适应未来更新**，我们采用 **四层解耦架构**：

1. **标准协议优先 + 多通道降级链（Multi-Transport Fallback Chain）**：
   - 每个 Agent 不绑定单一调用方式，而是按稳定性从高到低配置多个 Transport：
     `ACP (JSON-RPC) -> 本地/云端 HTTP API -> 自适应 CLI -> Windows UI Automation / 浏览器`
   - 当某个 Agent 更新导致某个通道失效时，系统自动降级到下一个可用通道，并在 `doctor` 诊断中给出修复建议。
2. **CLI 能力动态探测（Self-Adapting CLI Probing）**：
   - 启动或调用前自动运行 `<bin> --version` 与 `<subcmd> --help`，动态检测当前版本支持哪些标志（例如 Codex 的 `--json`、`--skip-git-repo-check`、`-o`、`--sandbox`，或 OpenCode 的 `--format json`），**绝不把易变参数写死在代码里**。
   - 在 Windows 上自动优先解析 `.cmd` / `.exe`，绕过 PowerShell ExecutionPolicy 阻止 `.ps1` 脚本的问题。
3. **声明式配置驱动扩展（Declarative YAML Registry）**：
   - 所有 Agent 的元数据、专长标签、探测命令、降级通道链全部外部化在 `agents.yaml` 与用户目录 `~/.omni-agent-hub/agents.yaml` 中。
   - 后续新增任何 Agent（如 Claude Code、Gemini CLI、DeepSeek、Kimi、Ollama、Cursor 等），只需增加几行 YAML 配置或在 Web UI 中点击“添加 Agent”，无需改动核心代码。
4. **智能路由 + 多模式编排（Smart Router & Orchestrator）**：
   - 支持 **自动路由（Auto）**、**复杂任务自动拆解（Decompose）**、**并行对比（Broadcast）**、**流水线接力（Pipeline）** 以及 **`@agent` 定向点名**。
   - 支持纯本地规则/关键词评分路由（零依赖、毫秒级）以及可选的 LLM 智能规划路由。
