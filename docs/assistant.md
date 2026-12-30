# Ecphory Harness · 圣诞前夜

使命是让每个人都能用上先进的人工智能。当前聚焦打造跑在用户自己电脑上的通用 AI Harness（系统对外名称为 **Ecphory**，归属总项目「圣诞前夜」（Christmas Eve），界面采用中文，内部代码包沿用 `christmas_eve/` 以保持兼容）：结合可控的 Agent Harness、持久化长期记忆与安全工作区工具，让本地大模型真正具备接近成熟产品的分步执行与个性化体验。

## 现状与边界

- 根目录 `index.html` 是原有的离线用户访谈页，继续独立保留、不作修改。
- 外部项目 `Dragon Core`（`qwen_mcp.py`，提供摘要/分类/改写/提取四类工具）与 `LocalLab`（`API_SPEC_v0.0.2`）暂未直接接入，保留未来统一扩展边界。
- 本仓库当前已完整实现应用层与智能体层基础闭环（Web UI + FastAPI + Agent Harness + SQLite 持久化 + 安全工作区工具 + Ollama/Mock 双后端）。

## 层次与依赖

1. **应用层（`apps/assistant/index.html` → `apps/assistant/api.py`）**
   - 极简黑白灰桌面工作台风格（浅色/深色/跟随系统、左侧可收起导航栏与对话搜索、居中/底部无缝过渡输入框、右侧文件/记忆/工具三合一面板、`@` 引用文件、`/` 快捷命令、`Ctrl+K`、`Ctrl+B`）。
   - 核心接口：`/api/bootstrap`、`/api/models/detail`、`/api/harness/chat`（NDJSON 流式事件）、`/api/sessions`（含重命名、压缩与回退重发）、`/api/memories`（含 `/extract` 自动提炼与 `/{id}/revert` 版本恢复）、`/api/memory-candidates`（待确认建议的接受与忽略）、`/api/workspace`（含文件预览与目录切换）、`/api/approvals/{id}`（含拒绝补充意见）、`/api/changes/{id}/revert`（含外部修改冲突检测与强制覆盖）、`/api/runs`（含审计快照与实时取消）。
   - 仅监听 `127.0.0.1`，启用 `TrustedHostMiddleware`、同源校验、全接口恒定时间 `X-CE-Token` 校验，以及浏览器安全响应头（严格 `Content-Security-Policy`、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer`）。
   - 支持双启动模式：`启动助手.cmd`（个人版，端口 `8765`，使用 `data/`）与 `启动安全版.cmd`（安全隔离版，端口 `8766`，`CE_SAFE_MODE=1`，独立临时沙箱且锁定禁止切出工作区、正常退出时尝试清理，异常退出可能残留）。
2. **智能体层（`christmas_eve/`）**
   - `harness.py`：`AgentHarness` 负责执行位置预检（禁止不同信任域共享历史、禁止断连静默降级）、单显卡串行锁与排队提示、多步工具循环（限次、超时、重复调用拦截、步间动态上下文防溢出）、基于 `asyncio.Event/Queue` 的实时暂停审批与恢复、失败空回复时自动回滚孤立用户消息、文件撤销冲突检测与一键恢复。
   - `memory.py`：Memory 2.0 自动个人记忆引擎（类似 ChatGPT / Gemini），支持对话结束后同 `num_ctx` 零显存重载提取用户画像（`profile`）、偏好（`preference`）、项目（`project`）与事实（`fact`），支持「自动记住（一键撤销）/ 提炼建议再确认 / 仅手动」三档学习模式、去重与对立偏好冲突更新（保留 `previous_content` 随时恢复上一版）、零显存中文双字组+概念语义相似度匹配，并严格屏蔽临时对话与「仅这一次」临时指令。
   - `context.py`：Prefix-KV-Cache 友好的静态前缀组装、自动注入当前真实模型身份/执行位置/工作区及 `AGENTS.md`、核心画像优先与语义关联混合召回（排除无关场景记忆）、首轮及多步循环中的 Token 预算裁剪（`build_context` / `trim_working_messages`）。
   - `storage.py`：单文件 SQLite（`data/assistant.db`，WAL 模式），包含 `sessions`、`messages`、`memories`、`memory_candidates`、`file_changes`、`audit_runs` 六张表（兼容旧库无损增量迁移）；统计记忆参考次数，支持恢复上一版，删除记忆同步清理各版本审计快照及关联候选并执行 `VACUUM`。临时对话纯内存存放，禁止写入长期记忆。
   - `tools.py`：`WorkspaceSandbox` 强制相对路径并拦截路径越界与系统敏感目录；内置 `update_plan`、`list_files`、`read_file`、`search_files`、`apply_patch`、`write_file`、`delete_file`、`get_current_time`、`analyze_text_structure`、`safe_calculate`、`save_draft_note`（默认关闭，已纳入变更留底与撤销）；支持 `suggest` / `auto_edit` / `full_auto` 三档审批，删除文件始终需要人工确认。
3. **模型层（`christmas_eve/ollama.py`、`christmas_eve/runtime.py`）**
   - `Ollama`：通过 `/api/tags` + `/api/show`（带缓存）发现本机聊天模型并过滤 `:cloud` / `remote_host`，自动识别底层权重相同的重复标签并提示；支持显式 `options.num_ctx`、`think`、原生 `tools`、中断取消与加载/首字/解码耗时统计。
   - `MockModel`（`mock/offline-harness`）：零显存离线模拟器，仅用于自动化测试与界面流程演示，不冒充真实模型能力。
4. **社区算力层（预留）**
   - 保持明确隐私边界：未来接入外部节点时，禁止默认携带个人记忆与历史，必须以独立非敏感会话显式确认出站。

## 后续演进重点

- **办公文档支持**：直接拖入并解析 Word（`.docx`）、Excel（`.xlsx`）、PDF 与图片。
- **长期记忆持续演进**：定时记忆整理去重、跨对话历史检索与可选本地向量索引。
- **性能与易用性**：按需动态挂载工具减少闲聊 Token 消耗、模型驱动的智能对话压缩、24 GB 显存长上下文基准与桌面一键启动。
- **多角色与生态接入**：自定义 Agent 人格与权限配置，平滑对接外部 Dragon Core MCP 工具。
