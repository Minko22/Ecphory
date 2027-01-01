# Ecphory Harness · 圣诞前夜

使命是让每个人都能用上先进的人工智能。当前聚焦打造跑在用户自己电脑上的通用 AI Harness（系统对外名称为 **Ecphory**，归属总项目「圣诞前夜」（Christmas Eve），界面采用中文，内部代码包沿用 `christmas_eve/` 以保持兼容）：结合可控的 Agent Harness、持久化长期记忆与安全工作区工具，让本地大模型真正具备接近成熟产品的分步执行与个性化体验。

## 现状与边界

- 根目录 `index.html` 是原有的离线用户访谈页，继续独立保留、不作修改。
- 外部项目 `Dragon Core`（`qwen_mcp.py`，提供摘要/分类/改写/提取四类工具）与 `LocalLab`（`API_SPEC_v0.0.2`）暂未直接接入，保留未来统一扩展边界。
- 本仓库当前已完整实现应用层与智能体层基础闭环（Web UI + FastAPI + Agent Harness + SQLite 持久化 + 安全工作区工具 + Ollama/Mock 双后端）。

## 层次与依赖

1. **应用层（`apps/assistant/index.html` → `apps/assistant/api.py`）**
   - 极简黑白灰桌面工作台风格（浅色/深色/跟随系统、左侧可收起导航栏、笔记本列表与对话搜索、居中/底部无缝过渡输入框、右侧文件/笔记本/记忆/工具四合一面板、`@` 引用文件、`/` 快捷命令、`Ctrl+K`、`Ctrl+B`）。
   - 核心接口：`/api/bootstrap`、`/api/preferences`（可迁移基础界面偏好持久化）、`/api/models/detail`、`/api/harness/chat`（NDJSON 流式事件，支持多模态附件 `attachment_ids`、专题笔记本 `notebook_id`、按需原文回查与无损压缩指标）、`/api/sessions`（含重命名、无损压缩 `/compact`、摘要列表/重新生成/撤销/删除 `/compactions`、单条消息编辑/删除/定点回退）、`/api/search`（零显存中英文全文检索，精确总数统计与确定性分页 `offset`/`limit`，覆盖已压缩原文、记忆、笔记本与附件）、`/api/data/backup` 与 `/api/data/restore`（白名单精简导出、SHA-256 与自检校验、应用级 `RestoreGate` 并发写入互斥锁与失败回滚）、`/api/export/document`、`/api/sessions/{id}/export`、`/api/notebooks/{id}/export`（Word/Excel/PDF/CSV/Markdown/TXT 导出）、`/api/ocr/*` 与 `/api/attachments/from-text`（本地 CPU OCR 状态检测、纯文本模型无重复识字替换原图、混合扫描版 PDF 分页识别与取消）、`/api/tables/analyze`（全量 Excel/CSV 确定性数据分析与导出）、`/api/notebooks`（含资料上传/工作区导入、笔记卡片与笔记转来源）、`/api/attachments/*`、`/api/updates/check` 与 `/api/updates/apply`、`/api/memories/*`、`/api/memory-candidates/*`、`/api/workspace`、`/api/approvals/{id}`、`/api/changes/{id}/revert`（严格校验工作区边界即使 `force=true` 亦不可越权，含文本与办公二进制文件外部修改冲突检测与一键撤销）、`/api/runs`。
   - 仅监听 `127.0.0.1`，启用 `TrustedHostMiddleware`、同源校验、全接口恒定时间 `X-CE-Token` 校验，以及浏览器安全响应头（严格 `Content-Security-Policy`、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer`）。
   - 支持双启动模式：`启动助手.cmd`（个人版，端口 `8765`，使用 `data/`）与 `启动安全版.cmd`（安全隔离版，端口 `8766`，`CE_SAFE_MODE=1`，独立临时沙箱且锁定禁止切出工作区、正常退出时尝试清理，异常退出可能残留）。
2. **智能体层（`christmas_eve/`）**
   - `compaction.py`：无损对话压缩与原文按需回查引擎（`CompactionPolicyConfig` 集中配置 70%/85%/95% 裁剪前需求阈值、冷却与最小消息门槛，并根据当前 `num_ctx` 动态计算摘要输入/输出预算）。独立于原始 `messages` 表将结构化交接摘要存入 `session_compactions` 表，绝不删除或篡改原始消息；取消固定字数截断，对超长单条消息按标题/段落/表格/句子自然边界动态分段并逐段汇总；强制每份摘要仅覆盖严格连续的未压缩区间、相邻摘要才能合并（rollup）、按原始时间顺序组装上下文，杜绝跨区间拼接与顺序倒置；在单一 `BEGIN IMMEDIATE` 事务中核对消息内容指纹与状态，若整理期间发生删除/编辑/回退则原子中止防止旧信息回流；首次整理、合并与重新生成摘要统一执行含 XML 与交接包装的真实净 Token 收益校验，无有效节省则跳过并保留原有有效摘要，同时限制摘要占比以保护近期完整对话；配套提供 CPU 只读回查函数 `search_session_history_messages`（对应 `search_conversation_history` 工具与按需本地回查），支持长消息多命中位置检索、优先提取「更正/修改/最终决定/以此为准」等后续决定，并同步检索当前会话已持久化的附件文字（严格遵守会话隔离与独立 Token 预算）。打开历史回查且本轮允许工具调用时，没有新附件的明确历史追问会先检索当前会话有效摘要覆盖的原文，避免模型漏调工具。模型不支持工具时，可通过更宽的关键词规则触发同一个本地检索过程。引用的来源、标签和正文共用最多 550 个估算 Token，受本轮剩余空间限制。
   - `search.py`：零显存中英文全文检索引擎，直接对 SQLite 权威表执行 `INSTR(LOWER(...), ?)` 全量扫描、精确总数统计与确定性分页（`offset`/`limit`/`has_more`/`next_offset`）。架构评估说明：SQLite FTS5 默认 `unicode61` 分词器在连续中文句子中无法命中「预算」「读书会」等子串，而 `trigram` 分词器无法覆盖单字与双字中文查询；鉴于个人本地数据库规模通常在数千至数万条记录，直接检索权威表在保持毫秒级 CPU 响应的同时，100% 支持单字/双字/多字中文、英文及混合检索，无多余索引体积，且删除/彻底清除后天然零残留。
   - `backup.py`：白名单个人数据导出、自检备份与安全换机迁移引擎（格式 v2），在独立临时 SQLite 库中按严格白名单重建可迁移快照（仅含正常会话与消息、**仅当前有效 `active` 摘要**、记忆与候选项、笔记本及资料与笔记、记忆容量与可迁移基础 UI 偏好；彻底剔除失效/旧版/撤销摘要、`file_changes`、`audit_runs`、`workspace_dir`、消息内工具 diff/审批模式、临时会话与非白名单设置），兼容导入旧版 v1/v0.1.0 备份并同步执行安全脱敏；导出与恢复统一执行 256 MB ZIP / 512 MB 解压上限并在导出后自动调用 `inspect_personal_backup_zip` 校验可恢复性（含 SHA-256、SQLite 完整性及恶意 TRIGGER/VIEW 拦截）；配合应用层 `RestoreGate` 在恢复期间阻断并发写入（HTTP 409）并排空在途变更，恢复前自动留底、失败自动回滚，前端完整重置旧会话/附件/笔记本状态、保留可选未发送草稿并通过 `BroadcastChannel` + `storage` 事件同步刷新其他打开窗口。
   - `document_export.py`：办公文档与结构化导出引擎，基于 `python-docx`、`openpyxl`、`fpdf2` 支持 `.docx` / `.xlsx` / `.pdf` / `.csv` / `.md` / `.txt` 导出，支持中文嵌入字体排版、标题/列表/表格、Excel 多工作表/自动列宽/冻结首行/筛选/数字与货币日期格式；自动保留带前导零编号（如 `00123`、`0123`）及 12 位以上长整数编号为文本（`@`）防止前导零丢失或浮点精度损失，并内置公式注入防护。
   - `ocr.py`：本地 CPU OCR 接口与扫描版 PDF 混合提取引擎，在 Windows 上默认通过 WinRT `Windows.Media.Ocr` + 内存流执行零下载零显存识别，针对混合 PDF 优先复用 `pypdf` 原生文字层并仅用 `pypdfium2` 渲染扫描页识别，支持页码范围、进度查询、中途取消与页码来源追踪；配合 `/api/attachments/from-text` 为纯文本模型提供无重复 OCR 的文字替换附带流程（保留一键恢复原图）。
   - `table_analysis.py`：受控确定性 Excel/CSV 全量数据分析引擎（不开放任意代码执行），突破预览行数上限，支持概览、求和/均值/最值/计数、分类汇总与占比、条件筛选、稳定排序（统一处理数值/日期/文本/布尔混合类型不报错，且升序与降序下空值均排在末尾）、去重、空值统计、变化率与多工作表分析，原生日期/时间安全序列化为 ISO 字符串，并如实报告处理行数、忽略原因与未缓存公式/错误单元格。
   - `documents.py`：多模态与办公文档解析引擎，支持 Word（`.docx` 正文/标题/表格/脚注/批注）、Excel（`.xlsx` 多工作表/共享字符串/稀疏列/日期格式）、PowerPoint（`.pptx` 幻灯片/表格/演讲者备注）、PDF（`pypdf` 分页提取与扫描件检测）、CSV/TSV 及 PNG/JPG/WEBP/GIF/BMP 真实文件头校验与尺寸识别；内置 Zip 炸弹防护与纯内存 LRU 附件缓存，图片原始 base64 不落盘且审计快照自动脱敏。
   - `updater.py` & `version.py`：应用内安全更新引擎，支持 SemVer（含 Alpha/Beta）版本比对、仅允许官方 GitHub Releases HTTPS 主机与 SHA-256 校验、严格拦截 `data/` / `.venv/` / `.git/` 等受保护路径、升级前 SQLite 在线备份与 `PRAGMA quick_check` 校验、变更依赖时先安装 `requirements.txt`、原子替换程序文件与失败自动回滚，并配合 `启动助手.cmd` 退出码 `42` 实现无缝重启。
   - `harness.py`：`AgentHarness` 负责执行位置预检（禁止不同信任域共享历史、禁止断连静默降级、非视觉模型附带图片时显式拦截并保留输入）、单显卡串行锁与排队提示、多步工具循环（限次、超时、重复调用拦截、步间动态上下文防溢出）、基于 `asyncio.Event/Queue` 的实时暂停审批与恢复、失败空回复时自动回滚孤立用户消息、文件撤销冲突检测与一键恢复。
   - `memory_config.py` & `memory.py`：可控长期记忆治理与选择性提炼引擎，集中管理容量（默认 200 条可调、80% 预警、100% 暂停新增但仍允许更新/合并/删除、绝不自动遗忘）、单条 150 字上限、手动记忆 `protected` 额外保护、无个人信号纯问答快速跳过、独立提炼 Token 预算与冲突优先候选筛选、新记忆覆盖旧冲突记忆（保留 `previous_content` 随时恢复上一版）、零显存中文双字组+概念语义相似度匹配，并严格屏蔽临时对话与「仅这一次」临时指令。
   - `context.py`：Prefix-KV-Cache 友好的静态前缀组装、自动注入当前真实模型身份/执行位置/工作区及 `AGENTS.md`、选择性记忆召回（取消全局无条件召回，按分类格式化并同时受每轮最多 6 条与 `min(1000, num_ctx * 5%)` 含包装 Token 预算约束，无关问题允许零条注入，记录检索耗时与估算占比）、首轮及多步循环中的 Token 预算裁剪（`build_context` / `trim_working_messages`）。
   - `notebooks.py`：专题笔记本引擎，支持多来源资料库管理（Word/Excel/PPT/PDF/文本/工作区文档）、零显存中英文标题感知分块与跨来源相关性检索（预算内全文注入、超限时自动精选最相关片段）、`[来源N]` 溯源标注、四类 Studio 一键整理（资料总览/FAQ/时间线与待办/学习指南）及笔记一键转为资料来源。
   - `storage.py`：单文件 SQLite（`data/assistant.db`，WAL 模式），包含 `sessions`、`messages`、`session_compactions`、`memories`（含 `protected` 保护标记）、`memory_candidates`、`file_changes`（支持文本与二进制办公文件留底撤销）、`audit_runs`、`notebooks`、`notebook_sources`、`notebook_notes`、`app_settings` 十一张表（兼容旧库无损增量迁移）；统计记忆参考次数，支持恢复上一版，删除记忆同步清理各版本审计快照、无损摘要及升级备份并执行 `VACUUM`，删除笔记本自动保留原有对话记录。临时对话纯内存存放，禁止写入长期记忆或持久化压缩摘要。
     - 会话字段「title_is_auto」区分自动预览和手动标题，个人备份保留此标记。旧库仅在标题与首条用户消息预览一致时推断为自动。编辑、删除或回退消息时，同一事务内重算自动标题，清空该会话从受影响消息开始的审计提示词、工具事件及错误正文，并递增「history_revision」。推理完成后只有历史版本仍匹配时才写入快照。
     - 表格分析的工作区路径和附件编号互斥。明确指定目录时只读该路径。仅给出文件名且工作区与上传附件重名时需明确来源，可用「./文件名」选择工作区文件。
   - `tools.py`：`WorkspaceSandbox` 强制相对路径并拦截路径越界与系统敏感目录；内置 `update_plan`、`list_files`、`read_file`、`search_files`、`apply_patch`（禁止破坏二进制办公文件）、`write_file`、`create_office_document`（结构化生成 `.docx`/`.xlsx`/`.pdf`/`.csv` 并纳入审批与一键撤销）、`delete_file`、`get_current_time`、`analyze_text_structure`、`safe_calculate`、`analyze_table`（支持工作区路径及本会话受权上传表格附件，优先按唯一 `attachment_id` 定位，同名文件或多目标歧义必报确认错误、显式指定不存在文件名必报错不误选其他附件、仅在纯模糊指代且目标唯一时自动定位，拒绝未授权 ID 猜测并如实报告缓存过期）、`search_conversation_history`（仅限当前会话只读回查原始历史消息与已持久化附件文字，支持多命中与末尾更正优先，隔离临时会话与已删除消息）、`save_draft_note`；支持 `suggest` / `auto_edit` / `full_auto` 三档审批，删除文件始终需要人工确认。
3. **模型层（`christmas_eve/ollama.py`、`christmas_eve/runtime.py`）**
   - `Ollama`：通过 `/api/tags` + `/api/show`（带缓存）发现本机聊天模型并过滤 `:cloud` / `remote_host`，自动识别底层权重相同的重复标签并提示；支持显式 `options.num_ctx`、`think`、原生 `tools`、中断取消与加载/首字/解码耗时统计。
   - `cloud.py` 管理独立的云端配置。DeepSeek、OpenAI、Gemini 和自定义服务使用 Chat Completions，Claude 使用 Messages。模型服务接口为 `/api/cloud`、`/api/cloud/models`、`/api/cloud/test` 与 `DELETE /api/cloud/{uid}`。Windows 通过 DPAPI 加密整个配置，其他平台仅在进程内保留。密钥不写入会话、审计或个人备份。
   - `AgentHarness` 在读取工作区之前独立处理云端请求。每份配置绑定唯一 ID，聊天要求 `cloud_consent` 与所选 ID 一致。默认只用同一配置、同一会话内已完成的近期文字轮次，禁止静默切换。前端按标签页、对话 ID 和模型配置 ID 保存已确认的开关，新对话不继承。每个请求仍须显式传递授权，字段 `cloud_memory` 与 `cloud_tools` 必须为布尔值，缺省均为 false，普通本机开关无法隐式授权。使用过记忆或工具的轮次标为 `cloud_private`，下一轮组装历史时到此为止。
   - 记忆授权还要求 `use_memory` 开启且属于普通对话。复用 `select_memories` 的范围和预算，在本机预览只含正文的参考块，通过 `approval_required` 和既有审批接口确认后再发送。不会自动提炼云端聊天。记忆发生变化会停止后续发送。
   - 工具取注册表、云端允许清单与 `enabled_tools` 的交集。流式调用完整结束且校验后才执行。临时对话只用基础工具，普通对话可在工作区读取并逐次确认外发结果。写操作强制预览和逐次审批，不接受本地预批准，差异和错误留在本机。拒绝、取消、超时和超过预算均停止处理，不自动重试。
   - `MockModel`（`mock/offline-harness`）：零显存离线模拟器，仅用于自动化测试与界面流程演示，不冒充真实模型能力。
4. **社区算力层（预留）**
   - 保持明确隐私边界：未来接入外部节点时，禁止默认携带个人记忆与历史，必须以独立非敏感会话显式确认出站。

## 后续演进重点（v0.3.0-alpha+）

- **多模型生态适配**：扩展本机 LM Studio 和 llama.cpp 的适配。
- **联网与生态协议**：可控联网搜索与网页读取、标准 MCP 客户端与 Skills 扩展系统。
- **多 Agent 与客户端形态**：多 Agent 协作编排、独立桌面封装与可信社区算力网络（Dragon Core 对接）。
