# Ecphory Harness · 圣诞前夜（Christmas Eve）

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

**让每个人都能用上先进的人工智能。**

## Windows 第一次使用

1. 安装 Python 3.12（包含 Python 启动器）。把压缩包**完整解压到一个新的可写文件夹**，不要在压缩包里运行，也不要覆盖已有的 Ecphory。在同一台电脑试用第二份时，先关闭原来的服务，避免打开原来的记录。
2. 双击 `启动助手.cmd`，第一次出现 `Continue [Y,N]` 时按 **Y**。它会在本文件夹中创建运行环境并安装所需组件，首次安装可能需要联网。
3. 等窗口出现 `Uvicorn running`，打开 [Ecphory](http://127.0.0.1:8765/)。使用时保留窗口，退出时按 Ctrl+C。以后双击同一个启动文件即可。
4. 在输入框右下角选择模型。要真正与 AI 聊天，请先安装并运行 Ollama，下载本机聊天模型。没有模型也可以选「离线模拟助手」体验示例流程。

**每份新安装都有自己的记录。** 首次打开时没有历史对话和长期记忆，左侧显示「暂无项目」，本地工作区为空。点击「项目」旁的 ＋，粘贴已有文件夹的路径，点「添加」即可在本次运行中使用它。普通对话和已保存的记忆保存在这份安装的 `data/assistant.db`，默认工作区为 `data/workspace/`。关掉再打开仍会保留。使用同一个安装目录的人会共用这份数据，请勿共享用过的文件夹。

### 另外两种使用方式

- **临时对话**不进入聊天历史，不自动写入记忆。它仍可参考已有记忆，也会保留批准的文件改动。
- **演示用安全版**适合向别人展示。安装完成后双击 `启动安全版.cmd`，打开 [安全隔离模式](http://127.0.0.1:8766/)。它使用独立的临时数据库和锁定的临时工作区，正常退出时尝试清理，异常退出可能有残留。日常使用请选择 `启动助手.cmd`。

### 如何分享一份不含个人记录的副本

双击 `打包发布.cmd`，只分享窗口中显示的 `发布/` 下新生成的 ZIP。程序按照 [文件清单](scripts/build_release.py) 打包当前源码和公开文档，不读取聊天数据库、工作区、虚拟环境或 Git 历史。首次生成 `Ecphory.zip`，再次生成时添加时间，保留原包。若自行修改过清单内的代码或文档，请先检查是否写入私人内容。

### 手动安装与启动

[四层架构、接口与分阶段计划](docs/assistant.md) · [原离线访谈页](index.html)

在仓库根目录打开 Windows PowerShell。需要 Python 3.12 和现代浏览器。离线模拟无需安装模型。真实对话需要启动本机 Ollama 并安装聊天模型。首次安装依赖可能需要联网。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn apps.assistant.api:app --host 127.0.0.1 --port 8765
```

以后只运行最后一行。打开 [Ecphory](http://127.0.0.1:8765/)，在输入框右下角选择模型，按 Enter 或点向上箭头发送，Shift + Enter 换行。Ctrl + C 停止服务。可在启动前设置环境变量 CE_OLLAMA_PORT（默认 11434）和 CE_SYSTEM_PROMPT（助手指令）。仅供可信本机使用。

### 页面怎么用

- 左侧点「新对话」开始，点「搜索」或按 Ctrl + K 按标题查找普通对话。普通对话自动保存在本机，刷新可以继续。临时对话不进历史，已批准的文件改动仍然保留。
- 输入 `@` 选择工作区文件名，接着告诉助手要做什么。输入 `/` 查看示例和命令。左下角的「＋」可设置仅本轮生效的要求、选择场景或切换是否参考记忆。
- 聊天时提到你是谁、沟通偏好或正在推进的项目，助手会像 ChatGPT / Gemini 一样自动记住（回复下方会出现可一键撤销或恢复原版的记忆提示条）；也可在左侧「记忆」里切换「自动记住 / 提炼建议再确认 / 仅手动」，或按「关于我 / 偏好 / 项目 / 事实」分类管理、恢复上一版或彻底删除。把鼠标移到自己发的消息上点图钉，也可手动收藏。
- 「工具」可调整权限和查看运行记录。
- 右上角「打开」可浏览文件和撤销改动。默认数据在 `data/`，默认文件工作区在 `data/workspace/`。需要读写文档时，请选支持工具调用的本机模型。
- 左下角「设置」可切换浅色、深色或跟随系统，也可改为 Ctrl + Enter 发送。按 Ctrl + B 收起或展开左栏。

### 体验记忆提示

在新对话页点击「查看记忆更新示例」。弹窗中的对话与「已更新记忆」提示只用于演示，不会调用模型，也不会生成对话、长期记忆或待确认建议。关闭后可以正常聊天，真正发送的消息仍遵循你的记忆设置。

### 运行测试

第一条测试无需模型。后两条用临时目录分别验证真实模型遵守已保存的偏好（回复末尾附带 7319），以及列文件、读会议记录和拒绝写入。可将示例标签换成 ollama list 中的完整名称。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m tests.smoke "smtek/Qwen4-35B-A3B:IQ4_XS"
.\.venv\Scripts\python.exe -m tests.live_workspace "smtek/Qwen4-35B-A3B:IQ4_XS"
```

## 项目初衷与访谈

小时候，运动会有一句口号，叫「让每一个孩子都跑起来」。我们想把同样的愿望带到 AI 时代。一个人想试的时候，能找到入口，付得起费用，也能放心问一句「这个怎么用？」。如果他决定不用，我们同样尊重这个选择。

「圣诞前夜」（Christmas Eve）是总项目，Ecphory 是其中的 AI Harness。目前在准备第一轮访谈，尚无调查结论。

## 第一次参与，讲一件小事就好

[下载或打开访谈页](index.html)（下载后双击即可离线使用）。回想最近一次费时的学习或办公任务。你当时怎么做的？哪一步最费劲？从没用过 AI 也可以回答。页面只在本机生成文本，分享前请自行检查内容。

例如，下面是一条虚构的反馈。

> 班群里发了三次实习通知，截止日期改过一次。我把三张截图来回翻了好几遍，最后还是问了班长。我想知道哪一条才算数，最好能直接看到原话。

如果你愿意帮忙，可以找一位同学或同事试填，问问哪句话看不懂。征得对方同意后，只分享去掉个人信息的概括。仓库开放后，可以在 Issues 提建议，或通过 Pull Request 改进问题。请勿公开原始访谈记录、聊天截图、联系方式或单位内部资料。

## 我们准备怎么做

1. **听听实际经历。** 先邀请大学生和基层职员参加小范围试访，记录接入、费用、认知、实际操作和提问压力方面的障碍，也保留已有方法很好用的回答。公布样本来源和数量，避免把身边人的经历推及所有人。
2. **选一件值得改进的事。** 从重复出现的困难里选一个任务，用虚构材料做出可复现的例子。对比原有做法、中文教程和 AI 辅助，记录完成时间、错误和核对成本。若教程就能解决，先发布教程。
3. **验证算力成本。** 用相同的公开任务和验收条件，比较本地模型、云端 API 和 Dragon Core 本地与云端协作方案。按合格结果计费，计入失败重试、电费、硬件折旧和人工复核，公开不理想的结果。

消费级闲置 GPU 共享仍是假设。先在可信设备间验证稳定性和成本，再评估隐私与责任边界。目前不接入陌生节点，不收集算力，不开展交易。本仓库不含 Dragon Core 实现。

## 本地预览

用浏览器打开 `index.html`，无需安装依赖。修改后请试一下空白提交、中文多行输入和导出文件，检查下载内容与预览一致。刷新页面会清空本次输入。

## 开源协议与参与贡献 / License & Contributing

本项目采用 **GNU Affero General Public License v3.0（`AGPL-3.0-only`）** 开源协议，完整官方英文原文见根目录 [LICENSE](LICENSE)。

- 你可以自由使用、学习、修改和分发本项目代码；
- 若你分发修改后的版本，或通过网络/网页服务向其他用户提供修改后的本软件，必须按照 `AGPL-3.0-only` 协议公开对应的完整源代码，并保留原有版权与协议声明；
- 欢迎全球开发者参与共建，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（贡献代码遵循本项目 `AGPL-3.0-only` 协议，贡献者保留自身代码的著作权）。

---

This project is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**. See the official verbatim text in [LICENSE](LICENSE) for full terms.

- You are free to use, study, modify, and redistribute this software;
- If you distribute modified versions or make modified versions available to users over a network, you must make the corresponding complete source code available under `AGPL-3.0-only` and retain copyright and license notices;
- Global contributions are welcome — please read [CONTRIBUTING.md](CONTRIBUTING.md). All contributions follow `AGPL-3.0-only`, and contributors retain copyright to their own work.
