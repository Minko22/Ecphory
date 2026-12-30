# 参与贡献 / Contributing to Ecphory (Christmas Eve)

感谢你关注 **圣诞前夜（Christmas Eve）旗下的 Ecphory Harness**！我们的使命始终是：

> **让每个人都能用上先进的人工智能。**
> *Making advanced AI accessible to everyone.*

欢迎来自世界各地的开发者、设计师、测试者与普通用户参与共建——无论是提交 Bug 反馈、改进文档、优化界面，还是贡献新功能与测试。

---

## 开源协议与著作权说明 / License & Copyright

- 本项目采用 **GNU Affero General Public License v3.0（`AGPL-3.0-only`）**，详见 [LICENSE](LICENSE)。
- **贡献协议（Inbound = Outbound）**：向本项目提交 Pull Request、补丁或其他贡献，即表示你同意你的贡献遵循本项目的 **`AGPL-3.0-only`** 开源协议进行分发和使用。
- **著作权归属**：**贡献者保留对自己原创贡献代码的完整著作权（Copyright）**，无需签署著作权转让协议（CLA）。
- 请确保你提交的代码、文档或素材均为你本人原创，或拥有合法授权且与 `AGPL-3.0-only` 兼容，不包含受限的闭源第三方代码或侵权素材。

---

## 如何参与 / How to Contribute

1. **反馈问题与建议（Issues）**
   - 遇到 Bug 请尽量附上复现步骤、操作系统、Python 版本和报错信息（请先去除个人敏感内容）。
   - 有新想法或体验改进建议，欢迎直接提交 Issue 讨论。
2. **提交代码（Pull Requests）**
   - Fork 本仓库并从主分支拉出新分支进行修改。
   - 尽量保持改动聚焦、清晰，复用现有模块，避免引入不必要的重型依赖。
   - 新增或修改核心能力时，请补充对应的自动化测试（使用独立临时目录，不依赖个人真实数据）。
3. **本地运行测试 / Running Tests Locally**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -v
   ```
   提交前请确保自动化测试全部通过。

---

## 项目开发约定与安全红线 / Project Guidelines & Guardrails

- **隐私与本机安全优先**：绝不将用户的私人聊天记录、长期记忆或本地工作区文件静默发送至外部服务器；不得提交 `data/`、数据库文件（`*.db`）、`.env`、密钥、日志或个人文档。
- **保留原始访谈页**：根目录的 `index.html` 为独立的离线用户访谈页面，除非明确讨论决定，请勿在开发 Ecphory 功能时改动它。
- **安全护栏不可绕过**：涉及工作区文件修改、删除和权限审批的机制必须保持默认安全边界。
- **友善交流**：请尊重不同技术背景的参与者和初学者，沟通保持清晰、坦诚、建设性。

---

## English Summary

Welcome! Contributions from developers and users worldwide are warmly appreciated.

- **License (`AGPL-3.0-only`)**: By submitting a Pull Request or patch, you agree that your contribution is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**, matching [LICENSE](LICENSE).
- **Copyright Retention**: **Contributors retain copyright to their own contributions.** Please ensure that any third-party code or assets you introduce are compatible with `AGPL-3.0-only`.
- **Privacy & Safety**: Never commit personal databases (`data/`, `*.db`), credentials (`.env`, keys), logs, or unrelated personal files. Do not bypass workspace sandbox or approval safeguards, and keep the root offline interview page (`index.html`) untouched unless explicitly scoped.
- **Verification**: Please run `python -m unittest discover -v` and ensure all tests pass before opening a Pull Request.
