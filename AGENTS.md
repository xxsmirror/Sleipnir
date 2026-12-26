# Sleipnir Agent 唯一入口规则

你正在协助开发 **Sleipnir**（微内核、能力包可插拔的屏幕与设备交互自动化底座）。
动手改任何代码前，**必须先按需阅读**对应规则文件，严禁凭猜想写代码。

## 规则地图
- 项目背景、硬件与工具分工：`docs/rules/00-project-context.md`
- 目录边界、AST 依赖铁律与交付机制：`docs/rules/10-architecture.md`
- 代码风格、契约行数上限与配置规范：`docs/rules/20-coding-standards.md`
- 测试基线、离线回放与验真门禁：`docs/rules/30-testing.md`
- 紧急停止、防误触与数据/风控红线：`docs/rules/40-security.md`
- 当前需求规格、手算基线与切片进度：`docs/spec.md`
- 跨会话交接状态：`HANDOFF.md`

## 开发工作流铁律
1. **单切片推进**：每次只完成用户指定的当前 Slice，严禁顺手提前实现未来切片的能力包或“顺便重构”无关文件。
2. **先读契约再写业务**：新增或修改 `targets/` 下的业务时，只需读取 `contracts.py`、所声明能力包的公开接口头及对应规则，不要通读无关能力包实现。
3. **环境隔离**：本项目使用 Conda 环境 `Sleipnir`（Python 3.11）。严禁向系统全局 Python 安装包；执行命令前须确认处于 `Sleipnir` 环境（或由用户在本地终端执行）。
4. **交付前必跑门禁**：每次代码改动完成后，必须能通过 `pytest`（包含 `tests/test_boundaries.py` 的 AST 架构边界检查）。
5. **交接更新**：完成一个切片后，更新 `HANDOFF.md` 中的“已完成 / 当前状态 / 下一步”。