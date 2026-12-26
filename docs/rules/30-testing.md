# 30 - 测试基线与验真门禁

## 1. 测试原则：离线优先、确定性验真
- 任何纯逻辑、坐标换算、黑匣子缓冲、架构依赖检查，都**必须在不开游戏、不连手机、不触碰真实鼠键**的情况下一键跑通。
- 自动化测试套件中**严禁调用真实系统输入驱动**（`input_win32`、`input_hid`、`input_adb`），防止跑测试时鼠标乱点电脑界面。

## 2. 四层必跑测试门禁
1. **AST 架构边界检查（`tests/test_boundaries.py`）——最高优先级**
   - 校验 `contracts.py` 总行数 `<= 150` 且仅导入 Python 标准库。
   - 校验 `core/` 零向下依赖（不导入 `capabilities/`、`targets/`、`tools/`）。
   - 校验 `capabilities/` 之间零横向导入，且每个能力包均存在 `deps.txt`。
   - 校验 `targets/<name>/` 仅导入其 `manifest.yaml` 中声明的能力包，且互不导入。
2. **手算黄金基线单元测试（`tests/test_core_*.py`）**
   - 所有核心数学与状态逻辑（`viewport` 坐标映射、`blackbox` 循环队列淘汰、`lock` 独占锁与死锁清理、`manifest` 解析校验）必须对照 `docs/spec.md` 中的手算样例逐项断言，不允许用“自己跑出来的输出反填预期值”。
3. **离线回放冒烟测试（`sense_replay` + `input_dryrun`）**
   - 每个 `targets/<name>/` 交付前，必须使用本地静态截图通过 `sense_replay` 喂帧、配合 `input_dryrun` 空驱动跑完至少 1 个决策循环，验证零报错且黑匣子能正常生成带标注的调试落盘图。
4. **独立交付包校验（Slice 4 启用）**
   - 通过 `tools/exporter.py` 导出到临时目录后，须在导出目录内执行导入校验与离线冒烟测试，确保脱离主仓库后不缺文件、无冗余依赖。

## 3. 执行与汇报规范
- 统一在 Conda `Sleipnir` 环境中执行 `pytest -q`（命令行调用须显式使用 `conda run -n Sleipnir pytest -q`，或交由用户在本地终端执行）。
- 任何代码改动后，若未实际运行 `pytest`，不得声称“测试已通过”；测试失败时必须贴出真实报错定位原因，严禁删改测试断言去迁就错误代码。