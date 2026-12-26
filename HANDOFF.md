# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 0：立规矩
- **当前状态**：Slice 0 代码已编写，待本地 pytest 验真与提交
- **运行环境**：Windows + Conda `Sleipnir` (Python 3.11) + RTX 3060 Laptop 6GB

## 已完成
- 仓库根骨架、规则文件与 `docs/spec.md` 定稿，并完成首次 Git 提交（`6e02072`）
- Slice 0 产出落盘：
  - `pyproject.toml`（仅配置 pytest 的 `pythonpath` 与 `testpaths`）
  - `contracts.py`（5 个不可变值对象 + 3 个 Protocol，116 行，仅标准库）
  - `core/__init__.py`、`core/manifest.py`（`ManifestError`、`TargetManifest`、`load_manifest` 严格校验）
  - `tests/test_boundaries.py`（`check_boundaries` AST 静态门禁 + 用例 D 全套用例）
  - `tests/test_manifest.py`（manifest 正常加载与异常分支单测）

## 正在进行
- 待在本地 Conda `Sleipnir` 环境执行 `conda run -n Sleipnir pytest -q` 验真

## 下一步（Slice 0 收尾 → Slice 1）
- pytest 全绿后提交 Slice 0 变更
- 进入 Slice 1：微内核离线闭环（`viewport`、`blackbox`、`safety`、`lock`、`notifier` + `sense_replay` + `input_dryrun` + `demo_replay`）

## 暂缓记录（不要现在做）
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖