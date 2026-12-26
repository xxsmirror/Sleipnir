# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 1B：离线回放 + 演练空驱动 + 首个闭环 Demo
- **当前状态**：Slice 1B 代码已编写，待本地 pytest 与可视化验真
- **运行环境**：Windows + Conda `Sleipnir` (Python 3.11) + RTX 3060 Laptop 6GB

## 已完成
- 仓库根骨架、规则文件与 `docs/spec.md` 定稿并完成首次 Git 提交（`6e02072`）
- Slice 0（`98b0038`）：`contracts.py`、`core/manifest.py`、`tests/test_boundaries.py`、`tests/test_manifest.py`、`pyproject.toml`
- Slice 1A（仅标准库 + `contracts.py`，未触碰能力包与业务）：
  - `core/viewport.py`：`enable_dpi_awareness()`、`Viewport`（归一化/逻辑/物理三向换算，对齐用例 A）
  - `core/blackbox.py`：`Blackbox`（deque 循环队列，`dump(reason)` 落盘 `summary.json`，对齐用例 B）
  - `core/lock.py`：`DesktopLock` / `DesktopLockError`（桌面独占锁、僵尸锁与损坏锁清理，对齐用例 C）
  - `core/safety.py`：`SafetyGuard` / `SafetyStopError`（F12 急停、卡死超时、连续异常熔断，先 `release_all()` 再抛错）
  - `core/notifier.py`：`WebhookNotifier`（标准库 urllib 轻量通知，失败降级不抛异常）
  - 单元测试：`tests/test_viewport.py`、`tests/test_blackbox.py`、`tests/test_lock.py`、`tests/test_safety_notifier.py`
- Slice 1B（代码已编写，未触碰 `contracts.py` 与 `core/`，未实现真实截屏/YOLO/真实键鼠，未执行 pip/git）：
  - `capabilities/__init__.py`、`capabilities/sense_replay/`：`deps.txt`、`__init__.py`、`source.py`（`ReplayFrameSource`、`ColorBoxDetector`，支持文件排序回放、循环、停止迭代与 ROI 坐标还原）
  - `capabilities/input_dryrun/`：`deps.txt`、`__init__.py`、`driver.py`（`DryRunInputPort`、`annotate_frame`、`write_image_png`，全部基于 `imdecode`/`imencode` 规避中文路径）
  - `targets/__init__.py`、`targets/demo_replay/`：`manifest.yaml`、`config.yaml`、`app.py`（`generate_sample_frames`、`run_demo`、命令行入口，闭环串联锁/视口/安全/黑匣子/回放检测/空驱动）
  - 集成测试：`tests/test_slice1b_replay.py`（端到端误差与 click、release_all 审计、黑匣子落盘 PNG 标注像素、ROI 坐标还原等）

## 正在进行
- 待本地 Conda `Sleipnir` 环境执行 `conda run -n Sleipnir pytest -q` 与可视化验真

## 下一步
- 运行 `pytest -q`（含 `tests/test_boundaries.py` 与 `tests/test_slice1b_replay.py`）确认全绿
- 运行 `python -m targets.demo_replay.app`（或 `python targets/demo_replay/app.py`），打开 `runs/demo_replay/` 下落盘目录检查 `summary.json` 与 3 张标注 PNG 的绿框、红色十字准星、左上角文字
- Slice 1B 验真通过后提交变更，再进入 Slice 2 真实视觉与输入能力

## 暂缓记录（不要现在做）
- 暂不实现 `sense_cv`、`sense_yolo`、`input_win32`、`runner_hybrid` 等 Slice 2 能力
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖