# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 1A：微内核 5 件套
- **当前状态**：Slice 1A 代码已编写，待本地 pytest 验真与提交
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

## 正在进行
- 待在本地 Conda `Sleipnir` 环境执行 `conda run -n Sleipnir pytest -q` 验真

## 下一步（Slice 1A 收尾 → Slice 1B）
- pytest 全绿后提交 Slice 1A 变更
- Slice 1B：离线能力包 `capabilities/sense_replay/`、`capabilities/input_dryrun/` 与演示靶场 `targets/demo_replay/`，跑通干跑冒烟与黑匣子落盘

## 暂缓记录（不要现在做）
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖