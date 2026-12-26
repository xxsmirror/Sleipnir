# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 2A：Windows 真实视觉感知 + 底层键鼠驱动 + DPI 实机校准
- **当前状态**：Slice 2A 代码已编写，待本地 pytest 与实机 DPI 校准验收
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
- Slice 2A（仅新增能力包与校准工具，未修改 `contracts.py` 与 `core/`，未提前实现 `sense_yolo`/`runner_hybrid`/`torchlight2`）：
  - `capabilities/sense_cv/`：`deps.txt`（opencv-python、numpy、dxcam、mss）、`__init__.py`、`window.py`（`find_window_client_rect` / `WindowNotFoundError`，GetClientRect + ClientToScreen 纯客户区）、`capture.py`（`ScreenFrameSource`：dxcam 主后端 BGR、静态帧缓存复用、首帧失败回退 mss、logical_size 缩放、可注入 grabber）、`template.py`（`TemplateDetector`：TM_CCOEFF_NORMED + 贪心 NMS + ROI 坐标还原）
  - `capabilities/input_win32/`：`deps.txt`（纯标准库 ctypes）、`__init__.py`、`driver.py`（`Win32InputPort` / `InputEvent`：Viewport 换算、SendInput 虚拟桌面 [0,65535] 绝对坐标、MapVirtualKeyW 扫描码、按下状态集合与可重复 `release_all()`、可注入 sender）
  - `tools/calibrate_win32.py`：抓 1 帧打印 DPI 状态/匹配窗口标题/物理客户区 Rect/截屏耗时/是否全黑并保存 `debug/calibrate_capture.png`；`--test-move` 仅移动 (640,360) 与 (200,150) 并回读 GetCursorPos 像素误差，全程挂 SafetyGuard F12 急停，绝不点击
  - 离线单测：`tests/test_sense_cv.py`、`tests/test_input_win32.py`（零真实截屏、零真实 SendInput）

## 正在进行
- 待本地 Conda `Sleipnir` 环境执行 `conda run -n Sleipnir pytest -q` 与实机 DPI 校准验收

## 下一步
- 本地执行 `conda run -n Sleipnir pytest -q`（含 `tests/test_boundaries.py` 门禁）确认全绿
- 实机截屏校准（不移动鼠标）：`conda run -n Sleipnir python tools/calibrate_win32.py --backend dxcam`，检查 `debug/calibrate_capture.png` 非全黑且物理客户区正确
- 需要 DPI 移动校验时：`conda run -n Sleipnir python tools/calibrate_win32.py --title <窗口关键词> --test-move`，确认两个参考点像素误差接近 0 且 F12 可急停
- Slice 2A 验收通过后进入 Slice 2B（`sense_yolo`、`runner_hybrid`）

## 暂缓记录（不要现在做）
- 暂不实现 `sense_yolo`、`runner_hybrid` 与 `targets/torchlight2/`
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖