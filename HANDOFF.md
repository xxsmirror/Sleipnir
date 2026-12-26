# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 2B：ONNX YOLO 推理能力包 + ARPG 混合调度器
- **当前状态**：Slice 2B 代码已编写，待本地 pytest 验真与提交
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
- Slice 2B（仅新增能力包与离线单测，未修改 `contracts.py`、`core/` 与已完成的 `sense_cv`/`input_win32`，未提前实现 `torchlight2`，未下载或提交任何 `.onnx` 权重）：
  - `capabilities/sense_yolo/`：`deps.txt`（onnxruntime、opencv-python、numpy，无 torch/ultralytics）、`__init__.py`、`preprocess.py`（`letterbox` 等比缩放灰边填充返回 `(图像, scale, (pad_x, pad_y))`、`bgr_to_nchw_float32` BGR→RGB 归一化转 `(1, 3, H, W)` float32）、`detector.py`（`YoloOnnxDetector`：延迟加载 `onnxruntime.InferenceSession` 并按可用性过滤 CUDA/DML/CPU provider；可注入 `runner` 离线推理；兼容 `(1, 4+nc, anchors)` 与转置输出，解码 `(cx, cy, w, h)` 扣减 pad 除以 scale 还原整帧坐标；按类分组贪心 NMS；ROI 裁剪 + 偏移加回 + 整帧边界裁剪；`source="sense_yolo"`）
  - `capabilities/runner_hybrid/`：`deps.txt`（`# pure stdlib + contracts/core only`）、`__init__.py`、`runner.py`（`TickContext`、`PriorityRule`、`PriorityArbiter` 按 priority 降序命中首条即执行并返回 `(规则名, 目标状态名)`、`MacroState`（`on_enter`/`on_exit` 钩子 + `arbiter` 或自定义 `step`）、`HybridRunner.run()`：grab → 全量 detector → 状态决策 → Blackbox.push → `safety.check`；`StopIteration` 正常结束返回 `completed`，`SafetyStopError` 落盘 `blackbox.dump("safety_stop")` 并 `notifier.notify()` 返回 `safety_stop`，finally 必调 `input_port.release_all()` 与 `frame_source.close()`）
  - 离线单测：`tests/test_sense_yolo.py`（letterbox 1280x720→640 手算 scale=0.5/pad=(0,140)、伪造 `(1, 6, 3)` YOLOv8/v11 输出验证解码+NMS 抑止+低置信度过滤+转置输出兼容、ROI 坐标还原与越界裁剪）、`tests/test_runner_hybrid.py`（高优“喝药保命”抢占低优“寻路”、状态切换触发 on_exit/on_enter 且下一帧进入新状态、`SafetyStopError` 自动 release_all + blackbox.dump + notifier 通知 + frame_source.close）

## 正在进行
- Slice 2B 代码已编写，待本地 Conda `Sleipnir` 环境执行 `conda run -n Sleipnir pytest -q` 验真与提交

## 下一步
- 本地执行 `conda run -n Sleipnir pytest -q`（含 `tests/test_boundaries.py` 门禁）确认全绿
- 验收通过后提交 Slice 2B（含新能力包与离线单测，不提交任何 `.onnx` 权重）
- 进入 Slice 3：`targets/torchlight2/`（地图工坊闭环）与 `tools/dataset/`（抽帧/疑难帧/预标注）

## 暂缓记录（不要现在做）
- 暂不实现 `targets/torchlight2/` 业务与 `tools/dataset/`
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`、`runner_pipeline`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖，不下载或提交任何 `.onnx` 权重文件