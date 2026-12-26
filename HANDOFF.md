# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 4：单目标裁剪独立交付器（底座 v1.0.0 封板前最后一块）
- **当前状态**：Slice 4 独立交付器已编写，待本地 pytest 与实机导出验真，准备封板底座 v1.0.0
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
- Slice 4（仅新增 `tools/__init__.py`、`tools/exporter.py`、`tests/test_exporter.py` 并更新本交接单，未修改 `contracts.py`、`core/`、`capabilities/` 与 `targets/` 现有代码，未执行 pip/git）：
  - `tools/exporter.py`：`ExportError(RuntimeError)`、不可变 `ExportResult(target_name, output_dir, included_capabilities, requirements)`、`export_target(target_name, output_dir, repo_root=None, overwrite=False, verify=True)`
    - 路径安全防呆：拒绝 `output_dir` 等于 `repo_root` 或是其父目录（`overwrite=True` 也不得误删主仓）；非空目录未开 `overwrite` 抛 `ExportError`，开启后先安全清空
    - 清单校验：调用 `core.manifest.load_manifest`（传入 `capabilities_dir`）确认目标与声明能力包均存在
    - 精准裁剪拷贝（忽略 `__pycache__`、`*.pyc`、`.pytest_cache`）：`contracts.py`、整个 `core/`、`capabilities/__init__.py` + 仅 `manifest.requires` 声明的能力包、`targets/__init__.py` + 仅 `targets/<target_name>/`；严禁导出 `tools/`、`tests/`、`runs/`、`debug/`、`docs/` 及未声明能力包/其他目标
    - `requirements.txt`：基础必带 `pyyaml` + 已拷贝能力包 `deps.txt`（忽略空行与 `#` 注释，大小写不敏感去重，顺序稳定）
    - `run.py`：开头把导出目录置于 `sys.path[0]`，再 `runpy.run_module("targets.<target_name>.app", run_name="__main__")`
    - `verify_export(output_dir, target_name)`：校验必需文件/目录存在、未混入 `tools/`、`tests/`、`runs/`、`debug/`、`docs/`、未声明能力包与其他目标；在 `cwd=output_dir`、`PYTHONPATH` 仅指向 `output_dir` 的隔离子进程中导入 `contracts`、`core.manifest`、声明能力包与 `targets.<target_name>.app`，失败抛 `ExportError` 并附带 stderr
    - CLI：`python -m tools.exporter <target_name> --out <dir> [--overwrite] [--no-verify]`，成功打印导出目录、包含能力包与依赖列表
  - `tests/test_exporter.py`：`test_export_demo_replay_standalone`（导出 demo_replay 后校验必需项存在、未声明能力包与 `tools/`/`tests/` 不存在、requirements 仅含 `pyyaml`/`opencv-python`/`numpy` 且不含 `dxcam`/`mss`/`onnxruntime`，并在导出目录内隔离运行 `python run.py` 成功生成 `runs/demo_replay/...` 黑匣子 `summary.json` 与 3 张 PNG）、`test_export_minimal_no_cv_deps`（构造只声明 `input_win32` 的模拟仓库，导出 requirements 只含 `pyyaml`）、`test_export_error_guards`（目标不存在、非空目录未开 overwrite、output_dir 为 repo_root 或其父目录均抛 `ExportError` 且不破坏仓库）

## 正在进行
- Slice 4 独立交付器已编写，待本地 Conda `Sleipnir` 环境执行 `pytest -q`（含 `tests/test_boundaries.py` 门禁）与实机导出验真

## 下一步
- 本地执行 `conda run -n Sleipnir pytest -q --basetemp runs/pytest_tmp_s4 -p no:cacheprovider` 确认全绿（含 `tests/test_boundaries.py` 门禁）
- 实机执行 `conda run -n Sleipnir python -m tools.exporter demo_replay --out runs/dist_demo` 验真导出目录可独立 `python run.py` 通过离线冒烟
- 验收通过后提交 Slice 4，封板 Sleipnir 底座 v1.0.0

## 暂缓记录（不要现在做）
- 暂不实现 `targets/torchlight2/` 业务与 `tools/dataset/`
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`、`runner_pipeline`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖，不下载或提交任何 `.onnx` 权重文件