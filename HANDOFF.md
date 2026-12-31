# Sleipnir 项目交接单

## 当前阶段
- **当前切片**：Slice 6B：`targets/google_ai` 队列限速提问 + 历史页一键归档 + CLI 挂载
- **当前状态**：Slice 6B google_ai 队列限速提问与历史归档已编写，待制作 action_bar 模板与实机验收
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
- Slice 3A（仅新增 `tools/dataset/` 与 `tests/test_dataset_tools.py` 并更新本交接单，未修改 `contracts.py`、`core/`、`capabilities/`、`targets/` 现有代码，未引入 torch/ultralytics，未执行 pip/git）：
  - `tools/dataset/__init__.py`（包标记）、`tools/dataset/collector.py`（`frame_diff_score` 灰度缩放平均绝对像素差归一化 [0,1]；`collect_frames` 首帧必存、后续差异 >= 阈值才存 PNG、每轮 `safety.check()` 支持 F12 急停、捕获 `SafetyStopError`/`StopIteration` 优雅收尾、finally 必调 `frame_source.close()`；CLI `python -m tools.dataset.collector --title/--out/--max-frames/--interval-ms/--diff-threshold/--backend`，不传 `--title` 截主屏、逻辑尺寸 1280x720）
  - `tools/dataset/autolabel.py`（`detection_to_yolo_line` 输出 `<class_id> <cx> <cy> <w> <h>` 6 位小数且截断 [0,1]；`prelabel_directory` 生成 `classes.txt`/`labels/`/`uncertain/`，置信度 >= low 且类别命中写入 labels，落在 [low, high) 的疑难框把原图与 txt 一并捞取到 uncertain/，返回四项统计；CLI `python -m tools.dataset.autolabel --images/--model/--classes/--out/--low/--high`，内部调用 `YoloOnnxDetector` 且 `conf_threshold` 对齐 `--low`）
  - 离线单测 `tests/test_dataset_tools.py`：手算验证 `frame_diff_score`（同图 0.0、黑白 1.0、中灰 128/255）、假帧源 + 空 sleeper 测试 5 帧含 2 重复帧只落盘 3 张 PNG、`SafetyStopError` 中途打断正常返回且调用 `close()`、手算 `detection_to_yolo_line` 得 `"2 0.200000 0.200000 0.200000 0.200000"`、假检测器验证 `prelabel_directory` 三图（0.85 高置信 / 0.40 疑难 / 无目标）时 `classes.txt`、labels 与 uncertain/ 仅含图2
- Slice 3B（仅新增 `targets/torchlight2/` 与 `tests/test_torchlight2_core.py` 并更新本交接单，未修改 `contracts.py`、`core/`、`capabilities/`，未引入 YOLO 权重，未执行 pip/git）：
  - `targets/torchlight2/__init__.py`、`manifest.yaml`（`exclusive_desktop: true`、`logical_size: [1280, 720]`、requires：sense_cv / sense_replay / input_win32 / input_dryrun / runner_hybrid）、`config.yaml`（红血球 ROI、喝药阈值/按键/冷却、小地图中心/半径/环形掩膜/地板亮度饱和度阈值、移动原点/点击半径、卡墙位移阈值/触发帧数/阻塞 TTL、扇区数与航向惯性、黑匣子容量与输出目录全部外置）
  - `targets/torchlight2/sensors.py`：`estimate_hp_ratio(frame, orb_roi)`（中轴 5px 竖条 HSV 高饱和红色垂直覆盖率，HSV 阈值默认沿用规格且可由配置覆盖）；`MinimapAnalyzer`（`crop_minimap` 环形掩膜去外框与中心角色、`measure_shift` Hanning 窗灰度相位相关欧氏位移、`score_sectors` 12 扇区已探索地板占比打分、`pick_move_target` 基础分 + 航向惯性 - 阻塞惩罚映射为 move_origin 圆周逻辑点）
  - `targets/torchlight2/states.py`：`build_explore_states` 单宏观状态 `explore` 挂 `PriorityArbiter`：priority=100 `low_hp_potion`（低血且冷却结束按喝药键）、priority=80 `unstuck_escape`（已发移动动作且连续 `stuck_trigger_frames` 帧位移 < `stuck_shift_px` 时封锁当前及左右邻扇区并选脱困点）、priority=10 `minimap_explore`（小地图选点点击）；`draw_torchlight_debug` 叠加血量百分比、小地图圆环、移动箭头与命中规则名
  - `targets/torchlight2/app.py`：`run_torchlight2(mode, frames_dir, title, max_ticks, output_dir)`：dryrun 强制 `exclusive_desktop=False` 并以 `ReplayFrameSource` + `DryRunInputPort` + `HybridRunner` 干跑，落盘 `dryrun_complete`；live 按 manifest 独占锁 + `ScreenFrameSource` + `Viewport` + `Win32InputPort` + `SafetyGuard`（F12 急停）；CLI 支持 `--mode/--frames/--title/--max-ticks/--output`
  - 离线单测 `tests/test_torchlight2_core.py`：手算血量三态（全红 >=0.95、下半红 ~0.5、全黑 <=0.05）、平移 (dx=6, dy=0) 相位相关位移 [5.0, 7.0] 与同帧 <=0.2、右侧扇区选中与连续静态帧触发 `unstuck_escape` 且封锁 0/1/11 并切换目标点、6 张合成帧 dryrun 冒烟校验 `summary.json` reason/count 与 6 张调试 PNG 且不产生桌面锁文件
- Slice 5A（仅新增 `capabilities/odin_bridge/`、根目录 `cli.py`、`tests/test_odin_bridge.py`、`tests/test_cli.py` 并更新本交接单；未修改 `contracts.py`、`core/`、其他能力包与 `targets/`；核对确认 `core/safety.py` 默认急停键已为 F9 (`0x78`)，未改 `core/`；未执行 pip/git）：
  - `capabilities/odin_bridge/`：`deps.txt`（httpx）、`models.py`（异常族 `OdinBridgeError`/`OdinOfflineError`/`OdinApiError(status_code, code, message)`；不可变 `IngestRecord`（`to_payload()` 强制 `source_app="sleipnir"` 且不携带非空 `attachments`）、`IngestResult`、`VisionResult`）；`queue.py`（`PendingIngestQueue` UTF-8 JSON 原子落盘、文件名时间戳+短随机串排序、`flush` 遇 `created/duplicate` 删文件、遇 `OdinOfflineError` 立即中止保留文件并返回 `total/pushed/duplicate/failed/remaining`）
  - `client.py`：`OdinClient`（`httpx.Client(..., trust_env=False, timeout=...)` 强制绕过 Windows 本地代理，支持 context manager/close）：`health()`（3s 短超时、异常返回 False）、`mimir_exists()`（兼容 list / `existing` / `exists`）、`ingest()`（发送前二次剔除 `attachments`、强制 `source_app="sleipnir"`；网络/超时/5xx 且 `fallback_to_queue=True` 时入队返回 `status="queued"`，4xx 直抛 `OdinApiError` 不入队）、`flush_pending()`、`chat_text()`（校验 `content` 为 `str`，走 `/api/huginn/chat` 三段式信封）、`chat_vision()`（严格走 `/v1/chat/completions`，Header `Authorization: Bearer <caller>`，`model="vision"` 多模态 `text`+`image_url` data URI 数组，不传 tools/json_mode，按原生 OpenAI JSON 解析并按 `{"error":...}` 抛 `OdinApiError`）
  - 根目录 `cli.py`（Heimdall 非交互外壳）：argparse 子命令 `list-tasks`、`flush-pending [--odin-url/--queue-dir]`、`run --task ... [--dry-run/--title/--delay/--odin-url/--max-ticks/--json]`；预留 `register_task` 与 `TASK_REGISTRY` 供 5B 挂载 `win_snap`，5A 接入 `demo_replay` 零风险干跑任务；退出码 0 正常 / 2 `SafetyStopError`（提示 F9 急停）/ 1 参数或运行异常（无满屏 Traceback）；全程无 `input()`、强制 UTF-8、精简单行摘要（远低于 16KB 截断）
  - 离线单测：`tests/test_odin_bridge.py`（`httpx.MockTransport` 全离线，覆盖 `trust_env=False`、附件防呆、`created/duplicate`、断网入队与恢复补推、5xx 入队、400 不入队、`chat_vision` 协议头/body/原生解析与错误格式、`chat_text`、`mimir_exists`、`health`）与 `tests/test_cli.py`（干跑摘要 <2KB、未知任务返回 1、F9 急停返回 2、空队列 flush 返回 0）

- Slice 5B（增量补齐 `sense_cv/window.py` 两个纯 Win32 工具并在 `sense_cv/__init__.py` 导出，新增 `targets/win_snap/`、挂载 `cli.py` 并更新本交接单；未修改 `contracts.py`、`core/`、`odin_bridge` 与无关能力包/targets，未执行 pip/git）：
  - `capabilities/sense_cv/window.py`：`get_foreground_window_client_rect()`（GetForegroundWindow + GetWindowTextW + GetClientRect + ClientToScreen，宽高<=0 或空句柄抛 `WindowNotFoundError`）、`activate_window(title_keyword)`（可见窗口标题子串匹配，最小化时 `ShowWindow(SW_RESTORE)` 并尽力 `SetForegroundWindow`，返回最新物理客户区 Rect）
  - `targets/win_snap/`：`manifest.yaml`（`exclusive_desktop: true`，requires 仅 `sense_cv` / `odin_bridge`）、`config.yaml`（Odin 地址、dxcam 后端、默认/前置延时 3.0s/0.6s、VLM 长边上限 1600、max_tokens 1500、temperature 0.2、默认标签、截图与待补推目录全部外置）
  - `targets/win_snap/parser.py`：`build_vision_prompt`（紧凑 JSON 提示词）、`parse_vision_output`（剥离 ```json 代码块/首尾杂文解析，tags 去重清洗、extra_meta 仅留扁平基础类型，非 JSON 平滑降级 `parse_fallback=True`）、`resize_for_vision`（INTER_AREA 等比缩放不拉伸）
  - `targets/win_snap/app.py`：不可变 `WinSnapSummary`；`run_win_snap`（dry_run 或本地 `--image` 不占桌面锁；0.1s 切片延时逐片 `safety.check()` F9 急停；先缩放编码 PNG 计算 sha256 落盘 `runs/win_snap/<时间戳>_<hash8>/capture.png` 再调 VLM/Muninn；`chat_vision` 走 `/v1/chat/completions` Bearer sleipnir model=vision；`IngestRecord` source_uri 为 `sleipnir://win_snap/<sha256前16位>` 且不含 attachments；离线入队返回 `status="queued"`；支持 `client/capturer/sleeper/safety` 全注入离线单测；模块 CLI `python -m targets.win_snap.app`）
  - 根目录 `cli.py`：`register_task("win_snap", ...)`（处理器内部延迟 import），`run` 新增 `--image` 参数，`--delay` 未指定时交由 `win_snap` 配置默认值；退出码 0（ok/duplicate/queued/dry_run）/ 2（F9 急停）/ 1（vision 离线、窗口未找到等异常），单行精简 UTF-8 摘要含 item_id/ingest_status/screenshot_path
  - 离线单测 `tests/test_win_snap.py`（全离线 `httpx.MockTransport` + 合成 PNG，覆盖解析/缩放/实机协议断言/断网入队/dry_run 零 HTTP/capturer 延时切片/F9 急停/CLI 退出码）；已在 Sleipnir 环境执行 `pytest -q`：**207 passed**，`python -m cli list-tasks` 输出 `demo_replay, win_snap`

- Slice 6A（仅修改/新增 `capabilities/sense_cv/template.py`、`capabilities/sense_cv/__init__.py`、`capabilities/input_win32/clipboard.py`、`capabilities/input_win32/__init__.py`、全新独立能力包 `capabilities/sense_ocr/`、`tests/test_evergreen_caps.py` 并更新本交接单；未修改 `contracts.py`、`core/` 与 `targets/`，未执行 pip/git）：
  - `capabilities/sense_cv/template.py`：不可变 `TemplateMatch(bbox, center, score)`；`load_template_bgr`（`Path.read_bytes` + `cv2.imdecode` 支持中文路径，缺失/解码失败抛清晰异常）；`match_all_templates`（TM_CCOEFF_NORMED + ROI 裁切与偏移还原 + 贪心 NMS 去重 + score 降序，模板大于图像/ROI 安全返回空列表）；`match_template` 返回最高分单个匹配；`TemplateDetector` 复用上述匹配逻辑；全部在 `capabilities/sense_cv/__init__.py` 导出
  - `capabilities/input_win32/clipboard.py`：纯标准库 ctypes 实现 CF_UNICODETEXT（13）读写；显式声明 64 位安全 argtypes/restype（`wintypes.HANDLE` / `ctypes.c_void_p` / `ctypes.c_size_t`）；`get_clipboard_text` 带 OpenClipboard 占锁重试与 finally 释放；`set_clipboard_text` 写入 UTF-16LE 含空终止符（GMEM_MOVEABLE），SetClipboardData 成功移交所有权、失败 GlobalFree 防泄漏；`wait_clipboard_change` 轮询等待非空新文本并每次调用 `safety.check()`，超时返回 None；均在 `capabilities/input_win32/__init__.py` 导出
  - `capabilities/sense_ocr/`（新独立能力包）：`deps.txt`（rapidocr-onnxruntime）、`__init__.py`、`models.py`（`OcrUnavailableError`、不可变 `OcrLine`）、`engine.py`（`OcrEngine` 懒加载 RapidOCR，未安装抛含安装命令的 `OcrUnavailableError`；`recognize` 支持 ROI 偏移还原、四点框转外接 Rect、兼容列表项与 v2+ 对象属性、min_score 过滤、按先 y 后 x 排序；`extract_text` 拼接文本行）
  - 离线单测 `tests/test_evergreen_caps.py`：白底合成图双目标模板匹配/NMS/坐标误差/ROI 偏移/大模板安全返回/中文路径加载；假 Win32 user32/kernel32 模拟剪贴板（中文换行与空串 UTF-16LE 往返、占锁重试、失败 GlobalFree、64 位签名校验、wait 等到新文本/超时/SafetyStopError 立即中止）；mock OCR 后端验证四点框/ROI/过滤/排序/拼接与缺依赖报错，另含真实 RapidOCR 合成 "TEST 123" 推理冒烟；已在 Sleipnir 环境执行 `pytest -q`：**222 passed**

- Slice 6B（仅新增 `targets/google_ai/`（`__init__.py`、`manifest.yaml`、`config.yaml`、`queue_store.py`、`detector.py`、`app.py`）、`tests/test_google_ai.py`，向后兼容补齐 `capabilities/input_win32/driver.py` 的 `hotkey`/`paste_shortcut`/`scroll` 与 `InputEvent.wheel_delta`，更新根目录 `cli.py` 挂载 `google_ai` 并新增 `--mode/--queue-file/--import-txt` 参数，更新本交接单；未修改 `contracts.py`、`core/` 与其他能力包/targets，未执行 pip/git）：
  - `capabilities/input_win32/driver.py`：新增 `Win32InputPort.hotkey(*keys)`（按顺序按下、逆序抬起，重复/空参数校验）、`paste_shortcut()`（Ctrl+V）、`scroll(delta, point=None)`（可选先移动指针，发出 `mouse_wheel` 事件）；`InputEvent` 增加默认值字段 `wheel_delta`，`default_sender` 支持 `mouse_wheel`（`MOUSEEVENTF_WHEEL`，负值按 DWORD 掩码）
  - `targets/google_ai/queue_store.py`：`QueueItem` 与 `QuestionQueueStore`（UTF-8 JSON 原子写临时文件后 `os.replace`、`import_from_txt` 跳过空行与 `#` 注释并按归一化文本去重、`next_pending`、`mark_status` 立即落盘）
  - `targets/google_ai/detector.py`：`compute_frame_diff` 灰度均值归一化差异、`find_action_bars` 按 y 排序、`copy_button_point` 左侧 10% 复制图标坐标、`detect_risk_keyword` 验证码/限流关键词命中、`extract_question_from_ocr` 右侧气泡按 x_ratio 与 y 区间提取、`build_qa_ingest_record`（queue/archive 双模式 source_uri、Markdown 正文、扁平 `extra_meta`、无 attachments）
  - `targets/google_ai/app.py`：不可变 `GoogleAiSummary`；`run_google_ai` 支持依赖注入（capturer/input_port/clipboard/ocr_engine/client/sleeper/rng/safety/clock/config_path/template_path）；dry_run 单帧模板匹配（archive 附带 OCR 预览）零点击零 Odin 请求；queue 模式延时 0.1s 切片查 F9 → 切窗 → 粘贴提问 → 等待静止+底部工具栏+OCR 风险词（风控词/超时/复制重试仍失败即标 failed 熔断整批）→ 复制读剪贴板 → Odin 入库立即落盘 → 题间随机冷却；archive 模式滚屏扫描、维护 `last_seen_question` 应对跨屏长回答、回答 sha256 去重、连续 2 次画面静止判定触底结束；模块直跑 CLI `python -m targets.google_ai.app --mode queue|archive`
  - 根目录 `cli.py`：注册 `google_ai` 任务（处理器内延迟 import），`run` 新增 `--mode/--queue-file/--import-txt`，`--max-ticks` 透传 `max_items`，熔断/异常退出码 1、F9 急停 2、正常 0
  - 离线单测 `tests/test_google_ai.py`：覆盖队列导入去重与原子落盘、detector 全部纯逻辑与无附件校验、input_win32 新增 hotkey/scroll 事件断言、queue 模式连跑 2 题+冷却、风控词与等待超时熔断、冷却期间 F9 急停保留已完成题、archive 两屏跨屏提问/重复回答去重/触底结束、CLI dry-run 与 list-tasks

## 正在进行
- Slice 6B google_ai 队列限速提问与历史归档已编写，待制作 action_bar 模板与实机验收
- （前序）Slice 6A 模板匹配、Win32 剪贴板与 RapidOCR 能力包已通过离线测试
- （前序）Slice 5B win_snap 桌面围墙内容捕手已编写，待 Odin/Heimdall 实机联调

## 下一步
- 用 Win+Shift+S 截取谷歌 AI 回答底部 `[复制 分享 赞 踩]` 工具栏保存到 `targets/google_ai/templates/action_bar.png`，先用 `python -m targets.google_ai.app --mode queue --dry-run` / `--mode archive --dry-run` 校准 `template_threshold`，再实机验收队列限速提问与历史页归档
- （前序）本机启动 Odin（127.0.0.1:8700）与视觉模型后，实机验证 `python -m targets.win_snap.app --title <窗口关键词>` 与 `python -m cli run --task win_snap --title <窗口关键词>`（前台切换延时、VLM 提取质量、Muninn 入库及 Muninn 断网入队后 `python -m cli flush-pending` 补推）
- （前序）用 `datasets/torchlight2/raw` 真实截图执行 `python -m targets.torchlight2.app --mode dryrun --frames datasets/torchlight2/raw` 人工检查叠加图；实机《火炬之光2》窗口化验证血球喝药、脱困与急停

## 暂缓记录（不要现在做）
- 暂不在 `targets/torchlight2/` 内接入 YOLO 权重与识门/宝箱/精英逻辑（留到 Slice 3C）
- 暂不实现 `sense_uia`、`sense_adb`、`sense_uvc`、`input_hid`、`runner_pipeline`
- 暂不安装 `ultralytics` / `PyTorch` 训练依赖，不下载或提交任何 `.onnx` 权重文件