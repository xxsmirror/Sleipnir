# Sleipnir 技术规格书（v0.1）

## 1. 项目目标
构建一个**微内核、能力包可插拔、支持单项目裁剪独立交付**的屏幕与设备交互自动化底座，实现：
1. 新增自动化任务时，AI 仅需阅读极小上下文（`contracts.py` + 所需能力包接口头 + 规则文件）即可开发，大幅节省 Token。
2. 同一套微内核兼容 Windows PC、安卓模拟器与安卓真机；重型能力（如 YOLO 推理）与轻度任务物理隔离。
3. 以单机离线游戏 **《火炬之光2》地图工坊单图闭环** 作为首个全链路验收靶场。

---

## 2. 核心契约摘要（`contracts.py`，严格 <= 150 行，仅标准库）

- **基础值对象（均使用 `@dataclass(frozen=True)`）**：
  - `Point(x: int, y: int)`：逻辑画布整数像素点。
  - `Rect(x: int, y: int, width: int, height: int)`：矩形区域（用于窗口客户区、ROI、检测框）。
  - `Frame(frame_id: int, timestamp_ms: int, width: int, height: int, image: Any, source: str)`：统一图像帧（`image` 仅作通用占位，不在契约中导入 `numpy`）。
  - `Detection(label: str, confidence: float, box: Rect, source: str)`：统一感知结果（模板匹配、OCR、YOLO、控件树全部归一化为此结构）。
  - `ActionRecord(timestamp_ms: int, action: str, params: dict[str, Any], dry_run: bool)`：动作执行记录（供黑匣子落盘）。
- **核心协议（`typing.Protocol`）**：
  - `FrameSource`：`grab() -> Frame`、`close() -> None`
  - `Detector`：`detect(frame: Frame, roi: Rect | None = None) -> list[Detection]`
  - `InputPort`：`move(p: Point) -> None`、`click(p: Point, button: str = "left") -> None`、`swipe(start: Point, end: Point, duration_ms: int = 200) -> None`、`key_press(key: str, hold_ms: int = 50) -> None`、`release_all() -> None`

---

## 3. 目标清单规范（`targets/<name>/manifest.yaml`）

```yaml
name: torchlight2
version: "0.1.0"
exclusive_desktop: true
logical_size: [1280, 720]
requires:
  - sense_cv
  - sense_yolo
  - input_win32
  - runner_hybrid
```

- `name`：必须与所在文件夹名完全一致。
- `exclusive_desktop`：必填布尔值，控制本机前台鼠键为 `true`，后台 ADB / 离线回放为 `false`。
- `logical_size`：必填 `[width, height]`，默认 `[1280, 720]`。
- `requires`：必填列表，只允许填写 `capabilities/` 下真实存在的能力包名；AST 门禁据此校验代码 import。

---

## 4. 手算黄金测试用例（Golden Baselines）

实现核心模块时，单元测试必须精确复现以下手算结果：

### 用例 A：`core/viewport.py` 坐标双向换算（已开启 DPI 物理像素感知）
约定逻辑画布 `logical_size = (1280, 720)`，有效逻辑像素范围为 `x ∈ [0, 1279]`、`y ∈ [0, 719]`。

1. **等比无缩放窗口**：窗口物理客户区为 `Rect(x=320, y=180, width=1280, height=720)`
   - 归一化坐标 `(0.5, 0.5)` → 逻辑像素 `(640, 360)` → 物理屏幕像素 `(320 + 640, 180 + 360) = (960, 540)`。
2. **缩放窗口（1.5 倍）**：窗口物理客户区为 `Rect(x=100, y=50, width=1920, height=1080)`（`scale_x = 1.5, scale_y = 1.5`）
   - 逻辑点 `(200, 100)` → 物理点 `(100 + 200 * 1.5, 50 + 100 * 1.5) = (400, 200)`。
   - 逆向换算：物理点 `(700, 350)` → 逻辑点 `((700 - 100) / 1.5, (350 - 50) / 1.5) = (400, 200)`。
3. **越界边界处理**：
   - 输入逻辑点 `(-10, 800)`：
     - `clamp=True` 模式 → 截断为 `(0, 719)`。
     - `clamp=False`（严格模式） → 抛出 `ValueError`。

### 用例 B：`core/blackbox.py` 内存循环队列淘汰
- 初始化 `Blackbox(capacity=3, dump_dir=...)`。
- 依次写入 `frame_id = 1, 2, 3, 4, 5` 及其对应决策日志。
- 触发 `dump(reason="stuck")` 后：
  - 落盘目录中仅包含 `frame_id = 3, 4, 5` 共 **3** 条记录，按时间升序排列；`1, 2` 已被淘汰。
  - 元数据清单 `summary.json` 记录 `total_pushed = 5`、`dumped_count = 3`、`reason = "stuck"`。

### 用例 C：`core/lock.py` 桌面独占锁
- 进程 1（`exclusive_desktop=True`）申请锁 → 成功，锁文件写入当前活跃 `pid`。
- 进程 2（`exclusive_desktop=True`）在进程 1 存活期间申请锁 → 立即抛出 `DesktopLockError`。
- 进程 3（`exclusive_desktop=False`）在进程 1 存活期间启动 → 直接放行，不读写桌面独占锁。
- 僵尸锁恢复：若锁文件内记录的 `pid` 经校验已不存在（如测试用失效 PID）→ 自动清理旧锁并成功获取新锁。

### 用例 D：`tests/test_boundaries.py` AST 静态依赖门禁
- 合法用例：`targets/demo/app.py` 在 `manifest.yaml` 声明 `requires: [sense_replay]` 后导入 `capabilities.sense_replay` → **PASS**。
- 非法用例 1：`core/viewport.py` 导入 `capabilities.sense_cv` → **FAIL**。
- 非法用例 2：`capabilities/sense_yolo/detector.py` 导入 `capabilities.input_win32` → **FAIL**。
- 非法用例 3：`targets/demo/app.py` 未在 `manifest.yaml` 声明 `sense_yolo` 却直接导入 → **FAIL**。
- 非法用例 4：`contracts.py` 导入 `numpy` 或总行数超过 150 行 → **FAIL**。

---

## 5. 分阶段切片施工图（Slice Roadmap）

| 切片 | 交付内容 | 验收标准 | 推荐执行工具 |
| :--- | :--- | :--- | :--- |
| **Slice 0：立规矩** | `contracts.py`、`core/manifest.py`、`tests/test_boundaries.py` 及对应单测 | `pytest` 全绿，用例 D 全部命中 | 工作 Agent |
| **Slice 1：微内核离线闭环** | `core/`（`viewport`、`blackbox`、`safety`、`lock`、`notifier`）+ `capabilities/sense_replay/` + `capabilities/input_dryrun/` + `targets/demo_replay/` | 用例 A/B/C 全绿；本地静态图跑通干跑冒烟并成功落盘黑匣子 | 工作 Agent |
| **Slice 2：真实视觉与输入能力** | `capabilities/sense_cv/`、`capabilities/sense_yolo/`（ONNX）、`capabilities/input_win32/`、`capabilities/runner_hybrid/` | 1280×720 游戏窗口实机截屏无黑屏、高分屏 DPI 点击零偏移、ONNX 推理单帧 <10ms | **切回 VS Code + Cline** |
| **Slice 3：首个靶场与半自动标图** | `targets/torchlight2/`（地图工坊闭环、小地图寻路与防卡墙、YOLO 识门/宝箱/精英）+ `tools/dataset/`（去重抽帧、低置信度疑难帧捞取、预标注导出） | 控制台造数场景下连续跑通地图工坊循环，卡墙能脱困或自动熔断报警 | **VS Code + Cline** |
| **Slice 4：独立交付器与按需扩展** | `tools/exporter.py`；后续按真实需求再补 `sense_adb` / `input_adb` / `input_hid` / `sense_uia` / `sense_uvc` | 导出目录脱离主仓可独立通过离线冒烟测试，无多余依赖 | 视复杂度选择 |