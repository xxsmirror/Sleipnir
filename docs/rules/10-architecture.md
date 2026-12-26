# 10 - 架构设计与依赖铁律

## 1. 核心架构：微内核 + 可插拔能力包 + 独立交付
本项目采用“厚工具箱 + 薄业务”思路，内核只提供通用基础设施与接口契约，不把具体游戏的控制流写死在内核中。

```text
Sleipnir/
├── contracts.py              # 全局唯一接口契约与数据结构（<=150行，仅标准库）
├── core/                     # 极薄微内核（随每个交付包一起导出）
│   ├── viewport.py           # 逻辑画布与真实设备坐标换算 + DPI感知
│   ├── blackbox.py           # 内存循环队列黑匣子（保留最近N帧+决策日志，异常自动落盘）
│   ├── safety.py             # 全局紧急停止热键、超时看门狗、熔断机制
│   ├── lock.py               # 桌面独占锁（exclusive_desktop 防双任务互抢鼠键）
│   ├── manifest.py           # target 的 manifest.yaml 解析与能力声明校验
│   └── notifier.py           # 轻量 Webhook 异常通知
├── capabilities/             # 互相隔离的可插拔能力包（按需挂载、按需导出）
│   ├── sense_replay/         # 离线图片/录屏回放（测试必备）
│   ├── sense_cv/             # 高速截屏 + 模板匹配 + 找色 + 可选OCR
│   ├── sense_yolo/           # ONNX Runtime 推理 + ROI 裁剪 + 防抖
│   ├── sense_uia/            # [预留] Windows 控件树
│   ├── sense_adb/            # [预留] 安卓模拟器/真机画面拉取
│   ├── sense_uvc/            # [预留] 双机采集卡视频流
│   ├── input_dryrun/         # 演练空驱动（只把操作画进黑匣子，不真点击）
│   ├── input_win32/          # Windows 系统键鼠输入
│   ├── input_adb/            # [预留] 安卓 ADB 触控
│   ├── input_hid/            # [预留] 外接硬件键鼠盒子
│   ├── runner_pipeline/      # [预留] 线性步骤调度器（桌面RPA/签到）
│   └── runner_hybrid/        # 外层粗粒度状态机 + 内层优先级仲裁器（实时ARPG）
├── targets/                  # 具体业务项目（每个子目录可独立导出交付）
│   └── <target_name>/
│       ├── manifest.yaml     # 声明 requires 能力列表与 exclusive_desktop 标记
│       ├── config.yaml       # ROI区域、置信度阈值、按键映射（调参不改代码）
│       ├── assets/           # 该项目专属模板图与 .onnx 模型
│       └── app.py            # 业务入口
├── tools/                    # 离线辅助工具（绝不随交付包导出）
│   ├── exporter.py           # 裁剪打包器：按 manifest 导出独立可运行目录
│   └── dataset/              # 相似帧去重、疑难帧捞取、预标注辅助脚本
├── runs/                     # 运行期输出目录，严格按 runs/<target_name>/ 隔离
└── tests/                    # 单元测试与 AST 边界门禁
```

## 2. 三条 AST 静态依赖铁律（由 `tests/test_boundaries.py` 强制校验）
1. **`core/` 零向下依赖**：`core/` 只允许导入 Python 标准库、核心基础库（如 `pyyaml`）与 `contracts.py`，严禁导入 `capabilities/`、`targets/` 或 `tools/`。
2. **能力包零横向耦合**：`capabilities/<A>` 只允许导入 `contracts.py`、`core/` 和自身子模块，严禁导入 `capabilities/<B>` 或 `targets/`。每个能力包根目录必须自带 `deps.txt` 声明其独占第三方依赖。
3. **业务严格隔离与白名单声明**：
   - `targets/<A>` 严禁导入 `targets/<B>`。
   - `targets/<A>` 只能导入其自身 `manifest.yaml` 的 `requires` 列表中明确声明的能力包。
   - `targets/` 严禁导入 `tools/`。

## 3. 坐标系约定（Viewport）
- 业务代码和感知结果统一使用 **标准逻辑画布坐标**（默认 1280×720 客户区像素，或相对于逻辑画布的 `0.0~1.0` 比例坐标）。
- 严禁在业务代码中硬编码屏幕绝对坐标；窗口位置偏移、Windows DPI 缩放倍率、采集卡黑边裁切全部由 `core/viewport.py` 统一换算。

## 4. 多任务共存与独立交付约束
- **一进程一目标**：禁止在单个 Python 进程内编写多游戏/多任务抢占调度器；不同任务通过独立进程运行。
- **资源独占锁**：`manifest.yaml` 必须显式声明 `exclusive_desktop: true | false`。当为 `true` 时，启动前须通过 `core/lock.py` 获取桌面锁，若已有前台任务在跑则立即报错退出。
- **运行目录隔离**：所有日志、截图与黑匣子落盘必须写入 `runs/<target_name>/`。
- **可导出性**：每个 `targets/<name>/` 必须保证仅携带 `contracts.py` + `core/` + 其 `requires` 能力包即可独立运行。