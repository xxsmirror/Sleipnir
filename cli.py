"""Heimdall 非交互受控 CLI 外壳。

严禁调用 input()；所有标准输出强制 UTF-8 且保持精简（远低于 16KB 截断上限）。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.safety import SafetyStopError

TaskHandler = Callable[[argparse.Namespace], str]

# 可扩展任务注册表：Slice 5B 可通过 register_task("win_snap", handler) 挂载新任务。
TASK_REGISTRY: dict[str, TaskHandler] = {}

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_SAFETY_STOP = 2
_DETAIL_MAX_CHARS = 240


def register_task(name: str, handler: TaskHandler) -> None:
    """注册一个 CLI 任务处理器，接收解析后的 Namespace 并返回摘要详情字符串。"""
    if not name:
        raise ValueError("任务名不能为空")
    TASK_REGISTRY[name] = handler


def _demo_replay_handler(args: argparse.Namespace) -> str:
    """5A 零风险验证任务：跑 targets/demo_replay 离线回放 + DryRun 空驱动闭环。"""
    from targets.demo_replay.app import run_demo

    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="sleipnir_cli_demo_") as tmp_dir:
            run_demo(output_dir=Path(tmp_dir))
        return "demo_replay dry-run 回放闭环完成（临时目录已清理）"
    dump_path = run_demo(output_dir=Path("runs") / "cli_demo_replay")
    return f"demo_replay 回放闭环完成，黑匣子落盘 {dump_path}"


register_task("demo_replay", _demo_replay_handler)


def _win_snap_handler(args: argparse.Namespace) -> str:
    """win_snap 桌面内容捕手：按需延迟导入业务入口，返回单行精简摘要。"""
    from targets.win_snap.app import run_win_snap

    image_arg = getattr(args, "image", None)
    delay_arg = args.delay if args.delay and args.delay > 0 else None
    summary = run_win_snap(
        dry_run=bool(args.dry_run),
        title=args.title,
        delay_sec=delay_arg,
        odin_url=args.odin_url,
        image_path=Path(image_arg) if image_arg else None,
    )
    return summary.detail


register_task("win_snap", _win_snap_handler)


def _google_ai_handler(args: argparse.Namespace) -> str:
    """google_ai 队列限速提问/历史归档：按需延迟导入业务入口，返回单行摘要。"""
    from targets.google_ai.app import run_google_ai

    delay_arg = args.delay if args.delay and args.delay > 0 else None
    summary = run_google_ai(
        mode=getattr(args, "mode", None) or "queue",
        queue_file=Path(args.queue_file) if getattr(args, "queue_file", None) else None,
        import_txt=Path(args.import_txt) if getattr(args, "import_txt", None) else None,
        max_items=args.max_ticks if args.max_ticks is not None else None,
        title=args.title,
        delay_sec=delay_arg,
        dry_run=bool(args.dry_run),
        odin_url=args.odin_url,
    )
    if summary.status in ("circuit_breaker", "failed"):
        raise RuntimeError(summary.detail)
    return summary.detail


register_task("google_ai", _google_ai_handler)


def _force_utf8(stream: Any) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cli", description="Heimdall 非交互 CLI 外壳")
    sub = parser.add_subparsers(dest="command")

    p_list = sub.add_parser("list-tasks", help="列出已注册任务")
    p_list.add_argument("--json", action="store_true", help="以 JSON 输出")

    p_flush = sub.add_parser("flush-pending", help="补推 Odin 离线积压数据")
    p_flush.add_argument("--odin-url", default="http://127.0.0.1:8700")
    p_flush.add_argument("--queue-dir", default="runs/odin_pending")

    p_run = sub.add_parser("run", help="按名称运行已注册任务")
    p_run.add_argument("--task", required=True, help="任务名称")
    p_run.add_argument("--dry-run", action="store_true", help="演练模式（不触碰真实输入）")
    p_run.add_argument("--title", default=None, help="窗口标题关键词")
    p_run.add_argument("--delay", type=float, default=0.0, help="循环间隔秒数")
    p_run.add_argument("--odin-url", default="http://127.0.0.1:8700")
    p_run.add_argument("--max-ticks", type=int, default=None, help="最大循环轮数")
    p_run.add_argument("--image", default=None, help="本地图片路径（跳过截屏直接处理）")
    p_run.add_argument("--mode", default=None, help="任务运行模式（如 google_ai: queue/archive）")
    p_run.add_argument("--queue-file", default=None, help="问题队列文件路径")
    p_run.add_argument("--import-txt", default=None, help="待导入的问题文本文件路径")
    p_run.add_argument("--json", action="store_true", help="输出单段 JSON 摘要")
    return parser


def _clean_detail(text: Any) -> str:
    flat = " ".join(str(text).split())
    if len(flat) > _DETAIL_MAX_CHARS:
        return flat[: _DETAIL_MAX_CHARS - 3] + "..."
    return flat


def _print_run_summary(
    task_name: str,
    status: str,
    exit_code: int,
    elapsed_ms: int,
    detail: str,
    as_json: bool,
) -> None:
    if as_json:
        body = {
            "task": task_name,
            "status": status,
            "exit_code": exit_code,
            "elapsed_ms": elapsed_ms,
            "detail": _clean_detail(detail),
        }
        print(json.dumps(body, ensure_ascii=False, separators=(",", ":")))
    else:
        print(
            f"task={task_name} status={status} exit_code={exit_code} "
            f"elapsed_ms={elapsed_ms} detail={_clean_detail(detail)}"
        )


def main(argv: list[str] | None = None) -> int:
    _force_utf8(sys.stdout)
    _force_utf8(sys.stderr)
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
        return 0 if code == 0 else EXIT_ERROR

    if args.command is None:
        print("error: 缺少子命令，请使用 list-tasks / flush-pending / run", file=sys.stderr)
        return EXIT_ERROR

    if args.command == "list-tasks":
        names = sorted(TASK_REGISTRY)
        if args.json:
            print(json.dumps({"tasks": names}, ensure_ascii=False))
        else:
            print("tasks: " + ", ".join(names))
        return EXIT_OK

    if args.command == "flush-pending":
        try:
            from capabilities.odin_bridge import OdinClient

            with OdinClient(
                base_url=args.odin_url,
                queue_dir=Path(args.queue_dir),
            ) as client:
                summary = client.flush_pending()
            print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
            return EXIT_OK
        except Exception as exc:
            print(f"error: flush-pending 失败 {type(exc).__name__}: {_clean_detail(exc)}", file=sys.stderr)
            return EXIT_ERROR

    start = time.monotonic()
    task_name = args.task
    exit_code = EXIT_OK
    status = "completed"
    detail = ""
    try:
        handler = TASK_REGISTRY.get(task_name)
        if handler is None:
            available = ", ".join(sorted(TASK_REGISTRY))
            raise ValueError(f"未知任务 {task_name!r}（可用：{available}）")
        detail = handler(args)
        status = "dry_run" if args.dry_run else "completed"
    except SafetyStopError as exc:
        exit_code = EXIT_SAFETY_STOP
        status = "safety_stop"
        detail = f"F9 急停中止：{exc}"
    except Exception as exc:
        exit_code = EXIT_ERROR
        status = "error"
        detail = f"{type(exc).__name__}: {exc}"

    elapsed_ms = int((time.monotonic() - start) * 1000)
    _print_run_summary(task_name, status, exit_code, elapsed_ms, detail, args.json)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
