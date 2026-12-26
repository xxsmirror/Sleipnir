"""Slice 4 单目标裁剪独立交付器。

按 target 的 manifest.yaml 声明，从主仓库裁剪出可脱离主仓独立运行的最小目录：
contracts.py + core/ + 已声明能力包 + 目标业务 + requirements.txt + run.py。
工具本身（tools/）、测试（tests/）与运行产物（runs/）绝不随交付包导出。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from core.manifest import ManifestError, load_manifest

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
_IGNORE_PATTERNS = ("__pycache__", "*.pyc", ".pytest_cache")
_BASE_REQUIREMENTS = ("pyyaml",)
_FORBIDDEN_EXPORTED = ("tools", "tests", "runs", "debug", "docs")
_VERIFY_TIMEOUT_SECONDS = 180

_RUN_PY_TEMPLATE = '''"""独立交付启动入口：在导出目录执行 python run.py。"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

runpy.run_module("targets.{target_name}.app", run_name="__main__")
'''


class ExportError(RuntimeError):
    """导出失败：路径不安全、清单非法或独立性校验未通过。"""


@dataclass(frozen=True)
class ExportResult:
    """一次成功导出的不可变结果摘要。"""

    target_name: str
    output_dir: Path
    included_capabilities: tuple[str, ...]
    requirements: tuple[str, ...]


def _prepare_output_dir(output_dir: Path, repo_root: Path, overwrite: bool) -> Path:
    """校验输出目录安全性并在需要时安全清空，返回解析后的绝对路径。"""
    out = Path(output_dir).resolve()
    root = Path(repo_root).resolve()
    if out == root:
        raise ExportError(f"output_dir 不能等于仓库根目录：{out}")
    if out in root.parents:
        raise ExportError(f"output_dir 不能是仓库根目录的父目录：{out}")
    if out.exists():
        if not out.is_dir():
            raise ExportError(f"output_dir 已存在且不是目录：{out}")
        if any(out.iterdir()):
            if not overwrite:
                raise ExportError(
                    f"output_dir 已存在且非空：{out}（如需覆盖请显式开启 overwrite）"
                )
            shutil.rmtree(out)
            out.mkdir(parents=True)
    else:
        out.mkdir(parents=True)
    return out


def _copy_item(src: Path, dst: Path) -> None:
    """拷贝文件或整个目录，忽略 __pycache__、*.pyc 与 .pytest_cache。"""
    if not src.exists():
        raise ExportError(f"待导出内容缺失：{src}")
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*_IGNORE_PATTERNS))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _collect_requirements(out: Path, capabilities: tuple[str, ...]) -> tuple[str, ...]:
    """pyyaml + 已拷贝能力包 deps.txt 去重合并（大小写不敏感、顺序稳定）。"""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        key = name.lower()
        if key in seen:
            return
        seen.add(key)
        ordered.append(name)

    for base in _BASE_REQUIREMENTS:
        _add(base)
    for cap in capabilities:
        deps_file = out / "capabilities" / cap / "deps.txt"
        if not deps_file.is_file():
            raise ExportError(f"能力包 {cap} 缺少依赖声明文件 deps.txt：{deps_file}")
        text = deps_file.read_text(encoding="utf-8")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            _add(line)
    return tuple(ordered)


def _run_import_check(
    out: Path,
    target_name: str,
    capabilities: tuple[str, ...],
) -> None:
    """在脱离主仓库的隔离环境中执行导入校验。"""
    modules = [
        "contracts",
        "core.manifest",
        *(f"capabilities.{cap}" for cap in capabilities),
        f"targets.{target_name}.app",
    ]
    code = "; ".join(f"import {module}" for module in modules)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(out)
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(out),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_VERIFY_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise ExportError(f"独立性校验超时（{_VERIFY_TIMEOUT_SECONDS}s）：{code}") from exc
    if completed.returncode != 0:
        raise ExportError(
            "独立性校验失败：脱离主仓库后导入报错\n"
            f"校验代码：{code}\n"
            f"stderr：\n{completed.stderr.strip()}"
        )


def verify_export(output_dir: Path, target_name: str) -> None:
    """校验导出目录的文件完整性、纯净性与脱离主仓后的可导入性。"""
    out = Path(output_dir).resolve()
    try:
        manifest = load_manifest(
            out / "targets" / target_name / "manifest.yaml",
            capabilities_dir=out / "capabilities",
        )
    except ManifestError as exc:
        raise ExportError(f"独立性校验：导出清单不可用：{exc}") from exc
    declared = manifest.requires

    required_files = (
        out / "contracts.py",
        out / "core" / "__init__.py",
        out / "core" / "manifest.py",
        out / "capabilities" / "__init__.py",
        out / "targets" / "__init__.py",
        out / "targets" / target_name / "app.py",
        out / "requirements.txt",
        out / "run.py",
    )
    missing = [
        path.relative_to(out).as_posix()
        for path in required_files
        if not path.is_file()
    ]
    for cap in declared:
        if not (out / "capabilities" / cap).is_dir():
            missing.append(f"capabilities/{cap}")
    if missing:
        raise ExportError(f"独立性校验：导出目录缺少内容：{', '.join(missing)}")

    for forbidden in _FORBIDDEN_EXPORTED:
        if (out / forbidden).exists():
            raise ExportError(f"独立性校验：导出目录混入了禁止导出的 {forbidden}/")
    extra_caps = sorted(
        path.name
        for path in (out / "capabilities").iterdir()
        if path.is_dir() and path.name != "__pycache__" and path.name not in declared
    )
    if extra_caps:
        raise ExportError(
            f"独立性校验：混入了未声明的能力包：{', '.join(extra_caps)}"
        )
    extra_targets = sorted(
        path.name
        for path in (out / "targets").iterdir()
        if path.is_dir()
        and path.name != "__pycache__"
        and path.name != target_name
    )
    if extra_targets:
        raise ExportError(f"独立性校验：混入了其他目标：{', '.join(extra_targets)}")

    _run_import_check(out, target_name, declared)


def export_target(
    target_name: str,
    output_dir: Path,
    repo_root: Path | None = None,
    overwrite: bool = False,
    verify: bool = True,
) -> ExportResult:
    """把 targets/<target_name> 及其声明依赖裁剪导出到 output_dir。"""
    root = Path(repo_root).resolve() if repo_root is not None else _DEFAULT_REPO_ROOT
    if (
        not target_name
        or Path(target_name).name != target_name
        or target_name in {".", ".."}
    ):
        raise ExportError(f"非法的 target 名称：{target_name!r}")
    target_dir = root / "targets" / target_name
    if not target_dir.is_dir():
        raise ExportError(f"target 不存在：{target_dir}")
    try:
        manifest = load_manifest(
            target_dir / "manifest.yaml",
            capabilities_dir=root / "capabilities",
        )
    except ManifestError as exc:
        raise ExportError(f"清单校验失败：{exc}") from exc

    out = _prepare_output_dir(Path(output_dir), root, overwrite)

    _copy_item(root / "contracts.py", out / "contracts.py")
    _copy_item(root / "core", out / "core")
    _copy_item(
        root / "capabilities" / "__init__.py",
        out / "capabilities" / "__init__.py",
    )
    for cap in manifest.requires:
        _copy_item(root / "capabilities" / cap, out / "capabilities" / cap)
    _copy_item(root / "targets" / "__init__.py", out / "targets" / "__init__.py")
    _copy_item(target_dir, out / "targets" / target_name)

    requirements = _collect_requirements(out, manifest.requires)
    (out / "requirements.txt").write_text(
        "".join(f"{name}\n" for name in requirements),
        encoding="utf-8",
    )
    (out / "run.py").write_text(
        _RUN_PY_TEMPLATE.format(target_name=target_name),
        encoding="utf-8",
    )

    if verify:
        verify_export(out, target_name)

    return ExportResult(
        target_name=target_name,
        output_dir=out,
        included_capabilities=tuple(manifest.requires),
        requirements=requirements,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：python -m tools.exporter <target> --out <dir>。"""
    parser = argparse.ArgumentParser(
        prog="python -m tools.exporter",
        description="按 manifest.yaml 裁剪导出可脱离主仓库独立运行的目标目录",
    )
    parser.add_argument("target_name", help="targets/ 下的目标目录名")
    parser.add_argument("--out", required=True, type=Path, help="导出输出目录")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="输出目录非空时先安全清空",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="跳过导出后的独立性校验",
    )
    args = parser.parse_args(argv)
    try:
        result = export_target(
            args.target_name,
            args.out,
            overwrite=args.overwrite,
            verify=not args.no_verify,
        )
    except ExportError as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 1
    print(f"导出目录：{result.output_dir}")
    print(f"包含能力包：{', '.join(result.included_capabilities) or '(无)'}")
    print(f"依赖列表：{', '.join(result.requirements)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
