"""Slice 4 测试：单目标裁剪独立交付器。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.exporter import ExportError, ExportResult, export_target

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_minimal_repo(repo: Path) -> Path:
    """构造只声明 input_win32 的极简模拟仓库（复用真实 core/manifest.py）。"""
    _write(
        repo / "contracts.py",
        '"""最小 contracts。"""\n\nfrom __future__ import annotations\n',
    )
    _write(repo / "core" / "__init__.py", "")
    (repo / "core").mkdir(parents=True, exist_ok=True)
    shutil.copy2(_REPO_ROOT / "core" / "manifest.py", repo / "core" / "manifest.py")
    _write(repo / "capabilities" / "__init__.py", "")
    _write(repo / "targets" / "__init__.py", "")

    _write(
        repo / "capabilities" / "input_win32" / "__init__.py",
        '"""仅标准库的模拟输入能力包。"""\n',
    )
    _write(
        repo / "capabilities" / "input_win32" / "deps.txt",
        "# pure stdlib ctypes on Windows\n\n# 无第三方依赖\n",
    )
    # 未声明的噪声能力包：绝不能混入导出目录或 requirements.txt
    _write(repo / "capabilities" / "sense_cv" / "__init__.py", "")
    _write(
        repo / "capabilities" / "sense_cv" / "deps.txt",
        "opencv-python\nnumpy\ndxcam\nmss\n",
    )
    _write(
        repo / "targets" / "mini" / "manifest.yaml",
        'name: mini\nversion: "0.1.0"\nexclusive_desktop: false\n'
        "logical_size: [1280, 720]\nrequires:\n  - input_win32\n",
    )
    _write(
        repo / "targets" / "mini" / "app.py",
        '"""极简目标入口。"""\n\nfrom __future__ import annotations\n',
    )
    return repo


def _read_requirement_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_export_demo_replay_standalone(tmp_path: Path) -> None:
    out = tmp_path / "dist_demo"
    result = export_target("demo_replay", out, repo_root=_REPO_ROOT)

    assert isinstance(result, ExportResult)
    assert result.target_name == "demo_replay"
    assert result.output_dir == out.resolve()
    assert result.included_capabilities == ("sense_replay", "input_dryrun")
    assert result.requirements == ("pyyaml", "opencv-python", "numpy")

    # a) 必需内容全部存在
    for rel in (
        "contracts.py",
        "core",
        "capabilities/sense_replay",
        "capabilities/input_dryrun",
        "targets/demo_replay",
        "requirements.txt",
        "run.py",
    ):
        assert (out / rel).exists(), f"缺少导出内容：{rel}"

    # b) 未声明能力包与工具/测试目录均不得混入
    for rel in (
        "capabilities/sense_cv",
        "capabilities/sense_yolo",
        "capabilities/input_win32",
        "capabilities/runner_hybrid",
        "tools",
        "tests",
    ):
        assert not (out / rel).exists(), f"导出目录混入了禁止内容：{rel}"

    # c) requirements.txt 只含声明能力包的真实依赖
    requirements = _read_requirement_lines(out / "requirements.txt")
    lower = [item.lower() for item in requirements]
    assert "pyyaml" in lower
    assert "opencv-python" in lower
    assert "numpy" in lower
    assert "dxcam" not in lower
    assert "mss" not in lower
    assert "onnxruntime" not in lower
    assert lower.count("opencv-python") == 1
    assert lower.count("numpy") == 1

    # d) 脱离主仓库，在导出目录直接运行 run.py 完成离线冒烟并落盘黑匣子
    env = os.environ.copy()
    env["PYTHONPATH"] = str(out)
    completed = subprocess.run(
        [sys.executable, "run.py"],
        cwd=str(out),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr

    run_root = out / "runs" / "demo_replay"
    summary_files = sorted(run_root.glob("*/summary.json"))
    assert summary_files, f"未在导出目录内生成黑匣子落盘目录：{run_root}"
    dump_dir = summary_files[0].parent
    summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
    assert summary["reason"] == "demo_complete"
    assert summary["dumped_count"] == 3
    png_files = sorted(dump_dir.glob("*.png"))
    assert len(png_files) == 3


def test_export_minimal_no_cv_deps(tmp_path: Path) -> None:
    repo = _make_minimal_repo(tmp_path / "mini_repo")
    out = tmp_path / "dist_mini"

    result = export_target("mini", out, repo_root=repo, verify=False)

    assert result.included_capabilities == ("input_win32",)
    assert result.requirements == ("pyyaml",)
    assert _read_requirement_lines(out / "requirements.txt") == ["pyyaml"]
    assert (out / "capabilities" / "input_win32" / "deps.txt").is_file()
    assert not (out / "capabilities" / "sense_cv").exists()
    assert not (out / "tools").exists()


def test_export_error_guards(tmp_path: Path) -> None:
    repo = _make_minimal_repo(tmp_path / "repo")

    # 目标不存在
    with pytest.raises(ExportError):
        export_target("no_such_target", tmp_path / "dist_missing", repo_root=repo)

    # 输出目录非空且未开启 overwrite
    occupied = tmp_path / "occupied"
    _write(occupied / "keep.txt", "keep")
    with pytest.raises(ExportError):
        export_target("mini", occupied, repo_root=repo, verify=False)
    assert (occupied / "keep.txt").is_file()

    # 开启 overwrite 后允许安全清空并完成导出
    result = export_target(
        "mini", occupied, repo_root=repo, overwrite=True, verify=False
    )
    assert result.output_dir == occupied.resolve()
    assert not (occupied / "keep.txt").exists()
    assert (occupied / "run.py").is_file()

    # 输出目录等于仓库根目录：无论是否 overwrite 都必须拒绝且不破坏仓库
    for overwrite in (False, True):
        with pytest.raises(ExportError):
            export_target(
                "mini", repo, repo_root=repo, overwrite=overwrite, verify=False
            )
        assert (repo / "contracts.py").is_file()
        assert (repo / "targets" / "mini" / "manifest.yaml").is_file()

    # 输出目录是仓库根目录的父目录：必须拒绝且不破坏任何内容
    with pytest.raises(ExportError):
        export_target(
            "mini", repo.parent, repo_root=repo, overwrite=True, verify=False
        )
    assert (repo / "contracts.py").is_file()
