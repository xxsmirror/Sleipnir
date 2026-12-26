"""AST 架构边界静态门禁（对应 docs/spec.md 第 4 节“用例 D”）。

check_boundaries(root) 扫描仓库并返回违规描述列表，返回空列表即通过：
- contracts.py 存在、总行数 <= 150、且只导入 Python 标准库；
- core/ 禁止导入 capabilities、targets、tools；
- capabilities/<cap>/ 禁止横向导入其他能力包与 targets、tools，且必须有 deps.txt；
- targets/<t>/ 禁止导入其他 targets 与 tools，只允许导入 manifest.yaml 声明的能力包；
- capabilities/ 或 targets/ 不存在或为空时不报错。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import yaml

CONTRACTS_FILE = "contracts.py"
CONTRACTS_MAX_LINES = 150
CORE_FORBIDDEN_TOPS = ("capabilities", "targets", "tools")


def _iter_py_files(directory: Path) -> list[Path]:
    """列出目录下全部 .py 文件，忽略 __pycache__。"""
    if not directory.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(directory.rglob("*.py")):
        if "__pycache__" in path.relative_to(directory).parts:
            continue
        files.append(path)
    return files


def _absolute_import_name(node: ast.ImportFrom, rel_parts: tuple[str, ...]) -> str:
    """把 ImportFrom 节点转成绝对模块名；相对导入按文件在仓库内的路径解析。"""
    if node.level == 0:
        return node.module or ""
    package_parts = list(rel_parts[:-1])
    if node.level > len(package_parts):
        return ""
    base = package_parts[: len(package_parts) - node.level + 1]
    if node.module:
        base = base + node.module.split(".")
    return ".".join(base)


def _iter_imports(py_file: Path, root: Path) -> list[tuple[int, str]]:
    """解析单个文件，返回 (行号, 绝对模块名) 列表。"""
    rel_parts = py_file.resolve().relative_to(root.resolve()).parts
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.lineno, _absolute_import_name(node, rel_parts)))
    imports.sort(key=lambda item: item[0])
    return imports


def _rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _check_contracts(root: Path) -> list[str]:
    violations: list[str] = []
    contracts = root / CONTRACTS_FILE
    if not contracts.is_file():
        return [f"{CONTRACTS_FILE}: 文件缺失"]
    lines = contracts.read_text(encoding="utf-8").splitlines()
    if len(lines) > CONTRACTS_MAX_LINES:
        violations.append(
            f"{CONTRACTS_FILE}: 总行数 {len(lines)} 超过上限 {CONTRACTS_MAX_LINES} 行"
        )
    for lineno, module in _iter_imports(contracts, root):
        top = module.split(".")[0]
        if top not in sys.stdlib_module_names:
            violations.append(
                f"{CONTRACTS_FILE}:{lineno}: 只允许导入 Python 标准库，"
                f"发现非标准库导入 {module!r}"
            )
    return violations


def _check_core(root: Path) -> list[str]:
    violations: list[str] = []
    for py_file in _iter_py_files(root / "core"):
        for lineno, module in _iter_imports(py_file, root):
            top = module.split(".")[0]
            if top in CORE_FORBIDDEN_TOPS:
                violations.append(
                    f"{_rel(py_file, root)}:{lineno}: core/ 禁止向下导入 {module!r}"
                )
    return violations


def _check_capabilities(root: Path) -> list[str]:
    violations: list[str] = []
    cap_root = root / "capabilities"
    if not cap_root.is_dir():
        return violations
    cap_dirs = sorted(
        p
        for p in cap_root.iterdir()
        if p.is_dir() and p.name != "__pycache__" and not p.name.startswith(".")
    )
    for cap_dir in cap_dirs:
        cap_name = cap_dir.name
        if not (cap_dir / "deps.txt").is_file():
            violations.append(
                f"capabilities/{cap_name}: 能力包目录缺少依赖声明文件 deps.txt"
            )
        for py_file in _iter_py_files(cap_dir):
            for lineno, module in _iter_imports(py_file, root):
                parts = module.split(".")
                top = parts[0]
                if top in ("targets", "tools"):
                    violations.append(
                        f"{_rel(py_file, root)}:{lineno}: 能力包禁止导入 {module!r}"
                    )
                elif top == "capabilities":
                    other = parts[1] if len(parts) > 1 else None
                    if other != cap_name:
                        violations.append(
                            f"{_rel(py_file, root)}:{lineno}: 能力包 {cap_name} "
                            f"禁止横向导入其他能力包 {module!r}"
                        )
    return violations


def _load_target_requires(target_dir: Path) -> tuple[set[str], str | None]:
    """读取 target 的 manifest.yaml 中声明的 requires 能力包集合。"""
    manifest = target_dir / "manifest.yaml"
    prefix = f"targets/{target_dir.name}"
    if not manifest.is_file():
        return set(), f"{prefix}: 缺少 manifest.yaml，无法确认能力声明"
    try:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return set(), f"{prefix}: manifest.yaml 解析失败：{exc}"
    if not isinstance(data, dict) or not isinstance(data.get("requires"), list):
        return set(), f"{prefix}: manifest.yaml 缺少合法的 requires 列表"
    requires = {item for item in data["requires"] if isinstance(item, str)}
    return requires, None


def _check_targets(root: Path) -> list[str]:
    violations: list[str] = []
    target_root = root / "targets"
    if not target_root.is_dir():
        return violations
    target_dirs = sorted(
        p
        for p in target_root.iterdir()
        if p.is_dir() and p.name != "__pycache__" and not p.name.startswith(".")
    )
    for target_dir in target_dirs:
        target_name = target_dir.name
        requires, manifest_error = _load_target_requires(target_dir)
        if manifest_error:
            violations.append(manifest_error)
        for py_file in _iter_py_files(target_dir):
            for lineno, module in _iter_imports(py_file, root):
                parts = module.split(".")
                top = parts[0]
                if top == "tools":
                    violations.append(
                        f"{_rel(py_file, root)}:{lineno}: target 禁止导入 tools：{module!r}"
                    )
                elif top == "targets":
                    other = parts[1] if len(parts) > 1 else None
                    if other != target_name:
                        violations.append(
                            f"{_rel(py_file, root)}:{lineno}: target {target_name} "
                            f"禁止导入其他 target：{module!r}"
                        )
                elif top == "capabilities":
                    cap = parts[1] if len(parts) > 1 else None
                    if cap is None or cap not in requires:
                        violations.append(
                            f"{_rel(py_file, root)}:{lineno}: target {target_name} "
                            f"导入了未在 manifest.yaml requires 中声明的能力包 {module!r}"
                        )
    return violations


def check_boundaries(root: Path) -> list[str]:
    """扫描仓库根目录 root，返回全部架构边界违规描述（空列表代表通过）。"""
    root = Path(root)
    violations: list[str] = []
    violations.extend(_check_contracts(root))
    violations.extend(_check_core(root))
    violations.extend(_check_capabilities(root))
    violations.extend(_check_targets(root))
    return violations


# ---------------------------------------------------------------------------
# pytest 测试
# ---------------------------------------------------------------------------


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_legal_repo(base: Path) -> Path:
    """构造一个满足全部边界铁律的最小仓库（用例 D 合法基线）。"""
    _write(
        base / "contracts.py",
        '"""最小合法 contracts。"""\n\nfrom __future__ import annotations\n\n'
        "from dataclasses import dataclass\n",
    )
    _write(base / "core" / "__init__.py", "")
    _write(
        base / "core" / "sample.py",
        "from __future__ import annotations\n\nimport contracts\n",
    )
    _write(base / "capabilities" / "sense_replay" / "__init__.py", "")
    _write(base / "capabilities" / "sense_replay" / "deps.txt", "# 仅标准库\n")
    _write(
        base / "capabilities" / "sense_replay" / "source.py",
        "from __future__ import annotations\n\nimport contracts\n",
    )
    _write(
        base / "targets" / "demo" / "manifest.yaml",
        'name: demo\nversion: "0.1.0"\nexclusive_desktop: false\n'
        "logical_size: [1280, 720]\nrequires:\n  - sense_replay\n",
    )
    _write(
        base / "targets" / "demo" / "app.py",
        "from __future__ import annotations\n\n"
        "from capabilities.sense_replay import source\n",
    )
    return base


def _add_capability(base: Path, name: str) -> None:
    _write(base / "capabilities" / name / "__init__.py", "")
    _write(base / "capabilities" / name / "deps.txt", "# 仅标准库\n")


def test_real_repo_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert check_boundaries(repo_root) == []


def test_case_d_legal_target_imports_declared_capability(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    assert check_boundaries(root) == []


def test_case_d_illegal_1_core_imports_capability(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _add_capability(root, "sense_cv")
    _write(
        root / "core" / "viewport.py",
        "from __future__ import annotations\n\n"
        "from capabilities.sense_cv import source\n",
    )
    violations = check_boundaries(root)
    assert violations
    assert any(
        "core/viewport.py" in v and "capabilities.sense_cv" in v for v in violations
    )


def test_case_d_illegal_2_capability_imports_other_capability(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _add_capability(root, "sense_yolo")
    _add_capability(root, "input_win32")
    _write(
        root / "capabilities" / "sense_yolo" / "detector.py",
        "from __future__ import annotations\n\n"
        "from capabilities.input_win32 import port\n",
    )
    violations = check_boundaries(root)
    assert violations
    assert any(
        "capabilities/sense_yolo/detector.py" in v
        and "capabilities.input_win32" in v
        for v in violations
    )


def test_case_d_illegal_3_target_imports_undeclared_capability(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _add_capability(root, "sense_yolo")
    _write(
        root / "targets" / "demo" / "app.py",
        "from __future__ import annotations\n\n"
        "from capabilities.sense_yolo import detector\n",
    )
    violations = check_boundaries(root)
    assert violations
    assert any(
        "targets/demo/app.py" in v and "sense_yolo" in v and "未在" in v
        for v in violations
    )


def test_case_d_illegal_4a_contracts_imports_numpy(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(
        root / "contracts.py",
        '"""非法：导入了第三方库。"""\n\nfrom __future__ import annotations\n\n'
        "import numpy\n",
    )
    violations = check_boundaries(root)
    assert violations
    assert any("contracts.py" in v and "numpy" in v for v in violations)


def test_case_d_illegal_4b_contracts_exceeds_150_lines(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(
        root / "contracts.py",
        "".join(f"# 占位注释第 {i} 行\n" for i in range(1, 152)),
    )
    violations = check_boundaries(root)
    assert violations
    assert any("contracts.py" in v and "151" in v and "150" in v for v in violations)


def test_contracts_exactly_150_lines_passes(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(
        root / "contracts.py",
        "".join(f"# 占位注释第 {i} 行\n" for i in range(1, 151)),
    )
    assert check_boundaries(root) == []


def test_missing_and_empty_capabilities_targets_are_allowed(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    for name in ("capabilities", "targets"):
        for path in sorted((root / name).rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        (root / name).rmdir()
    assert check_boundaries(root) == []

    (root / "capabilities").mkdir()
    (root / "targets").mkdir()
    assert check_boundaries(root) == []


def test_capability_without_deps_txt_is_reported(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(root / "capabilities" / "sense_yolo" / "__init__.py", "")
    violations = check_boundaries(root)
    assert any("capabilities/sense_yolo" in v and "deps.txt" in v for v in violations)


def test_core_imports_tools_is_reported(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(root / "tools" / "__init__.py", "")
    _write(
        root / "core" / "notifier.py",
        "from __future__ import annotations\n\nimport tools\n",
    )
    violations = check_boundaries(root)
    assert any("core/notifier.py" in v and "tools" in v for v in violations)


def test_target_imports_tools_is_reported(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(root / "tools" / "__init__.py", "")
    _write(
        root / "targets" / "demo" / "app.py",
        "from __future__ import annotations\n\n"
        "from tools import exporter\n",
    )
    violations = check_boundaries(root)
    assert any("targets/demo/app.py" in v and "tools" in v for v in violations)


def test_target_imports_other_target_is_reported(tmp_path: Path) -> None:
    root = _make_legal_repo(tmp_path)
    _write(root / "targets" / "other" / "manifest.yaml", "name: other\nrequires: []\n")
    _write(
        root / "targets" / "demo" / "app.py",
        "from __future__ import annotations\n\n"
        "from targets.other import app as other_app\n",
    )
    violations = check_boundaries(root)
    assert any(
        "targets/demo/app.py" in v and "targets.other" in v for v in violations
    )