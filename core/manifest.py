"""target 的 manifest.yaml 解析与严格校验。

字段约定见 docs/spec.md 第 3 节。本模块只做加载校验，
不导入任何能力包，也不执行任何业务逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ManifestError(ValueError):
    """manifest.yaml 缺失、格式损坏或字段未通过校验。"""


@dataclass(frozen=True)
class TargetManifest:
    """一个 target 的清单声明（不可变）。"""

    name: str
    version: str
    exclusive_desktop: bool
    logical_size: tuple[int, int]
    requires: tuple[str, ...]


_REQUIRED_FIELDS = (
    "name",
    "version",
    "exclusive_desktop",
    "logical_size",
    "requires",
)


def _is_exact_int(value: Any) -> bool:
    """只接受真正的 int，排除 bool 与 float。"""
    return type(value) is int


def _validate_name(data: dict[str, Any], manifest_path: Path) -> str:
    raw = data.get("name")
    if not isinstance(raw, str) or not raw.strip():
        raise ManifestError(f"{manifest_path}: 字段 name 必填且必须是非空字符串")
    dir_name = manifest_path.resolve().parent.name
    if raw != dir_name:
        raise ManifestError(
            f"{manifest_path}: 字段 name={raw!r} 必须与所在目录名 {dir_name!r} 完全一致"
        )
    return raw


def _validate_version(data: dict[str, Any], manifest_path: Path) -> str:
    raw = data.get("version")
    if not isinstance(raw, str) or not raw.strip():
        raise ManifestError(f"{manifest_path}: 字段 version 必填且必须是非空字符串")
    return raw


def _validate_exclusive_desktop(data: dict[str, Any], manifest_path: Path) -> bool:
    raw = data.get("exclusive_desktop")
    if type(raw) is not bool:
        raise ManifestError(
            f"{manifest_path}: 字段 exclusive_desktop 必须是精确的 bool"
            f"（true/false），实际为 {raw!r}"
        )
    return raw


def _validate_logical_size(data: dict[str, Any], manifest_path: Path) -> tuple[int, int]:
    raw = data.get("logical_size")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ManifestError(
            f"{manifest_path}: 字段 logical_size 必须是长度为 2 的正整数列表 "
            f"[width, height]，实际为 {raw!r}"
        )
    width, height = raw
    if not (_is_exact_int(width) and _is_exact_int(height)) or width <= 0 or height <= 0:
        raise ManifestError(
            f"{manifest_path}: 字段 logical_size 的两个元素必须是正整数，实际为 {raw!r}"
        )
    return (width, height)


def _validate_requires(
    data: dict[str, Any],
    manifest_path: Path,
    capabilities_dir: Path | None,
) -> tuple[str, ...]:
    raw = data.get("requires")
    if not isinstance(raw, list):
        raise ManifestError(f"{manifest_path}: 字段 requires 必填且必须是字符串列表")
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ManifestError(
                f"{manifest_path}: requires 的每一项必须是非空字符串，实际为 {item!r}"
            )
        if Path(item).name != item or item in {".", ".."}:
            raise ManifestError(f"{manifest_path}: requires 中存在非法的能力包名 {item!r}")
        if item in seen:
            raise ManifestError(f"{manifest_path}: requires 中存在重复的能力包 {item!r}")
        seen.add(item)
        result.append(item)
    if capabilities_dir is not None:
        cap_root = Path(capabilities_dir)
        for cap in result:
            if not (cap_root / cap).is_dir():
                raise ManifestError(
                    f"{manifest_path}: requires 声明了不存在的能力包 {cap!r}"
                    f"（未在 {cap_root} 下找到同名目录）"
                )
    return tuple(result)


def load_manifest(
    manifest_path: Path,
    capabilities_dir: Path | None = None,
) -> TargetManifest:
    """读取并校验 manifest.yaml，任何不合法情况都抛出 ManifestError。"""
    path = Path(manifest_path)
    if not path.is_file():
        raise ManifestError(f"manifest 文件不存在：{path}")
    try:
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ManifestError(f"{path}: YAML 语法错误：{exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ManifestError(f"{path}: 无法读取文件：{exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: manifest 顶层必须是键值映射")
    missing = [field for field in _REQUIRED_FIELDS if field not in data]
    if missing:
        raise ManifestError(f"{path}: 缺少必填字段：{', '.join(missing)}")
    return TargetManifest(
        name=_validate_name(data, path),
        version=_validate_version(data, path),
        exclusive_desktop=_validate_exclusive_desktop(data, path),
        logical_size=_validate_logical_size(data, path),
        requires=_validate_requires(data, path, capabilities_dir),
    )