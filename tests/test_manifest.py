"""core/manifest.py 的单元测试：正常加载与各类非法 manifest 分支。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
import yaml

from core.manifest import ManifestError, TargetManifest, load_manifest


def _write_manifest(base: Path, dir_name: str, data: dict[str, Any] | str) -> Path:
    path = base / dir_name / "manifest.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        path.write_text(text, encoding="utf-8")
    return path


def _valid_payload(name: str = "torchlight2") -> dict[str, Any]:
    return {
        "name": name,
        "version": "0.1.0",
        "exclusive_desktop": True,
        "logical_size": [1280, 720],
        "requires": ["sense_cv", "sense_yolo"],
    }


def _make_caps(base: Path, names: list[str]) -> Path:
    caps_dir = base / "capabilities"
    for name in names:
        (caps_dir / name).mkdir(parents=True, exist_ok=True)
    return caps_dir


# ---------------------------------------------------------------------------
# 正常加载
# ---------------------------------------------------------------------------


def test_load_valid_manifest(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, "torchlight2", _valid_payload())
    manifest = load_manifest(path)

    assert isinstance(manifest, TargetManifest)
    assert manifest.name == "torchlight2"
    assert manifest.version == "0.1.0"
    assert manifest.exclusive_desktop is True
    assert manifest.logical_size == (1280, 720)
    assert manifest.requires == ("sense_cv", "sense_yolo")


def test_load_valid_manifest_with_capabilities_dir(tmp_path: Path) -> None:
    payload = _valid_payload("demo")
    payload["exclusive_desktop"] = False
    payload["requires"] = ["sense_replay"]
    path = _write_manifest(tmp_path, "demo", payload)
    caps_dir = _make_caps(tmp_path, ["sense_replay", "sense_cv"])

    manifest = load_manifest(path, capabilities_dir=caps_dir)

    assert manifest.exclusive_desktop is False
    assert manifest.requires == ("sense_replay",)


def test_manifest_is_immutable(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, "torchlight2", _valid_payload())
    manifest = load_manifest(path)
    with pytest.raises(FrozenInstanceError):
        manifest.name = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 异常分支
# ---------------------------------------------------------------------------


def test_missing_manifest_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "torchlight2" / "manifest.yaml")


def test_name_must_match_directory_name(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, "other_dir", _valid_payload("torchlight2"))
    with pytest.raises(ManifestError, match="目录名"):
        load_manifest(path)


@pytest.mark.parametrize(
    "field",
    ["name", "version", "exclusive_desktop", "logical_size", "requires"],
)
def test_missing_required_field_raises(tmp_path: Path, field: str) -> None:
    payload = _valid_payload()
    del payload[field]
    path = _write_manifest(tmp_path, "torchlight2", payload)
    with pytest.raises(ManifestError, match="缺少必填字段"):
        load_manifest(path)


@pytest.mark.parametrize("bad_name", ["", "   ", 123, None, ["torchlight2"]])
def test_invalid_name_raises(tmp_path: Path, bad_name: Any) -> None:
    payload = _valid_payload()
    payload["name"] = bad_name
    path = _write_manifest(tmp_path, "torchlight2", payload)
    with pytest.raises(ManifestError, match="name"):
        load_manifest(path)


@pytest.mark.parametrize("bad_version", ["", "   ", 1, 0.1, None])
def test_invalid_version_raises(tmp_path: Path, bad_version: Any) -> None:
    payload = _valid_payload()
    payload["version"] = bad_version
    path = _write_manifest(tmp_path, "torchlight2", payload)
    with pytest.raises(ManifestError, match="version"):
        load_manifest(path)


@pytest.mark.parametrize("bad_flag", [1, 0, "true", "false", None, [True]])
def test_exclusive_desktop_requires_exact_bool(tmp_path: Path, bad_flag: Any) -> None:
    payload = _valid_payload()
    payload["exclusive_desktop"] = bad_flag
    path = _write_manifest(tmp_path, "torchlight2", payload)
    with pytest.raises(ManifestError, match="exclusive_desktop"):
        load_manifest(path)


@pytest.mark.parametrize(
    "bad_size",
    [
        [1280],
        [1280, 720, 1],
        [0, 720],
        [1280, 0],
        [-1, 720],
        [1280, -720],
        [1280.0, 720],
        ["1280", "720"],
        [True, 720],
        [None, 720],
        1280,
        "1280x720",
        {"width": 1280, "height": 720},
    ],
)
def test_logical_size_requires_two_positive_ints(
    tmp_path: Path, bad_size: Any
) -> None:
    payload = _valid_payload()
    payload["logical_size"] = bad_size
    path = _write_manifest(tmp_path, "torchlight2", payload)
    with pytest.raises(ManifestError, match="logical_size"):
        load_manifest(path)


@pytest.mark.parametrize(
    "bad_requires",
    [
        "sense_cv",
        {"sense_cv": True},
        ["sense_cv", 123],
        ["sense_cv", ""],
        ["sense_cv", "   "],
        ["sense_cv", "sense_cv"],
        ["../sense_cv"],
        ["sense_cv", "a/b"],
    ],
)
def test_requires_must_be_unique_non_empty_string_list(
    tmp_path: Path, bad_requires: Any
) -> None:
    payload = _valid_payload()
    payload["requires"] = bad_requires
    path = _write_manifest(tmp_path, "torchlight2", payload)
    with pytest.raises(ManifestError, match="requires"):
        load_manifest(path)


def test_requires_unknown_capability_raises_when_capabilities_dir_given(
    tmp_path: Path,
) -> None:
    payload = _valid_payload()
    payload["requires"] = ["sense_cv", "sense_missing"]
    path = _write_manifest(tmp_path, "torchlight2", payload)
    caps_dir = _make_caps(tmp_path, ["sense_cv"])

    with pytest.raises(ManifestError, match="sense_missing"):
        load_manifest(path, capabilities_dir=caps_dir)


def test_requires_not_checked_when_capabilities_dir_is_none(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["requires"] = ["sense_missing"]
    path = _write_manifest(tmp_path, "torchlight2", payload)

    manifest = load_manifest(path)

    assert manifest.requires == ("sense_missing",)


def test_broken_yaml_raises(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, "torchlight2", "name: [未闭合\n")
    with pytest.raises(ManifestError, match="YAML"):
        load_manifest(path)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, "torchlight2", "- a\n- b\n")
    with pytest.raises(ManifestError, match="映射"):
        load_manifest(path)


def test_empty_yaml_raises(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, "torchlight2", "")
    with pytest.raises(ManifestError):
        load_manifest(path)