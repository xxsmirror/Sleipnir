"""core/blackbox.py 单元测试：精确复现 docs/spec.md 第 4 节用例 B，并覆盖图像写出分支。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from contracts import ActionRecord, Detection, Frame, Rect
from core.blackbox import Blackbox


def _frame(frame_id: int, image: Any = None) -> Frame:
    return Frame(
        frame_id=frame_id,
        timestamp_ms=frame_id * 100,
        width=8,
        height=8,
        image=image,
        source="test",
    )


def _detection(label: str = "door") -> Detection:
    return Detection(
        label=label,
        confidence=0.9,
        box=Rect(x=1, y=2, width=3, height=4),
        source="stub",
    )


def _action(action: str = "click") -> ActionRecord:
    return ActionRecord(
        timestamp_ms=10,
        action=action,
        params={"x": 1, "y": 2},
        dry_run=True,
    )


def _read_summary(dump_path: Path) -> dict[str, Any]:
    return json.loads((dump_path / "summary.json").read_text(encoding="utf-8"))


def test_case_b_circular_eviction_and_dump(tmp_path: Path) -> None:
    bb = Blackbox(capacity=3, dump_dir=tmp_path / "dumps")
    for frame_id in range(1, 6):
        bb.push(
            _frame(frame_id),
            detections=[_detection(f"label_{frame_id}")],
            actions=[_action(f"act_{frame_id}")],
            note=f"note_{frame_id}",
        )

    dump_path = bb.dump(reason="stuck")

    assert dump_path.is_dir()
    assert sorted(p.name for p in dump_path.iterdir()) == ["summary.json"]
    summary = _read_summary(dump_path)
    assert summary["total_pushed"] == 5
    assert summary["dumped_count"] == 3
    assert summary["reason"] == "stuck"
    records = summary["records"]
    assert len(records) == 3
    assert [r["frame"]["frame_id"] for r in records] == [3, 4, 5]
    assert [r["frame"]["timestamp_ms"] for r in records] == [300, 400, 500]

    first = records[0]
    assert first["frame"] == {
        "frame_id": 3,
        "timestamp_ms": 300,
        "width": 8,
        "height": 8,
        "source": "test",
        "has_image": False,
    }
    assert first["detections"] == [
        {
            "label": "label_3",
            "confidence": 0.9,
            "box": {"x": 1, "y": 2, "width": 3, "height": 4},
            "source": "stub",
        }
    ]
    assert first["actions"] == [
        {
            "timestamp_ms": 10,
            "action": "act_3",
            "params": {"x": 1, "y": 2},
            "dry_run": True,
        }
    ]
    assert first["note"] == "note_3"
    assert first["image_file"] is None


def test_bytes_image_written_directly_as_png(tmp_path: Path) -> None:
    raw = b"\x89PNG\r\n\x1a\nfake-image-bytes"
    bb = Blackbox(capacity=3, dump_dir=tmp_path / "dumps")
    bb.push(_frame(1, image=raw))

    dump_path = bb.dump(reason="bytes")
    record = _read_summary(dump_path)["records"][0]

    image_file = record["image_file"]
    assert image_file is not None
    assert image_file.endswith(".png")
    assert record["frame"]["has_image"] is True
    assert (dump_path / image_file).read_bytes() == raw


def test_custom_image_writer_is_preferred(tmp_path: Path) -> None:
    calls: list[tuple[Any, Path]] = []

    def writer(image: Any, path: Path) -> None:
        calls.append((image, path))
        path.write_bytes(b"written-by-custom-writer")

    image_obj = object()
    bb = Blackbox(capacity=2, dump_dir=tmp_path / "dumps", image_writer=writer)
    bb.push(_frame(7, image=image_obj))

    dump_path = bb.dump(reason="custom")

    assert len(calls) == 1
    assert calls[0][0] is image_obj
    assert calls[0][1].parent == dump_path
    assert calls[0][1].name.endswith(".png")
    record = _read_summary(dump_path)["records"][0]
    assert record["image_file"] == calls[0][1].name
    assert (dump_path / record["image_file"]).read_bytes() == b"written-by-custom-writer"


def test_non_bytes_image_without_writer_only_records_metadata(tmp_path: Path) -> None:
    bb = Blackbox(capacity=2, dump_dir=tmp_path / "dumps")
    bb.push(_frame(1, image=object()))

    dump_path = bb.dump(reason="opaque")
    record = _read_summary(dump_path)["records"][0]

    assert record["image_file"] is None
    assert record["frame"]["has_image"] is True


def test_image_writer_failure_does_not_break_dump(tmp_path: Path) -> None:
    def bad_writer(image: Any, path: Path) -> None:
        raise RuntimeError("writer boom")

    bb = Blackbox(capacity=2, dump_dir=tmp_path / "dumps", image_writer=bad_writer)
    bb.push(_frame(1, image=object()))

    dump_path = bb.dump(reason="broken")
    summary = _read_summary(dump_path)

    assert summary["dumped_count"] == 1
    assert summary["records"][0]["image_file"] is None


def test_repeated_dumps_create_independent_directories(tmp_path: Path) -> None:
    bb = Blackbox(capacity=2, dump_dir=tmp_path / "dumps")
    bb.push(_frame(1))

    first = bb.dump(reason="same")
    second = bb.dump(reason="same")

    assert first != second
    assert first.is_dir() and second.is_dir()
    assert _read_summary(first)["total_pushed"] == 1
    assert _read_summary(second)["total_pushed"] == 1


@pytest.mark.parametrize("bad_capacity", [0, -1, 1.5, True])
def test_invalid_capacity_raises(tmp_path: Path, bad_capacity: Any) -> None:
    with pytest.raises(ValueError):
        Blackbox(capacity=bad_capacity, dump_dir=tmp_path / "dumps")