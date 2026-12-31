"""google_ai 纯视觉与文本解析逻辑（零键鼠/网络依赖，便于全离线测试）。"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

import cv2
import numpy as np

from capabilities.odin_bridge import IngestRecord
from capabilities.sense_cv import TemplateMatch, match_all_templates
from capabilities.sense_ocr import OcrLine
from contracts import Point, Rect


def compute_frame_diff(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> float:
    """计算两帧灰度均值归一化差异，范围 [0.0, 1.0]（完全相同为 0）。"""
    if prev_bgr is None or curr_bgr is None:
        raise ValueError("compute_frame_diff 输入帧不能为空")
    prev = np.asarray(prev_bgr)
    curr = np.asarray(curr_bgr)
    if prev.size == 0 or curr.size == 0:
        raise ValueError("compute_frame_diff 输入帧不能是空图像")
    prev_gray = prev if prev.ndim == 2 else cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    curr_gray = curr if curr.ndim == 2 else cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
    if prev_gray.shape[:2] != curr_gray.shape[:2]:
        curr_gray = cv2.resize(
            curr_gray, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_AREA
        )
    diff = np.abs(prev_gray.astype(np.float32) - curr_gray.astype(np.float32))
    value = float(diff.mean() / 255.0)
    return max(0.0, min(1.0, value))


def find_action_bars(
    image_bgr: np.ndarray,
    template_bgr: np.ndarray,
    threshold: float,
    roi: Rect | None = None,
) -> list[TemplateMatch]:
    """匹配画面中全部 [复制 分享 赞 踩] 工具栏，并按 y 从上到下排序。"""
    matches = match_all_templates(image_bgr, template_bgr, threshold=threshold, roi=roi)
    return sorted(matches, key=lambda match: (match.bbox.y, match.bbox.x))


def _as_bgr(image: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError(f"{name} 不能是空图像")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif not (arr.ndim == 3 and arr.shape[2] == 3):
        raise ValueError(f"{name} 必须是 BGR 图像，实际形状为 {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def max_template_score(
    image_bgr: np.ndarray, template_bgr: np.ndarray, roi: Rect | None = None
) -> float:
    """返回 ROI 内最高原始模板匹配分（即使低于阈值也如实计算）。"""
    image = _as_bgr(image_bgr, "image_bgr")
    template = _as_bgr(template_bgr, "template_bgr")
    height, width = image.shape[:2]
    region = image
    if roi is not None:
        x0, y0 = max(0, roi.x), max(0, roi.y)
        x1, y1 = min(width, roi.x + roi.width), min(height, roi.y + roi.height)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        region = image[y0:y1, x0:x1]
    tpl_h, tpl_w = template.shape[:2]
    reg_h, reg_w = region.shape[:2]
    if tpl_w > reg_w or tpl_h > reg_h:
        return 0.0
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(scores)
    if not np.isfinite(max_val):
        return 0.0
    return max(0.0, min(1.0, float(max_val)))


def copy_button_point(bar_match: TemplateMatch, copy_icon_rel_x: float = 0.10) -> Point:
    """计算工具栏内复制图标的点击坐标（默认工具栏宽度左侧 10% 处）。"""
    if not (0.0 <= float(copy_icon_rel_x) <= 1.0):
        raise ValueError(f"copy_icon_rel_x 必须在 [0, 1] 之间，实际为 {copy_icon_rel_x!r}")
    bbox = bar_match.bbox
    offset_x = int(round(bbox.width * float(copy_icon_rel_x)))
    x = bbox.x + max(0, min(bbox.width - 1, offset_x))
    y = bbox.y + bbox.height // 2
    return Point(x=int(x), y=int(y))


def detect_risk_keyword(ocr_lines: list[OcrLine], keywords: list[str]) -> str | None:
    """检测验证码/限流关键词，命中即返回该关键词触发熔断。"""
    for keyword in keywords:
        if not keyword:
            continue
        needle = keyword.lower()
        for line in ocr_lines:
            if needle in (line.text or "").lower():
                return keyword
    return None


def is_gray_bubble_line(
    image_bgr: np.ndarray,
    bbox: Rect,
    luma_min: int = 225,
    luma_max: int = 250,
) -> bool:
    """判断文字行背后是否为浅灰气泡底色：外扩 6px 取灰度 75 分位数避开文字笔画。"""
    if image_bgr is None:
        return False
    image = np.asarray(image_bgr)
    if image.size == 0:
        return False
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    x0 = max(0, bbox.x - 6)
    y0 = max(0, bbox.y - 6)
    x1 = min(width, bbox.x + bbox.width + 6)
    y1 = min(height, bbox.y + bbox.height + 6)
    if x1 <= x0 or y1 <= y0:
        return False
    region = gray[y0:y1, x0:x1]
    p75 = float(np.percentile(region, 75))
    return float(luma_min) <= p75 <= float(luma_max)


def _has_clean_left_margin(
    image_bgr: np.ndarray,
    bbox: Rect,
    main_col_x: int,
    dark_luma: int = 180,
    max_dark_ratio: float = 0.003,
    pad_left: int = 24,
) -> bool:
    """校验同一行主栏左侧是否纯白无 AI 正文，排除行内引用胶囊与全宽代码块。"""
    if image_bgr is None:
        return False
    image = np.asarray(image_bgr)
    if image.size == 0:
        return False
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    y0 = max(0, bbox.y)
    y1 = min(height, bbox.y + bbox.height)
    if y1 <= y0:
        return False
    strip_x0 = max(0, int(main_col_x))
    strip_x1 = min(width, int(main_col_x) + 12)
    if strip_x1 <= strip_x0:
        return False
    left_strip = gray[y0:y1, strip_x0:strip_x1]
    if left_strip.size == 0:
        return False
    if float(np.percentile(left_strip, 75)) < 251.0:
        return False
    slice_x0 = max(0, int(main_col_x))
    slice_x1 = min(width, bbox.x - pad_left)
    if slice_x1 - slice_x0 < 16:
        return False
    region = gray[y0:y1, slice_x0:slice_x1]
    if region.size == 0:
        return False
    dark_ratio = float(np.mean(region < dark_luma))
    return dark_ratio <= max_dark_ratio


_INLINE_CITATION_RE = re.compile(r"^.{1,40}\s+\+\d+$")


def _cluster_question_lines(
    lines: list[OcrLine], max_y: int
) -> list[list[OcrLine]]:
    """按垂直距离把筛选后的文字行聚类为独立气泡，并返回距离 max_y 最近的簇。"""
    ordered = sorted(lines, key=lambda line: (line.bbox.y, line.bbox.x))
    heights = sorted(max(1, line.bbox.height) for line in ordered)
    median_height = heights[len(heights) // 2]
    gap_threshold = max(12, int(round(median_height * 1.5)))
    clusters: list[list[OcrLine]] = []
    current: list[OcrLine] = [ordered[0]]
    current_bottom = ordered[0].bbox.y + ordered[0].bbox.height
    for line in ordered[1:]:
        if line.bbox.y - current_bottom <= gap_threshold:
            current.append(line)
            current_bottom = max(current_bottom, line.bbox.y + line.bbox.height)
        else:
            clusters.append(current)
            current = [line]
            current_bottom = line.bbox.y + line.bbox.height
    clusters.append(current)

    def _distance(cluster: list[OcrLine]) -> tuple[float, int]:
        bottom = max(line.bbox.y + line.bbox.height for line in cluster)
        return abs(float(max_y) - float(bottom)), -bottom

    return min(clusters, key=_distance)


def extract_question_from_ocr(
    ocr_lines: list[OcrLine],
    viewport_width: int,
    min_y: int,
    max_y: int,
    min_x_ratio: float = 0.45,
    *,
    image_bgr: np.ndarray | None = None,
    main_col_x: int | None = None,
    main_col_width: int | None = None,
    bubble_min_rel_x: float = 0.35,
    bubble_luma_min: int = 225,
    bubble_luma_max: int = 250,
) -> str | None:
    """提取 [min_y, max_y] 内主对话栏右对齐提问气泡，返回距目标回答最近的气泡。"""
    if viewport_width <= 0:
        raise ValueError(f"viewport_width 必须为正整数，实际为 {viewport_width!r}")
    if max_y < min_y:
        return None
    if main_col_x is not None and main_col_width is not None and main_col_width > 0:
        min_center_x = float(main_col_x) + float(main_col_width) * float(bubble_min_rel_x)
        max_center_x: float | None = float(main_col_x) + float(main_col_width) * 1.05
    else:
        min_center_x = viewport_width * float(min_x_ratio)
        max_center_x = None
    selected: list[OcrLine] = []
    for line in ocr_lines:
        text = (line.text or "").strip()
        if not text:
            continue
        if _INLINE_CITATION_RE.match(text):
            continue
        center_x = line.bbox.x + line.bbox.width / 2.0
        center_y = line.bbox.y + line.bbox.height / 2.0
        if center_y < min_y or center_y > max_y:
            continue
        if center_x < min_center_x:
            continue
        if max_center_x is not None and center_x > max_center_x:
            continue
        if image_bgr is not None and not is_gray_bubble_line(
            image_bgr, line.bbox, bubble_luma_min, bubble_luma_max
        ):
            continue
        if image_bgr is not None and main_col_x is not None and not _has_clean_left_margin(
            image_bgr, line.bbox, main_col_x
        ):
            continue
        selected.append(line)
    if not selected:
        return None
    best_cluster = _cluster_question_lines(selected, max_y)
    joined = "\n".join(
        (line.text or "").strip()
        for line in sorted(best_cluster, key=lambda item: (item.bbox.y, item.bbox.x))
    ).strip()
    return joined or None


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _build_title(question: str, answer: str) -> str:
    if question:
        flat = " ".join(question.split())
        return flat[:80] if flat else "Google AI"
    first_line = next((line.strip() for line in answer.splitlines() if line.strip()), "")
    if first_line:
        return first_line[:40]
    return "Google AI"


def build_qa_ingest_record(
    question: str, answer: str, mode: str, tags: tuple[str, ...]
) -> IngestRecord:
    """构造 Muninn 入库记录：source_uri 按模式生成，content_text 统一为 Markdown。"""
    if mode not in ("queue", "archive"):
        raise ValueError(f"mode 只支持 'queue' 或 'archive'，实际为 {mode!r}")
    q = (question or "").strip()
    a = (answer or "").strip()
    if mode == "queue":
        source_uri = f"sleipnir://google_ai/q/{_sha16(q)}"
    else:
        source_uri = f"sleipnir://google_ai/a/{_sha16(a)}"
    content_text = (
        "## 提问\n\n"
        f"{q or '（未识别到提问）'}\n\n"
        "## 回答\n\n"
        f"{a or '（空回答）'}\n"
    )
    return IngestRecord(
        title=_build_title(q, a),
        content_text=content_text,
        occurred_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        source_uri=source_uri,
        tags=tuple(tags),
        extra_meta={
            "task": "google_ai",
            "mode": mode,
            "question": q,
            "answer_chars": len(a),
        },
    )
