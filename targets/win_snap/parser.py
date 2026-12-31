"""win_snap 视觉提示词构造、模型输出解析清洗与等比缩放（纯逻辑，便于离线单测）。"""

from __future__ import annotations

import json
import re
from typing import Any

import cv2
import numpy as np

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_FLAT_TYPES = (str, int, float, bool)


def build_vision_prompt(window_title: str) -> tuple[str, str]:
    """返回 (system_prompt, user_prompt)，约束视觉模型输出紧凑 JSON。"""
    system_prompt = (
        "你是桌面截图信息提取助手。只输出一个紧凑 JSON 对象，严禁输出任何解释文字或 Markdown 代码块标记。"
        '格式：{"title":"简明中文标题(<=30字)","summary":"1-2句核心要点",'
        '"content_text":"完整结构化Markdown正文(忠实提取文字、数据、表格或报错信息)",'
        '"tags":["标签1","标签2"],"extra_meta":{"doc_type":"article|chat|error|table|document|ui",'
        '"app_hint":"应用名"}}。extra_meta 的值只能是字符串、数字或布尔值，禁止嵌套对象或数组。'
    )
    user_prompt = (
        f"请识别这张桌面截图（窗口标题：{window_title or '屏幕快照'}）中的全部有效内容，"
        "忠实转写关键文字、数据、表格或报错堆栈，按要求的紧凑 JSON 返回。"
    )
    return system_prompt, user_prompt


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    """依次尝试直接解析、剥离 ```json 代码块、截取首尾花括号。"""
    text = raw_text.strip()
    candidates: list[str] = [text]
    for match in _JSON_BLOCK_RE.finditer(text):
        candidates.append(match.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return None


def _clean_tags(value: Any) -> list[str]:
    """把 tags 清洗为非空字符串列表并去重（保持顺序）。"""
    if not isinstance(value, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, str):
            tag = item.strip()
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            tag = str(item)
        else:
            continue
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def _clean_flat_meta(value: Any) -> dict[str, Any]:
    """只保留扁平基础类型 str/int/float/bool，丢弃嵌套对象、数组与 None。"""
    if not isinstance(value, dict):
        return {}
    return {
        str(k): v
        for k, v in value.items()
        if isinstance(k, str) and k.strip() and type(v) in _FLAT_TYPES
    }


def parse_vision_output(raw_text: str, window_title: str) -> dict[str, Any]:
    """解析并清洗视觉模型输出；非合法 JSON 时平滑降级为原文摘要结构。"""
    raw = raw_text or ""
    fallback_title = f"桌面捕获：{window_title or '屏幕快照'}"
    data = _extract_json_dict(raw)
    if data is None:
        return {
            "title": fallback_title,
            "summary": None,
            "content_text": raw.strip(),
            "tags": [],
            "extra_meta": {"parse_fallback": True},
        }
    title = data.get("title")
    summary = data.get("summary")
    content = data.get("content_text")
    return {
        "title": title.strip() if isinstance(title, str) and title.strip() else fallback_title,
        "summary": summary.strip() if isinstance(summary, str) and summary.strip() else None,
        "content_text": content if isinstance(content, str) and content.strip() else raw.strip(),
        "tags": _clean_tags(data.get("tags")),
        "extra_meta": _clean_flat_meta(data.get("extra_meta")),
    }


def resize_for_vision(bgr_image: np.ndarray, max_edge: int = 1600) -> np.ndarray:
    """若长边超过 max_edge 则等比缩小（INTER_AREA），否则原样返回，绝不拉伸变形。"""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("bgr_image 不能为空图像")
    if max_edge <= 0:
        raise ValueError(f"max_edge 必须为正整数，实际为 {max_edge!r}")
    height, width = bgr_image.shape[:2]
    longest = max(width, height)
    if longest <= max_edge:
        return bgr_image
    scale = max_edge / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
