"""Pure selection/rendering helpers for ``recall_video``.

All functions here are offline and side-effect free (the only file access is
``fit_jpeg_bytes`` reading/converting one key frame). The plugin handler decides
which note to use, touches ``last_used_at`` and attaches at most one image.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Iterable

_TRUNCATION_MARKER = "\n[内容过长，后文已截断]"


def format_mmss(seconds: Any) -> str:
    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return "??:??"
    if total != total or total < 0:
        return "??:??"
    whole = int(total)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _terms(query: Any) -> list[str]:
    parts = str(query or "").split()
    return [part.casefold() for part in parts[:8] if part.strip()]


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text if text is not None else "").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _clean_segments(segments: Any) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    if not isinstance(segments, list):
        return cleaned
    for item in segments:
        if not isinstance(item, dict):
            continue
        start = _number(item.get("start"))
        end = _number(item.get("end"))
        text = item.get("text")
        if start is None or end is None or not isinstance(text, str):
            continue
        cleaned.append(
            {
                "start": start,
                "end": end,
                "text": " ".join(text.split()),
                "hit": False,
            }
        )
    return cleaned


def select_transcript(
    segments: Any,
    *,
    query: Any = "",
    at_sec: Any = -1.0,
    max_segments: int = 8,
    match_limit: int = 4,
    neighbor: int = 1,
    window_s: float = 5.0,
) -> dict[str, Any]:
    """Pick transcript segments for a recall request.

    Modes: ``time`` (segments intersecting ``at_sec ± window_s``; takes
    precedence when both query and at_sec are given — query already picked the
    note), ``query`` (segments containing any query term plus neighbours;
    ``hits`` counts the direct matches) or ``head`` (first segments).
    """
    cleaned = _clean_segments(segments)
    limit = max(1, int(max_segments))
    try:
        at = float(at_sec)
    except (TypeError, ValueError):
        at = -1.0
    if at >= 0:
        low, high = at - float(window_s), at + float(window_s)
        chosen = [
            seg for seg in cleaned if seg["end"] >= low and seg["start"] <= high
        ][:limit]
        return {
            "mode": "time",
            "segments": chosen,
            "window": [low, high],
            "hits": 0,
            "total": len(cleaned),
        }
    terms = _terms(query)
    if terms:
        hit_indexes = [
            index
            for index, seg in enumerate(cleaned)
            if any(term in seg["text"].casefold() for term in terms)
        ]
        picked: set[int] = set()
        for index in hit_indexes[: max(1, int(match_limit))]:
            for other in range(
                max(0, index - max(0, int(neighbor))),
                min(len(cleaned), index + max(0, int(neighbor)) + 1),
            ):
                picked.add(other)
        selected = []
        for index in sorted(picked)[:limit]:
            seg = dict(cleaned[index])
            seg["hit"] = index in hit_indexes
            selected.append(seg)
        return {
            "mode": "query",
            "segments": selected,
            "window": None,
            "hits": len(hit_indexes),
            "total": len(cleaned),
        }
    return {
        "mode": "head",
        "segments": [dict(seg) for seg in cleaned[:limit]],
        "window": None,
        "hits": 0,
        "total": len(cleaned),
    }


def _clean_frames(frames: Any) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    if not isinstance(frames, list):
        return cleaned
    for position, item in enumerate(frames):
        if not isinstance(item, dict):
            continue
        time_s = _number(item.get("time_s"))
        if time_s is None:
            continue
        frame = dict(item)
        frame["time_s"] = time_s
        try:
            frame["index"] = int(item.get("index"))
        except (TypeError, ValueError):
            frame["index"] = position + 1
        cleaned.append(frame)
    return cleaned


def select_frames(
    frames: Any,
    *,
    query: Any = "",
    at_sec: Any = -1.0,
    limit: int = 3,
    overview_limit: int = 2,
) -> dict[str, Any]:
    """Pick frames for a recall request.

    Modes: ``time`` (nearest frames to at_sec, distance order; takes precedence
    when both query and at_sec are given), ``query`` (frames whose OCR or model
    visual description contains any query term, time order) or ``overview``
    (evenly spaced sample, up to overview_limit; pass 0 to get none).
    """
    cleaned = _clean_frames(frames)
    cap = max(1, int(limit))
    try:
        at = float(at_sec)
    except (TypeError, ValueError):
        at = -1.0
    if at >= 0:
        ordered = sorted(
            cleaned,
            key=lambda frame: (abs(frame["time_s"] - at), frame["time_s"], frame["index"]),
        )
        return {"mode": "time", "frames": ordered[:cap], "hits": 0, "total": len(cleaned)}
    terms = _terms(query)
    if terms:
        matched = []
        for frame in sorted(cleaned, key=lambda f: (f["time_s"], f["index"])):
            haystack = (
                str(frame.get("ocr_text") or "")
                + "\n"
                + str(frame.get("visual_description") or "")
            ).casefold()
            if any(term in haystack for term in terms):
                matched.append(frame)
        return {
            "mode": "query",
            "frames": matched[:cap],
            "hits": len(matched),
            "total": len(cleaned),
        }
    sample_limit = max(0, int(overview_limit))
    ordered = sorted(cleaned, key=lambda f: (f["time_s"], f["index"]))
    if sample_limit <= 0 or not ordered:
        return {"mode": "overview", "frames": [], "hits": 0, "total": len(ordered)}
    if len(ordered) <= sample_limit:
        chosen = ordered
    elif sample_limit == 1:
        chosen = [ordered[0]]
    else:
        indexes: list[int] = []
        for slot in range(sample_limit):
            idx = round(slot * (len(ordered) - 1) / (sample_limit - 1))
            if idx not in indexes:
                indexes.append(idx)
        chosen = [ordered[idx] for idx in indexes]
    return {
        "mode": "overview",
        "frames": chosen,
        "hits": 0,
        "total": len(ordered),
    }


def compose_bounded(
    sections: Iterable[str],
    *,
    max_chars: int = 6000,
    marker: str = _TRUNCATION_MARKER,
) -> str:
    """Join sections and guarantee ``len(result) <= max_chars``."""
    limit = max(0, int(max_chars))
    out = ""
    for section in sections:
        if not section:
            continue
        candidate = section if not out else "\n\n" + section
        if len(out) + len(candidate) <= limit:
            out += candidate
            continue
        remaining = limit - len(out) - len(marker)
        if remaining > 0:
            out += candidate[:remaining].rstrip()
        elif len(out) > limit - len(marker):
            # Very little budget is left before the overflowing section; trim
            # the tail of what was already kept so the truncation marker still
            # fits (the caller and model must know the text is incomplete).
            out = out[: max(0, limit - len(marker))].rstrip()
        if len(out) + len(marker) <= limit:
            out += marker
        break
    if len(out) > limit:
        out = out[:limit]
    return out


def render_note_summary(note: dict[str, Any], *, limit: int = 1200) -> str:
    """Compact summary returned by ``watch_video`` when a note already exists."""
    status = str(note.get("note_status") or "pending")
    lines = [
        f"video_id={note.get('video_id') or ''}（内部标识，仅用于 recall_video 定位；不要直接报给用户）",
        f"笔记状态={status}",
    ]
    if status == "ready":
        data: Any = None
        try:
            data = json.loads(str(note.get("note_json") or ""))
        except (TypeError, ValueError):
            data = None
        if isinstance(data, dict):
            lines.append(f"主题：{_clip(data.get('topic'), 80)}")
            lines.append(f"摘要：{_clip(data.get('summary'), 300)}")
            points = data.get("key_points")
            if isinstance(points, list) and points:
                lines.append("要点：")
                for point in points[:8]:
                    if not isinstance(point, dict):
                        continue
                    lines.append(
                        f"- [{format_mmss(point.get('t_start'))}–"
                        f"{format_mmss(point.get('t_end'))}] "
                        f"{_clip(point.get('text'), 100)}"
                    )
            uncertain = data.get("uncertain")
            if isinstance(uncertain, list) and uncertain:
                lines.append(
                    "不确定/局限：" + "；".join(_clip(item, 80) for item in uncertain[:5])
                )
            if data.get("coverage_note"):
                lines.append(f"覆盖说明：{_clip(data.get('coverage_note'), 160)}")
        else:
            lines.append("摘要数据不可用（只有原始转写/帧证据，可用 recall_video 查看）。")
    else:
        error = str(note.get("note_error") or status)
        lines.append(
            f"摘要不可用（{error}）；目前只有转写与抽样帧证据，可用 recall_video 查看，不要编造摘要。"
        )
    return compose_bounded(["\n".join(lines)], max_chars=limit)


def fit_jpeg_bytes(
    path: str | Path, *, max_bytes: int = 300 * 1024
) -> tuple[bytes | None, str]:
    """Read one key frame as JPEG; re-encode only if > max_bytes.

    Returns ``(jpeg_bytes, note)``; ``(None, note)`` means skip the image and
    tell the model why. Never guesses or generates picture content.
    """
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None, "关键帧文件缺失，未附图"
    if not raw:
        return None, "关键帧文件为空，未附图"
    cap = max(1024, int(max_bytes))
    if raw.startswith(b"\xff\xd8") and len(raw) <= cap:
        return raw, ""
    try:
        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(raw)) as image:
            converted = image.convert("RGB")
            width, height = converted.size
            for scale in (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.22, 0.15):
                if scale == 1.0:
                    candidate = converted
                else:
                    candidate = converted.resize(
                        (max(1, int(width * scale)), max(1, int(height * scale))),
                        PILImage.LANCZOS,
                    )
                for quality in (82, 72, 62, 52, 42, 32):
                    buffer = io.BytesIO()
                    candidate.save(
                        buffer, format="JPEG", quality=quality, optimize=True
                    )
                    data = buffer.getvalue()
                    if len(data) <= cap:
                        note = ""
                        if raw.startswith(b"\xff\xd8") and len(raw) > cap:
                            note = (
                                f"关键帧原图 {len(raw)} 字节超过约 {cap // 1024}KB，"
                                f"已缩放/重编码后附上（{len(data)} 字节）"
                            )
                        return data, note
    except Exception:  # noqa: BLE001 - an unreadable frame is simply not attached
        return None, "关键帧无法压缩为可用的 JPEG，未附图；别猜画面"
    return None, "关键帧超过附图字节上限且压缩后仍过大，未附图；别猜画面"
