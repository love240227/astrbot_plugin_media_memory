"""Small, defensive config reader for the first image-memory release."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def _value(raw: Any, key: str, default: Any) -> Any:
    if isinstance(raw, Mapping):
        value = raw.get(key, default)
    else:
        value = getattr(raw, key, default)
    return default if value is None else value


def _bounded_int(raw: Any, key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(_value(raw, key, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _bounded_float(raw: Any, key: str, default: float, low: float, high: float) -> float:
    try:
        value = float(_value(raw, key, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


@dataclass(frozen=True)
class MediaConfig:
    enabled: bool = True
    service_url: str = "http://127.0.0.1:8770"
    ocr_timeout_seconds: float = 20.0
    ocr_max_concurrency: int = 2
    retention_days: float = 30.0
    max_images: int = 500
    max_images_mb: int = 500
    max_total_images: int = 2000
    max_total_mb: int = 2000
    pin_max_per_umo: int = 50
    pin_max_total: int = 200
    pin_admin_only: bool = True
    image_delete_admin_only: bool = True
    max_archive_mb: int = 32
    max_image_pixels: int = 24_000_000
    max_ocr_mb: int = 24
    max_ocr_pixels: int = 24_000_000
    max_stored_ocr_chars: int = 20_000
    max_response_ocr_chars: int = 4_000
    max_preview_pixels: int = 1_500_000
    max_tool_image_mb: int = 2
    max_zoom_per_turn: int = 3
    recall_candidates: int = 3
    caption_enabled: bool = True
    caption_timeout_seconds: float = 30.0
    caption_max_concurrency: int = 3
    max_caption_chars: int = 400
    caption_retry_after_seconds: float = 300.0
    query_rewrite_enabled: bool = True
    query_rewrite_timeout_seconds: float = 8.0
    query_rewrite_max_queries: int = 3
    query_rewrite_max_per_turn: int = 2
    semantic_recall_enabled: bool = True
    semantic_recall_timeout_seconds: float = 10.0
    semantic_recall_max_candidates: int = 20
    semantic_recall_max_per_turn: int = 2
    video_enabled: bool = True
    video_auto_notify_enabled: bool = True
    video_extractor_url: str = "http://127.0.0.1:8765"
    video_max_duration_s: int = 600
    video_max_source_mb: int = 200
    video_max_frames: int = 8
    video_frame_max_width: int = 1280
    video_quality: int = 720
    video_session_per_hour: int = 3
    video_session_per_day: int = 10
    video_queue_max: int = 10
    video_retention_days: float = 30.0
    video_max_notes: int = 200
    video_max_notes_mb: int = 1024
    video_prune_interval_minutes: int = 60
    video_jobs_retention_days: float = 30.0
    video_note_timeout_s: float = 90.0
    video_max_transcript_chars: int = 20000
    video_pending_ttl_s: float = 300.0
    video_pending_max: int = 20
    context_image_view_enable: bool = False
    context_image_pending_ttl_s: int = 600
    context_image_pending_max: int = 20
    context_image_pending_max_mb: int = 64

    @classmethod
    def from_config(cls, raw: Any = None) -> "MediaConfig":
        raw = raw or {}
        default = cls()
        return cls(
            enabled=bool(_value(raw, "enabled", default.enabled)),
            service_url=str(_value(raw, "service_url", default.service_url)).rstrip("/"),
            ocr_timeout_seconds=_bounded_float(
                raw, "ocr_timeout_seconds", default.ocr_timeout_seconds, 1.0, 120.0
            ),
            ocr_max_concurrency=_bounded_int(
                raw, "ocr_max_concurrency", default.ocr_max_concurrency, 1, 8
            ),
            retention_days=_bounded_float(
                raw, "retention_days", default.retention_days, 0.1, 3650.0
            ),
            max_images=_bounded_int(raw, "max_images", default.max_images, 1, 100_000),
            max_images_mb=_bounded_int(raw, "max_images_mb", default.max_images_mb, 1, 100_000),
            max_total_images=_bounded_int(
                raw, "max_total_images", default.max_total_images, 0, 1_000_000
            ),
            max_total_mb=_bounded_int(
                raw, "max_total_mb", default.max_total_mb, 0, 1_000_000
            ),
            pin_max_per_umo=_bounded_int(
                raw, "pin_max_per_umo", default.pin_max_per_umo, 0, 100_000
            ),
            pin_max_total=_bounded_int(
                raw, "pin_max_total", default.pin_max_total, 0, 1_000_000
            ),
            pin_admin_only=bool(_value(raw, "pin_admin_only", default.pin_admin_only)),
            image_delete_admin_only=bool(
                _value(
                    raw,
                    "image_delete_admin_only",
                    default.image_delete_admin_only,
                )
            ),
            max_archive_mb=_bounded_int(raw, "max_archive_mb", default.max_archive_mb, 1, 64),
            max_image_pixels=_bounded_int(
                raw, "max_image_pixels", default.max_image_pixels, 10_000, 100_000_000
            ),
            max_ocr_mb=_bounded_int(raw, "max_ocr_mb", default.max_ocr_mb, 1, 64),
            max_ocr_pixels=_bounded_int(
                raw, "max_ocr_pixels", default.max_ocr_pixels, 10_000, 100_000_000
            ),
            max_stored_ocr_chars=_bounded_int(
                raw, "max_stored_ocr_chars", default.max_stored_ocr_chars, 1_000, 100_000
            ),
            max_response_ocr_chars=_bounded_int(
                raw, "max_response_ocr_chars", default.max_response_ocr_chars, 200, 20_000
            ),
            max_preview_pixels=_bounded_int(
                raw, "max_preview_pixels", default.max_preview_pixels, 50_000, 20_000_000
            ),
            max_tool_image_mb=_bounded_int(
                raw, "max_tool_image_mb", default.max_tool_image_mb, 1, 20
            ),
            max_zoom_per_turn=_bounded_int(
                raw, "max_zoom_per_turn", default.max_zoom_per_turn, 1, 10
            ),
            recall_candidates=_bounded_int(
                raw, "recall_candidates", default.recall_candidates, 1, 10
            ),
            caption_enabled=bool(_value(raw, "caption_enabled", default.caption_enabled)),
            caption_timeout_seconds=_bounded_float(
                raw,
                "caption_timeout_seconds",
                default.caption_timeout_seconds,
                3.0,
                180.0,
            ),
            caption_max_concurrency=_bounded_int(
                raw,
                "caption_max_concurrency",
                default.caption_max_concurrency,
                1,
                8,
            ),
            max_caption_chars=_bounded_int(
                raw, "max_caption_chars", default.max_caption_chars, 80, 2_000
            ),
            caption_retry_after_seconds=_bounded_float(
                raw,
                "caption_retry_after_seconds",
                default.caption_retry_after_seconds,
                0.0,
                86_400.0,
            ),
            query_rewrite_enabled=bool(
                _value(raw, "query_rewrite_enabled", default.query_rewrite_enabled)
            ),
            query_rewrite_timeout_seconds=_bounded_float(
                raw,
                "query_rewrite_timeout_seconds",
                default.query_rewrite_timeout_seconds,
                1.0,
                30.0,
            ),
            query_rewrite_max_queries=_bounded_int(
                raw,
                "query_rewrite_max_queries",
                default.query_rewrite_max_queries,
                1,
                10,
            ),
            query_rewrite_max_per_turn=_bounded_int(
                raw,
                "query_rewrite_max_per_turn",
                default.query_rewrite_max_per_turn,
                0,
                10,
            ),
            semantic_recall_enabled=bool(
                _value(raw, "semantic_recall_enabled", default.semantic_recall_enabled)
            ),
            semantic_recall_timeout_seconds=_bounded_float(
                raw,
                "semantic_recall_timeout_seconds",
                default.semantic_recall_timeout_seconds,
                1.0,
                30.0,
            ),
            semantic_recall_max_candidates=_bounded_int(
                raw,
                "semantic_recall_max_candidates",
                default.semantic_recall_max_candidates,
                1,
                50,
            ),
            semantic_recall_max_per_turn=_bounded_int(
                raw,
                "semantic_recall_max_per_turn",
                default.semantic_recall_max_per_turn,
                0,
                10,
            ),
            video_enabled=bool(_value(raw, "video_enabled", default.video_enabled)),
            video_auto_notify_enabled=bool(
                _value(
                    raw,
                    "video_auto_notify_enabled",
                    default.video_auto_notify_enabled,
                )
            ),
            video_extractor_url=str(
                _value(raw, "video_extractor_url", default.video_extractor_url)
            ).rstrip("/"),
            video_max_duration_s=_bounded_int(
                raw,
                "video_max_duration_s",
                default.video_max_duration_s,
                1,
                600,
            ),
            video_max_source_mb=_bounded_int(
                raw,
                "video_max_source_mb",
                default.video_max_source_mb,
                1,
                200,
            ),
            video_max_frames=_bounded_int(
                raw, "video_max_frames", default.video_max_frames, 1, 8
            ),
            video_frame_max_width=_bounded_int(
                raw,
                "video_frame_max_width",
                default.video_frame_max_width,
                160,
                1280,
            ),
            video_quality=_bounded_int(
                raw, "video_quality", default.video_quality, 144, 1080
            ),
            video_session_per_hour=_bounded_int(
                raw,
                "video_session_per_hour",
                default.video_session_per_hour,
                1,
                1000,
            ),
            video_session_per_day=_bounded_int(
                raw,
                "video_session_per_day",
                default.video_session_per_day,
                1,
                10000,
            ),
            video_queue_max=_bounded_int(
                raw, "video_queue_max", default.video_queue_max, 1, 100
            ),
            video_retention_days=_bounded_float(
                raw,
                "video_retention_days",
                default.video_retention_days,
                0.1,
                3650.0,
            ),
            video_max_notes=_bounded_int(
                raw, "video_max_notes", default.video_max_notes, 1, 100000
            ),
            video_max_notes_mb=_bounded_int(
                raw,
                "video_max_notes_mb",
                default.video_max_notes_mb,
                1,
                100000,
            ),
            video_prune_interval_minutes=_bounded_int(
                raw,
                "video_prune_interval_minutes",
                default.video_prune_interval_minutes,
                0,
                1440,
            ),
            video_jobs_retention_days=_bounded_float(
                raw,
                "video_jobs_retention_days",
                default.video_jobs_retention_days,
                0.1,
                3650.0,
            ),
            video_note_timeout_s=_bounded_float(
                raw,
                "video_note_timeout_s",
                default.video_note_timeout_s,
                5.0,
                900.0,
            ),
            video_max_transcript_chars=_bounded_int(
                raw,
                "video_max_transcript_chars",
                default.video_max_transcript_chars,
                1000,
                100000,
            ),
            video_pending_ttl_s=_bounded_float(
                raw,
                "video_pending_ttl_s",
                default.video_pending_ttl_s,
                0.0,
                3600.0,
            ),
            video_pending_max=_bounded_int(
                raw,
                "video_pending_max",
                default.video_pending_max,
                1,
                200,
            ),
            context_image_view_enable=bool(
                _value(
                    raw,
                    "context_image_view_enable",
                    default.context_image_view_enable,
                )
            ),
            context_image_pending_ttl_s=_bounded_int(
                raw,
                "context_image_pending_ttl_s",
                default.context_image_pending_ttl_s,
                30,
                3600,
            ),
            context_image_pending_max=_bounded_int(
                raw,
                "context_image_pending_max",
                default.context_image_pending_max,
                1,
                200,
            ),
            context_image_pending_max_mb=_bounded_int(
                raw,
                "context_image_pending_max_mb",
                default.context_image_pending_max_mb,
                1,
                1024,
            ),
        )

    @property
    def max_archive_bytes(self) -> int:
        return self.max_archive_mb * 1024 * 1024

    @property
    def max_ocr_bytes(self) -> int:
        return self.max_ocr_mb * 1024 * 1024

    @property
    def max_images_bytes(self) -> int:
        return self.max_images_mb * 1024 * 1024

    @property
    def max_total_bytes(self) -> int:
        return self.max_total_mb * 1024 * 1024

    @property
    def max_tool_image_bytes(self) -> int:
        return self.max_tool_image_mb * 1024 * 1024

    @property
    def video_max_source_bytes(self) -> int:
        return self.video_max_source_mb * 1024 * 1024

    @property
    def video_max_notes_bytes(self) -> int:
        return self.video_max_notes_mb * 1024 * 1024

    @property
    def context_image_pending_max_bytes(self) -> int:
        return self.context_image_pending_max_mb * 1024 * 1024
