"""Single-concurrency in-plugin video worker.

``watch_video`` only writes a queued job and puts its id on an asyncio queue;
this worker (one task, one job at a time) does the expensive orchestration:

    extract -> download (8765) -> health/analyze (8770) -> note (session
    provider, no tools/history) -> persist frames + note -> clear video_tmp

Every failure is caught and written to the job (``failed``/``interrupted``);
nothing is raised into a chat event and nothing is retried automatically.
Logs carry only job id, stage, elapsed/counts and error codes — never the URL,
title, transcript, OCR, note text or exception bodies.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from .video_client import JsonHttpClient, VideoClientError
from .video_note import VideoNoteError, generate_video_note
from .video_urls import is_video_extension, safe_video_extension

PIPELINE_VERSION = "p3-v1"
_EXTRACT_FIELDS = [
    "platform",
    "kind",
    "kind_label",
    "elapsed",
    "cached",
    "produced",
    "media",
    "title",
    "description",
    "author",
    "stats",
    "create_time",
]
_VIDEO_ERROR_TEXT = {
    "extractor_offline": "视频提取服务当前不可用，没拿到视频（不是视频内容的问题）",
    "extract_failed": "视频解析失败，没拿到视频",
    "unsupported_url": "只支持当前消息里真实出现的 B 站视频链接（bilibili.com/video/... 或 b23.tv/...）",
    "not_in_current_message": "只能分析这条消息里实际带的链接，不能分析别的链接或编造链接",
    "no_video_attachment": "这条消息里没有可读取的 QQ 视频附件",
    "video_file_unreadable": "视频附件不是可读取的本地文件",
    "too_long": "视频超过本版时长上限（10 分钟），不会偷偷截短",
    "too_large": "视频超过本版体积上限（200 MB）",
    "download_failed": "视频下载失败",
    "download_timeout": "视频下载超时",
    "service_offline": "视频分析服务当前不可用",
    "bad_service_response": "视频分析服务返回了无法识别的结果",
    "duration_exceeded": "视频超过时长上限，整任务已拒绝",
    "no_video_stream": "没有可解码的视频画面",
    "asr_failed": "语音转写失败",
    "frame_failed": "画面抽帧/保存失败",
    "note_failed": "视频摘要生成失败（原始转写与抽样帧证据仍保留）",
    "interrupted_by_restart": "分析被重启中断了，没有完成，也不会自动重跑",
    "queue_full": "排队等待分析的视频太多了",
    "rate_limited": "这个会话提交的视频分析太频繁，已达上限",
    "internal_error": "视频分析内部出错，任务没有完成",
    "worker_unavailable": "后台视频工作器当前不可用",
}


def describe_video_error(code: Any) -> str:
    key = str(code or "").strip()
    return _VIDEO_ERROR_TEXT.get(key, "视频分析没有完成")


class VideoTaskError(Exception):
    """A failed pipeline step with a stable short code and hint."""

    def __init__(self, code: str, hint: str = "") -> None:
        self.code = str(code or "internal_error")
        self.hint = _safe_hint(hint)
        super().__init__(self.code)


def _safe_hint(value: Any, limit: int = 60) -> str:
    text = re.sub(r"[^A-Za-z0-9_.:-]", "", str(value or ""))
    return text[:limit]


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def bound_transcript(
    segments: Any, max_chars: int
) -> tuple[list[dict[str, Any]], bool]:
    """Clip a transcript to ``max_chars`` text chars, flagging any truncation."""
    out: list[dict[str, Any]] = []
    try:
        budget = max(1, int(max_chars))
    except (TypeError, ValueError):
        budget = 20000
    used = 0
    truncated = False
    for segment in segments if isinstance(segments, list) else []:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text") or "")
        if not text:
            continue
        # Account for the "\n" separator so the joined transcript_text also
        # stays within the configured character budget.
        separator = 1 if out else 0
        remaining = budget - used - separator
        if remaining <= 0:
            truncated = True
            break
        if len(text) > remaining:
            item = dict(segment)
            item["text"] = text[:remaining]
            out.append(item)
            used += separator + remaining
            truncated = True
            break
        out.append(dict(segment))
        used += separator + len(text)
    return out, truncated


def _analyze_error(exc: VideoClientError) -> tuple[str, str]:
    """Map a client error from /v1/video/analyze to a job error code."""
    if exc.code in ("offline", "timeout"):
        return "service_offline", exc.code
    if exc.code == "bad_json":
        return "bad_service_response", "bad_json"
    status = int(exc.status or 0)
    error = str(exc.error or "").strip().lower()
    if status == 413 or error == "file_too_large":
        return "too_large", error or "http_413"
    if status == 415 or error == "unsupported_media":
        return "no_video_stream", error or "http_415"
    if status == 422 or error == "duration_exceeded":
        return "duration_exceeded", error or "http_422"
    if error == "asr_failed":
        return "asr_failed", error
    if error == "frame_extract_failed":
        return "frame_failed", error
    if status == 503 or error in (
        "ffmpeg_unavailable",
        "asr_model_unavailable",
        "video_not_configured",
    ):
        return "service_offline", error or "http_503"
    if status == 429:
        return "service_offline", "busy"
    if status == 504:
        return "service_offline", "timeout"
    if status:
        return "bad_service_response", f"http_{status}"
    return "bad_service_response", error or "error"


class VideoWorker:
    def __init__(
        self,
        *,
        store: Any,
        video_store: Any,
        cfg: Any,
        context: Any = None,
        extractor: Any = None,
        media: Any = None,
        note_generator: Any = None,
        on_note_ready: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.time,
        logger: Any = None,
    ) -> None:
        self.store = store
        self.video_store = video_store
        self.cfg = cfg
        self.context = context
        self.extractor = extractor or JsonHttpClient(cfg.video_extractor_url)
        self.media = media or JsonHttpClient(cfg.service_url)
        self.note_generator = note_generator
        self.on_note_ready = on_note_ready if callable(on_note_ready) else None
        self.clock = clock if callable(clock) else time.time
        self.logger = logger
        # Tunables exist so offline tests can keep timeouts tiny; production
        # uses the fixed values from the design (1s poll, 300s download, 900s
        # analyze read timeout, short health check).
        self.poll_interval = 1.0
        self.download_timeout = 300.0
        self.analyze_timeout = 900.0
        self.health_timeout = 3.0
        self.extract_timeout = 60.0
        self.task_poll_timeout = 10.0
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._runner: asyncio.Task | None = None
        # Held while a job is being processed so the plugin's periodic video
        # prune (main._prune_videos_once) can never run concurrently with an
        # in-flight job (for example between _persist_frames and create_note).
        self.activity_lock = asyncio.Lock()

    # ── lifecycle ───────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._runner is not None and not self._runner.done()

    def start(self) -> None:
        if self.is_running:
            return
        self._runner = asyncio.create_task(self._run(), name="media_memory_video_worker")

    def submit(self, job_id: str) -> None:
        self._queue.put_nowait(str(job_id))
        self.start()

    async def join(self) -> None:
        """Wait until all queued jobs have been processed (tests/ops helper)."""
        await self._queue.join()

    async def stop(self) -> None:
        task = self._runner
        self._runner = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                async with self.activity_lock:
                    await self._process(job_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker must never die/leak
                # _process normally handles its own failures; this outer guard
                # covers errors before/around that handler (for example a DB
                # error while claiming the job) so a nonterminal row is not
                # left stuck running/queued.
                try:
                    current = self.video_store.get_job(job_id)
                    if current is not None and current.get("status") in ("queued", "running"):
                        self.video_store.fail_job(
                            job_id,
                            "internal_error",
                            error_hint=type(exc).__name__,
                            now=self.clock(),
                        )
                except Exception:  # noqa: BLE001 - best effort only
                    pass
                self._cleanup_temp(job_id)
                self._log(
                    "warning",
                    f"[media_memory] video_worker_error job={job_id} "
                    f"error=internal_error type={type(exc).__name__}",
                )
            finally:
                self._queue.task_done()

    def _log(self, level: str, message: str) -> None:
        if self.logger is None:
            return
        writer = getattr(self.logger, level, None)
        if not callable(writer):
            writer = getattr(self.logger, "info", None)
        if callable(writer):
            try:
                writer(message)
            except Exception:  # noqa: BLE001 - logging is best-effort
                pass

    def _set_stage(self, job_id: str, stage: str) -> None:
        try:
            self.video_store.set_stage(job_id, stage, now=self.clock())
        except Exception:  # noqa: BLE001 - a stage label must not fail the job
            pass

    def _cleanup_temp(self, job_id: str, video_id: str = "", note_created: bool = False) -> None:
        try:
            self.video_store.clear_job_tmp(job_id)
        except Exception:  # noqa: BLE001
            pass
        if video_id and not note_created:
            try:
                self.video_store._remove_video_dir(video_id)
            except Exception:  # noqa: BLE001
                pass

    # ── one job ─────────────────────────────────────────────────────────────

    async def _process(self, job_id: str) -> None:
        job = self.video_store.get_job(job_id)
        if job is None or job.get("status") != "queued":
            return
        kind = str(job.get("source_kind") or "")
        first_stage = "extracting" if kind == "bilibili" else "downloading"
        if not self.video_store.mark_running(job_id, stage=first_stage, now=self.clock()):
            return
        started = time.perf_counter()
        self._log(
            "info",
            f"[media_memory] video_job job={job_id} stage=started kind={_safe_hint(kind)}",
        )
        tmp = self.video_store.job_tmp_dir(job_id)
        video_id = ""
        note_created = False
        try:
            tmp.mkdir(parents=True, exist_ok=True)
            platform: dict[str, Any] = {
                "title": "",
                "description": "",
                "author_name": "",
                "stats": {},
                "platform_ident": str(job.get("platform_ident") or ""),
            }
            if kind == "bilibili":
                self._set_stage(job_id, "extracting")
                platform = await self._extract_bilibili(job)
                self._set_stage(job_id, "downloading")
                input_path = await self._download_bilibili(job, platform, tmp)
            elif kind == "qq_video":
                self._set_stage(job_id, "downloading")
                input_path = await self._prepare_qq(job, tmp)
            else:
                raise VideoTaskError("unsupported_url", "source_kind")
            try:
                stat = await asyncio.to_thread(input_path.stat)
            except OSError:
                raise VideoTaskError(
                    "download_failed" if kind == "bilibili" else "video_file_unreadable",
                    "input_missing",
                ) from None
            if stat.st_size <= 0:
                raise VideoTaskError(
                    "download_failed" if kind == "bilibili" else "video_file_unreadable",
                    "input_empty",
                )
            if stat.st_size > int(self.cfg.video_max_source_bytes):
                raise VideoTaskError("too_large", "input_size")
            self._set_stage(job_id, "analyzing")
            analysis = await self._analyze(job, input_path, tmp)
            duration = float(analysis["duration_s"])
            segments, cut = bound_transcript(
                analysis["segments"], int(self.cfg.video_max_transcript_chars)
            )
            transcript_truncated = bool(analysis.get("asr_truncated")) or cut
            transcript_text = "\n".join(str(seg.get("text") or "") for seg in segments)

            note_frames = [
                {
                    "index": frame["index"],
                    "time_s": frame["time_s"],
                    "path": str(frame["src_path"]),
                    "ocr_text": frame["ocr_text"],
                    "ocr_status": frame["ocr_status"],
                }
                for frame in analysis["frames"]
            ]
            platform_metadata = {
                "title": str(platform.get("title") or ""),
                "author": str(platform.get("author_name") or ""),
                "description": str(platform.get("description") or ""),
                "stats": platform.get("stats") if isinstance(platform.get("stats"), dict) else {},
            }
            video_id = self.video_store.new_video_id()
            note_status = "pending"
            note_json = ""
            note_text = ""
            note_model = ""
            note_error = ""
            note_obj: Any = None
            self._set_stage(job_id, "noting")
            generator = self.note_generator or generate_video_note
            try:
                result = await generator(
                    self.context,
                    umo=str(job.get("umo") or ""),
                    segments=segments,
                    frames=note_frames,
                    duration_s=duration,
                    transcript_truncated=transcript_truncated,
                    platform_metadata=platform_metadata,
                    timeout_seconds=float(self.cfg.video_note_timeout_s),
                    max_transcript_chars=int(self.cfg.video_max_transcript_chars),
                )
                note_obj = getattr(result, "note", None)
                note_json = str(getattr(result, "note_json", "") or "")
                note_text = str(getattr(result, "note_text", "") or "")
                note_model = str(getattr(result, "model", "") or "")
                if not isinstance(note_obj, dict) or not note_json:
                    raise VideoNoteError("empty_response")
                note_status = "ready"
            except asyncio.CancelledError:
                raise
            except VideoNoteError as exc:
                note_status = "failed"
                note_error = _safe_hint(exc.code) or "note_failed"
                note_obj = None
                note_json = note_text = note_model = ""
                self._log(
                    "warning",
                    f"[media_memory] video_job job={job_id} stage=noting error={note_error}",
                )
            except Exception as exc:  # noqa: BLE001 - evidence must survive note errors
                note_status = "failed"
                note_error = "note_failed"
                note_obj = None
                note_json = note_text = note_model = ""
                self._log(
                    "warning",
                    f"[media_memory] video_job job={job_id} stage=noting "
                    f"error={note_error} type={type(exc).__name__}",
                )

            visual_by_index: dict[int, str] = {}
            if isinstance(note_obj, dict):
                for item in note_obj.get("visual_notes") or []:
                    if not isinstance(item, dict):
                        continue
                    try:
                        frame_index = int(item.get("frame_index"))
                    except (TypeError, ValueError):
                        continue
                    visual_by_index.setdefault(
                        frame_index, str(item.get("description") or "")
                    )

            self._set_stage(job_id, "finalizing")
            persisted = await self._persist_frames(
                video_id, analysis["frames"], visual_by_index
            )

            derived = (
                f"asr={_safe_hint(analysis.get('asr_engine') or 'unknown', 40)};"
                f"frames={len(persisted)};note_model={_safe_hint(note_model or 'none', 80)};"
                f"pipeline={PIPELINE_VERSION}"
            )
            enqueue_notify = bool(
                note_status == "ready"
                and str(job.get("umo") or "").strip()
                and getattr(self.cfg, "video_auto_notify_enabled", True)
            )
            try:
                self.video_store.create_note(
                    video_id=video_id,
                    job_id=job_id,
                    umo=str(job.get("umo") or ""),
                    source_kind=kind,
                    source_key=str(job.get("source_key") or ""),
                    pipeline_version=str(job.get("pipeline_version") or PIPELINE_VERSION),
                    source_url=str(job.get("source_url") or ""),
                    display_name=str(job.get("display_name") or ""),
                    platform_ident=str(
                        platform.get("platform_ident") or job.get("platform_ident") or ""
                    ),
                    title=str(platform.get("title") or ""),
                    description=str(platform.get("description") or ""),
                    author_name=str(platform.get("author_name") or ""),
                    stats=platform.get("stats") if isinstance(platform.get("stats"), dict) else {},
                    duration_s=duration,
                    width=int(analysis.get("width") or 0),
                    height=int(analysis.get("height") or 0),
                    has_audio=bool(analysis.get("has_audio")),
                    asr_engine=str(analysis.get("asr_engine") or ""),
                    asr_language=str(analysis.get("asr_language") or ""),
                    segments=segments,
                    transcript_text=transcript_text,
                    transcript_truncated=transcript_truncated,
                    speech_detected=int(analysis.get("speech_detected", -1)),
                    frames=persisted,
                    derived_provenance=derived,
                    note_status=note_status,
                    note_json=note_json,
                    note_text=note_text,
                    note_model=note_model,
                    note_error=note_error,
                    created_at=self.clock(),
                    last_used_at=self.clock(),
                    enqueue_notify=enqueue_notify,
                )
                note_created = True
            except (sqlite3.Error, OSError) as exc:
                raise VideoTaskError("internal_error", "note_store_failed") from exc
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            transcript_chars = len(transcript_text)
            self._log(
                "info",
                f"[media_memory] video_job job={job_id} stage=done "
                f"elapsed_ms={elapsed_ms} frames={len(persisted)} "
                f"transcript_chars={transcript_chars} note_status={note_status} "
                f"note_chars={len(note_text)} note_error={note_error or '-'}",
            )
            if enqueue_notify and self.on_note_ready is not None:
                try:
                    self.on_note_ready(job_id)
                except Exception as exc:  # noqa: BLE001 - never fail a ready job
                    self._log(
                        "warning",
                        f"[media_memory] video_notify job={job_id} "
                        f"state=callback_failed type={type(exc).__name__}",
                    )
        except asyncio.CancelledError:
            self._cleanup_temp(job_id, video_id, note_created)
            try:
                self.video_store.update_job(
                    job_id,
                    status="interrupted",
                    error_code="interrupted_by_restart",
                    error_hint="cancelled",
                    finished_at=self.clock(),
                )
            except Exception:  # noqa: BLE001
                pass
            self._log("info", f"[media_memory] video_job job={job_id} stage=cancelled")
            raise
        except VideoTaskError as exc:
            await asyncio.to_thread(self._cleanup_temp, job_id, video_id, note_created)
            try:
                self.video_store.fail_job(
                    job_id, exc.code, error_hint=exc.hint, now=self.clock()
                )
            except Exception:  # noqa: BLE001
                pass
            self._log(
                "warning",
                f"[media_memory] video_job job={job_id} stage=failed "
                f"error={exc.code} hint={exc.hint or '-'} "
                f"elapsed_ms={int((time.perf_counter() - started) * 1000)}",
            )
        except Exception as exc:  # noqa: BLE001 - never raise into a chat event
            await asyncio.to_thread(self._cleanup_temp, job_id, video_id, note_created)
            try:
                self.video_store.fail_job(
                    job_id, "internal_error", error_hint=type(exc).__name__, now=self.clock()
                )
            except Exception:  # noqa: BLE001
                pass
            self._log(
                "warning",
                f"[media_memory] video_job job={job_id} stage=failed "
                f"error=internal_error type={type(exc).__name__}",
            )
        finally:
            await asyncio.to_thread(self._cleanup_temp, job_id, video_id, note_created)

    # ── 8765 extractor ──────────────────────────────────────────────────────

    async def _extract_bilibili(self, job: dict[str, Any]) -> dict[str, Any]:
        source_url = str(job.get("source_url") or "")
        if not source_url:
            raise VideoTaskError("extract_failed", "missing_url")
        payload = {
            "url": source_url,
            "comments": 0,
            "include_media": True,
            "fields": list(_EXTRACT_FIELDS),
        }
        try:
            response = await self.extractor.request_json(
                "POST", "/extract", payload, timeout=self.extract_timeout
            )
        except VideoClientError as exc:
            if exc.code in ("offline", "timeout"):
                raise VideoTaskError("extractor_offline", exc.code) from None
            raise VideoTaskError(
                "extract_failed",
                f"http_{exc.status}" if exc.code == "http" else "bad_json",
            ) from None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VideoTaskError("extractor_offline", type(exc).__name__) from None
        if not isinstance(response, dict) or response.get("ok") is not True:
            error_kind = ""
            if isinstance(response, dict):
                error_kind = str(response.get("error_kind") or response.get("error") or "")
            raise VideoTaskError("extract_failed", error_kind or "not_ok")
        platform = str(response.get("platform") or "").strip().lower()
        kind = str(response.get("kind") or "").strip().lower()
        if platform != "bilibili" or kind != "video":
            raise VideoTaskError("unsupported_url", f"{platform}_{kind}")
        work = response.get("work") if isinstance(response.get("work"), dict) else {}
        media_items = response.get("media") if isinstance(response.get("media"), list) else []
        video_item: dict[str, Any] | None = None
        item_index = 0
        for index, item in enumerate(media_items, 1):
            if isinstance(item, dict) and str(item.get("kind") or "").lower() == "video":
                video_item = item
                item_index = index
                break
        if video_item is None:
            raise VideoTaskError("extract_failed", "no_video_media")
        duration = _to_float(video_item.get("duration"))
        if duration is not None and duration > float(self.cfg.video_max_duration_s) + 1e-6:
            raise VideoTaskError("too_long", "duration")
        author = work.get("author") if isinstance(work.get("author"), dict) else {}
        author_name = str(author.get("name") or "").strip()
        if not author_name and isinstance(work.get("author"), str):
            author_name = str(work.get("author")).strip()
        if not author_name and isinstance(response.get("author"), str):
            author_name = str(response.get("author")).strip()
        title = str(work.get("title") or response.get("title") or "").strip()
        description = str(
            work.get("description") or response.get("description") or ""
        ).strip()
        stats = work.get("stats") if isinstance(work.get("stats"), dict) else {}
        if not stats and isinstance(response.get("stats"), dict):
            stats = response.get("stats")
        ident = str(work.get("ident") or job.get("platform_ident") or "").strip()
        return {
            "title": title[:300],
            "description": description[:4000],
            "author_name": author_name[:200],
            "stats": stats,
            "platform_ident": ident[:80],
            "item_index": item_index,
        }

    async def _download_bilibili(
        self, job: dict[str, Any], platform: dict[str, Any], tmp: Path
    ) -> Path:
        payload = {
            "url": str(job.get("source_url") or ""),
            "output": str(tmp),
            "quality": int(self.cfg.video_quality),
            "items": [int(platform.get("item_index") or 1)],
            "audio_only": False,
        }
        try:
            response = await self.extractor.request_json(
                "POST", "/download", payload, timeout=self.extract_timeout
            )
        except VideoClientError as exc:
            if exc.code in ("offline", "timeout"):
                raise VideoTaskError("extractor_offline", f"download_{exc.code}") from None
            raise VideoTaskError(
                "download_failed",
                f"http_{exc.status}" if exc.code == "http" else "bad_json",
            ) from None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VideoTaskError("download_failed", type(exc).__name__) from None
        if not isinstance(response, dict) or response.get("ok") is not True:
            raise VideoTaskError("download_failed", "not_ok")
        task_id = str(response.get("task_id") or response.get("id") or "").strip()
        if not task_id:
            raise VideoTaskError("download_failed", "no_task_id")
        deadline = time.monotonic() + float(self.download_timeout)
        while True:
            try:
                response = await self.extractor.request_json(
                    "GET",
                    "/tasks/" + quote(task_id[:120], safe=""),
                    timeout=self.task_poll_timeout,
                )
            except VideoClientError as exc:
                if exc.code == "http" and exc.status == 404:
                    raise VideoTaskError("extract_failed", "task_not_found") from None
                if exc.code == "http":
                    raise VideoTaskError("download_failed", f"poll_http_{exc.status}") from None
                raise VideoTaskError("download_failed", f"poll_{exc.code}") from None
            # Real 8765 single-task response is nested:
            #   {"ok": true, "task": {"id": ..., "status": "done", "ok": true, "files": [...]}}
            # Older/flat shape (status/files at top level) is still accepted.
            if not isinstance(response, dict):
                raise VideoTaskError("download_failed", "bad_task_response")
            if isinstance(response.get("task"), dict):
                if response.get("ok") is False:
                    raise VideoTaskError("download_failed", "task_query_not_ok")
                task = response["task"]
            else:
                task = response
            if not isinstance(task, dict):
                raise VideoTaskError("download_failed", "bad_task_response")
            status = str(task.get("status") or "").strip().lower()
            if not status:
                if task.get("ok") is True and task.get("files"):
                    status = "done"
                elif task.get("error"):
                    status = "failed"
            if status in ("done", "completed", "success", "finished"):
                if task.get("ok") is False:
                    raise VideoTaskError("download_failed", "task_not_ok")
                return self._pick_downloaded_video(task, tmp)
            if status in ("failed", "cancelled", "canceled", "error", "timeout"):
                error_kind = str(task.get("error_kind") or task.get("error") or "")
                raise VideoTaskError("download_failed", f"task_{status}" + error_kind)
            if time.monotonic() >= deadline:
                raise VideoTaskError("download_timeout", "poll_timeout")
            await asyncio.sleep(float(self.poll_interval))

    def _pick_downloaded_video(self, task: dict[str, Any], tmp: Path) -> Path:
        files = task.get("files") if isinstance(task.get("files"), list) else []
        try:
            root = tmp.resolve()
        except OSError:
            raise VideoTaskError("download_failed", "tmp_missing") from None
        for entry in files:
            raw = ""
            if isinstance(entry, str):
                raw = entry.strip()
            elif isinstance(entry, dict):
                for key in ("path", "file", "name", "output"):
                    value = entry.get(key)
                    if isinstance(value, str) and value.strip():
                        raw = value.strip()
                        break
            if not raw:
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = tmp / raw
            try:
                resolved = candidate.resolve()
                resolved.relative_to(root)
            except (ValueError, OSError):
                continue
            if not resolved.is_file() or not is_video_extension(resolved):
                continue
            try:
                size = resolved.stat().st_size
            except OSError:
                continue
            if size <= 0:
                continue
            if size > int(self.cfg.video_max_source_bytes):
                raise VideoTaskError("too_large", "file_size")
            return resolved
        raise VideoTaskError("download_failed", "no_video_file")

    # ── QQ attachment ───────────────────────────────────────────────────────

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    async def _prepare_qq(self, job: dict[str, Any], tmp: Path) -> Path:
        raw_path = str(job.get("source_url") or "")
        source = Path(raw_path)
        if not raw_path or not source.is_absolute():
            raise VideoTaskError("video_file_unreadable", "not_absolute")
        try:
            stat = await asyncio.to_thread(source.stat)
            if not source.is_file():
                raise OSError("not_file")
        except OSError:
            raise VideoTaskError("video_file_unreadable", "missing") from None
        if stat.st_size <= 0:
            raise VideoTaskError("video_file_unreadable", "empty")
        if stat.st_size > int(self.cfg.video_max_source_bytes):
            raise VideoTaskError("too_large", "file_size")
        target = tmp / ("source" + safe_video_extension(source.name))
        # watch_video copies QQ attachments into this job's tmp dir before
        # submit. That staged file IS the expected target: copying it onto
        # itself raises SameFileError, so skip the copy and just re-verify it.
        try:
            already_staged = source.resolve() == target.resolve()
        except OSError:
            already_staged = False
        if not already_staged:
            try:
                await asyncio.to_thread(shutil.copyfile, source, target)
            except (OSError, shutil.Error):
                raise VideoTaskError("video_file_unreadable", "copy_failed") from None
        try:
            final_size = await asyncio.to_thread(lambda: target.stat().st_size)
        except OSError:
            raise VideoTaskError("video_file_unreadable", "copy_failed") from None
        if final_size <= 0:
            raise VideoTaskError("video_file_unreadable", "copy_empty")
        if final_size > int(self.cfg.video_max_source_bytes):
            raise VideoTaskError("too_large", "file_size")
        source_key = str(job.get("source_key") or "")
        expected_sha = source_key[7:].lower() if source_key.startswith("sha256:") else ""
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise VideoTaskError("video_file_unreadable", "hash_unavailable")
        try:
            actual_sha = await asyncio.to_thread(self._sha256_file, target)
        except OSError:
            raise VideoTaskError("video_file_unreadable", "hash_failed") from None
        if actual_sha != expected_sha:
            raise VideoTaskError("video_file_unreadable", "hash_mismatch")
        return target

    # ── 8770 local media service ────────────────────────────────────────────

    async def _analyze(
        self, job: dict[str, Any], input_path: Path, tmp: Path
    ) -> dict[str, Any]:
        try:
            health = await self.media.request_json(
                "GET", "/health", timeout=self.health_timeout
            )
        except VideoClientError as exc:
            raise VideoTaskError("service_offline", f"health_{exc.code}") from None
        if isinstance(health, dict):
            if health.get("ok") is False or health.get("ready") is False:
                raise VideoTaskError("service_offline", "health_not_ok")
            modules = health.get("modules")
            if isinstance(modules, dict) and isinstance(modules.get("video"), dict):
                if modules["video"].get("ready") is False:
                    raise VideoTaskError("service_offline", "video_not_ready")

        output_dir = tmp / "frames"
        payload = {
            "run_id": str(job.get("job_id") or ""),
            "input_path": str(input_path),
            "output_dir": str(output_dir),
            "max_duration_s": int(self.cfg.video_max_duration_s),
            "max_frames": int(self.cfg.video_max_frames),
            "frame_max_width": int(self.cfg.video_frame_max_width),
            "frame_quality": 4,
            "asr": {"language": "zh"},
        }
        try:
            response = await self.media.request_json(
                "POST",
                "/v1/video/analyze",
                payload,
                timeout=self.analyze_timeout,
            )
        except VideoClientError as exc:
            code, hint = _analyze_error(exc)
            raise VideoTaskError(code, hint) from None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VideoTaskError("service_offline", type(exc).__name__) from None
        if not isinstance(response, dict) or response.get("ok") is not True:
            error = ""
            if isinstance(response, dict):
                error = str(response.get("error") or "").strip().lower()
            mapping = {
                "asr_failed": "asr_failed",
                "frame_extract_failed": "frame_failed",
                "duration_exceeded": "duration_exceeded",
                "file_too_large": "too_large",
                "unsupported_media": "no_video_stream",
            }
            raise VideoTaskError(
                mapping.get(error, "bad_service_response"), error or "not_ok"
            )
        return self._parse_analysis_response(response, output_dir)

    def _parse_analysis_response(
        self, response: dict[str, Any], output_dir: Path
    ) -> dict[str, Any]:
        media = response.get("media")
        asr = response.get("asr")
        frames = response.get("frames")
        if not isinstance(media, dict) or not isinstance(asr, dict) or not isinstance(frames, list):
            raise VideoTaskError("bad_service_response", "sections")
        duration = _to_float(media.get("duration_s"))
        if duration is None or duration <= 0:
            raise VideoTaskError("bad_service_response", "duration")
        if duration > float(self.cfg.video_max_duration_s) + 0.5:
            raise VideoTaskError("duration_exceeded", "duration")
        segments_raw = asr.get("segments")
        if not isinstance(segments_raw, list):
            raise VideoTaskError("bad_service_response", "segments")
        segments: list[dict[str, Any]] = []
        for item in segments_raw:
            if not isinstance(item, dict):
                continue
            start = _to_float(item.get("start"))
            end = _to_float(item.get("end"))
            text = item.get("text")
            if start is None or end is None or not isinstance(text, str):
                continue
            collapsed = " ".join(text.split())
            if not collapsed:
                continue
            segments.append(
                {
                    "start": max(0.0, round(start, 3)),
                    "end": max(0.0, round(end, 3)),
                    "text": collapsed,
                }
            )
        segments.sort(key=lambda seg: (seg["start"], seg["end"]))
        speech = asr.get("speech_detected")
        if speech is None:
            speech = bool(segments)
        try:
            out_root = output_dir.resolve()
        except OSError:
            raise VideoTaskError("bad_service_response", "output_dir") from None
        parsed_frames: list[dict[str, Any]] = []
        for position, item in enumerate(frames):
            if not isinstance(item, dict):
                raise VideoTaskError("bad_service_response", "frame_item")
            name = str(item.get("file") or "").strip()
            if not name or Path(name).name != name or name in (".", ".."):
                raise VideoTaskError("bad_service_response", "frame_name")
            candidate = output_dir / name
            try:
                resolved = candidate.resolve()
                resolved.relative_to(out_root)
            except (ValueError, OSError):
                raise VideoTaskError("bad_service_response", "frame_path") from None
            if not resolved.is_file():
                raise VideoTaskError("frame_failed", "frame_missing")
            time_s = _to_float(item.get("time_s"))
            if time_s is None or time_s < -0.01 or time_s > duration + 1.0:
                raise VideoTaskError("bad_service_response", "frame_time")
            ocr_text = str(item.get("ocr_text") or "")
            if len(ocr_text) > 8000:
                ocr_text = ocr_text[:8000] + "…"
            parsed_frames.append(
                {
                    "index": position + 1,
                    "time_s": max(0.0, float(time_s)),
                    "src_path": resolved,
                    "file_name": name,
                    "width": _to_int(item.get("width"), 0),
                    "height": _to_int(item.get("height"), 0),
                    "ocr_text": ocr_text,
                    "ocr_status": str(
                        item.get("ocr_status") or ("ready" if ocr_text else "empty")
                    )[:20],
                    "ocr_error": str(item.get("ocr_error") or "")[:80],
                }
            )
        if not parsed_frames:
            raise VideoTaskError("frame_failed", "no_frames")
        parsed_frames.sort(key=lambda frame: (frame["time_s"], frame["file_name"]))
        try:
            max_frames = max(1, min(8, int(self.cfg.video_max_frames)))
        except (TypeError, ValueError):
            max_frames = 8
        parsed_frames = parsed_frames[:max_frames]
        for index, frame in enumerate(parsed_frames, 1):
            frame["index"] = index
        return {
            "duration_s": duration,
            "width": _to_int(media.get("width"), 0),
            "height": _to_int(media.get("height"), 0),
            "has_audio": bool(media.get("has_audio")),
            "segments": segments,
            "speech_detected": 1 if bool(speech) else 0,
            "asr_engine": str(asr.get("engine") or "")[:80],
            "asr_language": str(asr.get("language") or "")[:20],
            "asr_truncated": bool(asr.get("truncated")),
            "frames": parsed_frames,
        }

    async def _persist_frames(
        self,
        video_id: str,
        frames: list[dict[str, Any]],
        visual_by_index: dict[int, str],
    ) -> list[dict[str, Any]]:
        frames_dir = self.video_store.video_dir / video_id / "frames"
        persisted: list[dict[str, Any]] = []
        try:
            await asyncio.to_thread(frames_dir.mkdir, parents=True, exist_ok=True)
            for frame in frames:
                name = f"frame_{frame['index']:02d}_{frame['time_s']:.2f}s.jpg"
                target = frames_dir / name
                await asyncio.to_thread(shutil.copyfile, frame["src_path"], target)
                size = target.stat().st_size
                if size <= 0:
                    raise OSError("empty_frame")
                persisted.append(
                    {
                        "index": int(frame["index"]),
                        "time_s": float(frame["time_s"]),
                        "rel_path": f"video/{video_id}/frames/{name}",
                        "width": int(frame.get("width") or 0),
                        "height": int(frame.get("height") or 0),
                        "bytes": int(size),
                        "ocr_text": str(frame.get("ocr_text") or ""),
                        "ocr_status": str(frame.get("ocr_status") or ""),
                        "ocr_error": str(frame.get("ocr_error") or ""),
                        "visual_description": str(visual_by_index.get(frame["index"]) or ""),
                    }
                )
        except (OSError, shutil.Error) as exc:
            raise VideoTaskError("frame_failed", "persist_failed") from exc
        return persisted
