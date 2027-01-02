"""UMO-scoped video jobs/notes on the same SQLite database as images.

The idempotent v3/v4 DDL lives in ``store.py`` (``VIDEO_SCHEMA_SQL``) and is
executed by ``MediaStore._create_schema`` so a plain ``MediaStore`` opening an
older database migrates it without touching the image tables; keeping the SQL
there lets store.py be loaded standalone by file path. Both migrations are
additive only: no image/video rows, files or captions are rewritten.

``VideoStore`` shares the ``MediaStore`` connection/lock and never checks the
schema version itself: ``MediaStore`` is the fail-closed version gate. Note
retention (``retention_days``) and old-job retention are global, while the
``max_notes``/``max_notes_bytes`` quotas are enforced per UMO by ``prune``
(each UMO's least-recently-used notes are evicted; other UMOs are never
evicted to make room). There is no video pinning.

Files live under ``data_dir/video/<video_id>/frames/`` (persistent, <=8 JPEGs)
and ``data_dir/video_tmp/<job_id>/`` (temporary). Deletion helpers only touch
paths resolved inside those two roots.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from .store import VIDEO_SCHEMA_SQL

logger = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_JOB_UPDATE_FIELDS = {
    "status",
    "stage",
    "error_code",
    "error_hint",
    "note_id",
    "started_at",
    "finished_at",
    "display_name",
    "platform_ident",
    "requested_message_id",
    "requested_sender_id",
    "source_url",
}
_NOTE_STATUSES = ("pending", "ready", "failed")

def ensure_video_schema(db: sqlite3.Connection) -> None:
    """Create the v3/v4 video tables/indexes if missing (pure idempotent DDL).

    DDL is defined in ``store.py`` so ``MediaStore._create_schema`` can use it
    even when store.py is loaded standalone without the plugin package.

    This helper is **not** a schema-version gate: it neither reads nor writes
    ``meta.schema_version``. Callers must only use a connection that has
    already passed ``MediaStore``'s version check.
    """
    db.executescript(VIDEO_SCHEMA_SQL)


def _json_text(value: Any, default: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return json.dumps(default, ensure_ascii=False)
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(default, ensure_ascii=False)


def _safe_hint(value: Any, limit: int = 80) -> str:
    text = re.sub(r"[^A-Za-z0-9_.:-]", "", str(value or ""))
    return text[:limit]


class VideoStore:
    """Video-specific SQL/file operations sharing a ``MediaStore`` connection."""

    def __init__(self, store: Any) -> None:
        self._store = store
        self._db: sqlite3.Connection = store._db
        self._lock = store._lock
        self.data_dir = Path(store.data_dir)
        self.video_dir = self.data_dir / "video"
        self.tmp_dir = self.data_dir / "video_tmp"
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    # ── ids / paths ──────────────────────────────────────────────────────────

    @staticmethod
    def new_job_id() -> str:
        return "job_" + secrets.token_hex(8)

    @staticmethod
    def new_video_id() -> str:
        return "vid_" + secrets.token_hex(8)

    def job_tmp_dir(self, job_id: str) -> Path:
        job_id = str(job_id or "")
        if not _ID_RE.fullmatch(job_id):
            raise ValueError("invalid_job_id")
        return self.tmp_dir / job_id

    def _remove_video_dir(self, video_id: str) -> None:
        video_id = str(video_id or "")
        if not _ID_RE.fullmatch(video_id):
            return
        root = self.video_dir.resolve()
        target = (root / video_id).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return
        if target == root:
            return
        try:
            if target.is_symlink() or target.is_file():
                target.unlink(missing_ok=True)
            elif target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass

    def clear_job_tmp(self, job_id: str) -> bool:
        job_id = str(job_id or "")
        if not _ID_RE.fullmatch(job_id):
            return False
        target = self.job_tmp_dir(job_id)
        try:
            target.parent.resolve().relative_to(self.tmp_dir.resolve())
        except ValueError:
            return False
        try:
            if target.is_symlink() or target.is_file():
                target.unlink(missing_ok=True)
            elif target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                return False
            return True
        except OSError:
            return False

    def clear_video_tmp(self) -> int:
        """Remove every child of ``video_tmp`` (the root itself is kept)."""
        removed = 0
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            children = list(self.tmp_dir.iterdir())
        except OSError:
            return 0
        for child in children:
            try:
                if child.is_symlink() or child.is_file():
                    child.unlink(missing_ok=True)
                elif child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                removed += 1
            except OSError:
                continue
        return removed

    # ── jobs ────────────────────────────────────────────────────────────────

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        if not job_id:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM video_jobs WHERE job_id = ?", (str(job_id),)
            ).fetchone()
            return dict(row) if row is not None else None

    def latest_job(self, umo: str) -> dict[str, Any] | None:
        if not umo:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM video_jobs WHERE umo = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (umo,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_jobs(self, umo: str = "") -> list[dict[str, Any]]:
        with self._lock:
            if umo:
                rows = self._db.execute(
                    "SELECT * FROM video_jobs WHERE umo = ? "
                    "ORDER BY created_at DESC, rowid DESC",
                    (umo,),
                )
            else:
                rows = self._db.execute(
                    "SELECT * FROM video_jobs ORDER BY created_at DESC, rowid DESC"
                )
            return [dict(row) for row in rows]

    def create_job(
        self,
        *,
        umo: str,
        source_kind: str,
        source_key: str,
        pipeline_version: str,
        source_url: str = "",
        display_name: str = "",
        platform_ident: str = "",
        requested_message_id: str = "",
        requested_sender_id: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        moment = time.time() if now is None else float(now)
        job_id = self.new_job_id()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO video_jobs (
                    job_id, umo, source_kind, source_key, source_url, display_name,
                    platform_ident, pipeline_version, status, stage, created_at,
                    updated_at, requested_message_id, requested_sender_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?, ?)
                """,
                (
                    job_id,
                    str(umo),
                    str(source_kind),
                    str(source_key),
                    str(source_url or ""),
                    str(display_name or ""),
                    str(platform_ident or ""),
                    str(pipeline_version),
                    moment,
                    moment,
                    str(requested_message_id or ""),
                    str(requested_sender_id or ""),
                ),
            )
            self._db.commit()
        job = self.get_job(job_id)
        assert job is not None
        return job

    def enqueue_or_reuse(
        self,
        *,
        umo: str,
        source_kind: str,
        source_key: str,
        pipeline_version: str,
        source_url: str = "",
        display_name: str = "",
        platform_ident: str = "",
        requested_message_id: str = "",
        requested_sender_id: str = "",
        per_hour: int = 3,
        per_day: int = 10,
        queue_max: int = 10,
        reuse_failure_window_s: float = 60.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Atomically reuse an existing job/note, enforce limits, or create one.

        Returns ``{"action": ..., "job": ..., "note": ...}`` where action is
        ``reuse_note`` (completed note touched) | ``reuse_job`` (queued/running)
        | ``recent_failure`` (failed/interrupted finished within the window) |
        ``rate_limited`` (``limit`` = hour|day) | ``queue_full`` | ``created``.
        Only a created job is counted against the per-UMO rate limits.
        """
        moment = time.time() if now is None else float(now)
        with self._lock:
            rows = [
                dict(row)
                for row in self._db.execute(
                    "SELECT * FROM video_jobs WHERE umo = ? AND source_key = ? "
                    "AND pipeline_version = ? "
                    "ORDER BY created_at DESC, rowid DESC",
                    (str(umo), str(source_key), str(pipeline_version)),
                )
            ]
            # 1) A completed, recallable note for the same source always wins.
            for job in rows:
                if job.get("status") != "ready" or not job.get("note_id"):
                    continue
                note_row = self._db.execute(
                    "SELECT * FROM video_notes WHERE umo = ? AND video_id = ?",
                    (str(umo), str(job["note_id"])),
                ).fetchone()
                if note_row is None:
                    continue
                self._db.execute(
                    "UPDATE video_notes SET last_used_at = ? "
                    "WHERE umo = ? AND video_id = ?",
                    (moment, str(umo), str(job["note_id"])),
                )
                self._db.commit()
                fresh = self._db.execute(
                    "SELECT * FROM video_notes WHERE umo = ? AND video_id = ?",
                    (str(umo), str(job["note_id"])),
                ).fetchone()
                return {
                    "action": "reuse_note",
                    "job": job,
                    "note": dict(fresh) if fresh is not None else dict(note_row),
                }
            # 1b) AUD-031: Fallback directly to video_notes when older video_jobs
            # rows were pruned by created_at while the note is still active by last_used_at.
            direct_note = self._db.execute(
                "SELECT * FROM video_notes WHERE umo = ? AND source_key = ? "
                "AND pipeline_version = ? "
                "ORDER BY last_used_at DESC, created_at DESC, rowid DESC LIMIT 1",
                (str(umo), str(source_key), str(pipeline_version)),
            ).fetchone()
            if direct_note is not None:
                vid = str(direct_note["video_id"])
                self._db.execute(
                    "UPDATE video_notes SET last_used_at = ? "
                    "WHERE umo = ? AND video_id = ?",
                    (moment, str(umo), vid),
                )
                self._db.commit()
                fresh = self._db.execute(
                    "SELECT * FROM video_notes WHERE umo = ? AND video_id = ?",
                    (str(umo), vid),
                ).fetchone()
                return {
                    "action": "reuse_note",
                    "job": None,
                    "note": dict(fresh) if fresh is not None else dict(direct_note),
                }
            # 2) An in-flight identical request reuses the same job.
            for job in rows:
                if job.get("status") in ("queued", "running"):
                    return {"action": "reuse_job", "job": job, "note": None}
            # 3) Recent failure/interruption is reported instead of re-running.
            if rows:
                latest = rows[0]
                finished = latest.get("finished_at")
                if (
                    latest.get("status") in ("failed", "interrupted")
                    and finished is not None
                    and moment - float(finished) <= float(reuse_failure_window_s)
                ):
                    return {"action": "recent_failure", "job": latest, "note": None}
            # 4) Rate limits only count newly created jobs (persisted rows).
            if per_hour:
                hour_count = self._db.execute(
                    "SELECT COUNT(*) AS n FROM video_jobs "
                    "WHERE umo = ? AND created_at >= ?",
                    (str(umo), moment - 3600.0),
                ).fetchone()["n"]
                if int(hour_count) >= int(per_hour):
                    return {
                        "action": "rate_limited",
                        "limit": "hour",
                        "job": None,
                        "note": None,
                    }
            if per_day:
                day_count = self._db.execute(
                    "SELECT COUNT(*) AS n FROM video_jobs "
                    "WHERE umo = ? AND created_at >= ?",
                    (str(umo), moment - 86400.0),
                ).fetchone()["n"]
                if int(day_count) >= int(per_day):
                    return {
                        "action": "rate_limited",
                        "limit": "day",
                        "job": None,
                        "note": None,
                    }
            if queue_max:
                queued = self._db.execute(
                    "SELECT COUNT(*) AS n FROM video_jobs WHERE status = 'queued'"
                ).fetchone()["n"]
                if int(queued) >= int(queue_max):
                    return {
                        "action": "queue_full",
                        "job": None,
                        "note": None,
                    }
            job = self.create_job(
                umo=umo,
                source_kind=source_kind,
                source_key=source_key,
                source_url=source_url,
                display_name=display_name,
                platform_ident=platform_ident,
                pipeline_version=pipeline_version,
                requested_message_id=requested_message_id,
                requested_sender_id=requested_sender_id,
                now=moment,
            )
            return {"action": "created", "job": job, "note": None}

    def update_job(
        self, job_id: str, *, now: float | None = None, **fields: Any
    ) -> dict[str, Any] | None:
        moment = time.time() if now is None else float(now)
        unknown = set(fields) - _JOB_UPDATE_FIELDS
        if unknown:
            raise ValueError("job_field_invalid")
        with self._lock:
            exists = self._db.execute(
                "SELECT job_id FROM video_jobs WHERE job_id = ?", (str(job_id),)
            ).fetchone()
            if exists is None:
                return None
            assignments = ["updated_at = ?"]
            values: list[Any] = [moment]
            for name, value in fields.items():
                assignments.append(f"{name} = ?")
                values.append(value)
            values.append(str(job_id))
            self._db.execute(
                f"UPDATE video_jobs SET {', '.join(assignments)} WHERE job_id = ?",
                values,
            )
            self._db.commit()
        return self.get_job(job_id)

    def mark_running(
        self, job_id: str, *, stage: str = "running", now: float | None = None
    ) -> bool:
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_jobs SET status = 'running', stage = ?, "
                "started_at = COALESCE(started_at, ?), updated_at = ? "
                "WHERE job_id = ? AND status = 'queued'",
                (str(stage), moment, moment, str(job_id)),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def set_stage(
        self, job_id: str, stage: str, *, now: float | None = None
    ) -> bool:
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_jobs SET stage = ?, updated_at = ? WHERE job_id = ?",
                (str(stage), moment, str(job_id)),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def fail_job(
        self,
        job_id: str,
        error_code: str,
        *,
        error_hint: str = "",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        moment = time.time() if now is None else float(now)
        with self._lock:
            self._db.execute(
                "UPDATE video_jobs SET status = 'failed', error_code = ?, "
                "error_hint = ?, finished_at = ?, updated_at = ? WHERE job_id = ?",
                (
                    str(error_code or "internal_error")[:80],
                    _safe_hint(error_hint),
                    moment,
                    moment,
                    str(job_id),
                ),
            )
            self._db.commit()
        return self.get_job(job_id)

    def recover_interrupted(self, *, now: float | None = None) -> int:
        """Mark queued/running jobs interrupted after a restart; never re-run."""
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_jobs SET status = 'interrupted', "
                "error_code = 'interrupted_by_restart', error_hint = '', "
                "finished_at = ?, updated_at = ? "
                "WHERE status IN ('queued', 'running')",
                (moment, moment),
            )
            self._db.commit()
            return int(cursor.rowcount or 0)

    # ── notes ───────────────────────────────────────────────────────────────

    def get_note(
        self,
        umo: str,
        video_id: str,
        *,
        touch: bool = False,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        if not umo or not video_id:
            return None
        moment = time.time() if now is None else float(now)
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM video_notes WHERE umo = ? AND video_id = ?",
                (str(umo), str(video_id)),
            ).fetchone()
            if row is None:
                return None
            if touch:
                self._db.execute(
                    "UPDATE video_notes SET last_used_at = ? "
                    "WHERE umo = ? AND video_id = ?",
                    (moment, str(umo), str(video_id)),
                )
                self._db.commit()
                row = self._db.execute(
                    "SELECT * FROM video_notes WHERE umo = ? AND video_id = ?",
                    (str(umo), str(video_id)),
                ).fetchone()
            return dict(row) if row is not None else None

    def touch_note(
        self, umo: str, video_id: str, *, now: float | None = None
    ) -> bool:
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_notes SET last_used_at = ? "
                "WHERE umo = ? AND video_id = ?",
                (moment, str(umo), str(video_id)),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def latest_note(self, umo: str) -> dict[str, Any] | None:
        if not umo:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM video_notes WHERE umo = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (str(umo),),
            ).fetchone()
            return dict(row) if row is not None else None

    def search_notes(
        self, umo: str, query: str, *, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Keyword search: whitespace terms are AND substrings (case-insensitive).

        Searches title/description/author, flattened note text, transcript text
        and the frame OCR + visual-description text. Not relevance ranked:
        newest created first. Empty query returns no rows.
        """
        if not umo:
            return []
        terms = [part.strip().lower() for part in str(query or "").split() if part.strip()]
        if not terms:
            return []
        clauses: list[str] = []
        args: list[Any] = [str(umo)]
        columns = (
            "title",
            "description",
            "author_name",
            "note_text",
            "transcript_text",
            "frames_text",
        )
        for term in terms[:8]:
            clause = "(" + " OR ".join(f"instr(lower({column}), ?) > 0" for column in columns) + ")"
            clauses.append(clause)
            args.extend([term] * len(columns))
        args.append(max(1, min(10, int(limit))))
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM video_notes WHERE umo = ? AND "
                + " AND ".join(clauses)
                + " ORDER BY created_at DESC, rowid DESC LIMIT ?",
                args,
            )
            return [dict(row) for row in rows]

    def create_note(
        self,
        *,
        video_id: str,
        job_id: str,
        umo: str,
        source_kind: str,
        source_key: str,
        pipeline_version: str,
        source_url: str = "",
        display_name: str = "",
        platform_ident: str = "",
        title: str = "",
        description: str = "",
        author_name: str = "",
        stats: Any = None,
        extra_meta: Any = None,
        duration_s: float = 0.0,
        width: int = 0,
        height: int = 0,
        has_audio: bool = False,
        asr_engine: str = "",
        asr_language: str = "",
        segments: Any = None,
        transcript_text: str | None = None,
        transcript_truncated: bool = False,
        speech_detected: int = -1,
        frames: Any = None,
        frames_text: str | None = None,
        platform_provenance: str = "platform_metadata",
        derived_provenance: str = "",
        note_status: str = "pending",
        note_json: str = "",
        note_text: str = "",
        note_model: str = "",
        note_error: str = "",
        created_at: float | None = None,
        last_used_at: float | None = None,
        enqueue_notify: bool = False,
    ) -> dict[str, Any]:
        """Insert the evidence note and mark its job ready in one transaction.

        ``enqueue_notify`` is set by the worker only for a ready note when
        automatic notification is enabled; the outbox row then commits or
        rolls back together with the note/job update.
        """
        if note_status not in _NOTE_STATUSES:
            raise ValueError("note_status_invalid")
        moment = time.time() if created_at is None else float(created_at)
        used = moment if last_used_at is None else float(last_used_at)
        segments_list = segments if isinstance(segments, list) else []
        frames_list = frames if isinstance(frames, list) else []
        if transcript_text is None:
            transcript_text = "\n".join(
                str(item.get("text") or "")
                for item in segments_list
                if isinstance(item, dict)
            )
        if frames_text is None:
            frames_text = "\n".join(
                (
                    str(item.get("ocr_text") or "")
                    + "\n"
                    + str(item.get("visual_description") or "")
                )
                for item in frames_list
                if isinstance(item, dict)
            )
        updated_at = moment if note_status in ("ready", "failed") else None
        values = (
            str(video_id),
            str(job_id),
            str(umo),
            str(source_kind),
            str(source_key),
            str(pipeline_version),
            str(source_url or ""),
            str(display_name or ""),
            str(platform_ident or ""),
            str(title or ""),
            str(description or ""),
            str(author_name or ""),
            _json_text(stats, {}),
            _json_text(extra_meta, {}),
            float(duration_s or 0.0),
            int(width or 0),
            int(height or 0),
            1 if has_audio else 0,
            str(asr_engine or ""),
            str(asr_language or ""),
            _json_text(segments_list, []),
            str(transcript_text),
            1 if transcript_truncated else 0,
            int(speech_detected if speech_detected in (-1, 0, 1) else -1),
            _json_text(frames_list, []),
            str(frames_text),
            str(platform_provenance or "platform_metadata"),
            str(derived_provenance or ""),
            str(note_status),
            str(note_json or ""),
            str(note_text or ""),
            str(note_model or ""),
            str(note_error or "")[:200],
            updated_at,
            moment,
            used,
        )
        with self._lock:
            try:
                self._db.execute(
                    """
                    INSERT INTO video_notes (
                        video_id, job_id, umo, source_kind, source_key,
                        pipeline_version, source_url, display_name, platform_ident,
                        title, description, author_name, stats_json, extra_meta_json,
                        duration_s, width, height, has_audio, asr_engine, asr_language,
                        transcript_json, transcript_text, transcript_truncated,
                        speech_detected, frames_json, frames_text, platform_provenance,
                        derived_provenance, note_status, note_json, note_text,
                        note_model, note_error, note_updated_at, created_at, last_used_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    values,
                )
                job_cursor = self._db.execute(
                    "UPDATE video_jobs SET status = 'ready', stage = 'done', "
                    "note_id = ?, error_code = '', error_hint = '', "
                    "finished_at = ?, updated_at = ? WHERE job_id = ? AND umo = ?",
                    (str(video_id), moment, moment, str(job_id), str(umo)),
                )
                if (
                    enqueue_notify
                    and int(job_cursor.rowcount or 0) > 0
                    and note_status == "ready"
                    and str(umo).strip()
                    and str(video_id).strip()
                ):
                    self._db.execute(
                        "INSERT INTO video_notifications "
                        "(job_id, umo, video_id, state, reason, created_at, updated_at) "
                        "VALUES (?, ?, ?, 'pending', '', ?, ?)",
                        (str(job_id), str(umo), str(video_id), moment, moment),
                    )
                self._db.commit()
            except sqlite3.Error:
                self._db.rollback()
                raise
        note = self.get_note(str(umo), str(video_id))
        assert note is not None
        return note

    # ── notifications (v0.7.0 outbox) ───────────────────────────────────────

    def get_notification(self, job_id: str) -> dict[str, Any] | None:
        if not str(job_id or ""):
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM video_notifications WHERE job_id = ?", (str(job_id),)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_notifications(self, state: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if state is None:
                rows = self._db.execute(
                    "SELECT * FROM video_notifications ORDER BY created_at, job_id"
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT * FROM video_notifications WHERE state = ? "
                    "ORDER BY created_at, job_id",
                    (str(state),),
                ).fetchall()
            return [dict(row) for row in rows]

    def claim_notification(self, job_id: str, *, now: float | None = None) -> bool:
        """Atomically move one pending notification to enqueued (single winner)."""
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_notifications SET state = 'enqueued', updated_at = ? "
                "WHERE job_id = ? AND state = 'pending'",
                (moment, str(job_id)),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def mark_notification_failed(
        self, job_id: str, reason: str = "", *, now: float | None = None
    ) -> bool:
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_notifications SET state = 'failed', reason = ?, "
                "updated_at = ? WHERE job_id = ? AND state = 'enqueued'",
                (str(reason or "")[:160], moment, str(job_id)),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def suppress_pending_notification(
        self, umo: str, video_id: str, reason: str = "", *, now: float | None = None
    ) -> int:
        """Suppress a not-yet-claimed notification for one already-answered note."""
        if not str(umo or "") or not str(video_id or ""):
            return 0
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_notifications SET state = 'suppressed', reason = ?, "
                "updated_at = ? WHERE umo = ? AND video_id = ? AND state = 'pending'",
                (str(reason or "")[:160], moment, str(umo), str(video_id)),
            )
            self._db.commit()
            return int(cursor.rowcount or 0)

    def suppress_pending_notifications(
        self, reason: str = "restart", *, now: float | None = None
    ) -> int:
        """Mark leftover pending notifications from a previous process as lost."""
        moment = time.time() if now is None else float(now)
        with self._lock:
            cursor = self._db.execute(
                "UPDATE video_notifications SET state = 'suppressed', reason = ?, "
                "updated_at = ? WHERE state = 'pending'",
                (str(reason or "")[:160], moment),
            )
            self._db.commit()
            return int(cursor.rowcount or 0)

    # ── cleanup / quota ─────────────────────────────────────────────────────

    def _dir_bytes(self, video_id: str) -> int:
        if not _ID_RE.fullmatch(str(video_id or "")):
            return 0
        target = self.video_dir / str(video_id)
        if target.is_symlink() or not target.is_dir():
            return 0
        total = 0
        for path in target.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
        return total

    def _note_text_bytes(self, row: dict[str, Any]) -> int:
        total = 0
        for column in (
            "note_json",
            "note_text",
            "transcript_json",
            "transcript_text",
            "frames_json",
            "frames_text",
            "title",
            "description",
            "author_name",
        ):
            total += len(str(row.get(column) or "").encode("utf-8"))
        return total

    def _note_bytes_locked(self, row: dict[str, Any]) -> int:
        return self._dir_bytes(str(row.get("video_id") or "")) + self._note_text_bytes(row)

    def _delete_note_sql_locked(self, video_id: str) -> int:
        cursor = self._db.execute(
            "DELETE FROM video_notifications WHERE video_id = ?", (str(video_id),)
        )
        notifications_removed = int(cursor.rowcount or 0)
        self._db.execute("DELETE FROM video_notes WHERE video_id = ?", (str(video_id),))
        return notifications_removed

    def _delete_note_locked(self, video_id: str) -> int:
        notifications_removed = self._delete_note_sql_locked(video_id)
        self._db.commit()
        self._remove_video_dir(video_id)
        return notifications_removed

    def _snapshot_known_video_refs_locked(self) -> tuple[set[str], set[str]]:
        known_ids: set[str] = set()
        known_files: set[str] = set()
        notes = list(
            self._db.execute("SELECT video_id, frames_json FROM video_notes")
        )
        for row in notes:
            video_id = str(row["video_id"])
            if not _ID_RE.fullmatch(video_id):
                continue
            known_ids.add(video_id)
            try:
                frames = json.loads(str(row["frames_json"] or "[]"))
            except (TypeError, ValueError):
                frames = []
            if isinstance(frames, list):
                for frame in frames:
                    if isinstance(frame, dict):
                        rel = str(frame.get("rel_path") or "").replace("\\", "/")
                        if rel:
                            known_files.add(rel)
        return known_ids, known_files

    def prune(
        self,
        *,
        now: float | None = None,
        retention_days: float = 30.0,
        max_notes: int = 200,
        max_notes_bytes: int = 1024 * 1024 * 1024,
        jobs_retention_days: float = 30.0,
    ) -> dict[str, int]:
        """TTL + per-UMO LRU notes (no pinning), old terminal jobs, orphans.

        AUD-063: Filesystem sizing (rglob/stat), directory removal (rmtree) and
        orphan sweeps run outside ``self._lock`` so SQLite reads/writes never
        stall behind disk traversal.
        """
        moment = time.time() if now is None else float(now)
        cutoff = moment - float(retention_days) * 86400.0
        removed = 0
        freed = 0
        jobs_removed = 0
        notifications_removed = 0

        # Phase 1: quick read-only snapshot of video_notes rows under lock.
        with self._lock:
            rows = [
                dict(row)
                for row in self._db.execute(
                    "SELECT * FROM video_notes ORDER BY last_used_at ASC, "
                    "created_at ASC, video_id ASC"
                )
            ]

        # Phase 2: compute directory sizes outside self._lock.
        weights: dict[str, int] = {
            str(row.get("video_id") or ""): self._dir_bytes(str(row.get("video_id") or ""))
            + self._note_text_bytes(row)
            for row in rows
        }

        # Phase 3: compute victims and apply SQLite deletions in one lock acquisition.
        victim_ids: list[str] = []
        with self._lock:
            live_rows = [
                dict(row)
                for row in self._db.execute(
                    "SELECT video_id, umo, last_used_at, created_at FROM video_notes "
                    "ORDER BY last_used_at ASC, created_at ASC, video_id ASC"
                )
            ]
            groups: dict[str, list[tuple[str, int]]] = {}
            for row in live_rows:
                vid = str(row.get("video_id") or "")
                weight = weights.get(vid, 0)
                if float(row.get("last_used_at") or 0.0) < cutoff:
                    freed += weight
                    victim_ids.append(vid)
                    removed += 1
                else:
                    groups.setdefault(str(row.get("umo") or ""), []).append((vid, weight))
            kept_notes = 0
            for group in groups.values():
                total = sum(weight for _vid, weight in group)
                while group and (
                    len(group) > int(max_notes) or total > int(max_notes_bytes)
                ):
                    vid, weight = group.pop(0)
                    total -= weight
                    freed += weight
                    victim_ids.append(vid)
                    removed += 1
                kept_notes += len(group)
            for vid in victim_ids:
                notifications_removed += self._delete_note_sql_locked(vid)
            jobs_cutoff = moment - float(jobs_retention_days) * 86400.0
            cursor = self._db.execute(
                "DELETE FROM video_jobs WHERE status NOT IN ('queued', 'running') "
                "AND created_at < ?",
                (jobs_cutoff,),
            )
            jobs_removed = int(cursor.rowcount or 0)
            cursor = self._db.execute(
                "DELETE FROM video_notifications "
                "WHERE job_id NOT IN (SELECT job_id FROM video_jobs) "
                "OR video_id NOT IN (SELECT video_id FROM video_notes)"
            )
            notifications_removed += int(cursor.rowcount or 0)
            self._db.commit()
            known_ids, known_files = self._snapshot_known_video_refs_locked()

        # Phase 4: remove deleted video dirs and orphan files outside self._lock.
        for vid in victim_ids:
            self._remove_video_dir(vid)
        orphans = self._cleanup_orphans_fs(known_ids, known_files)
        return {
            "notes_removed": removed,
            "freed_bytes": freed,
            "jobs_removed": jobs_removed,
            "notifications_removed": notifications_removed,
            "orphans_removed": orphans,
            "kept_notes": kept_notes,
        }

    def cleanup_orphans(self) -> int:
        with self._lock:
            known_ids, known_files = self._snapshot_known_video_refs_locked()
        return self._cleanup_orphans_fs(known_ids, known_files)

    def _cleanup_orphans_locked(self) -> int:
        known_ids, known_files = self._snapshot_known_video_refs_locked()
        return self._cleanup_orphans_fs(known_ids, known_files)

    def _cleanup_orphans_fs(
        self, known_ids: set[str], known_files: set[str]
    ) -> int:
        root = self.video_dir
        if not root.is_dir():
            return 0
        removed = 0
        try:
            entries = list(root.iterdir())
        except OSError:
            return 0
        if not entries:
            return 0
        if not known_ids:
            file_count = 0
            for entry in entries:
                try:
                    if entry.is_symlink() or entry.is_file():
                        file_count += 1
                    elif entry.is_dir():
                        file_count += sum(
                            1
                            for item in entry.rglob("*")
                            if item.is_file() or item.is_symlink()
                        )
                except OSError:
                    continue
            logger.warning(
                "[media_memory] video orphan cleanup skipped: video_notes table is empty "
                "(0 rows) while video/ still contains %d entry/entries (%d file(s)); "
                "preserving files to prevent data loss on empty/restored DB startup",
                len(entries),
                file_count,
            )
            return 0
        for entry in entries:
            try:
                if entry.is_symlink():
                    entry.unlink(missing_ok=True)
                    removed += 1
                    continue
                if not entry.is_dir():
                    entry.unlink(missing_ok=True)
                    removed += 1
                    continue
                if entry.name not in known_ids or not _ID_RE.fullmatch(entry.name):
                    file_count = sum(1 for item in entry.rglob("*") if item.is_file())
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += max(1, file_count)
                    continue
                # Known note: drop unreferenced files/symlinks, then empty dirs.
                items = sorted(
                    list(entry.rglob("*")), key=lambda p: len(p.parts), reverse=True
                )
                for item in items:
                    if item.is_symlink():
                        item.unlink(missing_ok=True)
                        removed += 1
                        continue
                    if item.is_file():
                        try:
                            rel = item.resolve().relative_to(
                                self.data_dir.resolve()
                            ).as_posix()
                        except (ValueError, OSError):
                            continue
                        if rel not in known_files:
                            item.unlink(missing_ok=True)
                            removed += 1
                directories = [
                    item
                    for item in items
                    if item.is_dir() and not item.is_symlink()
                ]
                directories.sort(key=lambda p: len(p.parts), reverse=True)
                for directory in directories:
                    try:
                        directory.rmdir()
                    except OSError:
                        pass
                try:
                    entry.rmdir()
                except OSError:
                    pass
            except OSError:
                continue
        return removed

    def stats(self, *, now: float | None = None) -> dict[str, int]:
        with self._lock:
            notes = [dict(row) for row in self._db.execute("SELECT * FROM video_notes")]
            jobs = int(
                self._db.execute("SELECT COUNT(*) AS n FROM video_jobs").fetchone()["n"]
            )
        total = sum(self._note_bytes_locked(note) for note in notes)
        return {"notes": len(notes), "bytes": total, "jobs": jobs}
