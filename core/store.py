"""Durable, UMO-scoped image archive on SQLite + immutable files."""

from __future__ import annotations

import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 4
DEFAULT_UMO = "snowluma:GroupMessage:100002122"

_CAPTION_STATUSES = ("ready", "failed", "pending")
_CAPTION_TEXT_MAX_CHARS = 1000
_CAPTION_MODEL_MAX_CHARS = 200
_CAPTION_ERROR_MAX_CHARS = 200

# Schema 3+ video tables. Kept in this module (rather than imported from
# video_store.py) so store.py can still be loaded standalone by file path —
# store_caption_test.py imports this file without loading the plugin package,
# and a relative import here would fail with ImportError in that mode.
VIDEO_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS video_jobs (
    job_id TEXT PRIMARY KEY,
    umo TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_key TEXT NOT NULL,
    source_url TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    platform_ident TEXT NOT NULL DEFAULT '',
    pipeline_version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT 'queued',
    error_code TEXT NOT NULL DEFAULT '',
    error_hint TEXT NOT NULL DEFAULT '',
    requested_message_id TEXT NOT NULL DEFAULT '',
    requested_sender_id TEXT NOT NULL DEFAULT '',
    note_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_video_jobs_umo_key
    ON video_jobs (umo, source_key, pipeline_version, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_video_jobs_umo_created
    ON video_jobs (umo, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_video_jobs_status
    ON video_jobs (status, created_at);

CREATE TABLE IF NOT EXISTS video_notes (
    video_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    umo TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_key TEXT NOT NULL DEFAULT '',
    pipeline_version TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    platform_ident TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    author_name TEXT NOT NULL DEFAULT '',
    stats_json TEXT NOT NULL DEFAULT '{}',
    extra_meta_json TEXT NOT NULL DEFAULT '{}',
    duration_s REAL NOT NULL DEFAULT 0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    has_audio INTEGER NOT NULL DEFAULT 0,
    asr_engine TEXT NOT NULL DEFAULT '',
    asr_language TEXT NOT NULL DEFAULT '',
    transcript_json TEXT NOT NULL DEFAULT '[]',
    transcript_text TEXT NOT NULL DEFAULT '',
    transcript_truncated INTEGER NOT NULL DEFAULT 0,
    speech_detected INTEGER NOT NULL DEFAULT -1,
    frames_json TEXT NOT NULL DEFAULT '[]',
    frames_text TEXT NOT NULL DEFAULT '',
    platform_provenance TEXT NOT NULL DEFAULT 'platform_metadata',
    derived_provenance TEXT NOT NULL DEFAULT '',
    note_status TEXT NOT NULL DEFAULT 'pending',
    note_json TEXT NOT NULL DEFAULT '',
    note_text TEXT NOT NULL DEFAULT '',
    note_model TEXT NOT NULL DEFAULT '',
    note_error TEXT NOT NULL DEFAULT '',
    note_updated_at REAL,
    created_at REAL NOT NULL,
    last_used_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_video_notes_umo_used
    ON video_notes (umo, last_used_at DESC);
CREATE INDEX IF NOT EXISTS idx_video_notes_umo_created
    ON video_notes (umo, created_at DESC);

CREATE TABLE IF NOT EXISTS video_notifications (
    job_id TEXT PRIMARY KEY,
    umo TEXT NOT NULL,
    video_id TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_video_notifications_state
    ON video_notifications (state, updated_at);
CREATE INDEX IF NOT EXISTS idx_video_notifications_umo_video
    ON video_notifications (umo, video_id);
"""


def _clean_caption_text(text: str | None) -> str:
    """Normalize line endings/outer whitespace and bound the stored caption."""
    cleaned = ("" if text is None else str(text))
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(cleaned) > _CAPTION_TEXT_MAX_CHARS:
        cleaned = cleaned[:_CAPTION_TEXT_MAX_CHARS].rstrip()
    return cleaned


def _row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class MediaStore:
    """One writer connection guarded by a re-entrant lock.

    Files are immutable originals under ``archive/``. The database is the
    metadata source of truth; a file without a row is an orphan and may be
    removed after a restart. No cross-UMO deduplication is performed.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        retention_days: float = 30.0,
        max_images: int = 500,
        max_bytes: int = 500 * 1024 * 1024,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.archive_dir = self.data_dir / "archive"
        self.db_path = self.data_dir / "media.sqlite3"
        self.retention_seconds = float(retention_days) * 86400.0
        self.max_images = int(max_images)
        self.max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(
            str(self.db_path), timeout=5.0, check_same_thread=False
        )
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("PRAGMA busy_timeout=5000")
            self._create_schema()
            self._cleanup_orphans_locked()

    def _create_schema(self) -> None:
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS images (
                image_id TEXT PRIMARY KEY,
                umo TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                blob_rel TEXT NOT NULL,
                mime TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                bytes INTEGER NOT NULL,
                source_kind TEXT NOT NULL,
                message_id TEXT NOT NULL DEFAULT '',
                sender_id TEXT NOT NULL DEFAULT '',
                first_seen_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                last_used_at REAL NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                pinned_at REAL,
                user_note TEXT NOT NULL DEFAULT '',
                ocr_text TEXT NOT NULL DEFAULT '',
                ocr_status TEXT NOT NULL DEFAULT 'pending',
                ocr_error TEXT NOT NULL DEFAULT '',
                ocr_engine TEXT NOT NULL DEFAULT '',
                ocr_updated_at REAL,
                caption TEXT NOT NULL DEFAULT '',
                caption_model TEXT NOT NULL DEFAULT '',
                caption_updated_at REAL,
                caption_attempted_at REAL,
                caption_status TEXT NOT NULL DEFAULT 'pending',
                caption_error TEXT NOT NULL DEFAULT '',
                UNIQUE (umo, sha256)
            );
            CREATE INDEX IF NOT EXISTS idx_images_umo_seen
                ON images (umo, last_seen_at DESC);
            CREATE INDEX IF NOT EXISTS idx_images_umo_used
                ON images (umo, last_used_at ASC);
            """
        )
        self._ensure_caption_columns_locked()
        # Schema 2 -> 3 and 3 -> 4 are purely additive: video tables/indexes
        # plus the v0.7.0 video_notifications outbox, no image row/caption/OCR
        # or archive file is touched. The DDL lives in this module's
        # VIDEO_SCHEMA_SQL so standalone loading stays import-safe.
        self._db.executescript(VIDEO_SCHEMA_SQL)
        self._db.execute(
            "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(SCHEMA_VERSION),),
        )
        self._db.commit()

    def _ensure_caption_columns_locked(self) -> None:
        """Add caption-state columns missing from a v1 or early v2 table in place."""
        columns = {
            str(row["name"]) for row in self._db.execute("PRAGMA table_info(images)")
        }
        additions = (
            ("caption_attempted_at", "REAL"),
            ("caption_status", "TEXT NOT NULL DEFAULT 'pending'"),
            ("caption_error", "TEXT NOT NULL DEFAULT ''"),
        )
        for name, definition in additions:
            if name not in columns:
                self._db.execute(f"ALTER TABLE images ADD COLUMN {name} {definition}")

    def _cleanup_orphans_locked(self) -> None:
        known: set[str] = set()
        for row in self._db.execute("SELECT blob_rel FROM images"):
            known.add(str(row["blob_rel"]).replace("\\", "/"))
        for path in self.archive_dir.iterdir():
            if not path.is_file():
                continue
            rel = path.relative_to(self.data_dir).as_posix()
            if path.name.endswith(".tmp") or rel not in known:
                try:
                    path.unlink()
                except OSError:
                    pass

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except sqlite3.Error:
                pass

    def _stats_locked(self) -> tuple[int, int]:
        row = self._db.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS total FROM images"
        ).fetchone()
        return int(row["n"]), int(row["total"])

    def _unlink_rel(self, rel: str) -> None:
        path = (self.data_dir / rel).resolve()
        try:
            path.relative_to(self.archive_dir.resolve())
        except ValueError:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _delete_ids_locked(self, image_ids: list[str]) -> int:
        deleted = 0
        for image_id in image_ids:
            row = self._db.execute(
                "SELECT blob_rel FROM images WHERE image_id = ?", (image_id,)
            ).fetchone()
            if row is None:
                continue
            self._db.execute("DELETE FROM images WHERE image_id = ?", (image_id,))
            self._db.commit()
            self._unlink_rel(str(row["blob_rel"]))
            deleted += 1
        return deleted

    def _oldest_unpinned(self, limit: int = 1) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                "SELECT image_id, blob_rel FROM images WHERE pinned = 0 "
                "ORDER BY last_used_at ASC, last_seen_at ASC, image_id ASC LIMIT ?",
                (limit,),
            )
        )

    def _prune_expired_locked(self, now: float) -> list[str]:
        cutoff = now - self.retention_seconds
        rows = list(
            self._db.execute(
                "SELECT image_id, blob_rel FROM images "
                "WHERE pinned = 0 AND last_seen_at < ?",
                (cutoff,),
            )
        )
        ids = [str(row["image_id"]) for row in rows]
        if ids:
            self._delete_ids_locked(ids)
        return ids

    def _make_room_locked(self, now: float, add_count: int, add_bytes: int) -> bool:
        self._prune_expired_locked(now)
        count, total = self._stats_locked()
        while count + add_count > self.max_images or total + add_bytes > self.max_bytes:
            victims = self._oldest_unpinned(1)
            if not victims:
                return False
            self._delete_ids_locked([str(victims[0]["image_id"])])
            count, total = self._stats_locked()
        return True

    def prune(self, *, now: float | None = None) -> dict[str, int]:
        moment = time.time() if now is None else float(now)
        with self._lock:
            before_n, before_bytes = self._stats_locked()
            self._make_room_locked(moment, 0, 0)
            after_n, after_bytes = self._stats_locked()
            return {
                "removed": before_n - after_n,
                "freed_bytes": before_bytes - after_bytes,
            }

    def get(
        self,
        umo: str,
        image_id: str,
        *,
        touch: bool = False,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        if not umo or not image_id:
            return None
        moment = time.time() if now is None else float(now)
        with self._lock:
            self._make_room_locked(moment, 0, 0)
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return None
            if touch:
                self._db.execute(
                    "UPDATE images SET last_used_at = ? WHERE umo = ? AND image_id = ?",
                    (moment, umo, image_id),
                )
                self._db.commit()
                row = self._db.execute(
                    "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
                ).fetchone()
            return _row_dict(row)

    def latest(self, umo: str, *, now: float | None = None) -> dict[str, Any] | None:
        if not umo:
            return None
        moment = time.time() if now is None else float(now)
        with self._lock:
            self._make_room_locked(moment, 0, 0)
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? ORDER BY last_seen_at DESC, rowid DESC LIMIT 1",
                (umo,),
            ).fetchone()
            return _row_dict(row)

    def search(
        self,
        umo: str,
        query: str,
        *,
        limit: int = 3,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        if not umo:
            return []
        terms = [part.strip().lower() for part in str(query or "").split() if part.strip()]
        if not terms:
            return []
        moment = time.time() if now is None else float(now)
        clauses: list[str] = []
        args: list[Any] = [umo]
        for term in terms[:8]:
            clauses.append(
                "(instr(lower(ocr_text), ?) > 0 OR instr(lower(user_note), ?) > 0 "
                "OR instr(lower(caption), ?) > 0)"
            )
            args.extend((term, term, term))
        args.append(max(1, min(10, int(limit))))
        with self._lock:
            self._make_room_locked(moment, 0, 0)
            rows = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND "
                + " AND ".join(clauses)
                + " ORDER BY pinned DESC, last_used_at DESC, last_seen_at DESC LIMIT ?",
                args,
            )
            return [dict(row) for row in rows]

    def caption_candidates(
        self,
        umo: str,
        *,
        limit: int = 20,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return one UMO's archives that have non-empty saved caption text.

        At most ``limit`` rows are returned (clamped to 1..100). Ordering reuses
        the existing listing order: ``pinned DESC, last_used_at DESC,
        last_seen_at DESC, rowid DESC`` — this is **not relevance ranking**.
        Rows whose caption status is failed/pending but still retain old caption
        text are included; callers must treat captions as fallible observations.
        """
        if not umo:
            return []
        try:
            cap = int(limit)
        except (TypeError, ValueError):
            return []
        if cap <= 0:
            return []
        cap = min(cap, 100)
        moment = time.time() if now is None else float(now)
        with self._lock:
            self._make_room_locked(moment, 0, 0)
            rows = self._db.execute(
                "SELECT * FROM images WHERE umo = ? "
                "AND caption IS NOT NULL AND TRIM(caption) != '' "
                "ORDER BY pinned DESC, last_used_at DESC, last_seen_at DESC, rowid DESC "
                "LIMIT ?",
                (umo, cap),
            ).fetchall()
            return [dict(row) for row in rows]

    def add_archive(
        self,
        *,
        umo: str,
        sha256: str,
        blob: bytes,
        ext: str,
        mime: str,
        width: int,
        height: int,
        source_kind: str,
        message_id: str = "",
        sender_id: str = "",
        now: float | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Insert one triggered static image or refresh the same hash in the same UMO."""
        if not umo:
            return None, "umo_empty"
        if ext not in {"jpg", "png", "webp", "bmp"}:
            return None, "extension_invalid"
        moment = time.time() if now is None else float(now)
        with self._lock:
            existing = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND sha256 = ?", (umo, sha256)
            ).fetchone()
            if existing is not None:
                self._db.execute(
                    "UPDATE images SET last_seen_at = ?, source_kind = ?, message_id = ?, "
                    "sender_id = ?, width = ?, height = ? WHERE umo = ? AND sha256 = ?",
                    (
                        moment,
                        source_kind,
                        str(message_id or ""),
                        str(sender_id or ""),
                        int(width),
                        int(height),
                        umo,
                        sha256,
                    ),
                )
                self._db.commit()
                fresh = self._db.execute(
                    "SELECT * FROM images WHERE umo = ? AND sha256 = ?", (umo, sha256)
                ).fetchone()
                return dict(fresh), "existing"
            if not self._make_room_locked(moment, 1, len(blob)):
                return None, "quota_full"
            image_id = "img_" + secrets.token_hex(8)
            rel = f"archive/{image_id}.{ext}"
            target = self.data_dir / rel
            tmp = target.with_suffix(target.suffix + ".tmp")
            try:
                tmp.write_bytes(blob)
                os.replace(tmp, target)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return None, "archive_write_failed"
            try:
                self._db.execute(
                    """
                    INSERT INTO images (
                        image_id, umo, sha256, blob_rel, mime, width, height, bytes,
                        source_kind, message_id, sender_id, first_seen_at,
                        last_seen_at, last_used_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image_id,
                        umo,
                        sha256,
                        rel,
                        mime,
                        int(width),
                        int(height),
                        len(blob),
                        source_kind,
                        str(message_id or ""),
                        str(sender_id or ""),
                        moment,
                        moment,
                        moment,
                    ),
                )
                self._db.commit()
            except sqlite3.Error:
                self._db.rollback()
                self._unlink_rel(rel)
                return None, "archive_db_failed"
            row = self._db.execute(
                "SELECT * FROM images WHERE image_id = ?", (image_id,)
            ).fetchone()
            return dict(row), "created"

    def set_ocr(
        self,
        umo: str,
        image_id: str,
        *,
        status: str,
        text: str = "",
        error: str = "",
        engine: str = "",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        moment = time.time() if now is None else float(now)
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return None
            self._db.execute(
                "UPDATE images SET ocr_text = ?, ocr_status = ?, ocr_error = ?, "
                "ocr_engine = ?, ocr_updated_at = ? WHERE umo = ? AND image_id = ?",
                (text, status, error, engine, moment, umo, image_id),
            )
            self._db.commit()
            fresh = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            return _row_dict(fresh)

    def set_caption(
        self,
        umo: str,
        image_id: str,
        *,
        status: str,
        text: str | None = None,
        model: str = "",
        error: str = "",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Record the automatic caption state for one UMO-scoped image.

        ``ready`` replaces caption/model with cleaned text and stamps both
        ``caption_updated_at`` (last success) and ``caption_attempted_at``.
        ``failed`` and ``pending`` only change status/error and the attempt
        timestamp; any previous caption/model and its success timestamp stay
        untouched.
        """
        if status not in _CAPTION_STATUSES:
            raise ValueError("caption_status_invalid")
        clean_text = ""
        if status == "ready":
            clean_text = _clean_caption_text(text)
            if not clean_text:
                raise ValueError("caption_text_empty")
        if not umo or not image_id:
            return None
        clean_model = str(model or "").strip()[:_CAPTION_MODEL_MAX_CHARS]
        clean_error = str(error or "").strip()[:_CAPTION_ERROR_MAX_CHARS]
        moment = time.time() if now is None else float(now)
        with self._lock:
            row = self._db.execute(
                "SELECT image_id FROM images WHERE umo = ? AND image_id = ?",
                (umo, image_id),
            ).fetchone()
            if row is None:
                return None
            if status == "ready":
                self._db.execute(
                    "UPDATE images SET caption = ?, caption_model = ?, "
                    "caption_status = 'ready', caption_error = '', "
                    "caption_updated_at = ?, caption_attempted_at = ? "
                    "WHERE umo = ? AND image_id = ?",
                    (clean_text, clean_model, moment, moment, umo, image_id),
                )
            elif status == "failed":
                self._db.execute(
                    "UPDATE images SET caption_status = 'failed', caption_error = ?, "
                    "caption_attempted_at = ? WHERE umo = ? AND image_id = ?",
                    (clean_error, moment, umo, image_id),
                )
            else:
                self._db.execute(
                    "UPDATE images SET caption_status = 'pending', caption_error = '', "
                    "caption_attempted_at = ? WHERE umo = ? AND image_id = ?",
                    (moment, umo, image_id),
                )
            self._db.commit()
            fresh = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            return _row_dict(fresh)

    def pin(
        self,
        umo: str,
        image_id: str,
        *,
        note: str = "",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        moment = time.time() if now is None else float(now)
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return None
            clean_note = str(note or "").strip()[:500]
            self._db.execute(
                "UPDATE images SET pinned = 1, pinned_at = COALESCE(pinned_at, ?), "
                "user_note = CASE WHEN ? <> '' THEN ? ELSE user_note END "
                "WHERE umo = ? AND image_id = ?",
                (moment, clean_note, clean_note, umo, image_id),
            )
            self._db.commit()
            fresh = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            return _row_dict(fresh)

    def delete_image(
        self, umo: str, image_id: str, *, now: float | None = None
    ) -> bool:
        if not umo or not image_id:
            return False
        with self._lock:
            row = self._db.execute(
                "SELECT image_id FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return False
            self._delete_ids_locked([image_id])
            return True

    def stats(self, umo: str = "", *, now: float | None = None) -> dict[str, int]:
        moment = time.time() if now is None else float(now)
        with self._lock:
            self._make_room_locked(moment, 0, 0)
            if umo:
                row = self._db.execute(
                    "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS total, "
                    "COALESCE(SUM(CASE WHEN pinned = 1 THEN 1 ELSE 0 END), 0) AS pinned "
                    "FROM images WHERE umo = ?",
                    (umo,),
                ).fetchone()
            else:
                row = self._db.execute(
                    "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS total, "
                    "COALESCE(SUM(CASE WHEN pinned = 1 THEN 1 ELSE 0 END), 0) AS pinned "
                    "FROM images"
                ).fetchone()
            return {
                "images": int(row["n"]),
                "bytes": int(row["total"]),
                "pinned": int(row["pinned"]),
            }
