"""Durable, UMO-scoped image archive on SQLite + immutable files.

Schema handling is fail-closed: before any DDL, write PRAGMA or orphan cleanup
the existing ``meta.schema_version`` is read (read-only). A version newer than
``SCHEMA_VERSION`` or an unparseable/negative value raises
``SchemaTooNewError``/``SchemaVersionError`` and leaves the database file and
``archive/`` untouched. Older/newer layouts are migrated with idempotent DDL
only; the version/owner rows are written as the very last migration step.

Quotas are enforced per UMO (``umo``); optional global caps
(``max_total_images``/``max_total_bytes``, 0 = unlimited) only reject new
archives and never evict across UMOs. ``store.py`` must remain importable by
file path (the offline tests load it without the plugin package), so it has
no package-relative imports.
"""

from __future__ import annotations

import logging
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 4
SCHEMA_OWNER = "astrbot_plugin_media_memory"
DEFAULT_UMO = "snowluma:GroupMessage:100002122"

logger = logging.getLogger(__name__)


class SchemaVersionError(RuntimeError):
    """Schema metadata is unreadable or not allowed to be opened (fail-closed)."""


class SchemaTooNewError(SchemaVersionError):
    """On-disk schema_version is higher than this code's SCHEMA_VERSION."""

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
CREATE INDEX IF NOT EXISTS idx_video_notes_umo_key
    ON video_notes (umo, source_key, pipeline_version, created_at DESC);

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
    removed after a restart, except when the ``images`` table is empty while
    ``archive/`` still holds archive files (empty-DB guard: skip deletion and
    log WARNING to prevent data loss on abnormal/empty-DB startup). No
    cross-UMO deduplication is performed.

    ``max_images``/``max_bytes`` are per-UMO quotas (LRU eviction of that
    UMO's oldest unpinned rows only). ``max_total_images``/``max_total_bytes``
    (0 = unlimited) are global caps that reject new archives with
    ``quota_full`` without deleting other UMOs' data.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        retention_days: float = 30.0,
        max_images: int = 500,
        max_bytes: int = 500 * 1024 * 1024,
        max_total_images: int = 0,
        max_total_bytes: int = 0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.archive_dir = self.data_dir / "archive"
        self.db_path = self.data_dir / "media.sqlite3"
        self.retention_seconds = float(retention_days) * 86400.0
        self.max_images = int(max_images)
        self.max_bytes = int(max_bytes)
        self.max_total_images = int(max_total_images)
        self.max_total_bytes = int(max_total_bytes)
        self._lock = threading.RLock()
        # SQLite cannot create the DB file when its parent directory is
        # missing. Creating data_dir itself is harmless on the fail-closed
        # future-version path (the DB file already lives there); archive/ is
        # only created after the version gate, before orphan cleanup.
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(
            str(self.db_path), timeout=5.0, check_same_thread=False
        )
        self._db.row_factory = sqlite3.Row
        try:
            with self._lock:
                # Connection-level only; does not write the database file.
                self._db.execute("PRAGMA busy_timeout=5000")
                # Version gate: strictly read-only, before any write PRAGMA,
                # DDL, migration, archive_dir creation or orphan cleanup.
                disk_version, owner = self._read_schema_meta_locked()
                if disk_version is not None and disk_version > SCHEMA_VERSION:
                    raise SchemaTooNewError(
                        f"media.sqlite3 的 schema_version={disk_version} 高于本插件支持的 "
                        f"{SCHEMA_VERSION}；本插件拒绝打开且不会修改该文件。请升级插件，"
                        "或换回写入它的版本；不要手工改小版本号。"
                    )
                if disk_version is not None and disk_version < 0:
                    raise SchemaVersionError(
                        f"media.sqlite3 的 schema_version 非法（{disk_version}）；"
                        "拒绝打开且不修改该文件。"
                    )
                if owner and owner != SCHEMA_OWNER:
                    logger.warning(
                        "[media_memory] schema_owner=%r 不是本插件；仍按 "
                        "schema_version=%r 校验",
                        owner,
                        disk_version,
                    )
                # Only after the gate may write-type PRAGMAs touch the file.
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=NORMAL")
                self._create_schema(disk_version)
                self.archive_dir.mkdir(parents=True, exist_ok=True)
                self._cleanup_orphans_locked()
        except BaseException:
            try:
                self._db.close()
            except Exception:
                pass
            raise

    def _read_schema_meta_locked(self) -> tuple[int | None, str]:
        """Read ``meta.schema_version``/``schema_owner`` without writing anything.

        Returns ``(None, owner)`` when the ``meta`` table or the version row is
        missing (brand-new or very old database -> idempotent migration).
        Raises ``SchemaVersionError`` when the stored version is not an integer.
        """
        table = self._db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
        ).fetchone()
        if table is None:
            return None, ""
        rows: dict[str, str] = {}
        for row in self._db.execute(
            "SELECT key, value FROM meta WHERE key IN ('schema_version', 'schema_owner')"
        ):
            value = row["value"]
            rows[str(row["key"])] = "" if value is None else str(value)
        owner = rows.get("schema_owner", "")
        if "schema_version" not in rows:
            return None, owner
        raw = rows["schema_version"].strip()
        try:
            version = int(raw)
        except (TypeError, ValueError):
            raise SchemaVersionError(
                f"media.sqlite3 的 schema_version 无法解析：{raw!r}；"
                "拒绝打开且不修改该文件。"
            ) from None
        return version, owner

    def _create_schema(self, from_version: int | None = None) -> None:
        """Idempotent DDL/migration; version and owner are written last."""
        _ = from_version  # documented for callers/debugging; migration is idempotent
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
            CREATE INDEX IF NOT EXISTS idx_images_pinned_seen
                ON images (pinned, last_seen_at);
            """
        )
        self._ensure_caption_columns_locked()
        # Schema 2 -> 3 and 3 -> 4 are purely additive: video tables/indexes
        # plus the v0.7.0 video_notifications outbox, no image row/caption/OCR
        # or archive file is touched. The DDL lives in this module's
        # VIDEO_SCHEMA_SQL so standalone loading stays import-safe.
        self._db.executescript(VIDEO_SCHEMA_SQL)
        # Migration succeeded as a whole: only now record the version plus
        # ownership. A failure above leaves the old version (or its absence)
        # in place so the next open retries the same idempotent steps.
        self._db.execute(
            "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(SCHEMA_VERSION),),
        )
        self._db.execute(
            "INSERT INTO meta (key, value) VALUES ('schema_owner', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (SCHEMA_OWNER,),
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

    def _cleanup_orphans_locked(self) -> int:
        known: set[str] = set()
        row_count = 0
        for row in self._db.execute("SELECT blob_rel FROM images"):
            row_count += 1
            known.add(str(row["blob_rel"]).replace("\\", "/"))
        try:
            files = [p for p in self.archive_dir.iterdir() if p.is_file()]
        except OSError:
            return 0
        if not files:
            return 0
        archive_files = [p for p in files if not p.name.endswith(".tmp")]
        if row_count == 0 and archive_files:
            logger.warning(
                "[media_memory] archive orphan cleanup skipped: images table is empty "
                "(0 rows) while archive/ still contains %d file(s); preserving files "
                "to prevent data loss on empty/restored DB startup",
                len(archive_files),
            )
            return 0
        removed = 0
        for path in files:
            rel = path.relative_to(self.data_dir).as_posix()
            if path.name.endswith(".tmp") or rel not in known:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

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

    def _umo_stats_locked(self, umo: str) -> tuple[int, int]:
        row = self._db.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS total FROM images "
            "WHERE umo = ?",
            (umo,),
        ).fetchone()
        return int(row["n"]), int(row["total"])

    def _distinct_umos_locked(self) -> list[str]:
        return [
            str(row["umo"])
            for row in self._db.execute("SELECT DISTINCT umo FROM images ORDER BY umo")
        ]

    def _pin_counts_locked(self, umo: str) -> tuple[int, int]:
        n_umo = int(
            self._db.execute(
                "SELECT COUNT(*) AS n FROM images WHERE umo = ? AND pinned = 1",
                (umo,),
            ).fetchone()["n"]
        )
        n_total = int(
            self._db.execute(
                "SELECT COUNT(*) AS n FROM images WHERE pinned = 1"
            ).fetchone()["n"]
        )
        return n_umo, n_total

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

    def _unlink_rels(self, rels: list[str]) -> None:
        for rel in rels:
            self._unlink_rel(rel)

    def _delete_ids_sql_locked(self, image_ids: list[str]) -> tuple[int, list[str]]:
        """Batch-delete rows in a single SQLite transaction; return blob_rels for out-of-lock unlink."""
        unique_ids = list(dict.fromkeys(str(i) for i in image_ids if i))
        if not unique_ids:
            return 0, []
        rels: list[str] = []
        deleted = 0
        # Chunk to stay well under SQLite variable limit (999).
        for start in range(0, len(unique_ids), 500):
            chunk = unique_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._db.execute(
                f"SELECT blob_rel FROM images WHERE image_id IN ({placeholders})",
                chunk,
            ).fetchall()
            rels.extend(str(row["blob_rel"]) for row in rows if row["blob_rel"])
            cursor = self._db.execute(
                f"DELETE FROM images WHERE image_id IN ({placeholders})",
                chunk,
            )
            deleted += int(cursor.rowcount or 0)
        if deleted:
            self._db.commit()
        return deleted, rels

    def _delete_ids_locked(self, image_ids: list[str]) -> int:
        deleted, rels = self._delete_ids_sql_locked(image_ids)
        self._unlink_rels(rels)
        return deleted

    def _oldest_unpinned(self, limit: int = 1, umo: str = "") -> list[sqlite3.Row]:
        if umo:
            return list(
                self._db.execute(
                    "SELECT image_id, blob_rel FROM images WHERE pinned = 0 AND umo = ? "
                    "ORDER BY last_used_at ASC, last_seen_at ASC, image_id ASC LIMIT ?",
                    (umo, limit),
                )
            )
        return list(
            self._db.execute(
                "SELECT image_id, blob_rel FROM images WHERE pinned = 0 "
                "ORDER BY last_used_at ASC, last_seen_at ASC, image_id ASC LIMIT ?",
                (limit,),
            )
        )

    def _prune_expired_locked(
        self, now: float, umo: str = "", *, pending_unlinks: list[str] | None = None
    ) -> list[str]:
        cutoff = now - self.retention_seconds
        if umo:
            rows = list(
                self._db.execute(
                    "SELECT image_id FROM images "
                    "WHERE pinned = 0 AND last_seen_at < ? AND umo = ?",
                    (cutoff, umo),
                )
            )
        else:
            rows = list(
                self._db.execute(
                    "SELECT image_id FROM images "
                    "WHERE pinned = 0 AND last_seen_at < ?",
                    (cutoff,),
                )
            )
        ids = [str(row["image_id"]) for row in rows]
        if ids:
            _n, rels = self._delete_ids_sql_locked(ids)
            if pending_unlinks is not None:
                pending_unlinks.extend(rels)
            else:
                self._unlink_rels(rels)
        return ids

    def _evict_over_quota_locked(
        self,
        umo: str,
        add_count: int,
        add_bytes: int,
        *,
        pending_unlinks: list[str] | None = None,
    ) -> bool:
        """Evict this UMO's oldest unpinned rows until its own quota fits.

        Never touches another UMO, and never evicts pinned rows.
        """
        count, total = self._umo_stats_locked(umo)
        if count + add_count <= self.max_images and total + add_bytes <= self.max_bytes:
            return True
        candidates = list(
            self._db.execute(
                "SELECT image_id, bytes FROM images WHERE pinned = 0 AND umo = ? "
                "ORDER BY last_used_at ASC, last_seen_at ASC, image_id ASC",
                (umo,),
            )
        )
        victims: list[str] = []
        for row in candidates:
            if count + add_count <= self.max_images and total + add_bytes <= self.max_bytes:
                break
            victims.append(str(row["image_id"]))
            count -= 1
            total -= int(row["bytes"])
        if count + add_count > self.max_images or total + add_bytes > self.max_bytes:
            # Evict what we could? Match original behavior: evict unpinned until none left, then return False.
            if victims:
                _n, rels = self._delete_ids_sql_locked(victims)
                if pending_unlinks is not None:
                    pending_unlinks.extend(rels)
                else:
                    self._unlink_rels(rels)
            return False
        if victims:
            _n, rels = self._delete_ids_sql_locked(victims)
            if pending_unlinks is not None:
                pending_unlinks.extend(rels)
            else:
                self._unlink_rels(rels)
        return True

    def _global_caps_allow_locked(self, add_count: int, add_bytes: int) -> bool:
        if add_count <= 0 and add_bytes <= 0:
            # Read-path/maintenance calls add nothing; caps only gate additions.
            return True
        if not (self.max_total_images or self.max_total_bytes):
            return True
        gcount, gtotal = self._stats_locked()
        if self.max_total_images and gcount + add_count > self.max_total_images:
            return False
        if self.max_total_bytes and gtotal + add_bytes > self.max_total_bytes:
            return False
        return True

    def _make_room_locked(
        self,
        now: float,
        add_count: int,
        add_bytes: int,
        *,
        umo: str = "",
        pending_unlinks: list[str] | None = None,
    ) -> bool:
        """Enforce TTL and per-UMO quotas; the global caps only reject.

        For a concrete ``umo``: TTL cleanup (global, as before) -> global cap
        pre-check (reject without evicting anything) -> per-UMO LRU eviction ->
        global cap re-check. With ``umo == ""`` (``prune()`` maintenance) every
        UMO is brought under its own quota; the global caps never evict.
        """
        self._prune_expired_locked(now, pending_unlinks=pending_unlinks)
        if not umo:
            for each_umo in self._distinct_umos_locked():
                self._evict_over_quota_locked(
                    each_umo, 0, 0, pending_unlinks=pending_unlinks
                )
            return True
        if not self._global_caps_allow_locked(add_count, add_bytes):
            return False
        if not self._evict_over_quota_locked(
            umo, add_count, add_bytes, pending_unlinks=pending_unlinks
        ):
            return False
        return self._global_caps_allow_locked(add_count, add_bytes)

    def prune(self, *, now: float | None = None) -> dict[str, int]:
        moment = time.time() if now is None else float(now)
        unlinks: list[str] = []
        with self._lock:
            before_n, before_bytes = self._stats_locked()
            self._make_room_locked(moment, 0, 0, pending_unlinks=unlinks)
            after_n, after_bytes = self._stats_locked()
        self._unlink_rels(unlinks)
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
        cutoff = moment - self.retention_seconds
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ? "
                "AND (pinned = 1 OR last_seen_at >= ?)",
                (umo, image_id, cutoff),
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
        cutoff = moment - self.retention_seconds
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? "
                "AND (pinned = 1 OR last_seen_at >= ?) "
                "ORDER BY last_seen_at DESC, rowid DESC LIMIT 1",
                (umo, cutoff),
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
        cutoff = moment - self.retention_seconds
        clauses: list[str] = ["(pinned = 1 OR last_seen_at >= ?)"]
        args: list[Any] = [umo, cutoff]
        for term in terms[:8]:
            clauses.append(
                "(instr(lower(ocr_text), ?) > 0 OR instr(lower(user_note), ?) > 0 "
                "OR instr(lower(caption), ?) > 0)"
            )
            args.extend((term, term, term))
        args.append(max(1, min(10, int(limit))))
        with self._lock:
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
        cutoff = moment - self.retention_seconds
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM images WHERE umo = ? "
                "AND (pinned = 1 OR last_seen_at >= ?) "
                "AND caption IS NOT NULL AND TRIM(caption) != '' "
                "ORDER BY pinned DESC, last_used_at DESC, last_seen_at DESC, rowid DESC "
                "LIMIT ?",
                (umo, cutoff, cap),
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
        # Fast-path duplicate check under lock before touching disk.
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

        # Write immutable blob outside self._lock so large writes never block SQLite readers.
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

        unlinks: list[str] = []
        created_row: dict[str, Any] | None = None
        status = ""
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
                created_row, status = dict(fresh), "existing"
                unlinks.append(rel)
            elif not self._make_room_locked(
                moment, 1, len(blob), umo=umo, pending_unlinks=unlinks
            ):
                created_row, status = None, "quota_full"
                unlinks.append(rel)
            else:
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
                    row = self._db.execute(
                        "SELECT * FROM images WHERE image_id = ?", (image_id,)
                    ).fetchone()
                    created_row, status = dict(row), "created"
                except sqlite3.Error:
                    self._db.rollback()
                    created_row, status = None, "archive_db_failed"
                    unlinks.append(rel)
        self._unlink_rels(unlinks)
        return created_row, status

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

    def pin_counts(self, umo: str) -> tuple[int, int]:
        """Read-only (pinned in this UMO, pinned in the whole store)."""
        with self._lock:
            return self._pin_counts_locked(umo)

    def pin_checked(
        self,
        umo: str,
        image_id: str,
        *,
        note: str = "",
        now: float | None = None,
        max_per_umo: int = 0,
        max_total: int = 0,
    ) -> tuple[dict[str, Any] | None, str]:
        """Pin one UMO-scoped image with optional per-UMO/total limits.

        Returns ``(row, reason)`` where ``reason`` is ``""`` for a newly pinned
        row, ``"already_pinned"`` when it was pinned before (only the note is
        updated; limits are not applied to already-pinned rows, so historical
        pins over the limits are grandfathered), ``"not_found"``,
        ``"pin_limit_umo"`` or ``"pin_limit_total"`` (``None`` row for the
        latter three). ``0`` means unlimited for both limits.
        """
        moment = time.time() if now is None else float(now)
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return None, "not_found"
            clean_note = str(note or "").strip()[:500]
            if int(row["pinned"] or 0) == 1:
                if clean_note:
                    self._db.execute(
                        "UPDATE images SET user_note = ? WHERE umo = ? AND image_id = ?",
                        (clean_note, umo, image_id),
                    )
                    self._db.commit()
                fresh = self._db.execute(
                    "SELECT * FROM images WHERE umo = ? AND image_id = ?",
                    (umo, image_id),
                ).fetchone()
                return _row_dict(fresh), "already_pinned"
            n_umo, n_total = self._pin_counts_locked(umo)
            if int(max_per_umo) > 0 and n_umo >= int(max_per_umo):
                return None, "pin_limit_umo"
            if int(max_total) > 0 and n_total >= int(max_total):
                return None, "pin_limit_total"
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
            return _row_dict(fresh), ""

    def pin(
        self,
        umo: str,
        image_id: str,
        *,
        note: str = "",
        now: float | None = None,
        max_per_umo: int = 0,
        max_total: int = 0,
    ) -> dict[str, Any] | None:
        """Compatibility wrapper around ``pin_checked`` returning only the row."""
        row, _reason = self.pin_checked(
            umo,
            image_id,
            note=note,
            now=now,
            max_per_umo=max_per_umo,
            max_total=max_total,
        )
        return row

    def unpin(self, umo: str, image_id: str) -> dict[str, Any] | None:
        """Clear the pin flag while keeping ``user_note``; idempotent."""
        if not umo or not image_id:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return None
            if int(row["pinned"] or 0):
                self._db.execute(
                    "UPDATE images SET pinned = 0, pinned_at = NULL "
                    "WHERE umo = ? AND image_id = ?",
                    (umo, image_id),
                )
                self._db.commit()
                row = self._db.execute(
                    "SELECT * FROM images WHERE umo = ? AND image_id = ?",
                    (umo, image_id),
                ).fetchone()
            return _row_dict(row)

    def delete_image(
        self, umo: str, image_id: str, *, now: float | None = None
    ) -> bool:
        if not umo or not image_id:
            return False
        unlinks: list[str] = []
        with self._lock:
            row = self._db.execute(
                "SELECT image_id FROM images WHERE umo = ? AND image_id = ?", (umo, image_id)
            ).fetchone()
            if row is None:
                return False
            _n, rels = self._delete_ids_sql_locked([image_id])
            unlinks.extend(rels)
        self._unlink_rels(unlinks)
        return True

    def stats(self, umo: str = "", *, now: float | None = None) -> dict[str, int]:
        moment = time.time() if now is None else float(now)
        cutoff = moment - self.retention_seconds
        with self._lock:
            all_row = self._db.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS total, "
                "COALESCE(SUM(CASE WHEN pinned = 1 THEN 1 ELSE 0 END), 0) AS pinned "
                "FROM images WHERE pinned = 1 OR last_seen_at >= ?",
                (cutoff,),
            ).fetchone()
            total_n = int(all_row["n"])
            total_bytes = int(all_row["total"])
            pinned_total = int(all_row["pinned"])
            if umo:
                row = self._db.execute(
                    "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS total, "
                    "COALESCE(SUM(CASE WHEN pinned = 1 THEN 1 ELSE 0 END), 0) AS pinned "
                    "FROM images WHERE umo = ? AND (pinned = 1 OR last_seen_at >= ?)",
                    (umo, cutoff),
                ).fetchone()
                images = int(row["n"])
                total = int(row["total"])
                pinned = int(row["pinned"])
            else:
                images = total_n
                total = total_bytes
                pinned = pinned_total
            return {
                "images": images,
                "bytes": total,
                "pinned": pinned,
                "images_total": total_n,
                "bytes_total": total_bytes,
                "pinned_total": pinned_total,
            }
