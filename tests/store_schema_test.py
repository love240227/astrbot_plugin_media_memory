"""Offline tests for the media.sqlite3 schema-version gate (AUD-005 / MM).

Run with AstrBot's venv Python:
  <astrbot-venv>/Scripts/python.exe -X utf8 -B tests/store_schema_test.py

Pure stdlib + sqlite3; store.py is loaded directly so no AstrBot/PIL/plugin
package is needed. Temporary SQLite files live under tests/_schema_tmp and are
removed on teardown.

Covers: new DB, v4 reopen (data + orphan cleanup), future v5 fail-closed
(bytes/archive/owner untouched), v4 missing-column self-heal, v1/v3 legacy
migration, meta without version row, missing meta table / empty / missing DB,
invalid versions (non-integer, negative, zero-as-legacy), failed migration
keeps the old version and retries, orphan cleanup only after the gate, and
foreign schema_owner warning + rewrite. Corrupt SQLite recovery (C2-04/MM-11)
is explicitly out of scope.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import secrets
import shutil
import sqlite3
import time
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

HERE = Path(__file__).resolve().parents[1]
_TMP_ROOT = HERE / "tests" / "_schema_tmp"
_STORE_PATH = HERE / "core" / "store.py"


def _load_store_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_media_memory_store_schema_test", _STORE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_STORE_PATH.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_store_module = _load_store_module()
MediaStore = _store_module.MediaStore
SCHEMA_VERSION = _store_module.SCHEMA_VERSION
SCHEMA_OWNER = _store_module.SCHEMA_OWNER
SchemaVersionError = _store_module.SchemaVersionError
SchemaTooNewError = _store_module.SchemaTooNewError


def setUpModule() -> None:
    _TMP_ROOT.mkdir(parents=True, exist_ok=True)


def tearDownModule() -> None:
    try:
        _TMP_ROOT.rmdir()
    except OSError:
        pass


@contextlib.contextmanager
def _raw_db(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _meta(path: Path) -> dict[str, str]:
    with _raw_db(path) as conn:
        rows = conn.execute("SELECT key, value FROM meta").fetchall()
    return {str(row["key"]): str(row["value"]) for row in rows}


def _schema_version(path: Path) -> str | None:
    return _meta(path).get("schema_version")


def _schema_owner(path: Path) -> str | None:
    return _meta(path).get("schema_owner")


def _tables(path: Path) -> set[str]:
    with _raw_db(path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    return {str(row["name"]) for row in rows}


def _columns(path: Path, table: str = "images") -> set[str]:
    with _raw_db(path) as conn:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row["name"]) for row in rows}


def _image_rows(path: Path) -> dict[str, dict[str, Any]]:
    with _raw_db(path) as conn:
        rows = conn.execute("SELECT * FROM images ORDER BY image_id").fetchall()
    return {str(row["image_id"]): dict(row) for row in rows}


def _set_meta(path: Path, **values: str | None) -> None:
    with _raw_db(path) as conn:
        for key, value in values.items():
            if value is None:
                conn.execute("DELETE FROM meta WHERE key = ?", (key,))
            else:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
        conn.commit()


# Frozen copy of the v1 schema (before any caption state columns existed).
_V1_SCHEMA = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE images (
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
    UNIQUE (umo, sha256)
);
CREATE INDEX idx_images_umo_seen ON images (umo, last_seen_at DESC);
CREATE INDEX idx_images_umo_used ON images (umo, last_used_at ASC);
"""

_LEGACY_BLOB = b"legacy offline image bytes"
_LEGACY_REL = "archive/img_legacy.png"


def _write_legacy(
    root: Path,
    *,
    version: str | None = "1",
    with_meta: bool = True,
    owner: str | None = None,
    orphan: bool = False,
) -> None:
    """Create a v1-shaped DB with one image row + archive file."""
    archive = root / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    (root / _LEGACY_REL).write_bytes(_LEGACY_BLOB)
    if orphan:
        (archive / "orphan.png").write_bytes(b"orphan bytes")
    with _raw_db(root / "media.sqlite3") as conn:
        conn.executescript(_V1_SCHEMA)
        if not with_meta:
            conn.execute("DROP TABLE meta")
        else:
            if version is not None:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                    (version,),
                )
            if owner is not None:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_owner', ?)",
                    (owner,),
                )
        conn.execute(
            """
            INSERT INTO images (
                image_id, umo, sha256, blob_rel, mime, width, height, bytes,
                source_kind, message_id, sender_id, first_seen_at,
                last_seen_at, last_used_at, pinned, pinned_at, user_note,
                ocr_text, ocr_status, ocr_error, ocr_engine, ocr_updated_at,
                caption, caption_model, caption_updated_at
            ) VALUES (
                'img_legacy', 'umo-legacy', ?, ?, 'image/png', 4, 4, ?, 'current',
                'm-1', '10001', 1000.0, 1000.0, 1000.0, 1, 1000.0, '旧备注',
                '', 'pending', '', '', NULL, '', '', NULL
            )
            """,
            (hashlib.sha256(_LEGACY_BLOB).hexdigest(), _LEGACY_REL, len(_LEGACY_BLOB)),
        )
        conn.commit()


def _add_fake_image(
    store: Any,
    *,
    umo: str = "umo-a",
    seed: str = "img-1",
    now: float | None = None,
) -> dict[str, Any]:
    blob = f"offline fake image {seed}".encode("utf-8")
    if now is None:
        now = time.time()
    row, reason = store.add_archive(
        umo=umo,
        sha256=hashlib.sha256(blob).hexdigest(),
        blob=blob,
        ext="png",
        mime="image/png",
        width=4,
        height=4,
        source_kind="current",
        message_id="m-1",
        sender_id="10001",
        now=now,
    )
    assert row is not None and reason == "created", (row, reason)
    return row


class StoreSchemaTests(unittest.TestCase):
    store: Any = None

    def setUp(self) -> None:
        self.root = _TMP_ROOT / f"schema_{secrets.token_hex(8)}"
        self.root.mkdir(parents=False, exist_ok=False)
        self.store = None

    def tearDown(self) -> None:
        if self.store is not None:
            self.store.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def _open(self, **kwargs: Any) -> Any:
        if self.store is not None:
            self.store.close()
        self.store = MediaStore(self.root, **kwargs)
        return self.store

    # ── 1. new DB ───────────────────────────────────────────────────────────

    def test_new_database_writes_version_owner_and_tables(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 4)
        store = self._open()
        db_path = store.db_path
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertTrue(
            {"meta", "images", "video_jobs", "video_notes", "video_notifications"}
            <= _tables(db_path)
        )
        self.assertTrue((self.root / "archive").is_dir())
        self.assertEqual(store.stats()["images"], 0)

    # ── 2. current v4 reopen ────────────────────────────────────────────────

    def test_current_v4_reopen_keeps_data_and_still_cleans_orphans(self) -> None:
        store = self._open()
        image = _add_fake_image(store)
        store.set_caption(
            "umo-a",
            image["image_id"],
            status="ready",
            text="旧描述",
            model="m",
            now=image["last_seen_at"] + 10.0,
        )
        before = store.stats()
        db_path = store.db_path
        store.close()
        self.store = None

        with _raw_db(db_path) as conn:
            conn.execute(
                "INSERT INTO video_jobs (job_id, umo, source_kind, source_key, "
                "pipeline_version, status, stage, created_at, updated_at) "
                "VALUES ('job_keep', 'umo-a', 'bilibili', 'url:k1', 'p3-v1', "
                "'ready', 'done', 1000.0, 1000.0)"
            )
            conn.execute(
                "INSERT INTO video_notes (video_id, job_id, umo, source_kind, "
                "source_key, pipeline_version, note_status, created_at, last_used_at) "
                "VALUES ('vid_keep', 'job_keep', 'umo-a', 'bilibili', 'url:k1', "
                "'p3-v1', 'ready', 1000.0, 1000.0)"
            )
            conn.commit()
        orphan = self.root / "archive" / "orphan.png"
        orphan.write_bytes(b"orphan")
        self.assertTrue(orphan.is_file())

        reopened = self._open()
        self.assertEqual(reopened.stats(), before)
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        row = reopened.get("umo-a", image["image_id"])
        self.assertIsNotNone(row)
        self.assertEqual(row["caption"], "旧描述")
        self.assertTrue((self.root / image["blob_rel"]).is_file())
        self.assertFalse(orphan.exists())
        with _raw_db(db_path) as conn:
            note = conn.execute(
                "SELECT video_id FROM video_notes WHERE video_id = 'vid_keep'"
            ).fetchone()
        self.assertIsNotNone(note)

    # ── 3. future v5 fail-closed ────────────────────────────────────────────

    def test_future_v5_is_rejected_without_touching_db_bytes_or_archive(self) -> None:
        store = self._open()
        image = _add_fake_image(store)
        db_path = store.db_path
        store.close()
        self.store = None
        valid_file = self.root / image["blob_rel"]
        orphan = self.root / "archive" / "orphan.png"
        orphan.write_bytes(b"orphan bytes")
        _set_meta(db_path, schema_version="5")
        before_bytes = db_path.read_bytes()
        before_valid = valid_file.read_bytes()

        with self.assertRaises(SchemaTooNewError) as ctx:
            MediaStore(self.root)
        self.assertIsInstance(ctx.exception, SchemaVersionError)
        self.assertEqual(db_path.read_bytes(), before_bytes)
        self.assertEqual(_schema_version(db_path), "5")
        self.assertEqual(valid_file.read_bytes(), before_valid)
        self.assertTrue(orphan.is_file())

        # owner missing or foreign does not soften the version gate.
        for owner in (None, "some_other_plugin"):
            _set_meta(db_path, schema_version="5", schema_owner=owner)
            before_bytes = db_path.read_bytes()
            with self.assertRaises(SchemaTooNewError):
                MediaStore(self.root)
            self.assertEqual(db_path.read_bytes(), before_bytes)
            self.assertEqual(_schema_owner(db_path), owner)
            self.assertTrue(valid_file.is_file())
            self.assertTrue(orphan.is_file())

        # The rejected connection was closed: a fresh raw connection works and
        # no WAL/SHM sidecar with pending writes is left behind.
        with _raw_db(db_path) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1)
        self.assertEqual(_schema_version(db_path), "5")

    # ── 4. v4 missing column self-heal ──────────────────────────────────────

    def test_v4_missing_caption_column_is_healed_in_place(self) -> None:
        store = self._open()
        image = _add_fake_image(store)
        db_path = store.db_path
        store.close()
        self.store = None
        with _raw_db(db_path) as conn:
            conn.execute("ALTER TABLE images DROP COLUMN caption_error")
            conn.commit()
        self.assertNotIn("caption_error", _columns(db_path))
        self.assertEqual(_schema_version(db_path), "4")

        store = self._open()
        self.assertEqual(_schema_version(db_path), "4")
        self.assertIn("caption_error", _columns(db_path))
        self.assertIn("caption_status", _columns(db_path))
        row = store.get("umo-a", image["image_id"])
        self.assertIsNotNone(row)
        self.assertEqual(row["caption_status"], "pending")
        self.assertEqual(row["caption_error"], "")

    # ── 5. legacy v1/v3 migration ────────────────────────────────────────────

    def test_v1_database_migrates_to_v4_keeping_rows_and_files(self) -> None:
        _write_legacy(self.root, version="1")
        store = self._open()
        db_path = store.db_path
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        columns = _columns(db_path)
        self.assertTrue(
            {"caption_attempted_at", "caption_status", "caption_error"} <= columns
        )
        row = store.get("umo-legacy", "img_legacy")
        self.assertIsNotNone(row)
        self.assertEqual(row["caption_status"], "pending")
        self.assertEqual(row["caption_error"], "")
        self.assertEqual(row["user_note"], "旧备注")
        self.assertEqual(row["pinned"], 1)
        self.assertTrue((self.root / _LEGACY_REL).is_file())
        self.assertIn("video_notifications", _tables(db_path))

    def test_v3_database_gets_video_notifications_and_becomes_v4(self) -> None:
        store = self._open()
        image = _add_fake_image(store)
        db_path = store.db_path
        store.close()
        self.store = None
        with _raw_db(db_path) as conn:
            conn.execute("DROP TABLE video_notifications")
            conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
            conn.commit()
        self.assertNotIn("video_notifications", _tables(db_path))

        store = self._open()
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertIn("video_notifications", _tables(db_path))
        self.assertIsNotNone(store.get("umo-a", image["image_id"]))

    # ── 6/7. missing version row / missing meta table / fresh or empty DB ───

    def test_meta_table_without_version_row_is_migrated_and_owned(self) -> None:
        _write_legacy(self.root, version=None, owner="foreign_owner")
        self.assertEqual(_schema_version(self.root / "media.sqlite3"), None)
        store = self._open()
        db_path = store.db_path
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertIn("caption_error", _columns(db_path))
        self.assertIsNotNone(store.get("umo-legacy", "img_legacy"))

    def test_old_database_without_meta_table_is_treated_as_legacy(self) -> None:
        _write_legacy(self.root, with_meta=False)
        self.assertNotIn("meta", _tables(self.root / "media.sqlite3"))
        store = self._open()
        db_path = store.db_path
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertIn("caption_error", _columns(db_path))
        self.assertIsNotNone(store.get("umo-legacy", "img_legacy"))

    def test_missing_or_empty_database_is_created_as_new(self) -> None:
        store = self._open()
        self.assertEqual(_schema_version(store.db_path), "4")
        self.assertEqual(_schema_owner(store.db_path), SCHEMA_OWNER)

        root2 = _TMP_ROOT / f"schema_empty_{secrets.token_hex(8)}"
        root2.mkdir(parents=False, exist_ok=False)
        try:
            (root2 / "media.sqlite3").write_bytes(b"")
            store2 = MediaStore(root2)
            try:
                self.assertEqual(_schema_version(root2 / "media.sqlite3"), "4")
                self.assertEqual(_schema_owner(root2 / "media.sqlite3"), SCHEMA_OWNER)
                self.assertTrue(
                    {"meta", "images", "video_jobs", "video_notes"} <= _tables(root2 / "media.sqlite3")
                )
            finally:
                store2.close()
        finally:
            shutil.rmtree(root2, ignore_errors=True)

    # ── 8. invalid versions ──────────────────────────────────────────────────

    def test_invalid_versions_fail_closed_without_modifying_bytes(self) -> None:
        self._open()
        image = _add_fake_image(self.store)
        db_path = self.store.db_path
        self.store.close()
        self.store = None
        for raw in ("abc", "4.0", "", "   ", "-1", "-4"):
            _set_meta(db_path, schema_version=raw)
            before = db_path.read_bytes()
            with self.subTest(raw=raw):
                with self.assertRaises(SchemaVersionError) as ctx:
                    MediaStore(self.root)
                self.assertNotIsInstance(ctx.exception, SchemaTooNewError)
                self.assertEqual(db_path.read_bytes(), before)
                self.assertEqual(_schema_version(db_path), raw)
                self.assertTrue((self.root / image["blob_rel"]).is_file())

        # 0 is treated as a legacy pre-4 marker: migrate and rewrite to 4.
        _set_meta(db_path, schema_version="0")
        store = self._open()
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertIsNotNone(store.get("umo-a", image["image_id"]))

    # ── 9. failed migration keeps old version for retry ──────────────────────

    def test_failed_migration_keeps_old_version_and_can_retry(self) -> None:
        _write_legacy(self.root, version="1")
        db_path = self.root / "media.sqlite3"
        original = MediaStore._ensure_caption_columns_locked

        def boom(_self: Any) -> None:
            raise RuntimeError("boom")

        MediaStore._ensure_caption_columns_locked = boom  # type: ignore[method-assign]
        try:
            with self.assertRaises(RuntimeError):
                MediaStore(self.root)
        finally:
            MediaStore._ensure_caption_columns_locked = original  # type: ignore[method-assign]

        self.assertEqual(_schema_version(db_path), "1")
        self.assertIsNone(_schema_owner(db_path))
        rows = _image_rows(db_path)
        self.assertEqual(list(rows), ["img_legacy"])
        self.assertTrue((self.root / _LEGACY_REL).is_file())

        store = self._open()
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertIn("caption_error", _columns(db_path))
        self.assertEqual(list(_image_rows(db_path)), ["img_legacy"])
        self.assertIsNotNone(store.get("umo-legacy", "img_legacy"))
        self.assertTrue((self.root / _LEGACY_REL).is_file())

    # ── 10. orphan cleanup only after the gate ───────────────────────────────

    def test_orphan_cleanup_runs_only_after_version_gate(self) -> None:
        # v5: orphan is preserved.
        store = self._open()
        image = _add_fake_image(store)
        db_path = store.db_path
        store.close()
        self.store = None
        orphan = self.root / "archive" / "orphan.png"
        orphan.write_bytes(b"orphan")
        _set_meta(db_path, schema_version="5")
        with self.assertRaises(SchemaTooNewError):
            MediaStore(self.root)
        self.assertTrue(orphan.is_file())
        self.assertTrue((self.root / image["blob_rel"]).is_file())

        # v1 with an orphan: migration succeeds and only then the orphan goes.
        root2 = _TMP_ROOT / f"schema_v1_{secrets.token_hex(8)}"
        root2.mkdir(parents=False, exist_ok=False)
        try:
            _write_legacy(root2, version="1", orphan=True)
            orphan2 = root2 / "archive" / "orphan.png"
            self.assertTrue(orphan2.is_file())
            store2 = MediaStore(root2)
            try:
                self.assertEqual(_schema_version(root2 / "media.sqlite3"), "4")
                self.assertFalse(orphan2.exists())
                self.assertTrue((root2 / _LEGACY_REL).is_file())
                self.assertIsNotNone(store2.get("umo-legacy", "img_legacy"))
            finally:
                store2.close()
        finally:
            shutil.rmtree(root2, ignore_errors=True)

    # ── 11. foreign owner warns, then is rewritten ───────────────────────────

    def test_foreign_schema_owner_warns_and_is_rewritten(self) -> None:
        store = self._open()
        image = _add_fake_image(store)
        db_path = store.db_path
        store.close()
        self.store = None
        with _raw_db(db_path) as conn:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_owner', 'other_plugin') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
            conn.commit()
        with self.assertLogs(_store_module.logger, level="WARNING") as logs:
            store = self._open()
        self.assertTrue(any("other_plugin" in line for line in logs.output))
        self.assertEqual(_schema_version(db_path), "4")
        self.assertEqual(_schema_owner(db_path), SCHEMA_OWNER)
        self.assertIsNotNone(store.get("umo-a", image["image_id"]))

    # ── 12. AUD-043: empty-table guard for archive orphan cleanup ────────────

    def test_empty_images_table_skips_archive_orphan_cleanup_with_warning(self) -> None:
        archive_dir = self.root / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        keep_a = archive_dir / "img_preserved_a.png"
        keep_b = archive_dir / "img_preserved_b.jpg"
        keep_a.write_bytes(b"real archived png bytes")
        keep_b.write_bytes(b"real archived jpg bytes")

        # Brand-new / empty DB with existing archive files on disk must NOT wipe them.
        with self.assertLogs(_store_module.logger, level="WARNING") as logs:
            store = self._open()
        self.assertTrue(
            any("orphan cleanup skipped" in line and "images table is empty" in line for line in logs.output),
            logs.output,
        )
        self.assertTrue(keep_a.is_file())
        self.assertTrue(keep_b.is_file())
        self.assertEqual(store.stats()["images"], 0)

        # Reopening an existing DB whose images table has 0 rows still preserves files.
        store.close()
        self.store = None
        with self.assertLogs(_store_module.logger, level="WARNING") as logs2:
            store = self._open()
        self.assertTrue(any("orphan cleanup skipped" in line for line in logs2.output))
        self.assertTrue(keep_a.is_file())
        self.assertTrue(keep_b.is_file())

        # Once a valid row exists in images, reopening cleans unreferenced orphans normally.
        saved = _add_fake_image(store)
        store.close()
        self.store = None
        reopened = self._open()
        self.assertTrue((self.root / saved["blob_rel"]).is_file())
        self.assertFalse(keep_a.exists())
        self.assertFalse(keep_b.exists())

    def test_empty_images_table_still_cleans_lone_tmp_files(self) -> None:
        archive_dir = self.root / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = archive_dir / "img_partial.png.tmp"
        tmp_file.write_bytes(b"partial write")
        store = self._open()
        self.assertFalse(tmp_file.exists())
        self.assertEqual(store.stats()["images"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
