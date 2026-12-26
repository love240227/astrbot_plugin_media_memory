"""Offline tests for v2 caption state in MediaStore.

Run with AstrBot's venv Python:
  <astrbot-venv>/Scripts/python.exe -X utf8 -B \
      tests/store_caption_test.py

Pure stdlib + unittest. No AstrBot process, network, PIL, or user data is used;
temporary SQLite files live under tests/_caption_tmp and are removed on teardown.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import secrets
import shutil
import sqlite3
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

HERE = Path(__file__).resolve().parents[1]
_TMP_ROOT = HERE / "tests" / "_caption_tmp"
_STORE_PATH = HERE / "core" / "store.py"


def _load_store_module() -> ModuleType:
    # Load store.py directly so importing it never pulls in the plugin package,
    # AstrBot, or the caption client.
    spec = importlib.util.spec_from_file_location(
        "_media_memory_store_caption_test", _STORE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_STORE_PATH.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_store_module = _load_store_module()
MediaStore = _store_module.MediaStore
SCHEMA_VERSION = _store_module.SCHEMA_VERSION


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


def _table_info(path: Path) -> dict[str, dict[str, Any]]:
    with _raw_db(path) as conn:
        rows = conn.execute("PRAGMA table_info(images)").fetchall()
    return {str(row["name"]): dict(row) for row in rows}


def _schema_version(path: Path) -> str | None:
    with _raw_db(path) as conn:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
    return None if row is None else str(row["value"])


def _all_rows(path: Path) -> dict[str, dict[str, Any]]:
    with _raw_db(path) as conn:
        rows = conn.execute(
            "SELECT * FROM images ORDER BY umo, image_id"
        ).fetchall()
    return {str(row["image_id"]): dict(row) for row in rows}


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


class StoreCaptionTests(unittest.TestCase):
    store: Any = None

    def setUp(self) -> None:
        # Python 3.14's Windows tempfile.mkdtemp() applies a mode-0700 DACL
        # that this sandboxed interpreter cannot traverse; a plain mkdir under
        # the workspace's inherited ACL is both unique and cleaned up normally.
        self.root = _TMP_ROOT / f"caption_{secrets.token_hex(8)}"
        self.root.mkdir(parents=False, exist_ok=False)
        self.store = None

    def tearDown(self) -> None:
        if self.store is not None:
            self.store.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def _store(self, **kwargs: Any) -> Any:
        if self.store is not None:
            self.store.close()
        self.store = MediaStore(self.root, **kwargs)
        return self.store

    def _add(
        self,
        store: Any,
        *,
        umo: str = "umo-a",
        seed: str = "a",
        now: float = 1_000_000.0,
    ) -> dict[str, Any]:
        blob = f"offline fake image {seed}".encode("utf-8")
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
        self.assertIsNotNone(row, reason)
        self.assertEqual(reason, "created")
        assert row is not None
        self.assertEqual(row["caption_status"], "pending")
        self.assertEqual(row["caption_error"], "")
        self.assertIsNone(row["caption_updated_at"])
        self.assertIsNone(row["caption_attempted_at"])
        return dict(row)

    def _write_v1_database(self) -> tuple[str, bytes]:
        archive = self.root / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        blob = b"legacy offline image bytes"
        (archive / "img_legacy.png").write_bytes(blob)
        sha256 = hashlib.sha256(blob).hexdigest()
        with _raw_db(self.root / "media.sqlite3") as conn:
            conn.executescript(_V1_SCHEMA)
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', '1')"
            )
            conn.execute(
                """
                INSERT INTO images (
                    image_id, umo, sha256, blob_rel, mime, width, height, bytes,
                    source_kind, message_id, sender_id, first_seen_at,
                    last_seen_at, last_used_at, pinned, pinned_at, user_note,
                    ocr_text, ocr_status, ocr_error, ocr_engine, ocr_updated_at,
                    caption, caption_model, caption_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "img_legacy",
                    "umo-legacy",
                    sha256,
                    "archive/img_legacy.png",
                    "image/png",
                    8,
                    8,
                    len(blob),
                    "current",
                    "m-legacy",
                    "10001",
                    990_000.0,
                    1_000_000.0,
                    995_000.0,
                    1,
                    999_000.0,
                    "旧说明",
                    "旧 OCR",
                    "ready",
                    "",
                    "legacy-ocr",
                    998_000.0,
                    "旧的好描述",
                    "old-model-v1",
                    997_000.0,
                ),
            )
            conn.commit()
        return sha256, blob

    def test_fresh_database_has_new_columns_and_defaults(self) -> None:
        store = self._store()
        info = _table_info(store.db_path)
        self.assertEqual(SCHEMA_VERSION, 4)
        self.assertEqual(info["caption_status"]["type"], "TEXT")
        self.assertEqual(info["caption_status"]["notnull"], 1)
        self.assertEqual(info["caption_status"]["dflt_value"], "'pending'")
        self.assertEqual(info["caption_error"]["type"], "TEXT")
        self.assertEqual(info["caption_error"]["notnull"], 1)
        self.assertEqual(info["caption_error"]["dflt_value"], "''")
        self.assertEqual(info["caption_attempted_at"]["type"], "REAL")
        self.assertEqual(info["caption_attempted_at"]["notnull"], 0)
        self.assertIsNone(info["caption_attempted_at"]["dflt_value"])
        self.assertEqual(_schema_version(store.db_path), "4")

        with _raw_db(store.db_path) as conn:
            conn.execute(
                "INSERT INTO images (image_id, umo, sha256, blob_rel, mime, width, "
                "height, bytes, source_kind, first_seen_at, last_seen_at, last_used_at) "
                "VALUES ('img_defaults', 'umo-default', 'sha-default', "
                "'archive/missing.png', 'image/png', 1, 1, 1, 'current', "
                "1000000.0, 1000000.0, 1000000.0)"
            )
            conn.commit()
        row = store.get("umo-default", "img_defaults", now=1_000_000.0)
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["caption_status"], "pending")
        self.assertEqual(row["caption_error"], "")
        self.assertEqual(row["caption"], "")
        self.assertEqual(row["caption_model"], "")
        self.assertIsNone(row["caption_updated_at"])
        self.assertIsNone(row["caption_attempted_at"])

    def test_v1_database_migrates_in_place_and_reopen_is_idempotent(self) -> None:
        sha256, blob = self._write_v1_database()
        db_path = self.root / "media.sqlite3"
        before = _table_info(db_path)
        self.assertNotIn("caption_status", before)
        self.assertNotIn("caption_error", before)
        self.assertNotIn("caption_attempted_at", before)
        self.assertEqual(_schema_version(db_path), "1")

        store = self._store()
        info = _table_info(store.db_path)
        self.assertIn("caption_status", info)
        self.assertIn("caption_error", info)
        self.assertIn("caption_attempted_at", info)
        self.assertEqual(_schema_version(store.db_path), "4")
        row = store.get("umo-legacy", "img_legacy", now=1_000_000.0)
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["umo"], "umo-legacy")
        self.assertEqual(row["sha256"], sha256)
        self.assertEqual(row["caption"], "旧的好描述")
        self.assertEqual(row["caption_model"], "old-model-v1")
        self.assertEqual(row["caption_updated_at"], 997_000.0)
        self.assertIsNone(row["caption_attempted_at"])
        self.assertEqual(row["caption_status"], "pending")
        self.assertEqual(row["caption_error"], "")
        self.assertEqual(row["ocr_text"], "旧 OCR")
        self.assertEqual(row["ocr_status"], "ready")
        self.assertEqual(row["ocr_engine"], "legacy-ocr")
        self.assertEqual(row["user_note"], "旧说明")
        self.assertEqual(row["pinned"], 1)
        self.assertEqual(row["message_id"], "m-legacy")
        self.assertEqual((self.root / row["blob_rel"]).read_bytes(), blob)
        self.assertEqual(store.stats(now=1_000_000.0)["images"], 1)

        store.close()
        store = self._store()
        again = _table_info(store.db_path)
        self.assertEqual(list(again), list(info))
        self.assertEqual(_schema_version(store.db_path), "4")
        row_again = store.get("umo-legacy", "img_legacy", now=1_000_000.0)
        self.assertEqual(row_again, row)
        self.assertEqual((self.root / "archive" / "img_legacy.png").read_bytes(), blob)

    def test_partial_caption_migration_adds_only_missing_column(self) -> None:
        _sha256, _blob = self._write_v1_database()
        with _raw_db(self.root / "media.sqlite3") as conn:
            conn.execute(
                "ALTER TABLE images ADD COLUMN caption_status "
                "TEXT NOT NULL DEFAULT 'pending'"
            )
            conn.execute(
                "UPDATE images SET caption_status = 'ready' "
                "WHERE image_id = 'img_legacy'"
            )
            conn.commit()
        before = _table_info(self.root / "media.sqlite3")
        self.assertIn("caption_status", before)
        self.assertNotIn("caption_error", before)

        store = self._store()
        info = _table_info(store.db_path)
        self.assertIn("caption_error", info)
        self.assertIn("caption_attempted_at", info)
        self.assertEqual(_schema_version(store.db_path), "4")
        row = store.get("umo-legacy", "img_legacy", now=1_000_000.0)
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["caption_status"], "ready")
        self.assertEqual(row["caption_error"], "")
        self.assertEqual(row["caption"], "旧的好描述")
        self.assertIsNone(row["caption_attempted_at"])

    def test_set_caption_ready_cleans_text_and_persists(self) -> None:
        store = self._store()
        rec = self._add(store)
        updated = store.set_caption(
            "umo-a",
            rec["image_id"],
            status="ready",
            text="  一只橘猫趴在窗台\r\n晒太阳  ",
            model=" vision-mini ",
            error="ignored on ready",
            now=2_000_000.0,
        )
        self.assertIsInstance(updated, dict)
        assert updated is not None
        self.assertEqual(updated["caption"], "一只橘猫趴在窗台\n晒太阳")
        self.assertEqual(updated["caption_model"], "vision-mini")
        self.assertEqual(updated["caption_status"], "ready")
        self.assertEqual(updated["caption_error"], "")
        self.assertEqual(updated["caption_updated_at"], 2_000_000.0)
        self.assertEqual(updated["caption_attempted_at"], 2_000_000.0)
        self.assertEqual(
            updated, store.get("umo-a", rec["image_id"], now=2_000_000.0)
        )

        capped = store.set_caption(
            "umo-a",
            rec["image_id"],
            status="ready",
            text="长" * 1500,
            now=2_000_001.0,
        )
        self.assertIsNotNone(capped)
        assert capped is not None
        self.assertEqual(capped["caption"], "长" * 1000)
        self.assertEqual(capped["caption_model"], "")
        self.assertEqual(capped["caption_updated_at"], 2_000_001.0)
        self.assertEqual(capped["caption_attempted_at"], 2_000_001.0)

    def test_set_caption_rejects_bad_status_or_empty_ready_text(self) -> None:
        store = self._store()
        rec = self._add(store)
        before = store.get("umo-a", rec["image_id"], now=2_000_000.0)
        invalid_calls = (
            {"status": "ready", "text": None},
            {"status": "ready", "text": ""},
            {"status": "ready", "text": " \r\n\t "},
            {"status": "done", "text": "不会写入"},
            {"status": "", "text": "不会写入"},
        )
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    store.set_caption(
                        "umo-a", rec["image_id"], now=2_000_000.0, **kwargs
                    )
                self.assertEqual(
                    store.get("umo-a", rec["image_id"], now=2_000_000.0), before
                )

    def test_set_caption_failed_keeps_old_text_and_truncates_error(self) -> None:
        store = self._store()
        rec = self._add(store)
        store.set_caption(
            "umo-a",
            rec["image_id"],
            status="ready",
            text="旧的好描述",
            model="old-model",
            now=2_000_000.0,
        )
        short = store.set_caption(
            "umo-a",
            rec["image_id"],
            status="failed",
            text="不应覆盖",
            model="ignored-model",
            error="  网络超时  ",
            now=2_000_010.0,
        )
        self.assertIsNotNone(short)
        assert short is not None
        self.assertEqual(short["caption_status"], "failed")
        self.assertEqual(short["caption_error"], "网络超时")
        self.assertEqual(short["caption"], "旧的好描述")
        self.assertEqual(short["caption_model"], "old-model")
        self.assertEqual(short["caption_updated_at"], 2_000_000.0)
        self.assertEqual(short["caption_attempted_at"], 2_000_010.0)

        long_error = "连接失败 " * 100
        failed = store.set_caption(
            "umo-a",
            rec["image_id"],
            status="failed",
            error=long_error,
            now=2_000_020.0,
        )
        self.assertIsNotNone(failed)
        assert failed is not None
        self.assertEqual(len(failed["caption_error"]), 200)
        self.assertEqual(failed["caption_error"], long_error.strip()[:200])
        self.assertEqual(failed["caption"], "旧的好描述")
        self.assertEqual(failed["caption_model"], "old-model")
        self.assertEqual(failed["caption_status"], "failed")
        self.assertEqual(failed["caption_updated_at"], 2_000_000.0)
        self.assertEqual(failed["caption_attempted_at"], 2_000_020.0)

        blank = self._add(store, seed="blank")
        no_prior = store.set_caption(
            "umo-a",
            blank["image_id"],
            status="failed",
            error="首次失败",
            now=2_000_000.0,
        )
        self.assertIsNotNone(no_prior)
        assert no_prior is not None
        self.assertEqual(no_prior["caption"], "")
        self.assertEqual(no_prior["caption_model"], "")
        self.assertEqual(no_prior["caption_status"], "failed")
        self.assertEqual(no_prior["caption_error"], "首次失败")
        self.assertIsNone(no_prior["caption_updated_at"])
        self.assertEqual(no_prior["caption_attempted_at"], 2_000_000.0)

    def test_set_caption_pending_resets_error_and_keeps_previous_caption(self) -> None:
        store = self._store()
        rec = self._add(store)
        store.set_caption(
            "umo-a",
            rec["image_id"],
            status="ready",
            text="保留的描述",
            model="old-model",
            now=2_000_000.0,
        )
        store.set_caption(
            "umo-a",
            rec["image_id"],
            status="failed",
            error="上次失败",
            now=2_000_010.0,
        )
        reset = store.set_caption(
            "umo-a",
            rec["image_id"],
            status="pending",
            text="不应写入",
            model="ignored-model",
            error="不应保留",
            now=2_000_020.0,
        )
        self.assertIsNotNone(reset)
        assert reset is not None
        self.assertEqual(reset["caption_status"], "pending")
        self.assertEqual(reset["caption_error"], "")
        self.assertEqual(reset["caption"], "保留的描述")
        self.assertEqual(reset["caption_model"], "old-model")
        self.assertEqual(reset["caption_updated_at"], 2_000_000.0)
        self.assertEqual(reset["caption_attempted_at"], 2_000_020.0)

    def test_set_caption_is_umo_scoped_and_missing_rows_return_none(self) -> None:
        store = self._store()
        first = self._add(store, umo="umo-a", seed="a")
        second = self._add(store, umo="umo-b", seed="b")
        store.set_caption(
            "umo-a",
            first["image_id"],
            status="ready",
            text="A 的描述",
            model="m-a",
            now=2_000_000.0,
        )
        store.set_caption(
            "umo-b",
            second["image_id"],
            status="ready",
            text="B 的描述",
            model="m-b",
            now=2_000_000.0,
        )
        snapshot = _all_rows(store.db_path)
        for kwargs in (
            {"status": "ready", "text": "串台描述", "model": "x"},
            {"status": "failed", "error": "串台错误"},
            {"status": "pending"},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertIsNone(
                    store.set_caption(
                        "umo-b", first["image_id"], now=2_000_010.0, **kwargs
                    )
                )
                self.assertEqual(_all_rows(store.db_path), snapshot)
        self.assertIsNone(
            store.set_caption(
                "umo-a", "img_missing", status="ready", text="x", now=2_000_010.0
            )
        )
        self.assertIsNone(
            store.set_caption(
                "", first["image_id"], status="ready", text="x", now=2_000_010.0
            )
        )
        self.assertIsNone(
            store.set_caption(
                "umo-a", "", status="ready", text="x", now=2_000_010.0
            )
        )
        self.assertEqual(_all_rows(store.db_path), snapshot)
        self.assertEqual(snapshot[first["image_id"]]["caption"], "A 的描述")
        self.assertEqual(snapshot[second["image_id"]]["caption"], "B 的描述")

    def test_search_finds_caption_only_hits_within_umo(self) -> None:
        store = self._store()
        first = self._add(store, umo="umo-a", seed="a")
        second = self._add(store, umo="umo-b", seed="b")
        caption = "窗台上的橘猫正在晒太阳"
        store.set_caption(
            "umo-a",
            first["image_id"],
            status="ready",
            text=caption,
            model="vision-mini",
            now=2_000_000.0,
        )
        store.set_caption(
            "umo-b",
            second["image_id"],
            status="ready",
            text=caption,
            model="vision-mini",
            now=2_000_000.0,
        )
        found = store.search("umo-a", "橘猫", now=2_000_000.0)
        self.assertEqual([row["image_id"] for row in found], [first["image_id"]])
        self.assertEqual(found[0]["caption"], caption)
        self.assertEqual(found[0]["ocr_text"], "")
        self.assertEqual(found[0]["user_note"], "")
        self.assertEqual(
            [
                row["image_id"]
                for row in store.search("umo-a", "窗台 晒太阳", now=2_000_000.0)
            ],
            [first["image_id"]],
        )
        self.assertEqual(store.search("umo-a", "不存在的词", now=2_000_000.0), [])
        self.assertEqual(
            [
                row["image_id"]
                for row in store.search("umo-b", "橘猫", now=2_000_000.0)
            ],
            [second["image_id"]],
        )
        self.assertEqual(store.search("umo-c", "橘猫", now=2_000_000.0), [])

    def test_failed_status_keeps_old_caption_searchable(self) -> None:
        store = self._store()
        rec = self._add(store)
        store.set_caption(
            "umo-a",
            rec["image_id"],
            status="ready",
            text="海边日落的旧描述",
            model="old-model",
            now=2_000_000.0,
        )
        store.set_caption(
            "umo-a",
            rec["image_id"],
            status="failed",
            error="新一次描述失败",
            now=2_000_010.0,
        )
        found = store.search("umo-a", "海边日落", now=2_000_020.0)
        self.assertEqual([row["image_id"] for row in found], [rec["image_id"]])
        self.assertEqual(found[0]["caption_status"], "failed")
        self.assertEqual(found[0]["caption"], "海边日落的旧描述")
        self.assertEqual(found[0]["caption_error"], "新一次描述失败")
        self.assertEqual(found[0]["caption_updated_at"], 2_000_000.0)
        self.assertEqual(found[0]["caption_attempted_at"], 2_000_010.0)

    def test_existing_ocr_and_note_search_still_work(self) -> None:
        store = self._store()
        ocr_row = self._add(store, umo="umo-a", seed="ocr")
        note_row = self._add(store, umo="umo-a", seed="note")
        store.set_ocr(
            "umo-a",
            ocr_row["image_id"],
            status="ready",
            text="票价 128 元 座位 B12",
            engine="fake-ocr",
            now=2_000_000.0,
        )
        store.pin(
            "umo-a",
            note_row["image_id"],
            note="记住这张蓝色海报",
            now=2_000_000.0,
        )
        self.assertEqual(
            [
                row["image_id"]
                for row in store.search("umo-a", "票价 128", now=2_000_001.0)
            ],
            [ocr_row["image_id"]],
        )
        self.assertEqual(
            [
                row["image_id"]
                for row in store.search("umo-a", "蓝色海报", now=2_000_001.0)
            ],
            [note_row["image_id"]],
        )
        self.assertEqual(store.search("umo-a", "128 蓝色", now=2_000_001.0), [])
        self.assertEqual(store.search("umo-b", "票价 128", now=2_000_001.0), [])
        self.assertEqual(store.search("umo-b", "蓝色海报", now=2_000_001.0), [])

    def test_ttl_still_removes_unpinned_with_caption_and_keeps_pinned(self) -> None:
        store = self._store()
        pinned = self._add(store, seed="pinned", now=1_000_000.0)
        unpinned = self._add(store, seed="unpinned", now=1_000_000.0)
        store.pin(
            "umo-a", pinned["image_id"], note="留住这张", now=1_000_000.0
        )
        store.set_caption(
            "umo-a",
            pinned["image_id"],
            status="ready",
            text="值得留下的描述",
            model="m",
            now=1_000_000.0,
        )
        store.set_caption(
            "umo-a",
            unpinned["image_id"],
            status="ready",
            text="会过期的描述",
            model="m",
            now=1_000_000.0,
        )
        future = 1_000_000.0 + 31 * 86400
        result = store.prune(now=future)
        self.assertEqual(result["removed"], 1)
        self.assertIsNotNone(store.get("umo-a", pinned["image_id"], now=future))
        self.assertIsNone(store.get("umo-a", unpinned["image_id"], now=future))
        self.assertEqual(
            [
                row["image_id"]
                for row in store.search("umo-a", "值得留下", now=future)
            ],
            [pinned["image_id"]],
        )
        self.assertEqual(store.search("umo-a", "会过期", now=future), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
