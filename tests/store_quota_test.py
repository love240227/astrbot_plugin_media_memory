"""Offline unit tests for per-UMO image quotas and pin limits (AUD-009).

Run with AstrBot's venv Python:
  <astrbot-venv>/Scripts/python.exe -X utf8 -B tests/store_quota_test.py

Pure stdlib + sqlite3; ``core/store.py`` is loaded directly by file path (no
AstrBot/PIL/plugin package). Temporary SQLite files live under
``tests/_quota_tmp`` and are removed on teardown.

Covers: per-UMO count/byte LRU (never cross-UMO eviction), pinned-full session
only blocks itself, global caps reject without evicting, pin limits (per-UMO
and total, historical pins grandfathered), unpin semantics, delete scope,
stats scope/total keys, and read-path/prune per-UMO maintenance.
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
from typing import Any

HERE = Path(__file__).resolve().parents[1]
_TMP_ROOT = HERE / "tests" / "_quota_tmp"
_STORE_PATH = HERE / "core" / "store.py"


def _load_store_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_media_memory_store_quota_test", _STORE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_STORE_PATH.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_store_module = _load_store_module()
MediaStore = _store_module.MediaStore
SCHEMA_VERSION = _store_module.SCHEMA_VERSION

NOW = 1_700_000_000.0
_SEQ = [0]


def setUpModule() -> None:
    _TMP_ROOT.mkdir(parents=True, exist_ok=True)


def tearDownModule() -> None:
    try:
        _TMP_ROOT.rmdir()
    except OSError:
        pass


def _raw(store: Any, umo: str, image_id: str, *, now: float = NOW) -> dict[str, Any] | None:
    return store.get(umo, image_id, now=now)


class StoreQuotaTests(unittest.TestCase):
    store: Any = None

    def setUp(self) -> None:
        self.root = _TMP_ROOT / f"quota_{secrets.token_hex(8)}"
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

    def _add(
        self,
        store: Any,
        umo: str = "umo-a",
        *,
        size: int = 20,
        now: float = NOW,
    ) -> tuple[dict[str, Any] | None, str]:
        _SEQ[0] += 1
        raw = (f"img-{_SEQ[0]}-" + "x" * max(0, size - 8)).encode("utf-8")
        return store.add_archive(
            umo=umo,
            sha256=hashlib.sha256(raw).hexdigest(),
            blob=raw,
            ext="png",
            mime="image/png",
            width=4,
            height=4,
            source_kind="current",
            message_id="m-1",
            sender_id="10001",
            now=now,
        )

    def _add_raw(
        self,
        store: Any,
        umo: str,
        raw: bytes,
        *,
        now: float = NOW,
    ) -> tuple[dict[str, Any] | None, str]:
        return store.add_archive(
            umo=umo,
            sha256=hashlib.sha256(raw).hexdigest(),
            blob=raw,
            ext="png",
            mime="image/png",
            width=4,
            height=4,
            source_kind="current",
            message_id="m-1",
            sender_id="10001",
            now=now,
        )

    def _add_ok(self, store: Any, umo: str = "umo-a", *, size: int = 20, now: float = NOW) -> dict[str, Any]:
        row, reason = self._add(store, umo, size=size, now=now)
        self.assertIsNotNone(row, reason)
        self.assertEqual(reason, "created")
        assert row is not None
        return row

    # ── 1. cross-UMO eviction stays inside the UMO ───────────────────────────

    def test_cross_umo_eviction_never_touches_other_session(self) -> None:
        store = self._open(retention_days=30, max_images=2)
        a1 = self._add_ok(store, "umo-a", now=NOW + 1)
        a2 = self._add_ok(store, "umo-a", now=NOW + 2)
        b1 = self._add_ok(store, "umo-b", now=NOW + 3)
        b2 = self._add_ok(store, "umo-b", now=NOW + 4)
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["images"], 2)
        self.assertEqual(store.stats("umo-b", now=NOW + 10)["images"], 2)

        b3 = self._add_ok(store, "umo-b", now=NOW + 5)
        # Only umo-b's oldest row is evicted; umo-a is untouched.
        self.assertIsNone(_raw(store, "umo-b", b1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b3["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a2["image_id"], now=NOW + 10))
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["images"], 2)
        self.assertEqual(store.stats(now=NOW + 10)["images_total"], 4)
        self.assertTrue((self.root / a1["blob_rel"]).is_file())
        self.assertFalse((self.root / b1["blob_rel"]).exists())

    # ── 2. a pinned-full session only locks itself ───────────────────────────

    def test_pinned_full_session_does_not_block_other_sessions(self) -> None:
        store = self._open(retention_days=30, max_images=2)
        a1 = self._add_ok(store, "umo-a", now=NOW + 1)
        a2 = self._add_ok(store, "umo-a", now=NOW + 2)
        self.assertIsNotNone(store.pin("umo-a", a1["image_id"], now=NOW + 1))
        self.assertIsNotNone(store.pin("umo-a", a2["image_id"], now=NOW + 2))

        # umo-b can still fill its own quota (old global pool would refuse).
        b1 = self._add_ok(store, "umo-b", now=NOW + 3)
        b2 = self._add_ok(store, "umo-b", now=NOW + 4)
        self.assertEqual(store.stats("umo-b", now=NOW + 10)["images"], 2)

        # umo-a itself is full of pinned rows -> quota_full, nothing deleted.
        a3, reason = self._add(store, "umo-a", now=NOW + 5)
        self.assertIsNone(a3)
        self.assertEqual(reason, "quota_full")
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["images"], 2)
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["pinned"], 2)
        self.assertIsNotNone(_raw(store, "umo-a", a1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a2["image_id"], now=NOW + 10))

        # umo-b still evicts only its own oldest row.
        b3 = self._add_ok(store, "umo-b", now=NOW + 6)
        self.assertIsNone(_raw(store, "umo-b", b1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b3["image_id"], now=NOW + 10))
        self.assertEqual(store.stats(now=NOW + 10)["images_total"], 4)

    # ── 3. global caps reject only; never evict ──────────────────────────────

    def test_global_count_cap_rejects_without_evicting_anyone(self) -> None:
        store = self._open(retention_days=30, max_images=2, max_total_images=3)
        a1 = self._add_ok(store, "umo-a", now=NOW + 1)
        a2 = self._add_ok(store, "umo-a", now=NOW + 2)
        b1 = self._add_ok(store, "umo-b", now=NOW + 3)
        self.assertEqual(store.stats(now=NOW + 10)["images_total"], 3)

        # umo-b has room under its own quota, but the global cap is reached:
        # rejected up front and NO existing row (own or other UMO) is evicted.
        b2, reason = self._add(store, "umo-b", now=NOW + 4)
        self.assertIsNone(b2)
        self.assertEqual(reason, "quota_full")
        for umo, row in (("umo-a", a1), ("umo-a", a2), ("umo-b", b1)):
            self.assertIsNotNone(_raw(store, umo, row["image_id"], now=NOW + 10))
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["images"], 2)
        self.assertEqual(store.stats("umo-b", now=NOW + 10)["images"], 1)

        # Same-UMO addition when already at the cap: the pre-check runs before
        # own-UMO eviction, so the old rows of umo-a are not deleted either.
        a3, reason = self._add(store, "umo-a", now=NOW + 5)
        self.assertIsNone(a3)
        self.assertEqual(reason, "quota_full")
        self.assertIsNotNone(_raw(store, "umo-a", a1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a2["image_id"], now=NOW + 10))

        # A brand-new UMO is rejected at the cap.
        c1, reason = self._add(store, "umo-c", now=NOW + 6)
        self.assertIsNone(c1)
        self.assertEqual(reason, "quota_full")

        # Freeing a slot (delete) allows new archives again.
        self.assertTrue(store.delete_image("umo-a", a1["image_id"]))
        b2 = self._add_ok(store, "umo-b", now=NOW + 7)
        self.assertIsNotNone(_raw(store, "umo-b", b2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b1["image_id"], now=NOW + 10))
        self.assertEqual(store.stats(now=NOW + 10)["images_total"], 3)

    def test_global_byte_cap_rejects_without_evicting_anyone(self) -> None:
        store = self._open(
            retention_days=30, max_images=10, max_bytes=10_000, max_total_bytes=300
        )
        a1, r1 = self._add_raw(store, "umo-a", b"a" * 100, now=NOW + 1)
        a2, r2 = self._add_raw(store, "umo-a", b"b" * 100, now=NOW + 2)
        b1, r3 = self._add_raw(store, "umo-b", b"c" * 50, now=NOW + 3)
        self.assertEqual((r1, r2, r3), ("created", "created", "created"))
        assert a1 is not None and a2 is not None and b1 is not None

        over, reason = self._add_raw(store, "umo-c", b"d" * 60, now=NOW + 4)
        self.assertIsNone(over)
        self.assertEqual(reason, "quota_full")
        for umo, row in (("umo-a", a1), ("umo-a", a2), ("umo-b", b1)):
            self.assertIsNotNone(_raw(store, umo, row["image_id"], now=NOW + 10))

        fits, reason = self._add_raw(store, "umo-b", b"e" * 40, now=NOW + 5)
        self.assertIsNotNone(fits, reason)
        self.assertEqual(reason, "created")
        assert fits is not None
        # Total is now 290/300: another 20 bytes would exceed the shared cap.
        too_big, reason = self._add_raw(store, "umo-b", b"f" * 20, now=NOW + 6)
        self.assertIsNone(too_big)
        self.assertEqual(reason, "quota_full")
        self.assertIsNotNone(_raw(store, "umo-b", fits["image_id"], now=NOW + 10))
        self.assertEqual(store.stats(now=NOW + 10)["bytes_total"], 290)

    # ── 4. per-UMO byte quota ────────────────────────────────────────────────

    def test_per_umo_byte_quota_evicts_only_same_session(self) -> None:
        store = self._open(retention_days=30, max_images=10, max_bytes=250)
        a1, _ = self._add_raw(store, "umo-a", b"a" * 100, now=NOW + 1)
        a2, _ = self._add_raw(store, "umo-a", b"b" * 100, now=NOW + 2)
        assert a1 is not None and a2 is not None
        a3, reason = self._add_raw(store, "umo-a", b"c" * 100, now=NOW + 3)
        self.assertEqual(reason, "created")
        assert a3 is not None
        # 100+100+100 > 250 -> umo-a's oldest row evicted; the other two stay.
        self.assertIsNone(_raw(store, "umo-a", a1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a3["image_id"], now=NOW + 10))
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["bytes"], 200)

        # umo-b has its own 250-byte budget; global bytes exceed it but there
        # is no global byte cap configured.
        b1, _ = self._add_raw(store, "umo-b", b"d" * 100, now=NOW + 4)
        b2, _ = self._add_raw(store, "umo-b", b"e" * 100, now=NOW + 5)
        assert b1 is not None and b2 is not None
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["images"], 2)
        self.assertEqual(store.stats("umo-b", now=NOW + 10)["images"], 2)
        self.assertEqual(store.stats(now=NOW + 10)["bytes_total"], 400)

        b3, reason = self._add_raw(store, "umo-b", b"f" * 100, now=NOW + 6)
        self.assertEqual(reason, "created")
        assert b3 is not None
        self.assertIsNone(_raw(store, "umo-b", b1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b3["image_id"], now=NOW + 10))
        # umo-a untouched by umo-b's byte eviction.
        self.assertIsNotNone(_raw(store, "umo-a", a2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a3["image_id"], now=NOW + 10))

    # ── 5. pin limits: per-UMO + grandfathering ──────────────────────────────

    def test_pin_limit_per_umo_grandfathers_existing_pins(self) -> None:
        store = self._open(retention_days=30, max_images=5)
        rows = [self._add_ok(store, "umo-a", now=NOW + i) for i in range(4)]
        # Historical pins created before limits existed (unlimited store.pin).
        for row in rows[:3]:
            self.assertEqual(
                store.pin("umo-a", row["image_id"], note="历史置顶", now=NOW + 1)["pinned"], 1
            )
        self.assertEqual(store.pin_counts("umo-a"), (3, 3))

        # Limit=2 already exceeded by history: new pin is rejected, old stay.
        row, why = store.pin_checked(
            "umo-a", rows[3]["image_id"], max_per_umo=2, now=NOW + 5
        )
        self.assertIsNone(row)
        self.assertEqual(why, "pin_limit_umo")
        self.assertEqual(_raw(store, "umo-a", rows[3]["image_id"], now=NOW + 10)["pinned"], 0)
        for row in rows[:3]:
            self.assertEqual(_raw(store, "umo-a", row["image_id"], now=NOW + 10)["pinned"], 1)
        self.assertEqual(store.pin_counts("umo-a"), (3, 3))

        # Already-pinned (grandfathered) rows can still be edited (note only);
        # pinned_at is unchanged and the limit does not block it.
        pinned_at = _raw(store, "umo-a", rows[0]["image_id"], now=NOW + 10)["pinned_at"]
        row, why = store.pin_checked(
            "umo-a", rows[0]["image_id"], note="补备注", max_per_umo=2, max_total=1, now=NOW + 6
        )
        self.assertIsNotNone(row)
        self.assertEqual(why, "already_pinned")
        assert row is not None
        self.assertEqual(row["user_note"], "补备注")
        self.assertEqual(row["pinned_at"], pinned_at)
        self.assertEqual(row["pinned"], 1)

        # Compatibility wrapper returns only the row and honours the limits.
        self.assertIsNone(
            store.pin("umo-a", rows[3]["image_id"], max_per_umo=2, now=NOW + 7)
        )
        self.assertEqual(_raw(store, "umo-a", rows[3]["image_id"], now=NOW + 10)["pinned"], 0)

        # Missing row / cross-UMO id -> not_found.
        self.assertEqual(store.pin_checked("umo-a", "img_missing"), (None, "not_found"))
        self.assertEqual(
            store.pin_checked("umo-b", rows[3]["image_id"]), (None, "not_found")
        )

        # The limit is a hard cap on pinned rows: with 3 historical pins and a
        # limit of 2, unpinning one still leaves 2 (>= 2), so a new pin is
        # still rejected; unpinning a second row leaves 1 and the 4th image
        # can be pinned.
        un = store.unpin("umo-a", rows[1]["image_id"])
        self.assertIsNotNone(un)
        self.assertEqual(store.pin_counts("umo-a"), (2, 2))
        row, why = store.pin_checked(
            "umo-a", rows[3]["image_id"], max_per_umo=2, now=NOW + 7.5
        )
        self.assertIsNone(row)
        self.assertEqual(why, "pin_limit_umo")
        store.unpin("umo-a", rows[2]["image_id"])
        self.assertEqual(store.pin_counts("umo-a"), (1, 1))
        row, why = store.pin_checked(
            "umo-a", rows[3]["image_id"], max_per_umo=2, now=NOW + 8
        )
        self.assertIsNotNone(row, why)
        self.assertEqual(why, "")
        assert row is not None
        self.assertEqual(row["pinned"], 1)
        self.assertEqual(row["pinned_at"], NOW + 8)
        self.assertEqual(store.pin_counts("umo-a"), (2, 2))

    # ── 6. pin limit total across UMOs ───────────────────────────────────────

    def test_pin_limit_total_across_umos(self) -> None:
        store = self._open(retention_days=30, max_images=5)
        a1 = self._add_ok(store, "umo-a", now=NOW + 1)
        b1 = self._add_ok(store, "umo-b", now=NOW + 2)
        c1 = self._add_ok(store, "umo-c", now=NOW + 3)

        row, why = store.pin_checked("umo-a", a1["image_id"], max_total=2, now=NOW + 1)
        self.assertIsNotNone(row, why)
        self.assertEqual(why, "")
        row, why = store.pin_checked("umo-b", b1["image_id"], max_total=2, now=NOW + 2)
        self.assertIsNotNone(row, why)
        self.assertEqual(why, "")
        self.assertEqual(store.pin_counts("umo-c"), (0, 2))

        row, why = store.pin_checked(
            "umo-c", c1["image_id"], max_per_umo=50, max_total=2, now=NOW + 3
        )
        self.assertIsNone(row)
        self.assertEqual(why, "pin_limit_total")
        self.assertEqual(_raw(store, "umo-c", c1["image_id"], now=NOW + 10)["pinned"], 0)

        # Already pinned also bypasses the total limit (note update only).
        row, why = store.pin_checked(
            "umo-a", a1["image_id"], note="补充", max_per_umo=1, max_total=1, now=NOW + 4
        )
        self.assertIsNotNone(row)
        self.assertEqual(why, "already_pinned")
        assert row is not None
        self.assertEqual(row["user_note"], "补充")

        # Unpin one -> the third UMO's pin succeeds again.
        store.unpin("umo-a", a1["image_id"])
        self.assertEqual(store.pin_counts("umo-c"), (0, 1))
        row, why = store.pin_checked(
            "umo-c", c1["image_id"], max_per_umo=50, max_total=2, now=NOW + 5
        )
        self.assertIsNotNone(row, why)
        self.assertEqual(why, "")
        assert row is not None
        self.assertEqual(row["pinned"], 1)
        self.assertEqual(store.pin_counts("umo-c"), (1, 2))

    # ── 7. unpin ─────────────────────────────────────────────────────────────

    def test_unpin_clears_pin_keeps_note_and_is_idempotent(self) -> None:
        store = self._open(retention_days=30, max_images=5)
        one = self._add_ok(store, "umo-a", now=NOW + 1)
        store.pin("umo-a", one["image_id"], note="记住这张", now=NOW + 1)
        pinned = _raw(store, "umo-a", one["image_id"], now=NOW + 2)
        self.assertEqual(pinned["pinned"], 1)
        self.assertEqual(pinned["pinned_at"], NOW + 1)
        self.assertEqual(pinned["user_note"], "记住这张")

        row = store.unpin("umo-a", one["image_id"])
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["pinned"], 0)
        self.assertIsNone(row["pinned_at"])
        self.assertEqual(row["user_note"], "记住这张")

        # Idempotent: unpinning again returns the row unchanged.
        again = store.unpin("umo-a", one["image_id"])
        self.assertIsNotNone(again)
        assert again is not None
        self.assertEqual(again["pinned"], 0)
        self.assertIsNone(again["pinned_at"])
        self.assertEqual(again["user_note"], "记住这张")

        self.assertIsNone(store.unpin("umo-a", "img_missing"))
        self.assertIsNone(store.unpin("umo-b", one["image_id"]))
        self.assertEqual(store.pin_counts("umo-a"), (0, 0))

        # After unpin the image is subject to normal TTL cleanup again.
        future = NOW + 31 * 86400
        self.assertIsNotNone(_raw(store, "umo-a", one["image_id"], now=NOW + 10))
        store.prune(now=future)
        self.assertIsNone(store.get("umo-a", one["image_id"], now=future))
        self.assertFalse((self.root / one["blob_rel"]).exists())

    # ── 8. delete pinned image + scope + counts released ─────────────────────

    def test_delete_pinned_image_releases_counts_and_file_scope(self) -> None:
        store = self._open(retention_days=30, max_images=2)
        a1 = self._add_ok(store, "umo-a", now=NOW + 1)
        a2 = self._add_ok(store, "umo-a", now=NOW + 2)
        self.pin_ok = store.pin("umo-a", a1["image_id"], now=NOW + 1)
        store.pin("umo-a", a2["image_id"], now=NOW + 2)
        self.assertEqual(store.pin_counts("umo-a"), (2, 2))

        # Cross-UMO delete is a no-op and does not touch the file or counts.
        self.assertFalse(store.delete_image("umo-b", a1["image_id"]))
        self.assertEqual(store.pin_counts("umo-a"), (2, 2))
        self.assertTrue((self.root / a1["blob_rel"]).is_file())

        self.assertTrue(store.delete_image("umo-a", a1["image_id"]))
        self.assertFalse((self.root / a1["blob_rel"]).exists())
        self.assertIsNone(_raw(store, "umo-a", a1["image_id"], now=NOW + 10))
        self.assertEqual(store.pin_counts("umo-a"), (1, 1))
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["images"], 1)
        self.assertEqual(store.stats("umo-a", now=NOW + 10)["pinned"], 1)

        # A new archive now fits again (the deleted row released its slot).
        a3 = self._add_ok(store, "umo-a", now=NOW + 3)
        self.assertIsNotNone(_raw(store, "umo-a", a3["image_id"], now=NOW + 10))
        self.assertFalse(store.delete_image("umo-a", "img_missing"))

    # ── 9. stats keys/scope and read-path/prune per-UMO maintenance ──────────

    def test_stats_reports_scope_and_total_keys(self) -> None:
        store = self._open(retention_days=30, max_images=5)
        a1, _ = self._add_raw(store, "umo-a", b"a" * 30, now=NOW + 1)
        a2, _ = self._add_raw(store, "umo-a", b"b" * 40, now=NOW + 2)
        b1, _ = self._add_raw(store, "umo-b", b"c" * 50, now=NOW + 3)
        assert a1 is not None and a2 is not None and b1 is not None
        store.pin("umo-a", a1["image_id"], now=NOW + 1)

        scoped = store.stats("umo-a", now=NOW + 10)
        self.assertEqual(
            scoped,
            {
                "images": 2,
                "bytes": 70,
                "pinned": 1,
                "images_total": 3,
                "bytes_total": 120,
                "pinned_total": 1,
            },
        )
        overall = store.stats(now=NOW + 10)
        self.assertEqual(overall["images"], 3)
        self.assertEqual(overall["bytes"], 120)
        self.assertEqual(overall["pinned"], 1)
        self.assertEqual(overall["images_total"], 3)
        self.assertEqual(overall["bytes_total"], 120)
        self.assertEqual(overall["pinned_total"], 1)

    def test_stats_scoped_maintenance_does_not_evict_other_umos(self) -> None:
        store = self._open(retention_days=30, max_images=3)
        a1 = self._add_ok(store, "umo-a", now=NOW + 1)
        a2 = self._add_ok(store, "umo-a", now=NOW + 2)
        a3 = self._add_ok(store, "umo-a", now=NOW + 3)
        b1 = self._add_ok(store, "umo-b", now=NOW + 4)
        store.close()
        self.store = None

        # DELTA-13: Reopen with smaller per-UMO quota; pure read stats() does NOT mutate DB.
        store = self._open(retention_days=30, max_images=2)
        st = store.stats("umo-a", now=NOW + 10)
        self.assertEqual(st["images"], 3)
        self.assertEqual(st["images_total"], 4)
        # Explicit prune() enforces per-UMO quota without touching umo-b.
        pruned = store.prune(now=NOW + 10)
        self.assertEqual(pruned["removed"], 1)
        st_after = store.stats("umo-a", now=NOW + 10)
        self.assertEqual(st_after["images"], 2)
        self.assertEqual(st_after["images_total"], 3)
        self.assertIsNone(_raw(store, "umo-a", a1["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a2["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-a", a3["image_id"], now=NOW + 10))
        self.assertIsNotNone(_raw(store, "umo-b", b1["image_id"], now=NOW + 10))

    def test_read_path_and_prune_maintain_each_umo_independently(self) -> None:
        store = self._open(retention_days=30, max_images=4)
        a = [self._add_ok(store, "umo-a", now=NOW + i) for i in range(3)]
        b = [self._add_ok(store, "umo-b", now=NOW + 10 + i) for i in range(3)]
        store.close()
        self.store = None

        # Reopen at max_images=2: both UMOs are over quota.
        store = self._open(retention_days=30, max_images=2)
        # DELTA-13: Read-path calls (latest/get/search/caption_candidates/stats)
        # never delete rows or run write transactions.
        self.assertIsNotNone(store.latest("umo-a", now=NOW + 20))
        self.assertEqual(store._umo_stats_locked("umo-a")[0], 3)
        self.assertEqual(store._umo_stats_locked("umo-b")[0], 3)

        # Global prune() maintenance evicts per UMO only (never across):
        # each UMO keeps its two newest rows; total ends at 4, not 2.
        result = store.prune(now=NOW + 20)
        self.assertEqual(result["removed"], 2)
        self.assertEqual(store.stats(now=NOW + 20)["images_total"], 4)
        self.assertIsNone(_raw(store, "umo-a", a[0]["image_id"], now=NOW + 20))
        self.assertIsNotNone(_raw(store, "umo-a", a[1]["image_id"], now=NOW + 20))
        self.assertIsNotNone(_raw(store, "umo-a", a[2]["image_id"], now=NOW + 20))
        self.assertIsNone(_raw(store, "umo-b", b[0]["image_id"], now=NOW + 20))
        self.assertIsNotNone(_raw(store, "umo-b", b[1]["image_id"], now=NOW + 20))
        self.assertIsNotNone(_raw(store, "umo-b", b[2]["image_id"], now=NOW + 20))

        # Global prune reports rows removed by its per-UMO enforcement.
        store.close()
        self.store = None
        store = self._open(retention_days=30, max_images=4)
        c = [self._add_ok(store, "umo-c", now=NOW + 30 + i) for i in range(3)]
        d = [self._add_ok(store, "umo-d", now=NOW + 40 + i) for i in range(3)]
        store.close()
        self.store = None
        store = self._open(retention_days=30, max_images=2)
        pruned = store.prune(now=NOW + 60)
        self.assertEqual(pruned["removed"], 2)
        self.assertEqual(store.stats(now=NOW + 60)["images_total"], 8)
        for umo, rows in (("umo-c", c), ("umo-d", d)):
            self.assertIsNone(_raw(store, umo, rows[0]["image_id"], now=NOW + 60))
            self.assertIsNotNone(_raw(store, umo, rows[1]["image_id"], now=NOW + 60))
            self.assertIsNotNone(_raw(store, umo, rows[2]["image_id"], now=NOW + 60))

    def test_delta13_read_filters_expired_without_mutating_and_indexes_exist(self) -> None:
        store = self._open(retention_days=30, max_images=5)
        old = self._add_ok(store, "umo-a", now=NOW)
        store.set_caption("umo-a", old["image_id"], status="ready", text="过期关键词", model="m", now=NOW)
        future = NOW + 40 * 86400
        # Read paths hide expired unpinned rows without executing DELETE.
        self.assertIsNone(store.get("umo-a", old["image_id"], now=future))
        self.assertIsNone(store.latest("umo-a", now=future))
        self.assertEqual(store.search("umo-a", "过期关键词", now=future), [])
        self.assertEqual(store.caption_candidates("umo-a", now=future), [])
        self.assertEqual(store.stats("umo-a", now=future)["images"], 0)
        # Underlying row and file remain untouched until prune()/write runs.
        raw_count = int(store._db.execute("SELECT COUNT(*) AS n FROM images").fetchone()["n"])
        self.assertEqual(raw_count, 1)
        self.assertTrue((store.data_dir / old["blob_rel"]).is_file())
        # Required indexes exist while staying on SCHEMA_VERSION=4.
        indexes = {
            str(r["name"])
            for r in store._db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        self.assertIn("idx_images_pinned_seen", indexes)
        self.assertIn("idx_video_notes_umo_key", indexes)

    # ── TTL is still global (existing semantics) ─────────────────────────────

    def test_ttl_expired_unpinned_rows_still_pruned_globally(self) -> None:
        store = self._open(retention_days=30, max_images=5)
        old_a = self._add_ok(store, "umo-a", now=NOW)
        old_b = self._add_ok(store, "umo-b", now=NOW)
        pinned_b = self._add_ok(store, "umo-b", now=NOW)
        store.pin("umo-b", pinned_b["image_id"], now=NOW)
        fresh_a = self._add_ok(store, "umo-a", now=NOW + 40 * 86400)

        # Any read for umo-a triggers TTL cleanup for all UMOs (as before).
        self.assertIsNotNone(_raw(store, "umo-a", fresh_a["image_id"], now=NOW + 40 * 86400))
        self.assertIsNone(store.get("umo-a", old_a["image_id"], now=NOW + 40 * 86400))
        self.assertIsNone(store.get("umo-b", old_b["image_id"], now=NOW + 40 * 86400))
        self.assertIsNotNone(
            store.get("umo-b", pinned_b["image_id"], now=NOW + 40 * 86400)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
