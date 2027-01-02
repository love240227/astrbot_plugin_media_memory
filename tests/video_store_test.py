"""Offline SQLite/file-layout tests for video_jobs/video_notes (P3).

Covers: v2->v3 additive idempotent migration with old images/captions intact,
UMO isolation/random ids, job lifecycle + startup interruption, idempotent
enqueue states, persisted rate limits, queue limit, TTL/200/1GB LRU with
directory removal, old job pruning, orphan cleanup and tmp clearing that never
touches files outside the plugin's video/video_tmp roots.

Run: projects\\astrbot\\.venv\\Scripts\\python.exe -X utf8 -B tests/video_store_test.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
import unittest
from pathlib import Path

from _tmpdir import make_temp_dir  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))

from astrbot_plugin_media_memory.core.store import SCHEMA_VERSION, MediaStore  # noqa: E402
from astrbot_plugin_media_memory.core.video_store import VideoStore  # noqa: E402

_TEST_TMP_ROOT = HERE / "_tmp_selftest" / "media_memory_video_store_test"
_TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)


def _raw_db(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(path), timeout=5.0)


class VideoStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_temp_dir("store-", _TEST_TMP_ROOT)
        self.store = MediaStore(self.root)
        self.vs = VideoStore(self.store)

    def tearDown(self) -> None:
        self.store.close()
        shutil.rmtree(self.root, ignore_errors=True)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _reopen(self) -> None:
        self.store.close()
        self.store = MediaStore(self.root)
        self.vs = VideoStore(self.store)

    def _add_image(self, *, caption: str = "") -> dict:
        raw = b"legacy image bytes"
        record, status = self.store.add_archive(
            umo="umo-img",
            sha256=hashlib.sha256(raw).hexdigest(),
            blob=raw,
            ext="png",
            mime="image/png",
            width=8,
            height=8,
            source_kind="current",
            message_id="m-img",
            sender_id="10001",
            now=1_000_000.0,
        )
        assert record is not None and status == "created"
        if caption:
            self.store.set_caption(
                "umo-img", record["image_id"], status="ready", text=caption, model="m", now=1_000_010.0
            )
        return record

    def _make_note(
        self,
        *,
        umo: str = "umo-a",
        source_key: str = "url:k1",
        created_at: float = 1000.0,
        last_used_at: float | None = None,
        frame_sizes: tuple[int, ...] = (10, 10),
        note_status: str = "ready",
        title: str = "标题",
        description: str = "平台描述",
        author: str = "作者",
        transcript: tuple[str, ...] = ("转写词",),
        note_text: str = "要点文字",
        frames_text: str | None = None,
        note_json: str | None = None,
        note_error: str = "",
        video_id: str | None = None,
    ) -> tuple[dict, dict]:
        job = self.vs.create_job(
            umo=umo,
            source_kind="bilibili",
            source_key=source_key,
            pipeline_version="p3-v1",
            source_url="https://www.bilibili.com/video/BV1AUM663Exh/",
            now=created_at - 1.0,
        )
        vid = video_id or self.vs.new_video_id()
        frames_dir = self.vs.video_dir / vid / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for index, size in enumerate(frame_sizes, 1):
            path = frames_dir / f"frame_{index:02d}.jpg"
            path.write_bytes(b"x" * int(size))
            frames.append(
                {
                    "index": index,
                    "time_s": float(index),
                    "rel_path": f"video/{vid}/frames/{path.name}",
                    "bytes": int(size),
                    "ocr_text": f"帧文字{index}",
                    "visual_description": f"画面描述{index}",
                }
            )
        if note_json is None and note_status == "ready":
            note_json = json.dumps(
                {
                    "topic": "主题",
                    "summary": "摘要",
                    "key_points": [{"t_start": 0, "t_end": 1, "text": "要点"}],
                    "visual_notes": [],
                    "uncertain": [],
                    "coverage_note": "覆盖",
                },
                ensure_ascii=False,
            )
        segments = [
            {"start": float(i), "end": float(i) + 0.8, "text": text}
            for i, text in enumerate(transcript)
        ]
        note = self.vs.create_note(
            video_id=vid,
            job_id=job["job_id"],
            umo=umo,
            source_kind="bilibili",
            source_key=source_key,
            pipeline_version="p3-v1",
            title=title,
            description=description,
            author_name=author,
            segments=segments,
            frames=frames,
            frames_text=frames_text,
            note_text=note_text,
            note_json=note_json or "",
            note_model="fake:model",
            note_status=note_status,
            note_error=note_error if note_status != "ready" else "",
            created_at=created_at,
            last_used_at=last_used_at if last_used_at is not None else created_at,
        )
        return job, note

    # ── migration ───────────────────────────────────────────────────────────

    def test_schema_v2_to_v3_is_additive_idempotent_and_keeps_old_data(self) -> None:
        image = self._add_image(caption="旧的好描述")
        self.store.close()
        # Turn the just-created file into a v2 database: no video tables.
        with _raw_db(self.root / "media.sqlite3") as conn:
            conn.execute("DROP TABLE video_jobs")
            conn.execute("DROP TABLE video_notes")
            conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
            conn.commit()
        self.assertEqual(SCHEMA_VERSION, 4)
        self.store = MediaStore(self.root)
        self.vs = VideoStore(self.store)
        with _raw_db(self.root / "media.sqlite3") as conn:
            names = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            self.assertIn("video_jobs", names)
            self.assertIn("video_notes", names)
            self.assertEqual(meta["schema_version"], "4")
            job_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(video_jobs)").fetchall()
            }
            note_columns = {
                row[1] for row in conn.execute("PRAGMA table_info(video_notes)").fetchall()
            }
        self.assertTrue(
            {
                "job_id",
                "umo",
                "source_kind",
                "source_key",
                "source_url",
                "display_name",
                "platform_ident",
                "pipeline_version",
                "status",
                "stage",
                "error_code",
                "error_hint",
                "created_at",
                "started_at",
                "finished_at",
                "note_id",
                "updated_at",
            }
            <= job_columns
        )
        self.assertTrue(
            {
                "video_id",
                "job_id",
                "umo",
                "source_kind",
                "source_url",
                "platform_ident",
                "title",
                "description",
                "author_name",
                "stats_json",
                "duration_s",
                "transcript_json",
                "transcript_text",
                "speech_detected",
                "frames_json",
                "note_status",
                "note_json",
                "note_text",
                "note_model",
                "note_error",
                "note_updated_at",
                "created_at",
                "last_used_at",
            }
            <= note_columns
        )
        # Old image row/caption/file survive; meta became 3.
        kept = self.store.get("umo-img", image["image_id"], now=1_000_020.0)
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertEqual(kept["caption"], "旧的好描述")
        self.assertEqual(kept["caption_status"], "ready")
        self.assertEqual((self.root / kept["blob_rel"]).read_bytes(), b"legacy image bytes")
        # Re-open (idempotent): same schema, same data, no duplicate/default churn.
        first_columns = (sorted(job_columns), sorted(note_columns))
        self._reopen()
        with _raw_db(self.root / "media.sqlite3") as conn:
            again_job = sorted(
                row[1] for row in conn.execute("PRAGMA table_info(video_jobs)").fetchall()
            )
            again_note = sorted(
                row[1] for row in conn.execute("PRAGMA table_info(video_notes)").fetchall()
            )
            self.assertEqual(
                dict(conn.execute("SELECT key, value FROM meta").fetchall())["schema_version"],
                "4",
            )
        self.assertEqual((again_job, again_note), first_columns)
        self.assertEqual(self.store.stats(now=1_000_020.0)["images"], 1)

    # ── isolation / ids / CRUD ───────────────────────────────────────────────

    def test_umo_isolation_random_ids_and_undo_scope(self) -> None:
        job_a, note_a = self._make_note(umo="umo-a", source_key="url:same")
        job_b, note_b = self._make_note(umo="umo-b", source_key="url:same")
        self.assertTrue(job_a["job_id"].startswith("job_"))
        self.assertTrue(note_a["video_id"].startswith("vid_"))
        self.assertNotEqual(job_a["job_id"], job_b["job_id"])
        self.assertNotEqual(note_a["video_id"], note_b["video_id"])
        # Same source in a different UMO is not reused.
        result = self.vs.enqueue_or_reuse(
            umo="umo-c",
            source_kind="bilibili",
            source_key="url:same",
            pipeline_version="p3-v1",
            per_hour=100,
            per_day=100,
            queue_max=100,
            now=5000.0,
        )
        self.assertEqual(result["action"], "created")
        self.assertNotIn(result["job"]["job_id"], {job_a["job_id"], job_b["job_id"]})
        self.assertIsNone(self.vs.get_note("umo-b", note_a["video_id"]))
        self.assertIsNone(self.vs.get_note("umo-a", note_b["video_id"]))
        self.assertEqual(self.vs.get_note("umo-a", note_a["video_id"])["umo"], "umo-a")
        self.assertEqual(self.vs.search_notes("umo-b", "转写词")[0]["video_id"], note_b["video_id"])
        self.assertEqual(self.vs.latest_note("umo-a")["video_id"], note_a["video_id"])
        self.assertIsNone(self.vs.get_note("", note_a["video_id"]))
        self.assertIsNone(self.vs.get_note("umo-a", "vid_missing"))

    def test_job_lifecycle_defaults_updates_and_recovery(self) -> None:
        job = self.vs.create_job(
            umo="umo-a",
            source_kind="bilibili",
            source_key="url:k",
            pipeline_version="p3-v1",
            source_url="https://www.bilibili.com/video/BV1AUM663Exh/",
            platform_ident="BV1AUM663Exh",
            display_name="name",
            requested_message_id="m1",
            requested_sender_id="u1",
            now=100.0,
        )
        self.assertEqual(job["status"], "queued")
        self.assertEqual(job["stage"], "queued")
        self.assertEqual(job["requested_message_id"], "m1")
        self.assertIsNone(job["started_at"])
        self.assertIsNone(job["finished_at"])
        self.assertTrue(self.vs.mark_running(job["job_id"], stage="extracting", now=110.0))
        self.assertFalse(self.vs.mark_running(job["job_id"], now=111.0))
        running = self.vs.get_job(job["job_id"])
        self.assertEqual((running["status"], running["stage"], running["started_at"]), ("running", "extracting", 110.0))
        self.assertTrue(self.vs.set_stage(job["job_id"], "analyzing", now=120.0))
        updated = self.vs.update_job(job["job_id"], display_name="new name", now=121.0)
        self.assertEqual((updated["display_name"], updated["stage"], updated["updated_at"]), ("new name", "analyzing", 121.0))
        with self.assertRaises(ValueError):
            self.vs.update_job(job["job_id"], evil="x")

        # queued + running -> interrupted; failed/ready are left untouched.
        queued = self.vs.create_job(umo="umo-a", source_kind="bilibili", source_key="url:q", pipeline_version="p3-v1", now=130.0)
        failed = self.vs.create_job(umo="umo-a", source_kind="bilibili", source_key="url:f", pipeline_version="p3-v1", now=131.0)
        self.vs.fail_job(failed["job_id"], "extract_failed", error_hint="e", now=140.0)
        ready_job = self.vs.create_job(umo="umo-a", source_kind="bilibili", source_key="url:r", pipeline_version="p3-v1", now=132.0)
        vid = self.vs.new_video_id()
        self.vs.create_note(video_id=vid, job_id=ready_job["job_id"], umo="umo-a", source_kind="bilibili", source_key="url:r", pipeline_version="p3-v1", created_at=150.0)
        count = self.vs.recover_interrupted(now=500.0)
        self.assertEqual(count, 2)
        for job_id in (job["job_id"], queued["job_id"]):
            row = self.vs.get_job(job_id)
            self.assertEqual(row["status"], "interrupted")
            self.assertEqual(row["error_code"], "interrupted_by_restart")
            self.assertEqual(row["finished_at"], 500.0)
        self.assertEqual(self.vs.get_job(failed["job_id"])["status"], "failed")
        self.assertEqual(self.vs.get_job(failed["job_id"])["finished_at"], 140.0)
        ready = self.vs.get_job(ready_job["job_id"])
        self.assertEqual((ready["status"], ready["note_id"], ready["stage"]), ("ready", vid, "done"))
        self.assertEqual(ready["finished_at"], 150.0)
        self.assertEqual(self.vs.recover_interrupted(now=600.0), 0)

    def test_create_note_fields_and_failed_note_keeps_job_ready(self) -> None:
        job = self.vs.create_job(umo="umo-a", source_kind="qq_video", source_key="sha256:abc", pipeline_version="p3-v1", display_name="clip.mp4", now=10.0)
        self.vs.mark_running(job["job_id"], now=11.0)
        segments = [{"start": 0.0, "end": 1.5, "text": "第一句"}, {"start": 2.0, "end": 3.0, "text": "第二句"}]
        frames = [
            {
                "index": 1,
                "time_s": 0.5,
                "rel_path": "video/vid_x/frames/frame_01_0.50s.jpg",
                "bytes": 12,
                "ocr_text": "画面里的字",
                "visual_description": "一只猫",
            }
        ]
        note = self.vs.create_note(
            video_id="vid_x",
            job_id=job["job_id"],
            umo="umo-a",
            source_kind="qq_video",
            source_key="sha256:abc",
            pipeline_version="p3-v1",
            display_name="clip.mp4",
            title="平台标题",
            description="平台文案",
            author_name="作者",
            stats={"play": 5},
            extra_meta={"x": 1},
            duration_s=12.5,
            width=1280,
            height=720,
            has_audio=True,
            asr_engine="faster-whisper-small",
            asr_language="zh",
            segments=segments,
            transcript_truncated=True,
            speech_detected=1,
            frames=frames,
            derived_provenance="asr=x;frames=1",
            note_status="ready",
            note_json='{"topic":"t"}',
            note_text="主题：t",
            note_model="prov:model",
            created_at=20.0,
            last_used_at=20.0,
        )
        self.assertEqual(note["transcript_text"], "第一句\n第二句")
        self.assertIn("画面里的字", note["frames_text"])
        self.assertIn("一只猫", note["frames_text"])
        self.assertEqual(json.loads(note["stats_json"]), {"play": 5})
        self.assertEqual(note["note_updated_at"], 20.0)
        self.assertEqual(note["speech_detected"], 1)
        self.assertEqual(note["has_audio"], 1)
        self.assertEqual(note["transcript_truncated"], 1)
        self.assertEqual(note["pipeline_version"], "p3-v1")
        done = self.vs.get_job(job["job_id"])
        self.assertEqual((done["status"], done["stage"], done["note_id"], done["error_code"]), ("ready", "done", "vid_x", ""))
        self.assertEqual(done["finished_at"], 20.0)

        # Note failure is NOT a job failure: evidence stays recallable.
        job2 = self.vs.create_job(umo="umo-a", source_kind="baidu", source_key="url:z", pipeline_version="p3-v1", now=30.0)
        failed_note = self.vs.create_note(
            video_id="vid_failed",
            job_id=job2["job_id"],
            umo="umo-a",
            source_kind="bilibili",
            source_key="url:z",
            pipeline_version="p3-v1",
            segments=segments,
            frames=frames,
            note_status="failed",
            note_error="timeout",
            created_at=40.0,
        )
        self.assertEqual((failed_note["note_status"], failed_note["note_error"], failed_note["note_json"]), ("failed", "timeout", ""))
        job2_row = self.vs.get_job(job2["job_id"])
        self.assertEqual((job2_row["status"], job2_row["note_id"]), ("ready", "vid_failed"))

    # ── idempotency / limits ────────────────────────────────────────────────

    def test_enqueue_or_reuse_all_states(self) -> None:
        common = dict(
            umo="umo-a",
            source_kind="bilibili",
            source_key="url:key1",
            pipeline_version="p3-v1",
            per_hour=100,
            per_day=200,
            queue_max=100,
        )
        first = self.vs.enqueue_or_reuse(**common, now=1000.0)
        self.assertEqual(first["action"], "created")
        job_id = first["job"]["job_id"]
        again = self.vs.enqueue_or_reuse(**common, now=1001.0)
        self.assertEqual((again["action"], again["job"]["job_id"]), ("reuse_job", job_id))
        self.assertEqual(len(self.vs.list_jobs("umo-a")), 1)
        self.vs.mark_running(job_id, now=1002.0)
        running = self.vs.enqueue_or_reuse(**common, now=1003.0)
        self.assertEqual((running["action"], running["job"]["job_id"]), ("reuse_job", job_id))
        self.assertEqual(len(self.vs.list_jobs("umo-a")), 1)

        vid = self.vs.new_video_id()
        self.vs.create_note(
            video_id=vid,
            job_id=job_id,
            umo="umo-a",
            source_kind="bilibili",
            source_key="url:key1",
            pipeline_version="p3-v1",
            note_status="ready",
            note_json='{"topic":"t"}',
            note_text="摘要",
            created_at=1004.0,
            last_used_at=1004.0,
        )
        reused = self.vs.enqueue_or_reuse(**common, now=1100.0)
        self.assertEqual(reused["action"], "reuse_note")
        self.assertEqual(reused["note"]["video_id"], vid)
        self.assertEqual(reused["note"]["last_used_at"], 1100.0)
        self.assertEqual(len(self.vs.list_jobs("umo-a")), 1)

        # Different pipeline_version never reuses the old note.
        other_version = self.vs.enqueue_or_reuse(**{**common, "pipeline_version": "p3-v2"}, now=1101.0)
        self.assertEqual(other_version["action"], "created")
        self.assertNotEqual(other_version["job"]["job_id"], job_id)

        # Recent failure: reported for 60s, then a new job is allowed.
        failed_request = dict(common)
        failed_request["source_key"] = "url:fail"
        failed = self.vs.enqueue_or_reuse(**failed_request, now=2000.0)
        self.assertEqual(failed["action"], "created")
        self.vs.fail_job(failed["job"]["job_id"], "extract_failed", now=2010.0)
        recent = self.vs.enqueue_or_reuse(**failed_request, now=2050.0)
        self.assertEqual(recent["action"], "recent_failure")
        self.assertEqual(recent["job"]["job_id"], failed["job"]["job_id"])
        self.assertEqual(len([j for j in self.vs.list_jobs("umo-a") if j["source_key"] == "url:fail"]), 1)
        later = self.vs.enqueue_or_reuse(**failed_request, now=2071.0)
        self.assertEqual(later["action"], "created")
        self.assertNotEqual(later["job"]["job_id"], failed["job"]["job_id"])
        self.assertEqual(len([j for j in self.vs.list_jobs("umo-a") if j["source_key"] == "url:fail"]), 2)

        # Interrupted is also a recent failure.
        int_req = {**common, "source_key": "url:int"}
        interrupted = self.vs.enqueue_or_reuse(**int_req, now=3000.0)
        self.vs.recover_interrupted(now=3010.0)
        got = self.vs.enqueue_or_reuse(**int_req, now=3020.0)
        self.assertEqual(got["action"], "recent_failure")
        self.assertEqual(got["job"]["error_code"], "interrupted_by_restart")

        # A ready job whose note was deleted no longer reuses; a new job is created.
        self.vs._db.execute("DELETE FROM video_notes WHERE video_id = ?", (vid,))
        self.vs._db.commit()
        rebuilt = self.vs.enqueue_or_reuse(**common, now=4000.0)
        self.assertEqual(rebuilt["action"], "created")
        self.assertNotEqual(rebuilt["job"]["job_id"], job_id)

    def test_rate_limits_are_persisted_and_only_count_new_jobs(self) -> None:
        base = 1_700_000_000.0
        common = dict(
            umo="umo-rate",
            source_kind="bilibili",
            pipeline_version="p3-v1",
            per_hour=3,
            per_day=10,
            queue_max=100,
        )
        for index in range(3):
            got = self.vs.enqueue_or_reuse(
                **common, source_key=f"url:s{index}", now=base + index
            )
            self.assertEqual(got["action"], "created")
        fourth = self.vs.enqueue_or_reuse(**common, source_key="url:s3", now=base + 5)
        self.assertEqual((fourth["action"], fourth["limit"]), ("rate_limited", "hour"))
        # Reusing an existing queued job is not rate-limited and creates no row.
        reuse = self.vs.enqueue_or_reuse(**common, source_key="url:s0", now=base + 6)
        self.assertEqual(reuse["action"], "reuse_job")
        self.assertEqual(len(self.vs.list_jobs("umo-rate")), 3)
        other_umo = self.vs.enqueue_or_reuse(
            **{**common, "umo": "umo-other"}, source_key="url:s3", now=base + 7
        )
        self.assertEqual(other_umo["action"], "created")

        # Persisted across close/reopen: the hour limit still applies.
        self._reopen()
        still = self.vs.enqueue_or_reuse(**common, source_key="url:s4", now=base + 20)
        self.assertEqual((still["action"], still["limit"]), ("rate_limited", "hour"))
        self.assertEqual(len(self.vs.list_jobs("umo-rate")), 3)

        # Later hours: each new job is >1h after the previous one, so the hour
        # window never blocks, and the day cap (10) is reached.
        built = 0
        for step in range(1, 8):
            moment = base + 3601 * step
            got = self.vs.enqueue_or_reuse(
                **common, source_key=f"url:later{step}", now=moment
            )
            self.assertEqual(got["action"], "created")
            built += 1
        self.assertEqual(built, 7)
        self.assertEqual(len(self.vs.list_jobs("umo-rate")), 10)
        day_hit = self.vs.enqueue_or_reuse(
            **common, source_key="url:day", now=base + 3601 * 7 + 1
        )
        self.assertEqual((day_hit["action"], day_hit["limit"]), ("rate_limited", "day"))
        # Next day (and >1h after the last creations) a new job is allowed again.
        next_day = self.vs.enqueue_or_reuse(**common, source_key="url:nextday", now=base + 86401)
        self.assertEqual(next_day["action"], "created")

    def test_queue_full_counts_only_queued_jobs(self) -> None:
        common = dict(
            umo="umo-q",
            source_kind="bilibili",
            pipeline_version="p3-v1",
            per_hour=100,
            per_day=100,
            queue_max=2,
        )
        first = self.vs.enqueue_or_reuse(**common, source_key="url:a", now=100.0)
        second = self.vs.enqueue_or_reuse(**common, source_key="url:b", now=101.0)
        self.assertEqual((first["action"], second["action"]), ("created", "created"))
        blocked = self.vs.enqueue_or_reuse(**common, source_key="url:c", now=102.0)
        self.assertEqual(blocked["action"], "queue_full")
        self.assertEqual(len(self.vs.list_jobs("umo-q")), 2)
        self.vs.mark_running(first["job"]["job_id"], now=103.0)
        allowed = self.vs.enqueue_or_reuse(**common, source_key="url:c", now=104.0)
        self.assertEqual(allowed["action"], "created")
        again_blocked = self.vs.enqueue_or_reuse(**common, source_key="url:d", now=105.0)
        self.assertEqual(again_blocked["action"], "queue_full")

    # ── cleanup / quota / orphans ───────────────────────────────────────────

    def test_prune_ttl_lru_count_bytes_and_deletes_note_dirs(self) -> None:
        base = 1_700_000_000.0
        job_old, old = self._make_note(
            source_key="url:old", created_at=base, last_used_at=base, frame_sizes=(100, 100)
        )
        job_new, fresh = self._make_note(
            source_key="url:new",
            created_at=base + 3 * 86400,
            last_used_at=base + 31 * 86400,
            frame_sizes=(100, 100),
        )
        # A sentinel outside the video roots and a temp file must never be touched.
        sentinel = self.root / "outside.txt"
        sentinel.write_text("keep", encoding="utf-8")
        tmp_keep = self.vs.tmp_dir / "keep.bin"
        tmp_keep.write_bytes(b"keep")
        archive_keep = self.root / "archive" / "keep.bin"
        archive_keep.write_bytes(b"keep")
        result = self.vs.prune(
            now=base + 32 * 86400,
            retention_days=30.0,
            max_notes=200,
            max_notes_bytes=1024 * 1024 * 1024,
            jobs_retention_days=30.0,
        )
        self.assertEqual(result["notes_removed"], 1)
        self.assertIsNone(self.vs.get_note("umo-a", old["video_id"]))
        self.assertIsNotNone(self.vs.get_note("umo-a", fresh["video_id"]))
        self.assertFalse((self.vs.video_dir / old["video_id"]).exists())
        self.assertTrue((self.vs.video_dir / fresh["video_id"]).exists())
        self.assertTrue(sentinel.exists() and tmp_keep.exists() and archive_keep.exists())
        # Old terminal job record removed with the old note; ready job kept for the fresh note.
        self.assertIsNone(self.vs.get_job(job_old["job_id"]))
        self.assertIsNotNone(self.vs.get_job(job_new["job_id"]))

        # LRU by last_used_at (not created order), count limit.
        self.root2 = make_temp_dir("lru-", _TEST_TMP_ROOT)
        store2 = MediaStore(self.root2)
        vs2 = VideoStore(store2)
        try:
            j1 = vs2.create_job(umo="u", source_kind="bilibili", source_key="k1", pipeline_version="p3-v1", now=1.0)
            n1 = vs2.create_note(
                video_id="vid_1", job_id=j1["job_id"], umo="u", source_kind="bilibili",
                source_key="k1", pipeline_version="p3-v1", created_at=1.0, last_used_at=500.0,
                frames=[{"index": 1, "time_s": 1.0, "rel_path": "video/vid_1/frames/f.jpg"}],
            )
            (vs2.video_dir / "vid_1" / "frames").mkdir(parents=True)
            (vs2.video_dir / "vid_1" / "frames" / "f.jpg").write_bytes(b"1" * 1000)
            j2 = vs2.create_job(umo="u", source_kind="bilibili", source_key="k2", pipeline_version="p3-v1", now=2.0)
            vs2.create_note(
                video_id="vid_2", job_id=j2["job_id"], umo="u", source_kind="bilibili",
                source_key="k2", pipeline_version="p3-v1", created_at=2.0, last_used_at=200.0,
                frames=[{"index": 1, "time_s": 1.0, "rel_path": "video/vid_2/frames/f.jpg"}],
            )
            (vs2.video_dir / "vid_2" / "frames").mkdir(parents=True)
            (vs2.video_dir / "vid_2" / "frames" / "f.jpg").write_bytes(b"2" * 1000)
            j3 = vs2.create_job(umo="u", source_kind="bilibili", source_key="k3", pipeline_version="p3-v1", now=3.0)
            vs2.create_note(
                video_id="vid_3", job_id=j3["job_id"], umo="u", source_kind="bilibili",
                source_key="k3", pipeline_version="p3-v1", created_at=3.0, last_used_at=300.0,
                frames=[{"index": 1, "time_s": 1.0, "rel_path": "video/vid_3/frames/f.jpg"}],
            )
            (vs2.video_dir / "vid_3" / "frames").mkdir(parents=True)
            (vs2.video_dir / "vid_3" / "frames" / "f.jpg").write_bytes(b"3" * 1000)
            pruned = vs2.prune(now=1000.0, retention_days=30.0, max_notes=2, max_notes_bytes=10**9, jobs_retention_days=30.0)
            self.assertEqual(pruned["notes_removed"], 1)
            self.assertEqual(pruned["kept_notes"], 2)
            self.assertIsNone(vs2.get_note("u", "vid_2"))
            self.assertIsNotNone(vs2.get_note("u", "vid_1"))
            self.assertIsNotNone(vs2.get_note("u", "vid_3"))
            self.assertFalse((vs2.video_dir / "vid_2").exists())
            self.assertTrue((vs2.video_dir / "vid_1" / "frames" / "f.jpg").exists())
            # Touch the least-recently-used vid_1: now vid_3 (last_used 300) is the LRU victim.
            self.assertTrue(vs2.touch_note("u", "vid_1", now=900.0))
            self.assertEqual(vs2.get_note("u", "vid_1")["last_used_at"], 900.0)
            pruned2 = vs2.prune(now=1000.0, retention_days=30.0, max_notes=2, max_notes_bytes=10**9, jobs_retention_days=30.0)
            self.assertEqual(pruned2["notes_removed"], 0)
            # Add a 4th and prune to 2 by count: LRU is vid_3 (last_used 300) then vid_2 gone already.
            j4 = vs2.create_job(umo="u", source_kind="bilibili", source_key="k4", pipeline_version="p3-v1", now=5.0)
            vs2.create_note(video_id="vid_4", job_id=j4["job_id"], umo="u", source_kind="bilibili", source_key="k4", pipeline_version="p3-v1", created_at=5.0, last_used_at=350.0)
            pruned3 = vs2.prune(now=1000.0, retention_days=30.0, max_notes=2, max_notes_bytes=10**9, jobs_retention_days=30.0)
            self.assertEqual(pruned3["notes_removed"], 1)
            self.assertIsNone(vs2.get_note("u", "vid_3"))
            self.assertIsNotNone(vs2.get_note("u", "vid_1"))
            self.assertIsNotNone(vs2.get_note("u", "vid_4"))
            # Byte limit: total is 2000 bytes of files + text; setting the cap to 1 forces LRU eviction.
            pruned4 = vs2.prune(now=1000.0, retention_days=30.0, max_notes=200, max_notes_bytes=1, jobs_retention_days=30.0)
            self.assertEqual(pruned4["notes_removed"], 2)
            self.assertEqual(vs2.stats()["notes"], 0)
            shutil.rmtree(self.root2, ignore_errors=True)
        finally:
            store2.close()

    def test_prune_mid_byte_quota_keeps_newest_only_after_lru_eviction(self) -> None:
        base = 2_000_000.0
        for index in range(3):
            self._make_note(
                umo="umo-bytes",
                source_key=f"url:b{index}",
                created_at=base + index,
                last_used_at=base + index,
                frame_sizes=(1000,),
            )
        total = self.vs.stats()["bytes"]
        # Fits after evicting the oldest note only.
        result = self.vs.prune(
            now=base + 10,
            retention_days=30.0,
            max_notes=200,
            max_notes_bytes=total - 900,
            jobs_retention_days=30.0,
        )
        self.assertEqual(result["notes_removed"], 1)
        self.assertEqual([n["source_key"] for n in self.vs.search_notes("umo-bytes", "转写词", limit=10)], ["url:b2", "url:b1"])

    def test_prune_old_jobs_only_when_terminal_and_keeps_images(self) -> None:
        image = self._add_image(caption="图片还在")
        base = 3_000_000.0
        old_failed = self.vs.create_job(umo="umo-j", source_kind="bilibili", source_key="k1", pipeline_version="p3-v1", now=base - 40 * 86400)
        self.vs.fail_job(old_failed["job_id"], "extract_failed", now=base - 40 * 86400)
        old_queued = self.vs.create_job(umo="umo-j", source_kind="bilibili", source_key="k2", pipeline_version="p3-v1", now=base - 40 * 86400)
        recent_failed = self.vs.create_job(umo="umo-j", source_kind="bilibili", source_key="k3", pipeline_version="p3-v1", now=base - 10 * 86400)
        self.vs.fail_job(recent_failed["job_id"], "extract_failed", now=base - 10 * 86400)
        result = self.vs.prune(now=base, retention_days=30.0, max_notes=200, max_notes_bytes=10**9, jobs_retention_days=30.0)
        self.assertEqual(result["jobs_removed"], 1)
        self.assertIsNone(self.vs.get_job(old_failed["job_id"]))
        self.assertIsNotNone(self.vs.get_job(old_queued["job_id"]))
        self.assertIsNotNone(self.vs.get_job(recent_failed["job_id"]))
        self.assertIsNotNone(self.store.get("umo-img", image["image_id"], now=base))
        self.assertIsNotNone(self.store.get("umo-img", image["image_id"], now=base)["caption"])

    def test_prune_count_quota_is_per_umo_and_never_cross_evicts(self) -> None:
        base = 1_700_000_000.0
        _, a_old = self._make_note(
            umo="umo-a",
            source_key="url:a-old",
            created_at=base,
            last_used_at=base + 1,
            frame_sizes=(100,),
        )
        _, a_new = self._make_note(
            umo="umo-a",
            source_key="url:a-new",
            created_at=base + 1,
            last_used_at=base + 2,
            frame_sizes=(100,),
        )
        _, b_only = self._make_note(
            umo="umo-b",
            source_key="url:b-only",
            created_at=base + 2,
            last_used_at=base + 3,
            frame_sizes=(100,),
        )
        result = self.vs.prune(
            now=base + 100,
            retention_days=30.0,
            max_notes=1,
            max_notes_bytes=10**9,
            jobs_retention_days=30.0,
        )
        # umo-a (2 notes, limit 1) loses only its own oldest note; umo-b keeps
        # its single note even though it is newer than nothing else in umo-a.
        self.assertEqual(result["notes_removed"], 1)
        self.assertEqual(result["kept_notes"], 2)
        self.assertIsNone(self.vs.get_note("umo-a", a_old["video_id"]))
        self.assertIsNotNone(self.vs.get_note("umo-a", a_new["video_id"]))
        self.assertIsNotNone(self.vs.get_note("umo-b", b_only["video_id"]))
        self.assertFalse((self.vs.video_dir / a_old["video_id"]).exists())
        self.assertTrue((self.vs.video_dir / a_new["video_id"]).exists())
        self.assertTrue((self.vs.video_dir / b_only["video_id"]).exists())

    def test_prune_byte_quota_is_per_umo(self) -> None:
        base = 1_710_000_000.0
        _, a_old = self._make_note(
            umo="umo-a",
            source_key="url:a-old",
            created_at=base,
            last_used_at=base + 1,
            frame_sizes=(3000,),
        )
        _, a_new = self._make_note(
            umo="umo-a",
            source_key="url:a-new",
            created_at=base + 1,
            last_used_at=base + 2,
            frame_sizes=(3000,),
        )
        _, b_only = self._make_note(
            umo="umo-b",
            source_key="url:b-only",
            created_at=base + 2,
            last_used_at=base + 3,
            frame_sizes=(100,),
        )
        w_old = self.vs._note_bytes_locked(self.vs.get_note("umo-a", a_old["video_id"]))
        w_new = self.vs._note_bytes_locked(self.vs.get_note("umo-a", a_new["video_id"]))
        w_b = self.vs._note_bytes_locked(self.vs.get_note("umo-b", b_only["video_id"]))
        # A cap every single note fits under, but umo-a's two notes exceed, and
        # (after evicting a_old) the old global pool would still exceed because
        # a_new + b_only > cap and would evict a_new too. Per-UMO must keep a_new.
        cap = max(w_old, w_new, w_b) + 50
        self.assertGreater(w_new + w_b, cap)
        self.assertGreater(w_old + w_new, cap)
        result = self.vs.prune(
            now=base + 100,
            retention_days=30.0,
            max_notes=200,
            max_notes_bytes=cap,
            jobs_retention_days=30.0,
        )
        self.assertEqual(result["notes_removed"], 1)
        self.assertEqual(result["kept_notes"], 2)
        self.assertIsNone(self.vs.get_note("umo-a", a_old["video_id"]))
        self.assertIsNotNone(self.vs.get_note("umo-a", a_new["video_id"]))
        self.assertIsNotNone(self.vs.get_note("umo-b", b_only["video_id"]))

    def test_prune_ttl_is_still_global_across_umos(self) -> None:
        base = 1_720_000_000.0
        _, old_a = self._make_note(
            umo="umo-a",
            source_key="url:old-a",
            created_at=base,
            last_used_at=base,
            frame_sizes=(100,),
        )
        _, fresh_b = self._make_note(
            umo="umo-b",
            source_key="url:fresh-b",
            created_at=base + 31 * 86400,
            last_used_at=base + 31 * 86400,
            frame_sizes=(100,),
        )
        result = self.vs.prune(
            now=base + 32 * 86400,
            retention_days=30.0,
            max_notes=200,
            max_notes_bytes=10**9,
            jobs_retention_days=30.0,
        )
        # TTL is evaluated globally by last_used_at, regardless of UMO.
        self.assertEqual(result["notes_removed"], 1)
        self.assertEqual(result["kept_notes"], 1)
        self.assertIsNone(self.vs.get_note("umo-a", old_a["video_id"]))
        self.assertIsNotNone(self.vs.get_note("umo-b", fresh_b["video_id"]))

    def test_orphan_cleanup_only_inside_video_root(self) -> None:
        _, note1 = self._make_note(source_key="url:o1", frame_sizes=(10, 10))
        _, note2 = self._make_note(source_key="url:o2", frame_sizes=(10,))
        vid1, vid2 = note1["video_id"], note2["video_id"]
        for frame in json.loads(note1["frames_json"]):
            self.assertTrue((self.root / frame["rel_path"]).is_file())
        # Orphans inside video/:
        junk_in_note = self.vs.video_dir / vid1 / "frames" / "junk.jpg"
        junk_in_note.write_bytes(b"junk")
        extra_dir_file = self.vs.video_dir / vid1 / "other" / "extra.bin"
        extra_dir_file.parent.mkdir(parents=True)
        extra_dir_file.write_bytes(b"junk")
        orphan_dir = self.vs.video_dir / "vid_orphan" / "frames"
        orphan_dir.mkdir(parents=True)
        (orphan_dir / "x.jpg").write_bytes(b"x")
        stray = self.vs.video_dir / "stray.bin"
        stray.write_bytes(b"x")
        # Sentinels outside video/ but near it:
        tmp_keep = self.vs.tmp_dir / "keep.tmp"
        tmp_keep.write_bytes(b"t")
        archive_keep = self.root / "archive" / "img_keep.png"
        archive_keep.write_bytes(b"i")
        outside_keep = self.root / "keep.txt"
        outside_keep.write_text("keep", encoding="utf-8")
        removed = self.vs.cleanup_orphans()
        self.assertGreaterEqual(removed, 4)
        self.assertFalse(junk_in_note.exists())
        self.assertFalse(extra_dir_file.exists())
        self.assertFalse(orphan_dir.parent.exists())
        self.assertFalse(stray.exists())
        self.assertFalse((self.vs.video_dir / vid1 / "other").exists())
        # Referenced frames and both notes stay intact.
        for frame in json.loads(note1["frames_json"]) + json.loads(note2["frames_json"]):
            self.assertTrue((self.root / frame["rel_path"]).is_file(), frame)
        self.assertIsNotNone(self.vs.get_note("umo-a", vid1))
        self.assertIsNotNone(self.vs.get_note("umo-a", vid2))
        self.assertTrue(tmp_keep.exists() and archive_keep.exists() and outside_keep.exists())

    def test_empty_video_notes_skips_orphan_cleanup_with_warning(self) -> None:
        from astrbot_plugin_media_memory.core import video_store as vs_mod

        orphan_dir = self.vs.video_dir / "vid_preserved" / "frames"
        orphan_dir.mkdir(parents=True)
        frame_file = orphan_dir / "f1.jpg"
        frame_file.write_bytes(b"preserved frame bytes")
        stray_file = self.vs.video_dir / "stray.bin"
        stray_file.write_bytes(b"stray bytes")

        # Direct cleanup_orphans skips deletion and logs WARNING when video_notes is empty.
        with self.assertLogs(vs_mod.logger, level="WARNING") as logs:
            removed = self.vs.cleanup_orphans()
        self.assertEqual(removed, 0)
        self.assertTrue(
            any("video orphan cleanup skipped" in line and "video_notes table is empty" in line for line in logs.output),
            logs.output,
        )
        self.assertTrue(frame_file.is_file())
        self.assertTrue(stray_file.is_file())

        # prune() also skips orphan deletion when video_notes is empty.
        with self.assertLogs(vs_mod.logger, level="WARNING") as prune_logs:
            summary = self.vs.prune()
        self.assertEqual(summary["orphans_removed"], 0)
        self.assertTrue(any("video orphan cleanup skipped" in line for line in prune_logs.output))
        self.assertTrue(frame_file.is_file())
        self.assertTrue(stray_file.is_file())

        # Once a valid note exists in video_notes, orphans are cleaned normally.
        _, note = self._make_note(source_key="url:nonempty", frame_sizes=(16,))
        cleaned = self.vs.cleanup_orphans()
        self.assertGreaterEqual(cleaned, 2)
        self.assertFalse(frame_file.exists())
        self.assertFalse(stray_file.exists())
        for frame in json.loads(note["frames_json"]):
            self.assertTrue((self.root / frame["rel_path"]).is_file())

    def test_clear_video_tmp_and_job_tmp_safety(self) -> None:
        keep_outside = self.root / "keep.bin"
        keep_outside.write_bytes(b"keep")
        archive_keep = self.root / "archive" / "keep.bin"
        archive_keep.write_bytes(b"keep")
        job_dir = self.vs.tmp_dir / "job_abc"
        (job_dir / "frames").mkdir(parents=True)
        (job_dir / "frames" / "x.jpg").write_bytes(b"x")
        (job_dir / "source.mp4").write_bytes(b"v")
        loose = self.vs.tmp_dir / "loose.txt"
        loose.write_text("loose", encoding="utf-8")
        removed = self.vs.clear_video_tmp()
        self.assertGreaterEqual(removed, 2)
        self.assertTrue(self.vs.tmp_dir.is_dir())
        self.assertEqual(list(self.vs.tmp_dir.iterdir()), [])
        self.assertTrue(keep_outside.exists() and archive_keep.exists())
        # clear_job_tmp only accepts safe ids and only removes that job directory.
        self.assertFalse(self.vs.clear_job_tmp("../outside"))
        self.assertFalse(self.vs.clear_job_tmp(".."))
        target = self.vs.tmp_dir / "job_ok"
        target.mkdir()
        (target / "a").write_bytes(b"a")
        self.assertTrue(self.vs.clear_job_tmp("job_ok"))
        self.assertFalse(target.exists())
        self.assertFalse(self.vs.clear_job_tmp("job_missing"))

    def test_search_latest_and_touch(self) -> None:
        _, first = self._make_note(
            source_key="url:s1",
            created_at=100.0,
            title="猫咪视频",
            description="作者说这只猫会开门",
            transcript=("今天讲苹果和香蕉", "下一段只说橘子"),
            note_text="主题：水果",
            frames_text="菜单价格 128 元\n白猫走过",
        )
        _, second = self._make_note(
            source_key="url:s2",
            created_at=200.0,
            title="第二个视频",
            description="别的描述",
            transcript=("完全不同的内容",),
            note_text="要点：另一个主题",
            frames_text="无关文字",
        )
        self.assertEqual([n["video_id"] for n in self.vs.search_notes("umo-a", "苹果")], [first["video_id"]])
        self.assertEqual([n["video_id"] for n in self.vs.search_notes("umo-a", "菜单")], [first["video_id"]])
        self.assertEqual([n["video_id"] for n in self.vs.search_notes("umo-a", "猫咪")], [first["video_id"]])
        self.assertEqual([n["video_id"] for n in self.vs.search_notes("umo-a", "白猫")], [first["video_id"]])
        # Multi-term AND across columns works; a missing term makes it miss.
        self.assertEqual(
            [n["video_id"] for n in self.vs.search_notes("umo-a", "苹果 菜单")],
            [first["video_id"]],
        )
        self.assertEqual(self.vs.search_notes("umo-a", "苹果 第二个视频"), [])
        self.assertEqual(
            [n["video_id"] for n in self.vs.search_notes("umo-a", "猫咪 白猫")],
            [first["video_id"]],
        )
        self.assertEqual(self.vs.search_notes("umo-a", "没有的词"), [])
        self.assertEqual(self.vs.search_notes("umo-a", "   "), [])
        self.assertEqual(self.vs.search_notes("umo-b", "苹果"), [])
        self.assertEqual(self.vs.latest_note("umo-a")["video_id"], second["video_id"])
        self.assertIsNone(self.vs.latest_note("umo-b"))
        # Touch changes last_used_at but NOT the "latest" (newest created) choice.
        touched = self.vs.get_note("umo-a", first["video_id"], touch=True, now=500.0)
        self.assertEqual(touched["last_used_at"], 500.0)
        self.assertEqual(self.vs.latest_note("umo-a")["video_id"], second["video_id"])
        self.assertFalse(self.vs.touch_note("umo-b", first["video_id"], now=600.0))
        self.assertEqual(self.vs.touch_note("umo-a", second["video_id"], now=600.0), True)

    def test_aud031_enqueue_falls_back_to_active_note_after_job_pruned(self) -> None:
        t0 = 1_000_000.0
        job, note = self._make_note(
            source_key="bili:BV1aud031",
            created_at=t0,
            title="常看视频",
        )
        # Touch note at day 25 so note stays within 30d retention by last_used_at,
        # while the original video_jobs row expires at day 31 by created_at.
        self.vs.touch_note("umo-a", note["video_id"], now=t0 + 25 * 86400)
        pruned = self.vs.prune(
            now=t0 + 31 * 86400,
            retention_days=30.0,
            jobs_retention_days=30.0,
        )
        self.assertEqual(pruned["jobs_removed"], 1)
        self.assertEqual(pruned["notes_removed"], 0)
        self.assertIsNone(self.vs.get_job(job["job_id"]))

        res = self.vs.enqueue_or_reuse(
            umo="umo-a",
            source_kind="bilibili",
            source_key="bili:BV1aud031",
            pipeline_version="p3-v1",
            now=t0 + 32 * 86400,
        )
        self.assertEqual(res["action"], "reuse_note")
        self.assertEqual(res["note"]["video_id"], note["video_id"])
        self.assertEqual(res["note"]["last_used_at"], t0 + 32 * 86400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
