"""Offline tests for v0.7.0 completion notifications + QQ source staging.

No network, no real AstrBot wakeup transport and no real model calls: fake
transport/note/event helpers come from ``video_worker_test.py``; the official
``wake_main_agent`` is replaced by a recording fake in these tests only.

Run: projects\\astrbot\\.venv\\Scripts\\python.exe -B -X utf8 tests/video_notify_test.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sqlite3
import sys
import time
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from _tmpdir import make_temp_dir  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))

from astrbot_plugin_media_memory import main as media_main  # noqa: E402
from astrbot_plugin_media_memory.core.config import MediaConfig  # noqa: E402
from astrbot_plugin_media_memory.core.store import SCHEMA_VERSION, MediaStore  # noqa: E402
from astrbot_plugin_media_memory.core.video_note import VideoNoteError  # noqa: E402
from astrbot_plugin_media_memory.core.video_store import VideoStore  # noqa: E402
from astrbot_plugin_media_memory.core.video_worker import (  # noqa: E402
    PIPELINE_VERSION,
    VideoTaskError,
)
import video_worker_test as wt  # noqa: E402

_TEST_TMP_ROOT = HERE / "_tmp_selftest" / "media_memory_video_notify_test"
_TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)


class FakeWake:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.error: BaseException | None = None

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return None


class _StoreMixin:
    def _store(self) -> tuple[MediaStore, VideoStore, Path]:
        root = make_temp_dir("notify-", _TEST_TMP_ROOT)
        self.addCleanup(shutil.rmtree, root, True)
        store = MediaStore(root)
        self.addCleanup(store.close)
        return store, VideoStore(store), root

    @staticmethod
    def _make_note(
        vs: VideoStore,
        *,
        umo: str = "umo-a",
        video_id: str = "vid_a1",
        source_key: str = "url:k1",
        ready: bool = True,
        enqueue: bool = True,
        job_now: float | None = None,
        note_now: float | None = None,
    ) -> tuple[dict, dict]:
        job = vs.create_job(
            umo=umo,
            source_kind="bilibili",
            source_key=source_key,
            pipeline_version=PIPELINE_VERSION,
            now=job_now,
        )
        note = vs.create_note(
            video_id=video_id,
            job_id=job["job_id"],
            umo=umo,
            source_kind="bilibili",
            source_key=source_key,
            pipeline_version=PIPELINE_VERSION,
            note_status="ready" if ready else "failed",
            note_text="fake note" if ready else "",
            enqueue_notify=enqueue,
            created_at=note_now,
            last_used_at=note_now,
        )
        return vs.get_job(job["job_id"]), note


class NotificationOutboxStoreTests(unittest.TestCase, _StoreMixin):
    def test_config_default_off_and_schema_key(self) -> None:
        default = MediaConfig.from_config({})
        self.assertTrue(default.video_auto_notify_enabled)
        off = MediaConfig.from_config({"video_auto_notify_enabled": False})
        self.assertFalse(off.video_auto_notify_enabled)
        schema = json.loads((HERE / "_conf_schema.json").read_text(encoding="utf-8"))
        entry = schema["video_auto_notify_enabled"]
        self.assertEqual(entry["type"], "bool")
        self.assertIs(entry["default"], True)
        self.assertTrue(entry["description"])
        self.assertEqual(SCHEMA_VERSION, 4)

    def test_create_note_enqueues_pending_only_for_ready_requested(self) -> None:
        _store, vs, _root = self._store()
        _job, _note = self._make_note(
            vs, video_id="vid_ready", source_key="url:ready", enqueue=True
        )
        row = vs.get_notification(_job["job_id"])
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["state"], "pending")
        self.assertEqual(row["video_id"], "vid_ready")
        self.assertEqual(row["umo"], "umo-a")
        # Failed note / notification disabled / default call: no outbox row.
        job_failed, _ = self._make_note(
            vs, video_id="vid_failed", source_key="url:failed", ready=False, enqueue=True
        )
        job_off, _ = self._make_note(
            vs, video_id="vid_off", source_key="url:off", ready=True, enqueue=False
        )
        self.assertIsNone(vs.get_notification(job_failed["job_id"]))
        self.assertIsNone(vs.get_notification(job_off["job_id"]))
        self.assertEqual(len(vs.list_notifications("pending")), 1)

    def test_claim_is_single_winner_and_failure_is_terminal(self) -> None:
        _store, vs, _root = self._store()
        job, _ = self._make_note(vs)
        self.assertTrue(vs.claim_notification(job["job_id"], now=2.0))
        self.assertFalse(vs.claim_notification(job["job_id"], now=3.0))
        row = vs.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual(row["state"], "enqueued")
        self.assertTrue(
            vs.mark_notification_failed(job["job_id"], "wake_error:RuntimeError", now=4.0)
        )
        row = vs.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual(row["state"], "failed")
        self.assertEqual(row["reason"], "wake_error:RuntimeError")
        self.assertFalse(vs.mark_notification_failed(job["job_id"], "again"))
        self.assertFalse(vs.claim_notification(job["job_id"]))

    def test_suppress_pending_for_recall_and_restart_only(self) -> None:
        _store, vs, _root = self._store()
        j1, _ = self._make_note(vs, video_id="vid_a1", source_key="url:a1")
        j2, _ = self._make_note(vs, video_id="vid_a2", source_key="url:a2")
        j3, _ = self._make_note(vs, video_id="vid_a3", source_key="url:a3")
        self.assertEqual(vs.suppress_pending_notification("umo-a", "vid_a1", "recalled"), 1)
        row1 = vs.get_notification(j1["job_id"])
        assert row1 is not None
        self.assertEqual((row1["state"], row1["reason"]), ("suppressed", "recalled"))
        self.assertFalse(vs.claim_notification(j1["job_id"]))
        # Only pending rows are suppressible; an already-claimed row stays put.
        self.assertTrue(vs.claim_notification(j3["job_id"]))
        self.assertEqual(vs.suppress_pending_notification("umo-a", "vid_a3", "recalled"), 0)
        row3 = vs.get_notification(j3["job_id"])
        assert row3 is not None
        self.assertEqual(row3["state"], "enqueued")
        # Startup recovery suppresses remaining pending rows with reason restart.
        self.assertEqual(vs.suppress_pending_notifications("restart", now=9.0), 1)
        row2 = vs.get_notification(j2["job_id"])
        assert row2 is not None
        self.assertEqual((row2["state"], row2["reason"]), ("suppressed", "restart"))
        self.assertEqual(vs.suppress_pending_notifications("restart"), 0)

    def test_prune_reconciles_notifications_with_removed_notes_and_jobs(self) -> None:
        _store, vs, _root = self._store()
        base = 1_000_000.0
        # (a) Old ready note+job: both removed -> notification deleted by note.
        old_job, _ = self._make_note(
            vs, video_id="vid_prune_old", source_key="url:old",
            job_now=base, note_now=base,
        )
        self.assertIsNotNone(vs.get_notification(old_job["job_id"]))
        result = vs.prune(
            now=base + 40 * 86400,
            retention_days=30.0,
            max_notes=200,
            max_notes_bytes=10**9,
            jobs_retention_days=30.0,
        )
        self.assertEqual(result["notifications_removed"], 1)
        self.assertIsNone(vs.get_note("umo-a", "vid_prune_old"))
        self.assertEqual(vs.list_notifications(), [])
        # (b) Fresh note whose job record is old terminal: job deleted by
        # retention, note survives, orphaned notification is reconciled too.
        fresh_job, _ = self._make_note(
            vs,
            umo="umo-b",
            video_id="vid_prune_fresh",
            source_key="url:fresh",
            job_now=base - 40 * 86400,
            note_now=base,
        )
        result2 = vs.prune(
            now=base,
            retention_days=30.0,
            max_notes=200,
            max_notes_bytes=10**9,
            jobs_retention_days=30.0,
        )
        self.assertEqual(result2["notifications_removed"], 1)
        self.assertIsNone(vs.get_job(fresh_job["job_id"]))
        self.assertIsNotNone(vs.get_note("umo-b", "vid_prune_fresh"))
        self.assertEqual(vs.list_notifications(), [])

    def test_schema_v3_to_v4_is_additive_and_preserves_old_rows(self) -> None:
        store, vs, root = self._store()
        job, note = self._make_note(vs, enqueue=False)
        self.assertIsNone(vs.get_notification(job["job_id"]))
        store.close()
        db_path = root / "media.sqlite3"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute("DROP TABLE video_notifications")
            conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
            conn.commit()
        self.assertEqual(SCHEMA_VERSION, 4)
        store2 = MediaStore(root)
        try:
            vs2 = VideoStore(store2)
            again = vs2.get_note("umo-a", note["video_id"])
            self.assertIsNotNone(again)
            self.assertEqual(again["note_text"], "fake note")
            self.assertIsNotNone(vs2.get_job(job["job_id"]))
            with closing(sqlite3.connect(db_path)) as conn:
                names = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            self.assertIn("video_notifications", names)
            self.assertEqual(meta["schema_version"], "4")
            self.assertEqual(vs2.list_notifications(), [])
        finally:
            store2.close()


class VideoNotifyAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._roots: list[Path] = []
        self._harnesses: list[wt.Harness] = []
        self._orig_wake = media_main.wake_main_agent
        self.wake = FakeWake()
        media_main.wake_main_agent = self.wake

    async def asyncTearDown(self) -> None:
        for harness in reversed(self._harnesses):
            await harness.stop()
        media_main.wake_main_agent = self._orig_wake
        for root in self._roots:
            shutil.rmtree(root, ignore_errors=True)

    async def _harness(self, **kwargs) -> wt.Harness:
        harness = wt.Harness(self, **kwargs)
        self._harnesses.append(harness)
        return harness

    async def _wait_notify(self, plugin) -> None:
        await asyncio.wait_for(plugin._notify_queue.join(), timeout=5.0)

    async def test_ready_note_enqueues_one_minimal_plugin_wake(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        await h.start()
        event = wt.FakeEvent(
            wt.VIDEO_URL_MSG,
            umo="umo-auto",
            message_id="m-wake-1",
            sender_id="10001",
            wake=True,
        )
        event.role = "admin"
        message = await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        self.assertIn("自动接着告诉你", message)
        self.assertNotIn("不会主动", message)
        await h.wait()
        await self._wait_notify(h.plugin)
        jobs = h.plugin.video_store.list_jobs("umo-auto")
        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        note = h.plugin.video_store.get_note("umo-auto", job["note_id"])
        self.assertIsNotNone(note)
        assert note is not None
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual(row["state"], "enqueued")
        self.assertEqual(row["video_id"], note["video_id"])
        self.assertEqual(len(self.wake.calls), 1)
        call = self.wake.calls[0]
        self.assertEqual(call["source"], "plugin")
        self.assertEqual(call["source_id"], "astrbot_plugin_media_memory")
        self.assertEqual(call["umo"], "umo-auto")
        self.assertEqual(call["role"], "admin")
        self.assertIs(call["source_event"], event)
        self.assertIs(call["ctx"], h.plugin.context)
        prompt = call["user_prompt"]
        self.assertEqual(prompt, media_main._render_video_auto_notify_prompt(note["video_id"]))
        self.assertIn(note["video_id"], prompt)
        for secret in (
            "测试标题",
            "平台文案节选",
            "测试作者",
            "苹果和香蕉",
            "作者讲了苹果香蕉并展示了菜单",
            "大家好今天讲苹果和香蕉",
            "frame_",
        ):
            self.assertNotIn(secret, prompt)
        self.assertNotIn(job["job_id"], prompt)
        self.assertNotIn("source_url", prompt)
        # A duplicated callback is harmless: claim/idempotency yields at most
        # one wake_main_agent call for the same job.
        h.plugin._on_video_note_ready(job["job_id"])
        await self._wait_notify(h.plugin)
        self.assertEqual(len(self.wake.calls), 1)
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual(row["state"], "enqueued")

    async def test_wake_exception_marks_failed_and_keeps_ready_evidence(self) -> None:
        self.wake.error = RuntimeError("queue unavailable")
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        await h.start()
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-wake-fail", wake=True)
        await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        await h.wait()
        await self._wait_notify(h.plugin)
        job = h.plugin.video_store.list_jobs("umo-wake-fail")[0]
        self.assertEqual(job["status"], "ready")
        note = h.plugin.video_store.get_note("umo-wake-fail", job["note_id"])
        self.assertIsNotNone(note)
        assert note is not None
        self.assertEqual(note["note_status"], "ready")
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual(row["state"], "failed")
        self.assertEqual(row["reason"], "wake_error:RuntimeError")
        self.assertEqual(len(self.wake.calls), 1)

    async def test_missing_wake_api_marks_failed_without_failing_job(self) -> None:
        media_main.wake_main_agent = None
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        await h.start()
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-no-api", wake=True)
        await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        await h.wait()
        await self._wait_notify(h.plugin)
        job = h.plugin.video_store.list_jobs("umo-no-api")[0]
        self.assertEqual(job["status"], "ready")
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual((row["state"], row["reason"]), ("failed", "wake_unavailable"))

    async def test_failed_note_does_not_enqueue_or_wake(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        h.note.error = VideoNoteError("timeout")
        await h.start()
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-note-fail-auto", wake=True)
        await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        await h.wait()
        await self._wait_notify(h.plugin)
        job = h.plugin.video_store.list_jobs("umo-note-fail-auto")[0]
        note = h.plugin.video_store.get_note("umo-note-fail-auto", job["note_id"])
        self.assertIsNotNone(note)
        assert note is not None
        self.assertEqual(note["note_status"], "failed")
        self.assertEqual(h.plugin.video_store.list_notifications(), [])
        self.assertEqual(self.wake.calls, [])

    async def test_auto_notify_off_keeps_pull_mode(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": False})
        wt.install_success(h.transport)
        await h.start()
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-pull", wake=True)
        message = await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        self.assertIn("不会主动发消息通知结果", message)
        await h.wait()
        await asyncio.sleep(0)
        job = h.plugin.video_store.list_jobs("umo-pull")[0]
        self.assertEqual(job["status"], "ready")
        self.assertEqual(h.plugin.video_store.list_notifications(), [])
        self.assertEqual(self.wake.calls, [])

    async def test_recall_suppresses_pending_before_notifier_claims(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        # Do not start the notifier yet: worker completes and leaves pending.
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-recalled", wake=True)
        await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        await h.wait()
        job = h.plugin.video_store.list_jobs("umo-recalled")[0]
        self.assertEqual(h.plugin.video_store.get_notification(job["job_id"])["state"], "pending")
        recalled = await h.plugin.recall_video(event)
        self.assertIsNotNone(recalled)
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual((row["state"], row["reason"]), ("suppressed", "recalled"))
        # Startup now starts the notifier; queued stale id is skipped forever.
        await h.start()
        await self._wait_notify(h.plugin)
        self.assertEqual(self.wake.calls, [])
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual((row["state"], row["reason"]), ("suppressed", "recalled"))

    async def test_reuse_note_suppresses_pending_before_notifier_claims(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-reuse", wake=True)
        await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        await h.wait()
        job = h.plugin.video_store.list_jobs("umo-reuse")[0]
        self.assertEqual(h.plugin.video_store.get_notification(job["job_id"])["state"], "pending")
        again = await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        self.assertIn("复用已有笔记", again)
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual((row["state"], row["reason"]), ("suppressed", "reuse_note"))
        await h.start()
        await self._wait_notify(h.plugin)
        self.assertEqual(self.wake.calls, [])

    async def test_startup_suppresses_leftover_pending_and_never_replays(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        wt.install_success(h.transport)
        event = wt.FakeEvent(wt.VIDEO_URL_MSG, umo="umo-restart", wake=True)
        await h.plugin.watch_video(event, url=wt.VIDEO_URL)
        await h.wait()
        job = h.plugin.video_store.list_jobs("umo-restart")[0]
        self.assertEqual(h.plugin.video_store.get_notification(job["job_id"])["state"], "pending")
        # Simulated process start: leftover pending must become suppressed(restart)
        # before the newly started notifier consumes the in-memory queue.
        await h.start()
        await self._wait_notify(h.plugin)
        row = h.plugin.video_store.get_notification(job["job_id"])
        assert row is not None
        self.assertEqual((row["state"], row["reason"]), ("suppressed", "restart"))
        self.assertEqual(self.wake.calls, [])
        note = h.plugin.video_store.get_note("umo-restart", job["note_id"])
        self.assertIsNotNone(note)
        assert note is not None
        self.assertEqual(note["note_status"], "ready")

    async def test_group_qq_snapshot_survives_original_removal(self) -> None:
        h = await self._harness()
        wt.install_media_success(h.transport)
        await h.start()
        source = h.root / "群聊 clip.mp4"
        source.write_bytes(b"snapshot-qq-video-bytes-" * 8)
        event = wt.FakeEvent(
            "",
            messages=[wt.AstrVideo(file=str(source), path=str(source), url="")],
            umo="snowluma:GroupMessage:100002122",
            message_id="m-group-qq",
            sender_id="20002",
            wake=True,
        )
        message = await h.plugin.watch_video(event)
        self.assertIn("已提交后台视频分析", message)
        job = h.plugin.video_store.list_jobs("snowluma:GroupMessage:100002122")[0]
        staged = h.plugin.video_store.job_tmp_dir(job["job_id"]) / "source.mp4"
        self.assertEqual(job["source_url"], str(staged))
        self.assertTrue(staged.is_file())
        self.assertEqual(staged.read_bytes(), source.read_bytes())
        # Original removed immediately after watch_video returns, before worker
        # runs: it must analyze our own snapshot, not the vanished host path.
        source.unlink()
        await h.wait()
        job = h.plugin.video_store.list_jobs("snowluma:GroupMessage:100002122")[0]
        self.assertEqual(job["status"], "ready")
        note = h.plugin.video_store.get_note(
            "snowluma:GroupMessage:100002122", job["note_id"]
        )
        self.assertIsNotNone(note)
        assert note is not None
        self.assertEqual(note["note_status"], "ready")
        self.assertFalse(source.exists())
        self.assertEqual(list((h.plugin.store.data_dir / "video_tmp").iterdir()), [])

    async def test_qq_stage_failure_fails_job_and_clears_tmp(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        await h.start()
        source = h.root / "stage fail.mp4"
        source.write_bytes(b"stage-fail-video-bytes")
        event = wt.FakeEvent(
            "",
            messages=[wt.AstrVideo(file=str(source), path=str(source), url="")],
            umo="umo-stage-fail",
            wake=True,
        )
        with mock.patch.object(
            media_main.shutil, "copyfile", side_effect=OSError("stage boom")
        ):
            message = await h.plugin.watch_video(event)
        self.assertIn("暂存失败", message)
        job = h.plugin.video_store.list_jobs("umo-stage-fail")[0]
        self.assertEqual(
            (job["status"], job["error_code"], job["error_hint"]),
            ("failed", "video_file_unreadable", "stage_failed"),
        )
        self.assertIsNone(job["note_id"] or None)
        self.assertEqual(h.plugin.video_store.list_notifications(), [])
        self.assertEqual(self.wake.calls, [])
        self.assertEqual(list((h.plugin.store.data_dir / "video_tmp").iterdir()), [])
        self.assertTrue(source.exists())

    async def test_submit_failure_fails_job_clears_tmp_and_does_not_notify(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        await h.start()
        source = h.root / "submit fail.mp4"
        source.write_bytes(b"submit-fail-video-bytes")
        event = wt.FakeEvent(
            "",
            messages=[wt.AstrVideo(file=str(source), path=str(source), url="")],
            umo="umo-submit-fail",
            wake=True,
        )
        with mock.patch.object(
            h.plugin.video_worker, "submit", side_effect=RuntimeError("worker down")
        ):
            message = await h.plugin.watch_video(event)
        self.assertIn("没能交给后台工作器", message)
        job = h.plugin.video_store.list_jobs("umo-submit-fail")[0]
        self.assertEqual((job["status"], job["error_code"]), ("failed", "worker_unavailable"))
        self.assertEqual(h.plugin.video_store.list_notifications(), [])
        self.assertEqual(self.wake.calls, [])
        self.assertEqual(list((h.plugin.store.data_dir / "video_tmp").iterdir()), [])
        self.assertTrue(source.exists())

    async def test_prepare_qq_accepts_staged_file_and_verifies_sha256(self) -> None:
        h = await self._harness()
        worker = h.plugin.video_worker
        tmp = h.root / "prepare-stage"
        tmp.mkdir(parents=True, exist_ok=True)
        staged = tmp / "source.mp4"
        data = b"staged-video-content"
        staged.write_bytes(data)
        good = "sha256:" + hashlib.sha256(data).hexdigest()
        job = {"source_url": str(staged), "source_key": good}
        result = await worker._prepare_qq(job, tmp)
        self.assertEqual(result, staged)
        self.assertEqual(staged.read_bytes(), data)
        # Tampered staged copy: verified before analysis, never silently used.
        staged.write_bytes(b"tampered-content")
        with self.assertRaises(VideoTaskError) as caught:
            await worker._prepare_qq(job, tmp)
        self.assertEqual((caught.exception.code, caught.exception.hint),
                         ("video_file_unreadable", "hash_mismatch"))
        # Legacy external source still goes through the copy path + hash check.
        legacy = h.root / "legacy.mp4"
        legacy.write_bytes(data)
        legacy_tmp = h.root / "prepare-legacy"
        legacy_tmp.mkdir(parents=True, exist_ok=True)
        legacy_job = {"source_url": str(legacy), "source_key": good}
        legacy_result = await worker._prepare_qq(legacy_job, legacy_tmp)
        self.assertEqual(legacy_result, legacy_tmp / "source.mp4")
        self.assertEqual(legacy_result.read_bytes(), data)

    async def test_auto_hint_mentions_completion_notification(self) -> None:
        h = await self._harness(config={"video_auto_notify_enabled": True})
        source = h.root / "hint.mp4"
        source.write_bytes(b"hint-video")
        umo = "snowluma:GroupMessage:777"
        await h.plugin.remember_recent_video(
            wt.FakeEvent(
                "",
                messages=[wt.AstrVideo(file=str(source), path=str(source), url="")],
                umo=umo,
                message_id="m-hint-v",
                sender_id="u1",
                wake=False,
                self_id="bot",
            )
        )
        req = SimpleNamespace(extra_user_content_parts=[])
        await h.plugin.hint_recent_video(
            wt.FakeEvent(
                "帮我看看这个视频讲了什么",
                umo=umo,
                message_id="m-hint-q",
                sender_id="u1",
                wake=True,
                self_id="bot",
            ),
            req,
        )
        self.assertEqual(len(req.extra_user_content_parts), 1)
        text = req.extra_user_content_parts[0].text
        self.assertIn("自动通知", text)
        self.assertNotIn("不会主动通知", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
