"""Offline tests for v0.6.0 pending QQ video cache and follow-up text gate.

Run: projects\\astrbot\\.venv\\Scripts\\python.exe -X utf8 -B tests/video_pending_test.py

Pure in-memory: no AstrBot process, network, conversion, files or model.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))

from astrbot_plugin_media_memory.core.video_pending import (  # noqa: E402
    VideoPendingStore,
    looks_like_video_followup,
)


class FakeComponent:
    def __init__(self, name: str) -> None:
        self.name = name
        self.convert_calls = 0

    async def convert_to_file_path(self) -> str:
        self.convert_calls += 1
        raise AssertionError("pending cache must never convert/download")


class PendingStoreTests(unittest.TestCase):
    def test_record_lookup_isolation_and_ttl_boundary(self) -> None:
        store = VideoPendingStore(ttl_seconds=300.0, max_entries=20)
        comp = FakeComponent("clip-a.mp4")
        self.assertTrue(
            store.record(
                umo="umo-group",
                sender_id="sender-1",
                message_id="m-video-1",
                components=[comp],
                now=1000.0,
            )
        )
        found = store.lookup(umo="umo-group", sender_id="sender-1", now=1000.5)
        self.assertEqual(len(found), 1)
        self.assertIs(found[0].component, comp)
        self.assertEqual(found[0].entry.message_id, "m-video-1")
        self.assertEqual(found[0].entry.recorded_at, 1000.0)
        self.assertEqual(found[0].entry.expires_at, 1300.0)
        # Strict isolation by both UMO and sender.
        self.assertEqual(store.lookup(umo="umo-other", sender_id="sender-1", now=1001), [])
        self.assertEqual(store.lookup(umo="umo-group", sender_id="sender-2", now=1001), [])
        self.assertEqual(store.lookup(umo="umo-group", sender_id="", now=1001), [])
        self.assertEqual(store.lookup(umo="", sender_id="sender-1", now=1001), [])
        # Still live one instant before TTL, expired exactly at TTL.
        self.assertEqual(len(store.lookup(umo="umo-group", sender_id="sender-1", now=1299.9)), 1)
        self.assertEqual(store.lookup(umo="umo-group", sender_id="sender-1", now=1300.0), [])
        self.assertEqual(store.count(now=1300.0), 0)

    def test_ttl_zero_disables_and_bad_arguments_are_rejected(self) -> None:
        disabled = VideoPendingStore(ttl_seconds=0.0, max_entries=5)
        self.assertFalse(
            disabled.record(
                umo="u", sender_id="s", message_id="m", components=["v"], now=1.0
            )
        )
        self.assertEqual(disabled.lookup(umo="u", sender_id="s", now=1.0), [])
        normal = VideoPendingStore(ttl_seconds=300.0, max_entries=20)
        self.assertFalse(normal.record(umo="", sender_id="s", message_id="m", components=["v"]))
        self.assertFalse(normal.record(umo="u", sender_id="", message_id="m", components=["v"]))
        self.assertFalse(normal.record(umo="u", sender_id="s", message_id="m", components=[]))
        self.assertFalse(normal.record(umo="u", sender_id="s", message_id="m", components=None))
        self.assertEqual(normal.count(), 0)
        # Empty message_id is allowed (dedup simply cannot apply).
        self.assertTrue(
            normal.record(umo="u", sender_id="s", message_id="", components=["v"], now=1.0)
        )
        self.assertEqual(len(normal.lookup(umo="u", sender_id="s", now=2.0)), 1)
        # Constructor guards against malformed direct values too.
        self.assertEqual(VideoPendingStore(ttl_seconds=float("nan")).ttl_seconds, 300.0)
        self.assertEqual(VideoPendingStore(ttl_seconds=float("inf")).ttl_seconds, 300.0)
        self.assertEqual(VideoPendingStore(ttl_seconds=-5).ttl_seconds, 0.0)
        self.assertEqual(VideoPendingStore(ttl_seconds="bad").ttl_seconds, 300.0)  # type: ignore[arg-type]
        self.assertEqual(VideoPendingStore(max_entries=0).max_entries, 1)
        self.assertEqual(VideoPendingStore(max_entries="bad").max_entries, 20)  # type: ignore[arg-type]

    def test_duplicate_message_id_ignored_per_umo_and_sender(self) -> None:
        store = VideoPendingStore(ttl_seconds=300.0, max_entries=20)
        self.assertTrue(
            store.record(umo="u1", sender_id="s1", message_id="m1", components=["a"], now=1.0)
        )
        self.assertFalse(
            store.record(umo="u1", sender_id="s1", message_id="m1", components=["b"], now=2.0)
        )
        found = store.lookup(umo="u1", sender_id="s1", now=3.0)
        self.assertEqual([item.component for item in found], ["a"])
        # Same message_id under another sender / UMO is an independent key.
        self.assertTrue(
            store.record(umo="u1", sender_id="s2", message_id="m1", components=["c"], now=2.0)
        )
        self.assertTrue(
            store.record(umo="u2", sender_id="s1", message_id="m1", components=["d"], now=2.0)
        )
        # Same key, different message_id -> a second live entry (ambiguous).
        self.assertTrue(
            store.record(umo="u1", sender_id="s1", message_id="m2", components=["e"], now=4.0)
        )
        self.assertEqual(len(store.lookup(umo="u1", sender_id="s1", now=5.0)), 2)

    def test_multiple_entries_and_components_returned_oldest_first_and_consume(self) -> None:
        store = VideoPendingStore(ttl_seconds=300.0, max_entries=20)
        c1, c2, c3 = FakeComponent("1"), FakeComponent("2"), FakeComponent("3")
        store.record(umo="u", sender_id="s", message_id="m1", components=[c1, c2], now=1.0)
        store.record(umo="u", sender_id="s", message_id="m2", components=[c3], now=2.0)
        found = store.lookup(umo="u", sender_id="s", now=3.0)
        self.assertEqual([item.component for item in found], [c1, c2, c3])
        self.assertEqual(store.count(now=3.0), 2)
        # Consuming one component drops its whole message entry.
        self.assertTrue(store.consume(found[1]))
        self.assertFalse(store.consume(found[1]))  # idempotent
        remaining = store.lookup(umo="u", sender_id="s", now=4.0)
        self.assertEqual([item.component for item in remaining], [c3])
        self.assertEqual(store.count(now=4.0), 1)
        # A message-level multi-video entry alone is still ambiguous (2 items).
        store.record(umo="u2", sender_id="s", message_id="m3", components=[c1, c2], now=5.0)
        self.assertEqual(len(store.lookup(umo="u2", sender_id="s", now=6.0)), 2)
        # Missing target consume is harmless.
        other = VideoPendingStore(ttl_seconds=300.0, max_entries=20)
        self.assertFalse(other.consume(found[2]))

    def test_max_entries_evicts_oldest_globally(self) -> None:
        store = VideoPendingStore(ttl_seconds=300.0, max_entries=2)
        store.record(umo="u1", sender_id="s1", message_id="m1", components=["a"], now=1.0)
        store.record(umo="u1", sender_id="s2", message_id="m2", components=["b"], now=2.0)
        store.record(umo="u2", sender_id="s3", message_id="m3", components=["c"], now=3.0)
        self.assertEqual(store.count(now=4.0), 2)
        self.assertEqual(store.lookup(umo="u1", sender_id="s1", now=4.0), [])
        self.assertEqual(
            [item.component for item in store.lookup(umo="u1", sender_id="s2", now=4.0)], ["b"]
        )
        self.assertEqual(
            [item.component for item in store.lookup(umo="u2", sender_id="s3", now=4.0)], ["c"]
        )
        # One message with several components is still one entry for the cap.
        store.record(umo="u3", sender_id="s4", message_id="m4", components=["d", "e", "f"], now=5.0)
        self.assertEqual(store.count(now=6.0), 2)
        self.assertEqual(store.lookup(umo="u1", sender_id="s2", now=6.0), [])
        self.assertEqual(len(store.lookup(umo="u3", sender_id="s4", now=6.0)), 3)

    def test_clear_and_no_mutation_of_components(self) -> None:
        store = VideoPendingStore(ttl_seconds=300.0, max_entries=20)
        comp = FakeComponent("clip.mp4")
        source = [comp]
        self.assertTrue(store.record(umo="u", sender_id="s", message_id="m", components=source, now=1.0))
        source.clear()  # caller mutating its list must not drop the stored component
        found = store.lookup(umo="u", sender_id="s", now=2.0)
        self.assertEqual(len(found), 1)
        self.assertIs(found[0].component, comp)
        self.assertEqual(comp.convert_calls, 0)
        store.clear()
        self.assertEqual(store.count(now=3.0), 0)
        self.assertEqual(store.lookup(umo="u", sender_id="s", now=3.0), [])

    def test_injected_clock_used_when_now_omitted(self) -> None:
        clock = {"t": 100.0}
        store = VideoPendingStore(
            ttl_seconds=10.0, max_entries=5, clock=lambda: clock["t"]
        )
        self.assertTrue(
            store.record(umo="u", sender_id="s", message_id="m", components=["v"])
        )
        self.assertEqual(len(store.lookup(umo="u", sender_id="s")), 1)
        clock["t"] = 110.0
        self.assertEqual(store.lookup(umo="u", sender_id="s"), [])


class FollowupGateTests(unittest.TestCase):
    def test_strong_signals_match_anywhere(self) -> None:
        for text in (
            "这个视频讲了什么",
            "看看这个",
            "刚才发的",
            "看了吗",
            "看完了吗",
            "这个说了什么",
            "帮我看看这个",
            "视频",
            "刚才那个视频呢",
            "这个讲了啥",
            "看看 这个",
            "刚发的那条看完了没",
            "这个视频是多少分钟",
        ):
            self.assertTrue(looks_like_video_followup(text), text)

    def test_weak_signals_only_in_short_messages(self) -> None:
        for text in ("刚才那个", "看看", "上面那个", "讲了啥", "这个咋样", "看了没"):
            self.assertTrue(looks_like_video_followup(text), text)
        for text in (
            "刚才我们一起去楼下吃了火锅然后散步回来",
            "这个周末打算出去走走顺便买点东西回来",
            "晚上要不要一起出去吃饭然后看个电影",
            "今天上班好累不想说话",
        ):
            self.assertFalse(looks_like_video_followup(text), text)

    def test_bare_pointers_emoji_and_empty_do_not_match(self) -> None:
        for text in (
            "",
            "   ",
            "这个",
            "那个",
            "这条",
            "它",
            "这个呢",
            "😀",
            "😂😂😂",
            "哈哈哈",
            "好",
            "晚上吃什么",
            "今天天气不错",
            None,
            123,
        ):
            self.assertFalse(looks_like_video_followup(text), repr(text))


if __name__ == "__main__":
    unittest.main(verbosity=2)
