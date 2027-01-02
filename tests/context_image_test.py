"""Offline tests for v0.8.0 context image staging, annotation and view_context_image."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import time
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image as PilImage

PLUGIN_DIR = Path(__file__).resolve().parents[1]
if str(PLUGIN_DIR.parent) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR.parent))
if str(PLUGIN_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR / "tests"))

from _tmpdir import make_temp_dir  # noqa: E402
from astrbot.api.platform import MessageType  # noqa: E402
from astrbot.core.agent.message import TextPart  # noqa: E402
from astrbot.core.message.components import Image, Plain, Reply  # noqa: E402
from astrbot.core.provider.entities import ProviderRequest  # noqa: E402
from mcp.types import CallToolResult  # noqa: E402

from astrbot_plugin_media_memory.core.config import MediaConfig  # noqa: E402
from astrbot_plugin_media_memory.core.context_image_pending import (  # noqa: E402
    ContextImagePendingStore,
    annotate_group_context_block,
    is_valid_context_image_id,
)
from astrbot_plugin_media_memory.main import MediaMemoryPlugin  # noqa: E402

_TMP_ROOT = PLUGIN_DIR / "_tmp_selftest" / "context_image_test"

GROUP_HEADER = (
    "<system_reminder>"
    "You are in a group chat. "
    "Belows are group chat context after your last reply:\n"
    "--- BEGIN CONTEXT---\n"
)
GROUP_FOOTER = "\n--- END CONTEXT ---\n</system_reminder>"


def _png_bytes(color: tuple[int, int, int] = (20, 140, 220), size: tuple[int, int] = (16, 16)) -> bytes:
    buf = BytesIO()
    PilImage.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _hhmmss(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


class _FakeEvent:
    def __init__(
        self,
        *,
        umo: str = "snowluma:GroupMessage:1000000001",
        sender_id: str = "1000000011",
        sender_name: str = "群友甲",
        message_id: str = "m-1",
        self_id: str = "1000000099",
        message_type: MessageType = MessageType.GROUP_MESSAGE,
        woken: bool = False,
        components: list | None = None,
        event_kind: str = "",
        extras: dict | None = None,
    ) -> None:
        self.unified_msg_origin = umo
        self._sender_id = sender_id
        self._sender_name = sender_name
        self._self_id = self_id
        self._message_type = message_type
        self.is_at_or_wake_command = woken
        self._components = list(components or [])
        self.event_kind = event_kind
        self._extras = dict(extras or {})
        self.message_obj = SimpleNamespace(
            message_id=message_id,
            sender=SimpleNamespace(nickname=sender_name, user_id=sender_id),
        )

    def get_message_type(self):
        return self._message_type

    def get_messages(self):
        return list(self._components)

    def get_sender_id(self):
        return self._sender_id

    def get_sender_name(self):
        return self._sender_name

    def get_self_id(self):
        return self._self_id

    def get_extra(self, key: str, default=None):
        return self._extras.get(key, default)

    def set_extra(self, key: str, value):
        self._extras[key] = value


class ContextImagePendingStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir("ctx_img_store_", _TMP_ROOT)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _img(self, color=(10, 20, 30)) -> dict:
        raw = _png_bytes(color)
        return {"blob": raw, "ext": "png", "mime": "image/png", "width": 16, "height": 16, "sha256": "abc"}

    def test_record_dedup_ttl_eviction_and_reset(self) -> None:
        store = ContextImagePendingStore(self.tmp, ttl_s=60.0, max_entries=2, max_bytes=10 * 1024 * 1024)
        t0 = 1_700_000_000.0
        e1 = store.record_message(
            umo="g1", sender_id="u1", sender_name="甲", message_id="m1", images=[self._img()], now=t0
        )
        self.assertEqual(len(e1), 1)
        self.assertTrue(is_valid_context_image_id(e1[0].ctx_id))
        self.assertTrue(e1[0].blob_path.is_file())
        self.assertEqual(e1[0].blob_path.parent.name, "context_pending")

        # Duplicate message_id is ignored.
        dup = store.record_message(
            umo="g1", sender_id="u1", sender_name="甲", message_id="m1", images=[self._img()], now=t0 + 1
        )
        self.assertEqual(dup, [])

        # Exceeding max_entries=2 evicts oldest and unlinks its file.
        e2 = store.record_message(
            umo="g1", sender_id="u1", sender_name="甲", message_id="m2", images=[self._img((40, 50, 60))], now=t0 + 2
        )
        e3 = store.record_message(
            umo="g1", sender_id="u1", sender_name="甲", message_id="m3", images=[self._img((70, 80, 90))], now=t0 + 3
        )
        self.assertIsNone(store.get("g1", e1[0].ctx_id, now=t0 + 4))
        self.assertFalse(e1[0].blob_path.exists())
        self.assertIsNotNone(store.get("g1", e2[0].ctx_id, now=t0 + 4))
        self.assertIsNotNone(store.get("g1", e3[0].ctx_id, now=t0 + 4))

        # Cross-UMO lookup always returns None.
        self.assertIsNone(store.get("g2", e3[0].ctx_id, now=t0 + 4))

        # TTL expiry removes entries and files.
        self.assertIsNone(store.get("g1", e2[0].ctx_id, now=t0 + 100.0))
        self.assertFalse(e2[0].blob_path.exists())

        # Startup/terminate reset_dir wipes leftover files.
        orphan = store.pending_dir / "leftover.png"
        orphan.write_bytes(b"123")
        removed = store.reset_dir()
        self.assertGreaterEqual(removed, 1)
        self.assertFalse(orphan.exists())


class AnnotatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = make_temp_dir("ctx_img_annot_", _TMP_ROOT)
        self.store = ContextImagePendingStore(self.tmp, ttl_s=600.0)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _img(self) -> dict:
        return {"blob": _png_bytes(), "ext": "png", "mime": "image/png", "width": 16, "height": 16, "sha256": "x"}

    def test_single_multi_slash_nick_quote_and_ambiguity(self) -> None:
        t0 = 1_700_000_100.0
        # 1) Single image with slash in nickname
        e1 = self.store.record_message(
            umo="g1", sender_id="u1", sender_name="小A/斜杠", message_id="m1", images=[self._img()], now=t0
        )
        # 2) Two images in one message 10s later
        e2 = self.store.record_message(
            umo="g1", sender_id="u2", sender_name="乙", message_id="m2", images=[self._img(), self._img()], now=t0 + 10
        )
        # 3) Quote line + non-matching line remain untouched
        block = (
            GROUP_HEADER
            + f"[小A/斜杠/{_hhmmss(t0)}]:  [Image]\n"
            + f"[乙/{_hhmmss(t0 + 10)}]:  看看 [Image] [Image]\n"
            + f"[丙/{_hhmmss(t0 + 15)}]:  [Quote(乙: [Image])] 哈哈\n"
            + f"[丁/{_hhmmss(t0 + 20)}]:  [Image]"
            + GROUP_FOOTER
        )
        cands = self.store.unbound_for_umo("g1", now=t0 + 25)
        out, bound = annotate_group_context_block(block, cands)
        self.assertEqual(bound, [e1[0].ctx_id, e2[0].ctx_id, e2[1].ctx_id])
        self.assertIn(f"[小A/斜杠/{_hhmmss(t0)}]:  [Image id={e1[0].ctx_id}]", out)
        self.assertIn(
            f"[乙/{_hhmmss(t0 + 10)}]:  看看 [Image id={e2[0].ctx_id}] [Image id={e2[1].ctx_id}]",
            out,
        )
        self.assertIn(f"[丙/{_hhmmss(t0 + 15)}]:  [Quote(乙: [Image])] 哈哈", out)
        self.assertIn(f"[丁/{_hhmmss(t0 + 20)}]:  [Image]", out)

        # Ambiguous: two single-image messages by same sender within 1s -> neither bound
        t1 = 1_700_000_500.0
        self.store.record_message(umo="g2", sender_id="u1", sender_name="甲", message_id="ma", images=[self._img()], now=t1)
        self.store.record_message(umo="g2", sender_id="u1", sender_name="甲", message_id="mb", images=[self._img()], now=t1 + 0.5)
        ambig_block = GROUP_HEADER + f"[甲/{_hhmmss(t1)}]:  [Image]" + GROUP_FOOTER
        out2, bound2 = annotate_group_context_block(ambig_block, self.store.unbound_for_umo("g2", now=t1 + 2))
        self.assertEqual(bound2, [])
        self.assertEqual(out2, ambig_block)

    def test_caption_form_and_non_context_text_untouched(self) -> None:
        t0 = 1_700_000_800.0
        e1 = self.store.record_message(
            umo="g1", sender_id="u1", sender_name="甲", message_id="mc", images=[self._img()], now=t0
        )
        cands = self.store.unbound_for_umo("g1", now=t0 + 1)
        # Non-context TextPart is never modified
        plain = f"[甲/{_hhmmss(t0)}]:  [Image]"
        self.assertEqual(annotate_group_context_block(plain, cands), (plain, []))
        # Caption form supported
        cap_block = GROUP_HEADER + f"[甲/{_hhmmss(t0)}]:  [Image: 一只蓝猫]" + GROUP_FOOTER
        out, bound = annotate_group_context_block(cap_block, cands)
        self.assertEqual(bound, [e1[0].ctx_id])
        self.assertIn(f"[Image id={e1[0].ctx_id}: 一只蓝猫]", out)


class PluginContextImageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.tmp = make_temp_dir("ctx_img_plugin_", _TMP_ROOT)
        self.img_file = self.tmp / "sample.png"
        self.img_file.write_bytes(_png_bytes((220, 60, 40)))

    async def asyncTearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_plugin(self, *, enable: bool) -> MediaMemoryPlugin:
        p = MediaMemoryPlugin(
            None,
            {
                "enabled": True,
                "video_enabled": False,
                "context_image_view_enable": enable,
                "context_image_pending_ttl_s": 600,
                "context_image_pending_max": 20,
                "context_image_pending_max_mb": 64,
            },
            data_dir=self.tmp / ("data_on" if enable else "data_off"),
        )
        return p

    async def test_disabled_by_default_and_schema_matches(self) -> None:
        cfg = MediaConfig.from_config({})
        self.assertFalse(cfg.context_image_view_enable)
        self.assertEqual(cfg.context_image_pending_ttl_s, 600)
        self.assertEqual(cfg.context_image_pending_max, 20)
        self.assertEqual(cfg.context_image_pending_max_mb, 64)
        schema = json.loads((PLUGIN_DIR / "_conf_schema.json").read_text(encoding="utf-8"))
        for k in (
            "context_image_view_enable",
            "context_image_pending_ttl_s",
            "context_image_pending_max",
            "context_image_pending_max_mb",
        ):
            self.assertIn(k, schema)
            self.assertEqual(schema[k]["default"], getattr(cfg, k))

        p = self._make_plugin(enable=False)
        await p.initialize()
        try:
            ev = _FakeEvent(components=[Image(file=str(self.img_file))], woken=False)
            await p.remember_recent_context_image(ev)
            self.assertEqual(p.context_image_pending.stats()["entries"], 0)
            res = await p.view_context_image(ev, image_id="ctximg_1234567890")
            self.assertEqual(res, "上下文图片查看当前未开启。")
        finally:
            await p.terminate()

    async def test_end_to_end_capture_annotate_and_view_without_archiving(self) -> None:
        p = self._make_plugin(enable=True)
        await p.initialize()
        try:
            # Ignored cases: woken, private, command, agent_wakeup, self, reply-only image
            for bad_ev in (
                _FakeEvent(message_id="b1", woken=True, components=[Image(file=str(self.img_file))]),
                _FakeEvent(message_id="b2", message_type=MessageType.FRIEND_MESSAGE, components=[Image(file=str(self.img_file))]),
                _FakeEvent(message_id="b3", extras={"handlers_parsed_params": {"x": 1}}, components=[Image(file=str(self.img_file))]),
                _FakeEvent(message_id="b4", event_kind="agent_wakeup", components=[Image(file=str(self.img_file))]),
                _FakeEvent(message_id="b5", sender_id="1000000099", components=[Image(file=str(self.img_file))]),
                _FakeEvent(message_id="b6", components=[Reply(id="r1", sender_nickname="乙", chain=[Image(file=str(self.img_file))])]),
            ):
                await p.remember_recent_context_image(bad_ev)
            self.assertEqual(p.context_image_pending.stats()["entries"], 0)

            # Valid non-waking group image
            img_comp = Image(file=str(self.img_file))
            img_comp.path = str(self.img_file)
            ev_img = _FakeEvent(message_id="ok-1", sender_name="群友甲", components=[img_comp], woken=False)
            t_cap = time.time()
            await p.remember_recent_context_image(ev_img)
            self.assertEqual(p.context_image_pending.stats()["entries"], 1)
            # Not written to formal MediaStore
            self.assertEqual(p.store.stats()["images_total"], 0)

            # Subsequent @ request with AstrBot GroupChatContext block
            ctx_part = TextPart(
                text=GROUP_HEADER + f"[群友甲/{_hhmmss(t_cap)}]:  [Image]" + GROUP_FOOTER
            )
            other_part = TextPart(text="（其他插件的提示，保持不动）")
            req = ProviderRequest(prompt="看看刚才那张图")
            req.extra_user_content_parts = [other_part, ctx_part]
            ev_ask = _FakeEvent(message_id="ask-1", sender_name="群友甲", woken=True, components=[Plain("看看刚才那张图")])
            await p.annotate_context_image_ids(ev_ask, req)

            self.assertIn("[Image id=ctximg_", ctx_part.text)
            self.assertEqual(other_part.text, "（其他插件的提示，保持不动）")
            self.assertEqual(len(req.extra_user_content_parts), 3)
            self.assertIn("view_context_image", req.extra_user_content_parts[-1].text)

            # Extract ctx_id
            import re
            m = re.search(r"ctximg_[0-9a-f]+", ctx_part.text)
            self.assertIsNotNone(m)
            ctx_id = m.group(0)

            # Second request does NOT re-bind already-bound entry
            ctx_part2 = TextPart(
                text=GROUP_HEADER + f"[群友甲/{_hhmmss(t_cap)}]:  [Image]" + GROUP_FOOTER
            )
            req2 = ProviderRequest(prompt="再问")
            req2.extra_user_content_parts = [ctx_part2]
            await p.annotate_context_image_ids(ev_ask, req2)
            self.assertNotIn("ctximg_", ctx_part2.text)

            # Tool call succeeds, returns ImageContent, does not expose paths/UMO/QQ, does not consume
            res = await p.view_context_image(ev_ask, image_id=ctx_id)
            self.assertIsInstance(res, CallToolResult)
            self.assertEqual(len(res.content), 2)
            head_txt = res.content[0].text
            self.assertIn("群友甲", head_txt)
            self.assertNotIn(str(self.tmp), head_txt)
            self.assertNotIn("1000000001", head_txt)
            self.assertNotIn("1000000011", head_txt)
            self.assertEqual(res.content[1].type, "image")
            # Can be viewed again (non-consuming) and still not in MediaStore
            res_again = await p.view_context_image(ev_ask, image_id=ctx_id)
            self.assertIsInstance(res_again, CallToolResult)
            self.assertEqual(p.store.stats()["images_total"], 0)

            # Cross-session access rejected with same generic message
            other_umo_ev = _FakeEvent(umo="snowluma:GroupMessage:1000000002", woken=True)
            cross_res = await p.view_context_image(other_umo_ev, image_id=ctx_id)
            self.assertEqual(cross_res, "没有找到这张上下文图片（ID 不存在或已过期）。")

            # Missing/unknown ID rejected
            self.assertEqual(
                await p.view_context_image(ev_ask, image_id=""),
                "没有找到这张上下文图片（ID 不存在或已过期）。",
            )
            self.assertEqual(
                await p.view_context_image(ev_ask, image_id="../etc/passwd"),
                "没有找到这张上下文图片（ID 不存在或已过期）。",
            )
        finally:
            await p.terminate()
            # Terminate clears staging dir
            pending_dir = (self.tmp / "data_on" / "context_pending")
            if pending_dir.exists():
                self.assertEqual(list(pending_dir.iterdir()), [])

    async def test_view_context_image_anonymizes_numeric_qq_sender_name(self) -> None:
        # AUD-053: if sender_name fell back to raw numeric QQ, never expose it to LLM.
        p = self._make_plugin(enable=True)
        await p.initialize()
        try:
            img_comp = Image(file=str(self.img_file))
            img_comp.path = str(self.img_file)
            ev_img = _FakeEvent(
                message_id="qq-fallback-1",
                sender_id="1000000001",
                sender_name="1000000001",
                components=[img_comp],
                woken=False,
            )
            await p.remember_recent_context_image(ev_img)
            entries = p.context_image_pending.unbound_for_umo("snowluma:GroupMessage:1000000001")
            self.assertEqual(len(entries), 1)
            ev_ask = _FakeEvent(
                message_id="qq-ask-1",
                sender_id="1000000002",
                sender_name="群友乙",
                woken=True,
                components=[Plain("看图")],
            )
            res = await p.view_context_image(ev_ask, image_id=entries[0].ctx_id)
            self.assertIsInstance(res, CallToolResult)
            head_txt = res.content[0].text
            self.assertNotIn("1000000001", head_txt)
            self.assertIn("发送人：群成员", head_txt)
        finally:
            await p.terminate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
