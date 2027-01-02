"""Offline contract tests for the first image-memory release.

Run with AstrBot's venv Python:
  <astrbot-venv>/Scripts/python.exe -X utf8 -B tests/selftest.py
No AstrBot process, network, real OCR service, or user data is touched.
"""

from __future__ import annotations

import asyncio
import base64
import io
import shutil
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image as PILImage
from _tmpdir import make_temp_dir  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))

from astrbot.core.agent.message import TextPart  # noqa: E402
from astrbot.core.message.components import Image as AstrImage  # noqa: E402
from astrbot.core.message.components import Reply as AstrReply  # noqa: E402
from mcp.types import CallToolResult, ImageContent  # noqa: E402

from astrbot_plugin_media_memory.core.caption import (  # noqa: E402
    CaptionError,
    CaptionResult,
)
from astrbot_plugin_media_memory.core.images import (  # noqa: E402
    ImageRejected,
    inspect_image,
    render_overview,
    render_zoom,
)
from astrbot_plugin_media_memory.core.ocr_client import OcrUnavailable  # noqa: E402
from astrbot_plugin_media_memory.core.store import MediaStore  # noqa: E402
from astrbot_plugin_media_memory.main import MediaMemoryPlugin  # noqa: E402

_TEST_TMP_ROOT = HERE / "_tmp_selftest" / "media_memory_selftest"
_TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)


def image_bytes(
    size: tuple[int, int] = (64, 48), color: str = "white", fmt: str = "PNG"
) -> bytes:
    out = io.BytesIO()
    PILImage.new("RGB", size, color).save(out, format=fmt)
    return out.getvalue()


class FakeOcr:
    def __init__(self, text: str = "票价 128 元\n座位 B12", error: str | None = None) -> None:
        self.text = text
        self.error = error
        self.calls = 0

    async def ocr(self, raw: bytes) -> dict:
        self.calls += 1
        if self.error:
            raise OcrUnavailable(self.error)
        return {
            "ok": True,
            "text": self.text,
            "engine": {"name": "fake-ocr", "version": "1"},
        }

    async def health(self) -> dict:
        return {"ok": True}


class FakeCaption:
    def __init__(
        self,
        text: str = "主体：一只白猫；场景：沙发；显著文字/符号：无；不确定：无",
        model: str = "fake-provider:fake-vision",
        error: CaptionError | None = None,
    ) -> None:
        self.text = text
        self.model = model
        self.error = error
        self.calls: list[dict] = []

    async def __call__(self, context, **kwargs) -> CaptionResult:
        self.calls.append({"context": context, **kwargs})
        if self.error is not None:
            raise self.error
        return CaptionResult(text=self.text, model=self.model)


class FakeEvent:
    """Minimal surface used by the plugin; deliberately not an AstrBot Event."""

    def __init__(
        self,
        messages: list | None = None,
        *,
        umo: str = "snowluma:FriendMessage:10001",
        message_id: str = "m-current",
        sender_id: str = "10001",
        role: str = "member",
    ) -> None:
        self._messages = list(messages or [])
        self.unified_msg_origin = umo
        self.message_obj = SimpleNamespace(message_id=message_id)
        self._sender_id = sender_id
        self.role = role
        self.extras: dict = {}
        self.message_str = ""

    def get_messages(self) -> list:
        return self._messages

    def get_sender_id(self) -> str:
        return self._sender_id

    def is_admin(self) -> bool:
        return self.role == "admin"

    def get_extra(self, key: str, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key: str, value) -> None:
        self.extras[key] = value


def image_component(path: Path) -> AstrImage:
    return AstrImage(file=str(path), path=str(path), url=str(path))


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_temp_dir("store-", _TEST_TMP_ROOT)
        self.store = MediaStore(self.root, retention_days=30, max_images=500)

    def tearDown(self) -> None:
        self.store.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def _add(self, umo: str = "umo-a", color: str = "white", now: float | None = None):
        raw = image_bytes(color=color)
        info = inspect_image(raw, max_pixels=100_000)
        import hashlib

        if now is None:
            now = time.time()
        return self.store.add_archive(
            umo=umo,
            sha256=hashlib.sha256(raw).hexdigest(),
            blob=raw,
            ext=info.ext,
            mime=info.mime,
            width=info.width,
            height=info.height,
            source_kind="current",
            message_id="m1",
            sender_id="10001",
            now=now,
        )

    def test_dedup_is_scope_local(self) -> None:
        first, status = self._add("umo-a")
        self.assertEqual(status, "created")
        again, status = self._add("umo-a", now=first["last_seen_at"] + 1.0)
        self.assertEqual(status, "existing")
        self.assertEqual(first["image_id"], again["image_id"])
        cross, status = self._add("umo-b")
        self.assertEqual(status, "created")
        self.assertNotEqual(first["image_id"], cross["image_id"])
        self.assertIsNone(self.store.get("umo-b", first["image_id"]))
        self.assertEqual(self.store.stats()["images"], 2)

    def test_ocr_text_search_and_scope(self) -> None:
        first, _ = self._add("umo-a")
        self.store.set_ocr("umo-a", first["image_id"], status="ready", text="票价 128 元")
        other, _ = self._add("umo-b", color="red")
        self.store.set_ocr("umo-b", other["image_id"], status="ready", text="票价 128 元")
        found = self.store.search("umo-a", "128 元")
        self.assertEqual([row["image_id"] for row in found], [first["image_id"]])
        self.assertEqual(self.store.search("umo-a", "没有"), [])

    def test_pin_survives_ttl_but_unpinned_does_not(self) -> None:
        pinned, _ = self._add("umo-a", "white", now=1_000_000.0)
        self.store.pin("umo-a", pinned["image_id"], note="记住这张", now=1_000_000.0)
        unpinned, _ = self._add("umo-a", "red", now=1_000_000.0)
        future = 1_000_000.0 + 31 * 86400
        self.store.prune(now=future)
        self.assertIsNotNone(self.store.get("umo-a", pinned["image_id"], now=future))
        self.assertIsNone(self.store.get("umo-a", unpinned["image_id"], now=future))
        self.assertTrue(self.store.get("umo-a", pinned["image_id"], now=future)["pinned"])
        self.assertEqual(self.store.search("umo-a", "记住", now=future)[0]["image_id"], pinned["image_id"])

    def test_pinned_never_evicted_for_quota(self) -> None:
        self.store.close()
        self.store = MediaStore(self.root / "quota", retention_days=30, max_images=2)
        one, _ = self._add("umo-a", "white")
        two, _ = self._add("umo-a", "red")
        self.store.pin("umo-a", one["image_id"])
        self.store.pin("umo-a", two["image_id"])
        three, reason = self._add("umo-a", "blue")
        self.assertIsNone(three)
        self.assertEqual(reason, "quota_full")
        self.assertEqual(self.store.stats("umo-a")["pinned"], 2)
        self.assertEqual(self.store.stats("umo-a")["images"], 2)

    def test_delete_removes_row_and_file_only_in_scope(self) -> None:
        one, _ = self._add("umo-a")
        path = self.store.data_dir / one["blob_rel"]
        self.assertTrue(path.is_file())
        self.assertFalse(self.store.delete_image("umo-b", one["image_id"]))
        self.assertTrue(self.store.delete_image("umo-a", one["image_id"]))
        self.assertFalse(path.exists())
        self.assertIsNone(self.store.get("umo-a", one["image_id"]))


class ImageHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_temp_dir("images-", _TEST_TMP_ROOT)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_animated_and_unknown_rejected(self) -> None:
        frames = []
        for color in ("red", "blue"):
            out = io.BytesIO()
            PILImage.new("RGB", (16, 16), color).save(out, format="GIF")
            frames.append(PILImage.open(io.BytesIO(out.getvalue())).copy())
        out = io.BytesIO()
        frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:])
        with self.assertRaises(ImageRejected) as ctx:
            inspect_image(out.getvalue(), max_pixels=100_000)
        self.assertEqual(str(ctx.exception), "animated_image_unsupported")
        with self.assertRaises(ImageRejected):
            inspect_image(b"not an image", max_pixels=100_000)

    def test_overview_byte_and_pixel_caps(self) -> None:
        path = self.root / "big.png"
        path.write_bytes(image_bytes((700, 500), "white", "PNG"))
        rendered = render_overview(
            path, original_mime="image/png", max_pixels=100_000, max_bytes=100_000
        )
        self.assertLessEqual(len(rendered.raw), 100_000)
        self.assertLessEqual(rendered.pixels, 100_000)
        self.assertTrue(rendered.downscaled)
        self.assertIn(rendered.mime, {"image/png", "image/jpeg"})

    def test_fixed_grid_selects_correct_quadrant(self) -> None:
        path = self.root / "quadrants.png"
        canvas = PILImage.new("RGB", (200, 200), "white")
        canvas.paste(PILImage.new("RGB", (100, 100), "red"), (0, 0))
        canvas.paste(PILImage.new("RGB", (100, 100), "blue"), (100, 0))
        canvas.paste(PILImage.new("RGB", (100, 100), "green"), (0, 100))
        canvas.paste(PILImage.new("RGB", (100, 100), "yellow"), (100, 100))
        canvas.save(path, format="PNG")
        red = render_zoom(path, grid=2, cell=1, max_pixels=100_000, max_bytes=100_000)
        self.assertEqual(red["source_size"], [100, 100])
        decoded = PILImage.open(io.BytesIO(red["raw"])).convert("RGB")
        r, g, b = decoded.getpixel((50, 50))
        self.assertGreater(r, 180)
        self.assertLess(g, 80)
        self.assertLess(b, 80)
        with self.assertRaises(ValueError):
            render_zoom(path, grid=4, cell=1, max_pixels=100_000, max_bytes=100_000)
        with self.assertRaises(ValueError):
            render_zoom(path, grid=2, cell=5, max_pixels=100_000, max_bytes=100_000)


class PluginTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.root = make_temp_dir("plugin-", _TEST_TMP_ROOT)
        self.source = self.root / "source.png"
        self.source.write_bytes(image_bytes((120, 80), "white"))
        self.ocr = FakeOcr()
        self.plugin = MediaMemoryPlugin(
            None,
            {
                "enabled": True,
                "max_zoom_per_turn": 2,
                "recall_candidates": 3,
                "max_tool_image_mb": 2,
                "max_preview_pixels": 1_500_000,
            },
            data_dir=self.root / "plugin-data",
            ocr_client=self.ocr,
        )
        await self.plugin.initialize()

    async def asyncTearDown(self) -> None:
        await self.plugin.terminate()
        shutil.rmtree(self.root, ignore_errors=True)

    async def _event(
        self,
        images: list[Path] | None = None,
        *,
        umo: str = "umo-a",
        role: str = "member",
    ):
        components = [image_component(path) for path in (images or [])]
        event = FakeEvent(components, umo=umo, role=role)
        req = SimpleNamespace(extra_user_content_parts=[], image_urls=[])
        await self.plugin.archive_triggered_images(event, req)
        return event, req

    async def _new_plugin(self, **overrides) -> MediaMemoryPlugin:
        """Replace self.plugin with an isolated data dir + config overrides."""
        await self.plugin.terminate()
        config = {
            "enabled": True,
            "max_zoom_per_turn": 2,
            "recall_candidates": 3,
            "max_tool_image_mb": 2,
            "max_preview_pixels": 1_500_000,
        }
        config.update(overrides)
        self.plugin = MediaMemoryPlugin(
            None,
            config,
            data_dir=self.root / f"plugin-data-{time.time_ns()}",
            ocr_client=self.ocr,
        )
        return self.plugin

    async def _wait_caption_jobs(self, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while self.plugin._caption_tasks and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        self.assertFalse(self.plugin._caption_tasks, "caption jobs did not finish")

    async def test_archive_uses_raw_event_not_processed_req_and_marks_hint_temp(self) -> None:
        processed = self.root / "processed.jpg"
        processed.write_bytes(image_bytes((12, 12), "red", "JPEG"))
        event = FakeEvent([image_component(self.source)], umo="umo-a")
        req = SimpleNamespace(extra_user_content_parts=[], image_urls=[str(processed)])
        await self.plugin.archive_triggered_images(event, req)
        ids = event.get_extra("_media_memory_turn_v1")["ids"]
        self.assertEqual(len(ids), 1)
        record = self.plugin.store.get("umo-a", ids[0])
        blob = self.plugin.store.data_dir / record["blob_rel"]
        self.assertEqual(blob.read_bytes(), self.source.read_bytes())
        self.assertNotEqual(blob.read_bytes(), processed.read_bytes())
        self.assertIsInstance(req.extra_user_content_parts[0], TextPart)
        self.assertTrue(getattr(req.extra_user_content_parts[0], "_no_save", False))

    async def test_archive_quoted_original(self) -> None:
        event = FakeEvent(
            [AstrReply(id="m-quoted", chain=[image_component(self.source)], sender_id=42)],
            umo="umo-a",
        )
        req = SimpleNamespace(extra_user_content_parts=[])
        await self.plugin.archive_triggered_images(event, req)
        record = self.plugin.store.latest("umo-a")
        self.assertEqual(record["source_kind"], "quoted")
        self.assertEqual(record["message_id"], "m-quoted")
        self.assertEqual(record["sender_id"], "42")

    async def test_ocr_then_recall_after_new_event_and_scope_rejection(self) -> None:
        event, _ = await self._event([self.source])
        text = await self.plugin.read_image_text(event)
        self.assertIn("票价 128 元", text)
        self.assertEqual(self.ocr.calls, 1)
        again = await self.plugin.read_image_text(event)
        self.assertIn("座位 B12", again)
        self.assertEqual(self.ocr.calls, 1)
        record = self.plugin.store.latest("umo-a")
        # A later request with no image may still recover the recent archive by mode "current".
        later, _ = await self._event([])
        recovered = await self.plugin.recall_image(later)
        self.assertIsInstance(recovered, CallToolResult)
        self.assertIn(record["image_id"], recovered.content[0].text)
        attached = recovered.content[1]
        self.assertIsInstance(attached, ImageContent)
        self.assertEqual(attached.mimeType, "image/png")
        self.assertTrue(base64.b64decode(attached.data).startswith(b"\x89PNG"))
        # A query result attaches only the best candidate.
        found = await self.plugin.recall_image(later, query="票价 128")
        self.assertIsInstance(found, CallToolResult)
        self.assertIn("票价", found.content[0].text)
        # Other UMO cannot get the image by ID or query.
        other, _ = await self._event([], umo="umo-b")
        denied = await self.plugin.read_image_text(other, image_id=record["image_id"])
        self.assertIn("不跨会话", denied)
        denied_recall = await self.plugin.recall_image(other, query="票价 128")
        self.assertIsInstance(denied_recall, str)
        self.assertIn("没有", denied_recall)
        # Cross-UMO same image gets its own row/id, never the old record.
        cross, _ = await self._event([self.source], umo="umo-b")
        cross_id = cross.get_extra("_media_memory_turn_v1")["ids"][0]
        self.assertNotEqual(cross_id, record["image_id"])

    async def test_multiple_current_images_require_id_and_failed_current_does_not_return_old(self) -> None:
        other = self.root / "other.png"
        other.write_bytes(image_bytes((30, 30), "red"))
        first, _ = await self._event([self.source])
        await self.plugin.read_image_text(first)
        # Multiple images: no-arg read refuses instead of choosing the newest row.
        multi, _ = await self._event([other, self.source])
        ids = multi.get_extra("_media_memory_turn_v1")["ids"]
        self.assertEqual(len(ids), 2)
        ambiguous = await self.plugin.read_image_text(multi)
        self.assertIn("多张", ambiguous)
        chosen = await self.plugin.read_image_text(multi, image_id=ids[0])
        self.assertIn("票价", chosen)
        # A current GIF is not archived; no-arg tools must not fall back to old rows.
        gif = self.root / "anim.gif"
        frames = []
        for color in ("red", "blue"):
            buf = io.BytesIO()
            PILImage.new("RGB", (10, 10), color).save(buf, format="GIF")
            frames.append(PILImage.open(io.BytesIO(buf.getvalue())).copy())
        frames[0].save(gif, format="GIF", save_all=True, append_images=frames[1:])
        gif_event, _ = await self._event([gif])
        refused = await self.plugin.read_image_text(gif_event)
        self.assertIn("不要拿前一张旧图", refused)

    async def test_ocr_failure_is_honest_and_not_called_twice_immediately(self) -> None:
        self.ocr.error = "ocr_unavailable"
        event, _ = await self._event([self.source])
        failed = await self.plugin.read_image_text(event)
        self.assertIn("OCR 不可用", failed)
        self.assertEqual(self.ocr.calls, 1)
        again = await self.plugin.read_image_text(event)
        self.assertIn("OCR 不可用", again)
        self.assertEqual(self.ocr.calls, 1)
        self.assertNotIn("票价", failed)

    async def test_zoom_is_bounded_and_returns_image(self) -> None:
        event, _ = await self._event([self.source])
        result = await self.plugin.zoom_image(event, grid=2, cell=1)
        self.assertIsInstance(result, CallToolResult)
        self.assertIsInstance(result.content[1], ImageContent)
        second = await self.plugin.zoom_image(event, grid=2, cell=2)
        self.assertIsInstance(second, CallToolResult)
        third = await self.plugin.zoom_image(event, grid=2, cell=3)
        self.assertIsInstance(third, str)
        self.assertIn("上限", third)
        bad = await self.plugin.zoom_image(event, grid=5, cell=1)
        self.assertIsInstance(bad, str)

    async def test_remember_pins_and_ttl_cleanup_keeps_it(self) -> None:
        event, _ = await self._event([self.source])
        record = self.plugin.store.latest("umo-a")
        admin = FakeEvent([], umo="umo-a", role="admin")
        message = await self.plugin.remember_image(admin, user_note="这张以后还要看")
        self.assertIn("已把", message)
        pinned = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(pinned["pinned"], 1)
        self.assertEqual(pinned["user_note"], "这张以后还要看")
        future = pinned["last_seen_at"] + 60 * 86400
        self.plugin.store.prune(now=future)
        self.assertIsNotNone(self.plugin.store.get("umo-a", record["image_id"], now=future))
        found = self.plugin.store.search("umo-a", "以后还要看", now=future)
        self.assertEqual(found[0]["image_id"], record["image_id"])

    async def test_remember_image_action_permissions_for_pin_and_unpin(self) -> None:
        await self._event([self.source])
        record = self.plugin.store.latest("umo-a")
        member = FakeEvent([], umo="umo-a", role="member")
        admin = FakeEvent([], umo="umo-a", role="admin")

        # Default pin_admin_only=true: member pin is rejected, data unchanged.
        denied = await self.plugin.remember_image(member, image_id=record["image_id"])
        self.assertIn("只有管理员", denied)
        self.assertEqual(self.plugin.store.get("umo-a", record["image_id"])["pinned"], 0)
        # Pin is validated before permission: the event role is what matters.
        self.assertFalse(FakeEvent([], role="member").is_admin())
        self.assertTrue(FakeEvent([], role="admin").is_admin())

        pinned_msg = await self.plugin.remember_image(
            admin, image_id=record["image_id"], user_note="管理员置顶"
        )
        self.assertIn("已把", pinned_msg)
        self.assertIn("1/50", pinned_msg)
        row = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(row["pinned"], 1)
        self.assertEqual(row["user_note"], "管理员置顶")

        # Re-pinning an already pinned image only updates the note.
        again = await self.plugin.remember_image(
            admin, image_id=record["image_id"], user_note="补充备注"
        )
        self.assertIn("之前已经置顶", again)
        row = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(row["pinned"], 1)
        self.assertEqual(row["user_note"], "补充备注")
        # Empty note on re-pin keeps the previous note.
        again_empty = await self.plugin.remember_image(admin, image_id=record["image_id"])
        self.assertIn("之前已经置顶", again_empty)
        self.assertEqual(
            self.plugin.store.get("umo-a", record["image_id"])["user_note"], "补充备注"
        )

        # Member cannot unpin while pin_admin_only=true.
        denied_unpin = await self.plugin.remember_image(
            member, image_id=record["image_id"], action="unpin"
        )
        self.assertIn("只有管理员", denied_unpin)
        self.assertEqual(self.plugin.store.get("umo-a", record["image_id"])["pinned"], 1)

        # Admin unpin keeps the user note and clears pinned_at.
        unpinned_msg = await self.plugin.remember_image(
            admin, image_id=record["image_id"], action="unpin"
        )
        self.assertIn("已取消", unpinned_msg)
        row = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(row["pinned"], 0)
        self.assertIsNone(row["pinned_at"])
        self.assertEqual(row["user_note"], "补充备注")
        self.assertIn("找不到", await self.plugin.remember_image(admin, image_id="img_missing", action="unpin"))

        # pin_admin_only=false: members can pin and unpin (limits still apply).
        await self._new_plugin(pin_admin_only=False)
        await self._event([self.source])
        record2 = self.plugin.store.latest("umo-a")
        member2 = FakeEvent([], umo="umo-a", role="member")
        ok_pin = await self.plugin.remember_image(
            member2, image_id=record2["image_id"], user_note="成员置顶"
        )
        self.assertIn("已把", ok_pin)
        self.assertEqual(self.plugin.store.get("umo-a", record2["image_id"])["pinned"], 1)
        ok_unpin = await self.plugin.remember_image(
            member2, image_id=record2["image_id"], action="unpin"
        )
        self.assertIn("已取消", ok_unpin)
        self.assertEqual(self.plugin.store.get("umo-a", record2["image_id"])["pinned"], 0)

    async def test_remember_image_pin_limits_and_release_after_unpin(self) -> None:
        await self._new_plugin(pin_max_per_umo=1, pin_max_total=1)
        other = self.root / "other-limit.png"
        other.write_bytes(image_bytes((30, 30), "red"))
        e1, _ = await self._event([self.source])
        id1 = e1.get_extra("_media_memory_turn_v1")["ids"][0]
        e2, _ = await self._event([other])
        id2 = e2.get_extra("_media_memory_turn_v1")["ids"][0]
        admin = FakeEvent([], umo="umo-a", role="admin")

        first = await self.plugin.remember_image(admin, image_id=id1)
        self.assertIn("已把", first)
        self.assertIn("1/1", first)
        blocked = await self.plugin.remember_image(admin, image_id=id2)
        self.assertIn("置顶图片已达上限", blocked)
        self.assertEqual(self.plugin.store.get("umo-a", id1)["pinned"], 1)
        self.assertEqual(self.plugin.store.get("umo-a", id2)["pinned"], 0)

        unpinned = await self.plugin.remember_image(admin, image_id=id1, action="unpin")
        self.assertIn("已取消", unpinned)
        second = await self.plugin.remember_image(admin, image_id=id2)
        self.assertIn("已把", second)
        self.assertEqual(self.plugin.store.get("umo-a", id2)["pinned"], 1)
        self.assertEqual(self.plugin.store.get("umo-a", id1)["pinned"], 0)

        # Total pin limit across UMOs: one pinned in umo-a blocks umo-b.
        await self._new_plugin(pin_max_per_umo=50, pin_max_total=1)
        ea, _ = await self._event([self.source], umo="umo-a")
        ida = ea.get_extra("_media_memory_turn_v1")["ids"][0]
        eb, _ = await self._event([self.source], umo="umo-b")
        idb = eb.get_extra("_media_memory_turn_v1")["ids"][0]
        self.assertIn("已把", await self.plugin.remember_image(FakeEvent([], umo="umo-a", role="admin"), image_id=ida))
        blocked_total = await self.plugin.remember_image(
            FakeEvent([], umo="umo-b", role="admin"), image_id=idb
        )
        self.assertIn("全库置顶图片已达上限", blocked_total)
        self.assertEqual(self.plugin.store.get("umo-b", idb)["pinned"], 0)
        self.assertEqual(self.plugin.store.pin_counts("umo-b"), (0, 1))

    async def test_remember_image_delete_permissions_and_quota_release(self) -> None:
        await self._new_plugin(max_images=2, pin_admin_only=False)
        second = self.root / "second.png"
        second.write_bytes(image_bytes((40, 40), "blue"))
        third = self.root / "third.png"
        third.write_bytes(image_bytes((50, 50), "green"))
        e1, _ = await self._event([self.source])
        id1 = e1.get_extra("_media_memory_turn_v1")["ids"][0]
        e2, _ = await self._event([second])
        id2 = e2.get_extra("_media_memory_turn_v1")["ids"][0]
        member = FakeEvent([], umo="umo-a", role="member")
        admin = FakeEvent([], umo="umo-a", role="admin")

        # Member may pin here (pin_admin_only=false) but not delete (default).
        self.assertIn("已把", await self.plugin.remember_image(member, image_id=id1))
        self.assertIn("已把", await self.plugin.remember_image(member, image_id=id2))
        self.assertEqual(self.plugin.store.pin_counts("umo-a"), (2, 2))
        denied = await self.plugin.remember_image(member, image_id=id1, action="delete")
        self.assertIn("删除图片档案目前只有管理员", denied)
        self.assertEqual(self.plugin.store.stats("umo-a")["images"], 2)
        rec1 = self.plugin.store.get("umo-a", id1)
        self.assertTrue((self.plugin.store.data_dir / rec1["blob_rel"]).is_file())

        # Both pinned and max_images=2: a third image cannot be archived.
        e3, _ = await self._event([third])
        self.assertEqual(e3.get_extra("_media_memory_turn_v1")["ids"], [])
        self.assertEqual(self.plugin.store.stats("umo-a")["images"], 2)

        # Unpin the first -> pinned count drops (image row still uses quota).
        self.assertIn("已取消", await self.plugin.remember_image(admin, image_id=id1, action="unpin"))
        self.assertEqual(self.plugin.store.pin_counts("umo-a"), (1, 1))
        rec2 = self.plugin.store.get("umo-a", id2)
        file2 = self.plugin.store.data_dir / rec2["blob_rel"]
        self.assertTrue(file2.is_file())

        # Admin delete removes the row + archived file and releases the counts.
        self.assertIn("已删除", await self.plugin.remember_image(admin, image_id=id2, action="delete"))
        self.assertIsNone(self.plugin.store.get("umo-a", id2))
        self.assertFalse(file2.exists())
        self.assertEqual(self.plugin.store.pin_counts("umo-a"), (0, 0))
        stats = self.plugin.store.stats("umo-a")
        self.assertEqual((stats["images"], stats["pinned"]), (1, 0))

        # Missing image id -> not_found message.
        missing = await self.plugin.remember_image(admin, image_id="img_missing", action="delete")
        self.assertIn("找不到", missing)

        # The freed quota slot allows archiving the third image again.
        e4, _ = await self._event([third])
        self.assertEqual(len(e4.get_extra("_media_memory_turn_v1")["ids"]), 1)
        self.assertEqual(self.plugin.store.stats("umo-a")["images"], 2)

        # image_delete_admin_only=false lets a member delete its own UMO's image.
        await self._new_plugin(image_delete_admin_only=False)
        e5, _ = await self._event([self.source])
        id5 = e5.get_extra("_media_memory_turn_v1")["ids"][0]
        rec5 = self.plugin.store.get("umo-a", id5)
        file5 = self.plugin.store.data_dir / rec5["blob_rel"]
        member5 = FakeEvent([], umo="umo-a", role="member")
        deleted = await self.plugin.remember_image(member5, image_id=id5, action="delete")
        self.assertIn("已删除", deleted)
        self.assertIsNone(self.plugin.store.get("umo-a", id5))
        self.assertFalse(file5.exists())

    async def test_remember_image_invalid_action_and_default_pin_compat(self) -> None:
        await self._event([self.source])
        record = self.plugin.store.latest("umo-a")
        admin = FakeEvent([], umo="umo-a", role="admin")

        bad = await self.plugin.remember_image(admin, image_id=record["image_id"], action="remove")
        self.assertIn("action 只能是 pin / unpin / delete", bad)
        self.assertEqual(self.plugin.store.get("umo-a", record["image_id"])["pinned"], 0)
        # Invalid action is rejected before any lookup/permission/data change.
        bad2 = await self.plugin.remember_image(
            FakeEvent([], umo="umo-z", role="member"), action="delete_all"
        )
        self.assertIn("action 只能是 pin / unpin / delete", bad2)

        # action="" (default) == pin, backward compatible with old calls.
        ok = await self.plugin.remember_image(
            admin, image_id=record["image_id"], user_note="兼容默认", action=""
        )
        self.assertIn("已把", ok)
        row = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(row["pinned"], 1)
        self.assertEqual(row["user_note"], "兼容默认")

        # Whitespace/case-insensitive unpin.
        unpinned = await self.plugin.remember_image(
            admin, image_id=record["image_id"], action=" UnPin "
        )
        self.assertIn("已取消", unpinned)
        self.assertEqual(self.plugin.store.get("umo-a", record["image_id"])["pinned"], 0)

        # No image_id / no action (old call shape) still pins the recent image.
        ok2 = await self.plugin.remember_image(admin)
        self.assertIn("已把", ok2)
        self.assertEqual(self.plugin.store.get("umo-a", record["image_id"])["pinned"], 1)

    async def test_disabled_tools_do_nothing(self) -> None:
        await self.plugin.terminate()
        self.plugin = MediaMemoryPlugin(
            None, {"enabled": False}, data_dir=self.root / "disabled", ocr_client=self.ocr
        )
        result = await self.plugin.read_image_text(FakeEvent([]))
        self.assertIn("关闭", result)
        result = await self.plugin.zoom_image(FakeEvent([]), grid=2, cell=1)
        self.assertIn("关闭", result)

    async def test_caption_after_agent_done_is_searchable_after_restart(self) -> None:
        fake = FakeCaption()
        # Without a configured context/generator the archive stays pending and
        # no background model call is attempted.
        event, _ = await self._event([self.source])
        record = self.plugin.store.latest("umo-a")
        self.assertEqual(record["caption_status"], "pending")
        await self.plugin.schedule_archived_captions(event)
        await self._wait_caption_jobs()
        self.assertEqual(fake.calls, [])

        self.plugin._caption_generator = fake
        await self.plugin.schedule_archived_captions(event)
        await self._wait_caption_jobs()
        self.assertEqual(len(fake.calls), 1)
        call = fake.calls[0]
        self.assertEqual(call["umo"], "umo-a")
        archived_path = self.plugin.store.data_dir / record["blob_rel"]
        self.assertEqual(Path(call["image_path"]), archived_path)
        self.assertEqual(call["timeout_seconds"], self.plugin.cfg.caption_timeout_seconds)
        self.assertEqual(call["max_chars"], self.plugin.cfg.max_caption_chars)
        updated = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(updated["caption_status"], "ready")
        self.assertEqual(updated["caption"], fake.text)
        self.assertEqual(updated["caption_model"], fake.model)
        self.assertIn("白猫", updated["caption"])
        # Another on_agent_done with the same image must not recaption a ready row.
        await self.plugin.schedule_archived_captions(event)
        await self._wait_caption_jobs()
        self.assertEqual(len(fake.calls), 1)

        # Simulate a restart (close DB, reopen same data dir) and retrieve by a
        # word that exists only in the model-generated caption.
        data_dir = self.plugin.store.data_dir
        await self.plugin.terminate()
        self.plugin = MediaMemoryPlugin(
            None,
            {"enabled": True},
            data_dir=data_dir,
            ocr_client=self.ocr,
        )
        await self.plugin.initialize()
        later = FakeEvent([], umo="umo-a")
        found = await self.plugin.recall_image(later, query="白猫")
        self.assertIsInstance(found, CallToolResult)
        self.assertIn("白猫", found.content[0].text)
        self.assertIn("模型生成的派生描述", found.content[0].text)
        self.assertIn(fake.model, found.content[0].text)
        self.assertIsInstance(found.content[1], ImageContent)

    async def test_caption_failure_is_recorded_and_retry_waits_cooldown(self) -> None:
        fake = FakeCaption(error=CaptionError("timeout"))
        self.plugin._caption_generator = fake
        event, _ = await self._event([self.source])
        record = self.plugin.store.latest("umo-a")
        await self.plugin.schedule_archived_captions(event)
        await self._wait_caption_jobs()
        failed = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(failed["caption_status"], "failed")
        self.assertEqual(failed["caption_error"], "timeout")
        self.assertEqual(failed["caption"], "")
        self.assertIsNone(failed["caption_updated_at"])
        self.assertIsNotNone(failed["caption_attempted_at"])
        self.assertEqual(len(fake.calls), 1)

        # The recall metadata tells the model that the caption is absent/failed
        # rather than pretending the image has no content.
        recalled = await self.plugin.recall_image(event, image_id=record["image_id"])
        self.assertIn("图片短描述生成失败", recalled.content[0].text)
        self.assertEqual(len(fake.calls), 1)

        # Immediately scheduling again is suppressed by the retry cooldown.
        await self.plugin.schedule_archived_captions(event)
        await self._wait_caption_jobs()
        self.assertEqual(len(fake.calls), 1)

        # Making the previous failure old enough allows one retry, which now succeeds.
        old = time.time() - 10_000
        self.plugin.store.set_caption(
            "umo-a", record["image_id"], status="failed", error="timeout", now=old
        )
        fake.error = None
        await self.plugin.schedule_archived_captions(event)
        await self._wait_caption_jobs()
        self.assertEqual(len(fake.calls), 2)
        ready = self.plugin.store.get("umo-a", record["image_id"])
        self.assertEqual(ready["caption_status"], "ready")
        self.assertEqual(ready["caption"], fake.text)
        self.assertIsNotNone(ready["caption_updated_at"])
        self.assertIsNotNone(ready["caption_attempted_at"])

    def test_brief_preview_marks_stale_caption_candidates(self) -> None:
        failed = {
            "caption": "主体：一只白猫",
            "caption_status": "failed",
        }
        self.assertIn(
            "旧短描述；最近生成失败，可能过期",
            self.plugin._brief_preview(failed),
        )
        pending = {"caption": "主体：一只白猫", "caption_status": "pending"}
        self.assertIn("旧短描述；待更新，可能过期", self.plugin._brief_preview(pending))
        ready = {"caption": "主体：一只白猫", "caption_status": "ready"}
        self.assertTrue(self.plugin._brief_preview(ready).startswith("主体：一只白猫"))

    def test_ocr_client_no_proxy_and_direct_timeout_classification(self) -> None:
        from astrbot_plugin_media_memory.core import ocr_client as oc

        # AUD-054: OcrClient uses ProxyHandler({}) opener (no proxy handlers with proxies).
        handlers = getattr(oc._NO_PROXY_OPENER, "handlers", [])
        active_proxies = [
            h for h in handlers
            if isinstance(h, oc.urllib.request.ProxyHandler) and getattr(h, "proxies", None)
        ]
        self.assertEqual(active_proxies, [])

        # DELTA-14: Direct TimeoutError maps to ocr_timeout (not ocr_unavailable).
        client = oc.OcrClient("http://127.0.0.1:8770", timeout=1.0)
        orig_open = oc._NO_PROXY_OPENER.open

        def _raise_timeout(*_a, **_k):
            raise TimeoutError("timed out")

        oc._NO_PROXY_OPENER.open = _raise_timeout
        try:
            with self.assertRaises(oc.OcrUnavailable) as ctx:
                client._post_sync(b"png")
            self.assertEqual(ctx.exception.code, "ocr_timeout")
        finally:
            oc._NO_PROXY_OPENER.open = orig_open


async def _main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])

    def _run() -> unittest.result.TestResult:
        return unittest.TextTestRunner(verbosity=2).run(suite)

    result = await asyncio.to_thread(_run)
    print(f"EXIT {'PASS' if result.wasSuccessful() else 'FAIL'} tests={result.testsRun}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
