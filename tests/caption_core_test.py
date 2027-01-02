"""Offline unit tests for the pure P2 archived-image caption module.

Run with AstrBot's venv Python:
  <astrbot-venv>/Scripts/python.exe -X utf8 -B tests/caption_core_test.py

Only in-memory fakes are used: no network, no real provider/config, no files
written, and no QQ/AstrBot process is started.
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))

from astrbot_plugin_media_memory.core.caption import (  # noqa: E402
    CAPTION_SYSTEM_PROMPT,
    CAPTION_USER_PROMPT,
    CaptionError,
    CaptionResult,
    generate_caption,
    make_caption_request_kwargs,
    parse_caption_response,
)

UMO = "snowluma:FriendMessage:10001"
IMAGE_PATH = Path("archive") / "img_offline_test.png"
KEYS = ("subject", "scene", "signals", "uncertain")
VALID = {
    "subject": "一只橘猫",
    "scene": "蜷在沙发上",
    "signals": "无",
    "uncertain": "无",
}
VALID_TEXT = "主体：一只橘猫；场景：蜷在沙发上；显著文字/符号：无；不确定：无"
_UNSET = object()


def dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def raw_json(**overrides: object) -> str:
    payload = dict(VALID)
    payload.update(overrides)
    return dump(payload)


class ParseCaptionTests(unittest.TestCase):
    def assert_code(self, raw, code: str, **kwargs) -> CaptionError:
        with self.assertRaises(CaptionError) as caught:
            parse_caption_response(raw, **kwargs)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(str(caught.exception), code)
        return caught.exception

    def test_plain_json_maps_to_one_stable_line(self) -> None:
        self.assertEqual(parse_caption_response(dump(VALID)), VALID_TEXT)

    def test_code_fence_and_small_surrounding_prose_are_tolerated(self) -> None:
        payload = dump(VALID)
        variants = [
            "```json\n" + payload + "\n```",
            "```JSON\r\n" + payload + "\r\n```",
            "```\n" + payload + "\n```",
            "下面是短描述：\n```json\n" + payload + "\n```\n以上。",
            "说明文字（不是 JSON 正文）。\n" + payload + "\n结束。",
            "说明 {占位}：\n" + payload + "\n完毕",
        ]
        for raw in variants:
            with self.subTest(raw=raw):
                self.assertEqual(parse_caption_response(raw), VALID_TEXT)

    def test_extra_keys_are_dropped_and_never_enter_output(self) -> None:
        out = parse_caption_response(
            raw_json(extra="SHOULD_NOT_LEAK", summary="整段原文")
        )
        self.assertEqual(out, VALID_TEXT)
        self.assertNotIn("SHOULD_NOT_LEAK", out)
        self.assertNotIn("整段原文", out)

    def test_whitespace_inside_values_is_collapsed(self) -> None:
        raw = dump(
            {
                "subject": "  一只\u3000\n橘猫\t",
                "scene": " 蜷在\n\n沙发上 ",
                "signals": " 无 ",
                "uncertain": "\u3000无\t",
            }
        )
        out = parse_caption_response(raw)
        self.assertEqual(
            out,
            "主体：一只 橘猫；场景：蜷在 沙发上；显著文字/符号：无；不确定：无",
        )
        self.assertEqual(len(out.splitlines()), 1)
        self.assertNotIn("\n", out)
        self.assertNotIn("\t", out)
        self.assertNotIn("  ", out)

    def test_each_missing_key_is_rejected(self) -> None:
        for key in KEYS:
            payload = dict(VALID)
            del payload[key]
            with self.subTest(key=key):
                self.assert_code(dump(payload), "missing_fields")

    def test_non_string_value_is_rejected(self) -> None:
        for value in (None, 3, ["猫"], {"text": "猫"}):
            with self.subTest(value=value):
                self.assert_code(raw_json(subject=value), "invalid_fields")

    def test_empty_and_non_json_are_rejected(self) -> None:
        for raw in ("", "   \n\t ", "\ufeff   "):
            with self.subTest(raw=raw):
                self.assert_code(raw, "empty_response")
        for raw in (
            "这不是 JSON",
            "```json\n不是 JSON\n```",
            "{",
            "[1, 2, 3]",
            '{"subject": 1',
        ):
            with self.subTest(raw=raw):
                self.assert_code(raw, "invalid_json")
        self.assert_code(None, "empty_response")  # type: ignore[arg-type]

    def test_all_none_values_are_rejected(self) -> None:
        cases = [
            {
                "subject": "无",
                "scene": " 无 ",
                "signals": "无\n",
                "uncertain": "\u3000无",
            },
            {"subject": "", "scene": "无", "signals": "无", "uncertain": "无"},
            {"subject": "无", "scene": "无", "signals": "无", "uncertain": ""},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                self.assert_code(dump(payload), "empty_response")

    def test_max_chars_is_inclusive_and_never_silently_truncates(self) -> None:
        exact = len(VALID_TEXT)
        self.assertEqual(
            parse_caption_response(dump(VALID), max_chars=exact), VALID_TEXT
        )
        self.assert_code(dump(VALID), "caption_too_long", max_chars=exact - 1)
        long_payload = {
            "subject": "猫" * 200,
            "scene": "沙发" * 100,
            "signals": "无",
            "uncertain": "无",
        }
        self.assert_code(dump(long_payload), "caption_too_long")

    def test_non_positive_max_chars_is_a_programming_error(self) -> None:
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_caption_response(dump(VALID), max_chars=value)  # type: ignore[arg-type]

    def test_prompts_pin_four_keys_and_derived_observation_rules(self) -> None:
        for prompt in (CAPTION_SYSTEM_PROMPT, CAPTION_USER_PROMPT):
            for key in KEYS:
                self.assertIn(key, prompt)
            self.assertIn("JSON", prompt)
            self.assertIn("工具", prompt)
            self.assertIn("不是事实", prompt)
            self.assertIn("无", prompt)


class FakeProvider:
    def __init__(
        self, provider_id: str = "prov-main", model: str = "vision-test"
    ) -> None:
        self.provider_config = {
            "id": provider_id,
            "key": ["sk-offline-do-not-leak"],
            "api_base": "https://offline.invalid/v1",
        }
        self._model = model

    def get_model(self) -> str:
        return self._model


class FakeContext:
    """Only the two provider-facing calls generate_caption is allowed to use."""

    def __init__(
        self,
        *,
        provider: object = _UNSET,
        provider_error: BaseException | None = None,
        provider_delay: float = 0.0,
        response: object = _UNSET,
        generate_error: BaseException | None = None,
        delay: float = 0.0,
    ) -> None:
        self.provider = FakeProvider() if provider is _UNSET else provider
        self.provider_error = provider_error
        self.provider_delay = provider_delay
        self.response = (
            SimpleNamespace(
                completion_text=raw_json(), text="TEXT_FALLBACK_MUST_NOT_WIN"
            )
            if response is _UNSET
            else response
        )
        self.generate_error = generate_error
        self.delay = delay
        self.provider_umos: list[object] = []
        self.calls: list[dict] = []

    async def get_using_provider_async(self, umo: object = None) -> object:
        self.provider_umos.append(umo)
        if self.provider_delay:
            await asyncio.sleep(self.provider_delay)
        if self.provider_error is not None:
            raise self.provider_error
        return self.provider

    async def llm_generate(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.generate_error is not None:
            raise self.generate_error
        return self.response


class GenerateCaptionTests(unittest.IsolatedAsyncioTestCase):
    async def _code_of(self, context: FakeContext, **kwargs) -> CaptionError:
        with self.assertRaises(CaptionError) as caught:
            await generate_caption(
                context, umo=UMO, image_path=IMAGE_PATH, **kwargs
            )
        exc = caught.exception
        self.assertIsInstance(exc.code, str)
        self.assertTrue(exc.code)
        self.assertEqual(str(exc), exc.code)
        return exc

    async def test_success_uses_one_tool_free_call_with_this_single_image(self) -> None:
        context = FakeContext()
        result = await generate_caption(
            context, umo=UMO, image_path=IMAGE_PATH
        )
        self.assertIsInstance(result, CaptionResult)
        self.assertEqual(result.text, VALID_TEXT)
        self.assertEqual(result.model, "prov-main:vision-test")
        self.assertEqual(context.provider_umos, [UMO])
        self.assertEqual(len(context.calls), 1)
        kwargs = context.calls[0]
        self.assertEqual(
            set(kwargs),
            {
                "chat_provider_id",
                "prompt",
                "image_urls",
                "system_prompt",
            },
        )
        self.assertEqual(kwargs["chat_provider_id"], "prov-main")
        self.assertEqual(kwargs["prompt"], CAPTION_USER_PROMPT)
        self.assertEqual(kwargs["system_prompt"], CAPTION_SYSTEM_PROMPT)
        self.assertEqual(kwargs["image_urls"], [str(IMAGE_PATH)])
        self.assertEqual(len(kwargs["image_urls"]), 1)
        self.assertNotIn("tools", kwargs)
        self.assertFalse(kwargs.get("tools"))
        self.assertNotIn("contexts", kwargs)
        self.assertNotIn("audio_urls", kwargs)
        self.assertNotIn("sk-offline-do-not-leak", result.model)
        self.assertNotIn("offline.invalid", result.model)

    async def test_string_path_custom_limits_and_exact_max_chars(self) -> None:
        context = FakeContext()
        result = await generate_caption(
            context,
            umo=UMO,
            image_path=str(IMAGE_PATH),
            timeout_seconds=5.0,
            max_chars=len(VALID_TEXT),
        )
        self.assertEqual(result.text, VALID_TEXT)
        self.assertEqual(context.calls[0]["image_urls"], [str(IMAGE_PATH)])
        self.assertNotIn("max_tokens", context.calls[0])
        self.assertNotIn("temperature", context.calls[0])

        context2 = FakeContext()
        exc = await self._code_of(context2, max_chars=len(VALID_TEXT) - 1)
        self.assertEqual(exc.code, "caption_too_long")
        self.assertEqual(len(context2.calls), 1)

    async def test_missing_provider_is_provider_unavailable(self) -> None:
        context = FakeContext(provider=None)
        exc = await self._code_of(context)
        self.assertEqual(exc.code, "provider_unavailable")
        self.assertEqual(context.provider_umos, [UMO])
        self.assertEqual(context.calls, [])

    async def test_provider_without_id_is_provider_unavailable(self) -> None:
        for provider in (
            FakeProvider(provider_id=""),
            FakeProvider(provider_id="   "),
        ):
            context = FakeContext(provider=provider)
            with self.subTest(provider_id=provider.provider_config["id"]):
                exc = await self._code_of(context)
                self.assertEqual(exc.code, "provider_unavailable")
                self.assertEqual(context.calls, [])
        broken = FakeProvider()
        broken.provider_config = {}
        context = FakeContext(provider=broken)
        self.assertEqual((await self._code_of(context)).code, "provider_unavailable")
        self.assertEqual(context.calls, [])

    async def test_provider_lookup_exception_is_provider_unavailable(self) -> None:
        context = FakeContext(provider_error=RuntimeError("lookup detail SECRET"))
        exc = await self._code_of(context)
        self.assertEqual(exc.code, "provider_unavailable")
        self.assertNotIn("SECRET", str(exc))
        self.assertEqual(context.calls, [])

    async def test_model_label_drops_blank_pieces(self) -> None:
        cases = (
            ("", "prov-main"),
            ("   ", "prov-main"),
            (" vision-test ", "prov-main:vision-test"),
            ("v2", "prov-main:v2"),
        )
        for model, expected in cases:
            context = FakeContext(provider=FakeProvider(model=model))
            with self.subTest(model=model):
                result = await generate_caption(
                    context, umo=UMO, image_path=IMAGE_PATH
                )
                self.assertEqual(result.model, expected)

    async def test_completion_text_wins_and_text_is_the_fallback(self) -> None:
        context = FakeContext(
            response=SimpleNamespace(
                completion_text=raw_json(subject="主体甲"),
                text=raw_json(subject="主体乙"),
            )
        )
        result = await generate_caption(
            context, umo=UMO, image_path=IMAGE_PATH
        )
        self.assertIn("主体甲", result.text)
        self.assertNotIn("主体乙", result.text)

        for response in (
            SimpleNamespace(text=raw_json()),
            SimpleNamespace(completion_text=None, text=raw_json()),
            SimpleNamespace(completion_text="   ", text=raw_json()),
        ):
            context = FakeContext(response=response)
            with self.subTest(response=response):
                result = await generate_caption(
                    context, umo=UMO, image_path=IMAGE_PATH
                )
                self.assertEqual(result.text, VALID_TEXT)

    async def test_blank_or_unusable_response_is_empty_response(self) -> None:
        for response in (
            SimpleNamespace(completion_text="", text=""),
            SimpleNamespace(completion_text="  \n ", text=None),
            None,
            object(),
        ):
            context = FakeContext(response=response)
            with self.subTest(response=response):
                exc = await self._code_of(context)
                self.assertEqual(exc.code, "empty_response")
                self.assertEqual(len(context.calls), 1)

    async def test_invalid_json_from_model_is_not_a_silent_success(self) -> None:
        context = FakeContext(
            response=SimpleNamespace(completion_text="模型没按格式回答")
        )
        exc = await self._code_of(context)
        self.assertEqual(exc.code, "invalid_json")

    async def test_timeout_is_mapped_and_calls_provider_once(self) -> None:
        context = FakeContext(delay=5.0)
        exc = await self._code_of(context, timeout_seconds=0.05)
        self.assertEqual(exc.code, "timeout")
        self.assertEqual(len(context.calls), 1)
        self.assertEqual(context.provider_umos, [UMO])

    async def test_llm_call_exception_maps_to_llm_error_without_body_leak(self) -> None:
        context = FakeContext(
            generate_error=RuntimeError("raw image body SECRET_BODY sk-key")
        )
        exc = await self._code_of(context)
        self.assertEqual(exc.code, "llm_error")
        self.assertEqual(str(exc), "llm_error")
        self.assertNotIn("SECRET_BODY", repr(exc))
        self.assertNotIn("sk-key", repr(exc))
        self.assertEqual(len(context.calls), 1)

    async def test_timeout_error_inside_call_maps_to_timeout(self) -> None:
        context = FakeContext(generate_error=TimeoutError("inner"))
        exc = await self._code_of(context)
        self.assertEqual(exc.code, "timeout")

    async def test_provider_lookup_hang_is_covered_by_wait_for_timeout(self) -> None:
        # AUD-061: hanging get_using_provider_async must time out within wait_for.
        context = FakeContext(provider_delay=5.0)
        started = asyncio.get_running_loop().time()
        exc = await self._code_of(context, timeout_seconds=0.05)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual(exc.code, "timeout")
        self.assertEqual(context.provider_umos, [UMO])
        self.assertEqual(context.calls, [])
        self.assertLess(elapsed, 1.0)

    async def test_provider_lookup_timeout_error_maps_to_timeout(self) -> None:
        context = FakeContext(provider_error=TimeoutError("provider timeout"))
        exc = await self._code_of(context)
        self.assertEqual(exc.code, "timeout")
        self.assertEqual(context.calls, [])

    async def test_request_kwargs_helper_is_pure_tool_free_and_fresh(self) -> None:
        first = make_caption_request_kwargs(
            chat_provider_id="prov-x", image_path=IMAGE_PATH
        )
        second = make_caption_request_kwargs(
            chat_provider_id="prov-x",
            image_path=str(IMAGE_PATH),
        )
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertEqual(
            set(first),
            {
                "chat_provider_id",
                "prompt",
                "image_urls",
                "system_prompt",
            },
        )
        self.assertEqual(first["image_urls"], [str(IMAGE_PATH)])
        self.assertNotIn("temperature", first)
        self.assertNotIn("max_tokens", first)
        self.assertNotIn("tools", first)
        self.assertNotIn("contexts", first)
        first["image_urls"].append("mutated")
        self.assertEqual(second["image_urls"], [str(IMAGE_PATH)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
