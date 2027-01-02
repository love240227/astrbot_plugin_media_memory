"""Tiny loopback HTTP client for the local OCR service (no AstrBot imports)."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any


class OcrUnavailable(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _read_json(response: Any) -> dict[str, Any]:
    raw = response.read(2 * 1024 * 1024)
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("OCR response is not an object")
    return value


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OcrClient:
    def __init__(self, base_url: str, *, timeout: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post_sync(self, raw: bytes) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + "/v1/ocr",
            data=raw,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(request, timeout=self.timeout) as response:
                payload = _read_json(response)
        except urllib.error.HTTPError as exc:
            # A rejected image is deterministic; do not echo response details into logs.
            code = f"ocr_http_{exc.code}"
            try:
                body = _read_json(exc)
                code = str(body.get("error") or code)
            except Exception:  # noqa: BLE001 - preserve only a coarse code
                pass
            raise OcrUnavailable(code) from exc
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError):
                raise OcrUnavailable("ocr_timeout") from exc
            raise OcrUnavailable("ocr_unavailable") from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise OcrUnavailable("ocr_bad_response") from exc
        if payload.get("ok") is not True or not isinstance(payload.get("text"), str):
            raise OcrUnavailable("ocr_bad_response")
        return payload

    async def ocr(self, raw: bytes) -> dict[str, Any]:
        return await asyncio.to_thread(self._post_sync, raw)

    async def health(self) -> dict[str, Any]:
        def _get() -> dict[str, Any]:
            try:
                with _NO_PROXY_OPENER.open(self.base_url + "/health", timeout=3.0) as response:
                    return _read_json(response)
            except Exception as exc:  # noqa: BLE001
                raise OcrUnavailable("ocr_unavailable") from exc

        return await asyncio.to_thread(_get)
