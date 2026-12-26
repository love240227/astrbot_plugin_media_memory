"""Async JSON clients for the local 8765 extractor and 8770 media service.

Only the standard library is used. Blocking ``urllib`` calls run in a worker
thread so the event loop stays responsive. Tests can inject a transport
``(method, url, payload, timeout) -> (status, body)`` (sync or async) and
exercise this module without any socket or network access.

Error mapping is intentionally coarse and body-free:
``VideoClientError.code`` is ``offline`` | ``timeout`` | ``http`` | ``bad_json``;
for HTTP errors ``status`` / ``error`` / ``message`` carry the service's short
error code and message (never a request URL or request body).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import urllib.error
import urllib.request
from typing import Any, Callable

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class VideoClientError(Exception):
    def __init__(
        self,
        code: str,
        *,
        status: int = 0,
        error: str = "",
        message: str = "",
    ) -> None:
        self.code = str(code)
        self.status = int(status or 0)
        self.error = str(error or "")[:120]
        self.message = str(message or "")[:200]
        super().__init__(self.code)


def _urllib_transport(
    method: str, url: str, payload: Any, timeout: float
) -> tuple[int, str]:
    data = None
    headers = {
        "Accept": "application/json",
        "User-Agent": "astrbot_plugin_media_memory/0.7.0",
    }
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    request = urllib.request.Request(
        url, data=data, headers=headers, method=str(method).upper()
    )
    try:
        with _OPENER.open(request, timeout=float(timeout)) as response:
            raw = response.read()
            return int(getattr(response, "status", 200)), raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - an unreadable error body is still a status
            body = ""
        return int(exc.code), body
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise TimeoutError("timeout") from None
        raise ConnectionError("unreachable") from None
    except TimeoutError:
        raise
    except OSError:
        raise ConnectionError("unreachable") from None
    except Exception:  # noqa: BLE001 - never surface URL/query in the error
        raise ConnectionError("unreachable") from None


class JsonHttpClient:
    """One local JSON service (base URL + injectable transport)."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: Callable[..., Any] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")
        self._transport = transport if transport is not None else _urllib_transport
        self._use_thread = transport is None
        self.timeout = float(timeout)

    async def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        base = self.base_url
        if not base:
            raise VideoClientError("offline")
        url = base + "/" + str(path).lstrip("/")
        wait = self.timeout if timeout is None else float(timeout)
        try:
            if self._use_thread:
                result = await asyncio.to_thread(
                    self._transport, method, url, payload, wait
                )
            else:
                result = self._transport(method, url, payload, wait)
                if inspect.isawaitable(result):
                    result = await result
        except VideoClientError:
            raise
        except (TimeoutError, asyncio.TimeoutError):
            raise VideoClientError("timeout") from None
        except (ConnectionError, OSError, urllib.error.URLError):
            raise VideoClientError("offline") from None
        except Exception:  # noqa: BLE001 - transport internals are never exposed
            raise VideoClientError("offline") from None
        try:
            status, body = result
            status_int = int(status)
        except Exception:  # noqa: BLE001
            raise VideoClientError("bad_json") from None
        parsed: Any = None
        if isinstance(body, (dict, list)):
            parsed = body
        else:
            if isinstance(body, (bytes, bytearray)):
                body_text = bytes(body).decode("utf-8", "replace")
            else:
                body_text = "" if body is None else str(body)
            try:
                parsed = json.loads(body_text.lstrip("\ufeff"))
            except (TypeError, ValueError):
                parsed = None
        if not (200 <= status_int < 300):
            error = ""
            message = ""
            if isinstance(parsed, dict):
                error = str(parsed.get("error") or "")
                message = str(parsed.get("message") or "")
            raise VideoClientError(
                "http", status=status_int, error=error, message=message
            )
        if not isinstance(parsed, dict):
            raise VideoClientError("bad_json", status=status_int)
        return parsed

    async def get(self, path: str, *, timeout: float | None = None) -> dict[str, Any]:
        return await self.request_json("GET", path, None, timeout=timeout)

    async def post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return await self.request_json("POST", path, payload, timeout=timeout)
