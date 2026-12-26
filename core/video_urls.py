"""Pure helpers for the P3 video closure: Bilibili URLs and current-message videos.

Nothing here performs network I/O. URL checks are deliberately strict:

* only ``bilibili.com`` / ``www.bilibili.com`` / ``m.bilibili.com`` ``/video/``
  links (BV or av) and ``b23.tv`` short links are accepted;
* tracking query parameters are dropped for canonical comparison (``p=2`` and
  other multi-part links are rejected in this first version);
* the tool handler separately checks that the canonical URL appears in the
  *current* top-level message text, so a fabricated / historical / other-domain
  URL never reaches the extractor.

For QQ ``Video`` components (v0.6.0): only the current event's messages are
inspected. Top-level ``Video`` components always win; only when there is none
are ``Video`` components inside a current ``Reply.chain`` considered. Older
history, forwarded messages and nested chains are never traversed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

_BILIBILI_HOSTS = {"bilibili.com", "www.bilibili.com", "m.bilibili.com"}
_B23_HOSTS = {"b23.tv", "www.b23.tv"}
_BV_PATH_RE = re.compile(r"^/video/(?P<ident>BV[0-9A-Za-z]{10}|av[0-9]+)/?$")
_B23_PATH_RE = re.compile(r"^/(?P<code>[0-9A-Za-z._-]+)/?$")
_TRAILING_JUNK = ".,;:!?)]}'\"，。！？、；：）】》」』"
# Optional-scheme Bilibili links inside a chat message. The lookbehind stops a
# match in the middle of another hostname such as ``evilbilibili.com``.
_CURRENT_URL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9.-])(?:https?://)?(?:(?:www|m)\.)?"
    r"(?:bilibili\.com/video/(?:BV[0-9A-Za-z]{10}|av[0-9]+)/?|b23\.tv/[0-9A-Za-z._-]+/?)"
    r"(?:\?[0-9A-Za-z._~=&%+\-]*)?(?:#[0-9A-Za-z._~=&%+\-]*)?"
)
_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".m4v",
    ".ts",
    ".avi",
    ".flv",
    ".mpeg",
    ".mpg",
}


@dataclass(frozen=True)
class ParsedVideoUrl:
    canonical: str = ""
    platform_ident: str = ""
    source_key: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def parse_bilibili_video_url(raw: Any) -> ParsedVideoUrl:
    """Normalize one user/model supplied URL, or return an error code.

    Error codes: ``unsupported_url`` (other domain, local path, malformed) and
    ``unsupported_part`` (multi-part ``p=2`` link; first version does not know
    which part the extractor would download).
    """
    text = "" if raw is None else str(raw).strip().strip("\"'<>")
    if not text or len(text) > 2048 or any(ch.isspace() for ch in text):
        return ParsedVideoUrl(error="unsupported_url")
    if "://" not in text:
        if re.match(r"(?i)^(?:(?:www|m)\.)?(?:bilibili\.com|b23\.tv)/", text):
            text = "https://" + text
        else:
            return ParsedVideoUrl(error="unsupported_url")
    try:
        parts = urlsplit(text)
    except ValueError:
        return ParsedVideoUrl(error="unsupported_url")
    if parts.scheme.lower() not in ("http", "https"):
        return ParsedVideoUrl(error="unsupported_url")
    if parts.username or parts.password:
        return ParsedVideoUrl(error="unsupported_url")
    try:
        port = parts.port
    except ValueError:
        return ParsedVideoUrl(error="unsupported_url")
    if port not in (None, 80, 443):
        return ParsedVideoUrl(error="unsupported_url")
    host = (parts.hostname or "").lower().rstrip(".")
    if host in _BILIBILI_HOSTS:
        match = _BV_PATH_RE.match(parts.path or "")
        if match is None:
            return ParsedVideoUrl(error="unsupported_url")
        ident = match.group("ident")
        for pair in (parts.query or "").split("&"):
            if not pair:
                continue
            key, _, value = pair.partition("=")
            if unquote(key).strip().lower() == "p":
                if unquote(value).strip() not in ("", "1"):
                    return ParsedVideoUrl(error="unsupported_part")
        canonical = f"https://www.bilibili.com/video/{ident}/"
        return ParsedVideoUrl(
            canonical=canonical,
            platform_ident=ident,
            source_key="url:" + canonical,
        )
    if host in _B23_HOSTS:
        match = _B23_PATH_RE.match(parts.path or "")
        if match is None:
            return ParsedVideoUrl(error="unsupported_url")
        code = match.group("code")
        if code in (".", ".."):
            return ParsedVideoUrl(error="unsupported_url")
        canonical = f"https://b23.tv/{code}"
        return ParsedVideoUrl(
            canonical=canonical,
            platform_ident=f"b23:{code}",
            source_key="url:" + canonical,
        )
    return ParsedVideoUrl(error="unsupported_url")


def extract_current_video_urls(texts: Iterable[Any]) -> list[str]:
    """Return canonical Bilibili video URLs found in the given current texts."""
    found: list[str] = []
    seen: set[str] = set()
    for text in texts or []:
        if not isinstance(text, str) or not text:
            continue
        for match in _CURRENT_URL_RE.finditer(text):
            raw = match.group(0).rstrip(_TRAILING_JUNK + "?&")
            parsed = parse_bilibili_video_url(raw)
            if not parsed.ok:
                continue
            if parsed.canonical not in seen:
                seen.add(parsed.canonical)
                found.append(parsed.canonical)
    return found


def validate_user_video_url(
    user_url: Any, current_texts: Iterable[Any]
) -> tuple[str, ParsedVideoUrl | None]:
    """Check a model-supplied URL against the current message's real links.

    Returns ``("ok", parsed)``, ``("unsupported_url", None)``,
    ``("unsupported_part", None)`` or ``("not_in_current_message", None)``.
    The comparison is canonical (tracking query ignored, scheme/host normalized).
    """
    parsed = parse_bilibili_video_url(user_url)
    if not parsed.ok:
        return (parsed.error or "unsupported_url"), None
    present = set(extract_current_video_urls(current_texts))
    if parsed.canonical not in present:
        return "not_in_current_message", None
    return "ok", parsed


def is_video_extension(path: Any) -> bool:
    return Path(str(path)).suffix.lower() in _VIDEO_EXTENSIONS


def safe_display_name(name: Any, *, max_chars: int = 120) -> str:
    """Make a filename safe for SQLite/UI display (never used as a path)."""
    text = "" if name is None else str(name)
    text = re.sub(r"[\x00-\x1f\x7f]", "", text)
    text = re.sub(r"[\\/]+", "_", text).strip().strip(".")
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_chars:
        suffix = Path(text).suffix[:16]
        text = text[: max(1, max_chars - len(suffix))] + suffix
    return text or "video"


def safe_video_extension(name: Any, *, default: str = ".mp4") -> str:
    suffix = Path(str(name or "")).suffix.lower()
    if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        return suffix
    return default


def _file_uri_to_path(uri: str) -> str:
    try:
        parts = urlsplit(uri)
    except ValueError:
        return ""
    if parts.scheme.lower() != "file":
        return ""
    if parts.netloc and parts.netloc.lower() not in ("", "localhost"):
        return ""
    try:
        return url2pathname(unquote(parts.path))
    except Exception:  # noqa: BLE001 - malformed URI is simply not a local path
        return ""


def video_component_local_path(component: Any) -> str:
    """Return an absolute local path for a QQ ``Video`` component, else ``""``.

    Only ``path`` / ``file`` local absolute paths (or a ``file://`` URI) are
    accepted. HTTP(S), base64/data URIs and relative paths are rejected; this
    function does not check existence.
    """
    raw_candidates: list[str] = []
    for attribute in ("path", "file"):
        value = getattr(component, attribute, "") or ""
        if isinstance(value, str) and value.strip():
            raw_candidates.append(value.strip())
    for raw in raw_candidates:
        lower = raw.lower()
        if lower.startswith("file://"):
            path = _file_uri_to_path(raw)
            if path and Path(path).is_absolute():
                return path
            continue
        if lower.startswith(("http://", "https://", "base64://", "data:")):
            continue
        if Path(raw).is_absolute():
            return raw
    return ""


def _video_candidate(component: Any) -> dict[str, Any]:
    """Describe one QQ ``Video`` component (no I/O, no conversion)."""
    local_path = video_component_local_path(component)
    raw_path = ""
    for attribute in ("path", "file"):
        value = getattr(component, attribute, "") or ""
        if isinstance(value, str) and value and not value.lower().startswith(
            ("http://", "https://", "base64://", "data:")
        ):
            raw_path = value
            break
    display_name = (
        safe_display_name(Path(local_path).name) if local_path else "video"
    )
    return {
        "local_path": local_path,
        "display_name": display_name,
        "raw_path": raw_path,
        "component": component,
    }


def video_candidate_from_component(component: Any) -> dict[str, Any]:
    """Build the candidate dict for one already-selected ``Video`` component.

    Used for pending videos recorded from an earlier non-waking message; the
    component still goes through the same ``convert_to_file_path()`` handoff
    as a current-message component. Nothing is downloaded here.
    """
    return _video_candidate(component)


def collect_top_level_video_candidates(
    messages: Iterable[Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Collect top-level QQ ``Video`` components and flag reply-chain videos.

    Returns ``(candidates, quoted_video_present)``. Each candidate has
    ``local_path`` (absolute local path or ``""``), ``display_name``,
    ``raw_path`` (for diagnostics only; never persisted as a name) and
    ``component`` (the original top-level ``Video`` object, so the tool handler
    may ask AstrBot's own ``convert_to_file_path()`` to materialize a remote
    OneBot attachment; this is never taken from model-supplied arguments).

    Only top-level ``Video`` components are returned here;
    ``quoted_video_present`` reports whether a current ``Reply.chain`` carries
    a ``Video`` (v0.6.0 uses it via ``collect_current_video_candidates`` when
    there is no top-level video).
    """
    from astrbot.core.message.components import Reply, Video

    candidates: list[dict[str, Any]] = []
    quoted = False
    for component in messages or []:
        if isinstance(component, Video):
            candidates.append(_video_candidate(component))
        elif isinstance(component, Reply):
            for sub in getattr(component, "chain", None) or []:
                if isinstance(sub, Video):
                    quoted = True
                    break
    return candidates, quoted


def collect_current_video_candidates(
    messages: Iterable[Any],
) -> tuple[list[dict[str, Any]], str]:
    """Collect QQ ``Video`` components from the current event only.

    Priority: top-level ``Video`` components first; only when there is no
    top-level video are ``Video`` components directly inside the current
    ``Reply.chain`` considered. Returns ``(candidates, source)`` where source
    is ``"top_level"``, ``"quoted"`` or ``""``. All candidates of the chosen
    source are returned, so multiple top-level videos AND multiple quoted
    videos are both rejected by the caller as ambiguous. Forwarded messages,
    nested replies and older history are never inspected.
    """
    from astrbot.core.message.components import Reply, Video

    top_level: list[dict[str, Any]] = []
    quoted: list[dict[str, Any]] = []
    for component in messages or []:
        if isinstance(component, Video):
            top_level.append(_video_candidate(component))
        elif isinstance(component, Reply):
            for sub in getattr(component, "chain", None) or []:
                if isinstance(sub, Video):
                    quoted.append(_video_candidate(sub))
    if top_level:
        return top_level, "top_level"
    if quoted:
        return quoted, "quoted"
    return [], ""
