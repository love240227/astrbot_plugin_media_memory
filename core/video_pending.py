"""Short-lived in-memory handoff for non-waking QQ video attachments (v0.6.0).

AstrBot 4.30.x only lets the LLM run for a group message that @s / replies to
the bot / uses a wake prefix. OneBot delivers a QQ video as its own message, so
"send a video, then @bot 看看这个" is two events: the video event never reaches
the LLM. This module keeps only the ``Video`` component object of such a
non-waking message for a short TTL, isolated by ``(umo, sender_id)``, so the
existing ``watch_video`` tool can pick it up when the same person follows up
in the same conversation.

Design constraints:

* pure memory: no I/O, no network, no persistence, no conversion/download;
* same conversation + same sender only, non-empty sender; the caller ignores
  self messages and messages that already woke the LLM;
* TTL (default 300s) and a global entry cap (default 20) bound memory;
* multiple live entries for one sender are ambiguous: never silently pick the
  newest one. The tool handler asks the user to quote or resend the video;
* consume only after ``watch_video`` actually created/reused a job/note;
* ``terminate`` clears everything.

It also owns the lightweight "is this follow-up about a video?" text gate used
by the temporary on_llm_request hint. The gate only decides whether a hint is
injected; it never restricts an explicit ``watch_video`` call.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable


@dataclass
class PendingVideoEntry:
    """One non-waking message that carried top-level QQ ``Video`` components."""

    umo: str
    sender_id: str
    message_id: str
    components: list[Any]
    recorded_at: float
    expires_at: float


@dataclass(frozen=True)
class PendingVideo:
    """One pending Video component together with its owning message entry."""

    entry: PendingVideoEntry
    component: Any


class VideoPendingStore:
    """In-memory short-TTL store of non-waking QQ video messages."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        max_entries: int = 20,
        clock: Callable[[], float] | None = None,
    ) -> None:
        try:
            ttl = float(ttl_seconds)
        except (TypeError, ValueError):
            ttl = 300.0
        if not math.isfinite(ttl):
            ttl = 300.0
        self.ttl_seconds = max(0.0, ttl)
        try:
            cap = int(max_entries)
        except (TypeError, ValueError):
            cap = 20
        self.max_entries = max(1, cap)
        self._clock = clock or time.monotonic
        self._entries: list[PendingVideoEntry] = []

    def _now(self, now: float | None) -> float:
        if now is None:
            try:
                return float(self._clock())
            except Exception:  # noqa: BLE001 - a broken clock falls back to monotonic
                return time.monotonic()
        try:
            moment = float(now)
        except (TypeError, ValueError):
            return time.monotonic()
        return moment if math.isfinite(moment) else time.monotonic()

    def _prune_locked(self, moment: float) -> int:
        live: list[PendingVideoEntry] = []
        removed = 0
        for entry in self._entries:
            if moment >= entry.expires_at:
                removed += 1
            else:
                live.append(entry)
        self._entries = live
        return removed

    def prune(self, now: float | None = None) -> int:
        """Drop expired entries and return how many were removed."""
        return self._prune_locked(self._now(now))

    def record(
        self,
        *,
        umo: str,
        sender_id: str,
        message_id: str,
        components: Iterable[Any],
        now: float | None = None,
    ) -> bool:
        """Remember one non-waking message's top-level Video components.

        Returns True when stored. A duplicate ``message_id`` for the same
        ``(umo, sender_id)`` while still pending is ignored. ``ttl_seconds``
        <= 0 disables recording entirely. The oldest entries are evicted first
        to keep the store within ``max_entries``.
        """
        if self.ttl_seconds <= 0:
            return False
        clean_umo = str(umo or "").strip()
        clean_sender = str(sender_id or "").strip()
        if not clean_umo or not clean_sender:
            return False
        videos = [component for component in (components or []) if component is not None]
        if not videos:
            return False
        moment = self._now(now)
        self._prune_locked(moment)
        clean_message = str(message_id or "").strip()
        if clean_message:
            for entry in self._entries:
                if (
                    entry.umo == clean_umo
                    and entry.sender_id == clean_sender
                    and entry.message_id == clean_message
                ):
                    return False
        while len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        self._entries.append(
            PendingVideoEntry(
                umo=clean_umo,
                sender_id=clean_sender,
                message_id=clean_message,
                components=list(videos),
                recorded_at=moment,
                expires_at=moment + self.ttl_seconds,
            )
        )
        return True

    def lookup(
        self,
        *,
        umo: str,
        sender_id: str,
        now: float | None = None,
    ) -> list[PendingVideo]:
        """Return every live pending Video for this exact (umo, sender), oldest first.

        Callers must treat more than one returned item as ambiguous instead of
        picking the newest one.
        """
        clean_umo = str(umo or "").strip()
        clean_sender = str(sender_id or "").strip()
        if not clean_umo or not clean_sender:
            return []
        moment = self._now(now)
        self._prune_locked(moment)
        found: list[PendingVideo] = []
        for entry in self._entries:
            if entry.umo == clean_umo and entry.sender_id == clean_sender:
                for component in entry.components:
                    found.append(PendingVideo(entry=entry, component=component))
        return found

    def consume(self, pending: PendingVideo) -> bool:
        """Drop the whole message entry the used component came from (idempotent)."""
        target = pending.entry
        for index, entry in enumerate(self._entries):
            if entry is target:
                del self._entries[index]
                return True
        return False

    def clear(self) -> None:
        self._entries.clear()

    def count(self, now: float | None = None) -> int:
        """Number of live message entries after pruning."""
        self._prune_locked(self._now(now))
        return len(self._entries)


# ── "Is this follow-up text about a video?" gate (hint injection only) ──────

# Strong signals: enough on their own anywhere in the current top-level text.
# Mirrors the spirit of link_parse._looks_related, adapted for video follow-ups
# ("video" itself is an explicit strong signal per the approved design).
_STRONG_FOLLOWUP_RE = re.compile(
    r"视频"
    r"|看看这个|看下这个|看一下这个|瞧瞧这个|瞅瞅这个"
    r"|看看那条|看下那条|看一下那条|看看刚才|看看上面"
    r"|帮我看看|帮忙看看|给我看看"
    r"|刚才(?:发|发的|发来|发过来|那个|这条|那条)"
    r"|刚刚(?:发|发的|发来|发过来|那个|这条|那条)"
    r"|刚发的|刚发来"
    r"|看了(?:吗|没|没有)|看完了?(?:吗|没|没有)|看过(?:吗|没)"
    r"|(?:这个|这|那个|那|它|上面|刚才|刚刚).{0,6}"
    r"(?:(?:说|讲)(?:了|的)?(?:什么|啥)|什么内容|啥内容|什么意思|啥意思)"
)

# Weak signals: only count in short messages (<= _WEAK_MAX_CHARS non-punctuation
# characters). Bare "这个"/"那个"/emoji do not match on their own.
_WEAK_FOLLOWUP_RE = re.compile(
    r"刚才|刚刚|上面|刚发|看看|看下|看一下|瞧瞧|瞅瞅"
    r"|(?:说|讲)(?:了|的)?(?:什么|啥)|什么内容|啥内容"
    r"|(?:这个|那个|这条|那条).{0,2}(?:咋样|怎么样|如何|行吗|可以吗|能看吗|好看吗|有意思吗)"
)
_WEAK_MAX_CHARS = 12
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_EMOJI_RE = re.compile(r"[\W_]+", re.UNICODE)


def looks_like_video_followup(text: Any) -> bool:
    """Return True when the current top-level text looks like it is about a video.

    This only gates whether the temporary pending-video hint is injected; it
    never blocks or permits the ``watch_video`` tool itself. Strong signals
    ("视频", "看看这个", "刚才发的", "看了吗", "看完了吗", "这个说了什么",
    "帮我看看这个", ...) match anywhere. Weak signals ("刚才", "看看",
    "上面那个", "讲了啥", ...) match only when the compact message has at most
    12 non-punctuation characters, so chit-chat that merely contains "刚才" or
    "看看" in a longer sentence does not trigger a hint. Bare "这个"/"那个",
    pure emoji or empty text never match.
    """
    if not isinstance(text, str):
        return False
    compact = _WHITESPACE_RE.sub("", text)
    if not compact:
        return False
    if _STRONG_FOLLOWUP_RE.search(compact):
        return True
    core = _PUNCT_EMOJI_RE.sub("", compact)
    if not core or len(core) > _WEAK_MAX_CHARS:
        return False
    return bool(_WEAK_FOLLOWUP_RE.search(compact))
