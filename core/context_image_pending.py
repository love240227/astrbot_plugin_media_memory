"""Short-TTL staging cache and conservative context-placeholder annotator for
non-waking group images (no AstrBot imports; standalone-testable).

Images captured here are NOT written to ``MediaStore`` SQLite, NOT OCR'd, and
NOT captioned. Files live strictly inside ``<data_dir>/context_pending/`` and
are wiped on plugin startup, TTL expiry, capacity eviction, and ``terminate()``.
"""

from __future__ import annotations

import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CTX_IMAGE_ID_PREFIX = "ctximg_"
_CTX_ID_RE = re.compile(r"^ctximg_[0-9a-f]{6,32}$")
_SAFE_EXTS = frozenset({"jpg", "jpeg", "png", "webp", "bmp"})

# AstrBot 4.30.5 GroupChatContext markers (verified in Phase 0).
_BLOCK_SIGNATURE = "group chat context after your last reply"
_BEGIN_MARKER = "--- BEGIN CONTEXT---\n"
_END_MARKER = "\n--- END CONTEXT ---"

# Line header produced by GroupChatContext._format_message():
#   [nickname/HH:MM:SS]: ...
# Anchor `/HH:MM:SS]:` from the right so nicknames containing `/` parse cleanly.
_LINE_RE = re.compile(
    r"^\[(?P<nick>.+)/(?P<hh>\d{2}):(?P<mm>\d{2}):(?P<ss>\d{2})\]:(?P<body>.*)$"
)
# Match plain `[Image]` or caption form `[Image: desc]`, but never already-annotated
# `[Image id=...]`.
_IMAGE_PLACEHOLDER_RE = re.compile(
    r"\[Image(?::\s*(?P<cap>[^\]]+))?\]"
)


@dataclass
class ContextImageEntry:
    ctx_id: str
    umo: str
    sender_id: str
    sender_name: str
    message_id: str
    captured_at: float
    expires_at: float
    seq: int
    img_index: int
    mime: str
    ext: str
    width: int
    height: int
    bytes: int
    sha256: str
    blob_path: Path
    state: str = "unbound"  # "unbound" | "bound"


def is_valid_context_image_id(value: str) -> bool:
    return bool(_CTX_ID_RE.fullmatch(str(value or "").strip()))


class ContextImagePendingStore:
    """In-memory index + short-lived staging directory under ``context_pending/``."""

    def __init__(
        self,
        data_dir: Path,
        *,
        ttl_s: float = 600.0,
        max_entries: int = 20,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.pending_dir = self.data_dir / "context_pending"
        self.ttl_s = max(30.0, min(3600.0, float(ttl_s)))
        self.max_entries = max(1, min(200, int(max_entries)))
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.RLock()
        self._entries: dict[str, ContextImageEntry] = {}
        self._seen_messages: dict[tuple[str, str, str], float] = {}
        self._seq = 0

    def _safe_unlink(self, path: Path) -> None:
        try:
            root = self.pending_dir.resolve()
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(root) or resolved == root:
                return
            resolved.unlink(missing_ok=True)
        except OSError:
            pass

    def _unlink_many(self, paths: list[Path]) -> None:
        for p in paths:
            self._safe_unlink(p)

    def reset_dir(self) -> int:
        """Clear in-memory state and remove any leftover files in ``context_pending/``."""
        with self._lock:
            self._entries.clear()
            self._seen_messages.clear()
        removed = 0
        if not self.pending_dir.is_dir():
            return 0
        try:
            children = list(self.pending_dir.iterdir())
        except OSError:
            return 0
        for child in children:
            try:
                if child.is_symlink() or child.is_file():
                    child.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        return removed

    def clear(self) -> int:
        """Alias used during ``terminate()``."""
        return self.reset_dir()

    def _prune_locked(self, now: float) -> list[Path]:
        expired_ids = [
            cid for cid, entry in self._entries.items() if entry.expires_at <= now
        ]
        to_unlink: list[Path] = []
        for cid in expired_ids:
            entry = self._entries.pop(cid, None)
            if entry is not None:
                to_unlink.append(entry.blob_path)
        for key in [k for k, exp in self._seen_messages.items() if exp <= now]:
            self._seen_messages.pop(key, None)
        return to_unlink

    def _evict_locked(self) -> list[Path]:
        to_unlink: list[Path] = []
        if not self._entries:
            return to_unlink
        ordered = sorted(self._entries.values(), key=lambda e: e.seq)
        total_bytes = sum(e.bytes for e in ordered)
        while ordered and (
            len(ordered) > self.max_entries or total_bytes > self.max_bytes
        ):
            victim = ordered.pop(0)
            self._entries.pop(victim.ctx_id, None)
            total_bytes -= victim.bytes
            to_unlink.append(victim.blob_path)
        return to_unlink

    def prune(self, *, now: float | None = None) -> int:
        moment = time.time() if now is None else float(now)
        with self._lock:
            to_unlink = self._prune_locked(moment)
        self._unlink_many(to_unlink)
        return len(to_unlink)

    def record_message(
        self,
        *,
        umo: str,
        sender_id: str,
        sender_name: str,
        message_id: str,
        images: list[dict[str, Any]],
        now: float | None = None,
    ) -> list[ContextImageEntry]:
        """Stage one non-waking group message's top-level images in original order."""
        umo = str(umo or "").strip()
        sender_id = str(sender_id or "").strip()
        sender_name = str(sender_name or "")
        message_id = str(message_id or "").strip()
        if not umo or not sender_id or not images:
            return []
        moment = time.time() if now is None else float(now)
        expires_at = moment + self.ttl_s

        with self._lock:
            pruned_paths = self._prune_locked(moment)
            if message_id:
                dedup_key = (umo, sender_id, message_id)
                if dedup_key in self._seen_messages:
                    self._unlink_many(pruned_paths)
                    return []
        self._unlink_many(pruned_paths)

        # Stage blobs outside the lock; skip individual oversized/invalid items.
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        staged: list[ContextImageEntry] = []
        created_paths: list[Path] = []
        try:
            for idx, item in enumerate(images):
                blob = item.get("blob")
                if not isinstance(blob, (bytes, bytearray)) or not blob:
                    continue
                blob_bytes = bytes(blob)
                if len(blob_bytes) > self.max_bytes:
                    continue
                ext = str(item.get("ext") or "").lower().lstrip(".")
                if ext not in _SAFE_EXTS:
                    continue
                ctx_id = CTX_IMAGE_ID_PREFIX + secrets.token_hex(5)
                target = self.pending_dir / f"{ctx_id}.{ext}"
                tmp = self.pending_dir / f".{ctx_id}.{ext}.tmp"
                try:
                    tmp.write_bytes(blob_bytes)
                    os.replace(tmp, target)
                except OSError:
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                created_paths.append(target)
                staged.append(
                    ContextImageEntry(
                        ctx_id=ctx_id,
                        umo=umo,
                        sender_id=sender_id,
                        sender_name=sender_name,
                        message_id=message_id,
                        captured_at=moment,
                        expires_at=expires_at,
                        seq=0,
                        img_index=idx,
                        mime=str(item.get("mime") or f"image/{ext}"),
                        ext=ext,
                        width=int(item.get("width") or 0),
                        height=int(item.get("height") or 0),
                        bytes=len(blob_bytes),
                        sha256=str(item.get("sha256") or ""),
                        blob_path=target,
                        state="unbound",
                    )
                )
        except BaseException:
            self._unlink_many(created_paths)
            raise

        if not staged:
            return []

        evicted_paths: list[Path] = []
        with self._lock:
            evicted_paths.extend(self._prune_locked(moment))
            if message_id:
                dedup_key = (umo, sender_id, message_id)
                if dedup_key in self._seen_messages:
                    evicted_paths.extend(created_paths)
                    staged = []
                else:
                    self._seen_messages[dedup_key] = expires_at
            for entry in staged:
                self._seq += 1
                entry.seq = self._seq
                self._entries[entry.ctx_id] = entry
            if staged:
                evicted_paths.extend(self._evict_locked())
            surviving = [e for e in staged if e.ctx_id in self._entries]
        self._unlink_many(evicted_paths)
        return surviving

    def unbound_for_umo(
        self, umo: str, *, now: float | None = None
    ) -> list[ContextImageEntry]:
        umo = str(umo or "").strip()
        if not umo:
            return []
        moment = time.time() if now is None else float(now)
        with self._lock:
            to_unlink = self._prune_locked(moment)
            items = [
                entry
                for entry in self._entries.values()
                if entry.umo == umo and entry.state == "unbound"
            ]
            items.sort(key=lambda e: e.seq)
        self._unlink_many(to_unlink)
        return items

    def mark_bound(
        self, ctx_ids: list[str], *, now: float | None = None
    ) -> int:
        if not ctx_ids:
            return 0
        moment = time.time() if now is None else float(now)
        changed = 0
        with self._lock:
            to_unlink = self._prune_locked(moment)
            for cid in ctx_ids:
                entry = self._entries.get(str(cid))
                if entry is not None and entry.state != "bound":
                    entry.state = "bound"
                    changed += 1
        self._unlink_many(to_unlink)
        return changed

    def get(
        self, umo: str, ctx_id: str, *, now: float | None = None
    ) -> ContextImageEntry | None:
        """Read-only UMO-scoped lookup; does NOT consume or delete the entry."""
        umo = str(umo or "").strip()
        ctx_id = str(ctx_id or "").strip()
        if not umo or not is_valid_context_image_id(ctx_id):
            return None
        moment = time.time() if now is None else float(now)
        with self._lock:
            to_unlink = self._prune_locked(moment)
            entry = self._entries.get(ctx_id)
            if entry is None or entry.umo != umo:
                result = None
            else:
                result = entry
        self._unlink_many(to_unlink)
        return result

    def stats(self, *, now: float | None = None) -> dict[str, int]:
        moment = time.time() if now is None else float(now)
        with self._lock:
            to_unlink = self._prune_locked(moment)
            entries = len(self._entries)
            total_bytes = sum(e.bytes for e in self._entries.values())
        self._unlink_many(to_unlink)
        return {"entries": entries, "bytes": total_bytes}


def _seconds_of_day_local(ts: float) -> float:
    lt = time.localtime(ts)
    return lt.tm_hour * 3600.0 + lt.tm_min * 60.0 + lt.tm_sec + (ts - int(ts))


def _circular_day_diff(sec_a: float, sec_b: float) -> float:
    diff = abs(sec_a - sec_b) % 86400.0
    return min(diff, 86400.0 - diff)


def _group_candidates_by_message(
    candidates: list[ContextImageEntry],
) -> list[list[ContextImageEntry]]:
    """Group unbound entries belonging to the same message while keeping arrival order."""
    groups: list[list[ContextImageEntry]] = []
    by_msg: dict[tuple[str, str], list[ContextImageEntry]] = {}
    for entry in sorted(candidates, key=lambda e: e.seq):
        if entry.message_id:
            key = (entry.sender_id, entry.message_id)
            grp = by_msg.get(key)
            if grp is None:
                grp = []
                by_msg[key] = grp
                groups.append(grp)
            grp.append(entry)
        else:
            # No message_id: keep each entry as its own group (conservative).
            groups.append([entry])
    return groups


def annotate_group_context_block(
    text: str,
    candidates: list[ContextImageEntry],
    *,
    time_tolerance_s: float = 2.0,
) -> tuple[str, list[str]]:
    """Annotate `[Image]` placeholders inside AstrBot's GroupChatContext block.

    Conservative rules:
    - Only modifies blocks containing both AstrBot's context header and markers.
    - Only rewrites a line when sender nickname, local HH:MM:SS (±time_tolerance_s),
      and placeholder count uniquely match a single unbound candidate group.
    - Skips lines containing `[Quote(` (MVP does not bind quoted images).
    - Never guesses on ambiguity; unmatched lines remain untouched.
    """
    if not text or not candidates:
        return text, []
    if _BLOCK_SIGNATURE not in text:
        return text, []
    begin_idx = text.find(_BEGIN_MARKER)
    if begin_idx < 0:
        return text, []
    content_start = begin_idx + len(_BEGIN_MARKER)
    end_idx = text.find(_END_MARKER, content_start)
    if end_idx < 0:
        return text, []

    prefix = text[:content_start]
    block_body = text[content_start:end_idx]
    suffix = text[end_idx:]

    remaining_groups = _group_candidates_by_message(candidates)
    if not remaining_groups:
        return text, []

    bound_ids: list[str] = []
    new_lines: list[str] = []
    for line in block_body.split("\n"):
        m = _LINE_RE.match(line)
        if not m:
            new_lines.append(line)
            continue
        body = m.group("body")
        # MVP: skip lines with quoted chains to prevent misbinding quoted images.
        if "[Quote(" in body:
            new_lines.append(line)
            continue
        matches = list(_IMAGE_PLACEHOLDER_RE.finditer(body))
        if not matches:
            new_lines.append(line)
            continue
        nick = m.group("nick")
        try:
            hh = int(m.group("hh"))
            mm = int(m.group("mm"))
            ss = int(m.group("ss"))
            if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
                new_lines.append(line)
                continue
        except ValueError:
            new_lines.append(line)
            continue
        line_sec = hh * 3600.0 + mm * 60.0 + ss
        count = len(matches)

        matched_indices: list[int] = []
        for idx, grp in enumerate(remaining_groups):
            if len(grp) != count:
                continue
            head = grp[0]
            if head.sender_name != nick:
                continue
            entry_sec = _seconds_of_day_local(head.captured_at)
            if _circular_day_diff(entry_sec, line_sec) <= float(time_tolerance_s) + 0.999:
                matched_indices.append(idx)

        if len(matched_indices) != 1:
            # 0 matches or ambiguous (>=2): leave the line untouched.
            new_lines.append(line)
            continue

        chosen_group = remaining_groups.pop(matched_indices[0])
        parts: list[str] = []
        cursor = 0
        for match_obj, entry in zip(matches, chosen_group):
            parts.append(body[cursor : match_obj.start()])
            cap = match_obj.group("cap")
            if cap:
                parts.append(f"[Image id={entry.ctx_id}: {cap}]")
            else:
                parts.append(f"[Image id={entry.ctx_id}]")
            bound_ids.append(entry.ctx_id)
            cursor = match_obj.end()
        parts.append(body[cursor:])
        rebuilt_body = "".join(parts)
        header = line[: m.start("body")]
        new_lines.append(header + rebuilt_body)

    if not bound_ids:
        return text, []
    return prefix + "\n".join(new_lines) + suffix, bound_ids
