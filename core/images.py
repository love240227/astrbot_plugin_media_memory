"""Image validation, persistent original bytes, and bounded tool renderings."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

STATIC_FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": ("jpg", "image/jpeg"),
    "PNG": ("png", "image/png"),
    "WEBP": ("webp", "image/webp"),
    "BMP": ("bmp", "image/bmp"),
}
PASSTHROUGH_MIMES = frozenset({"image/jpeg", "image/png", "image/webp"})


class ImageRejected(ValueError):
    """The incoming image cannot be archived by the first static-image release."""


@dataclass(frozen=True)
class ImageInfo:
    fmt: str
    ext: str
    mime: str
    width: int
    height: int
    pixels: int


@dataclass(frozen=True)
class RenderedImage:
    raw: bytes
    mime: str
    ext: str
    width: int
    height: int
    pixels: int
    downscaled: bool
    from_original: bool


def inspect_image(raw: bytes, *, max_pixels: int) -> ImageInfo:
    if not raw:
        raise ImageRejected("empty_image")
    try:
        image = Image.open(io.BytesIO(raw))
        fmt = str(image.format or "").upper()
        if getattr(image, "n_frames", 1) != 1 or getattr(image, "is_animated", False):
            raise ImageRejected("animated_image_unsupported")
        if fmt not in STATIC_FORMATS:
            raise ImageRejected("unsupported_image_format")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ImageRejected("invalid_dimensions")
        if width * height > max_pixels:
            raise ImageRejected("image_too_large")
        image.load()
        # Stored dimensions describe the image in model-visible orientation.
        normalized = ImageOps.exif_transpose(image)
        width, height = normalized.size
    except ImageRejected:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageRejected("image_decode_failed") from exc
    ext, mime = STATIC_FORMATS[fmt]
    return ImageInfo(fmt=fmt, ext=ext, mime=mime, width=width, height=height, pixels=width * height)


def _load_oriented(path: Path) -> tuple[Image.Image, str]:
    with Image.open(path) as opened:
        fmt = str(opened.format or "").upper()
        if getattr(opened, "n_frames", 1) != 1 or getattr(opened, "is_animated", False):
            raise ImageRejected("animated_image_unsupported")
        opened.load()
        return ImageOps.exif_transpose(opened).copy(), fmt


def _compose_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _resize_for_pixel_budget(image: Image.Image, max_pixels: int) -> Image.Image:
    pixels = image.width * image.height
    if pixels <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / float(pixels))
    width = max(1, int(image.width * scale))
    height = max(1, int(image.height * scale))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _encode_under_budget(
    rgb: Image.Image, *, prefer_png: bool, max_bytes: int
) -> tuple[bytes, str, str]:
    """Encode image within a hard byte cap; never writes untracked files."""
    current = rgb
    quality = 88
    for attempt in range(7):
        encoded = io.BytesIO()
        if prefer_png and attempt < 2:
            current.save(encoded, format="PNG", optimize=True)
            mime, ext = "image/png", "png"
        else:
            current.save(encoded, format="JPEG", quality=quality, optimize=True)
            mime, ext = "image/jpeg", "jpg"
        payload = encoded.getvalue()
        if len(payload) <= max_bytes:
            return payload, mime, ext
        if quality > 68:
            quality -= 10
        else:
            new_w = max(1, int(current.width * 0.88))
            new_h = max(1, int(current.height * 0.88))
            current = current.resize((new_w, new_h), Image.Resampling.LANCZOS)
            quality = 82
    raise ValueError("cannot_render_within_byte_budget")


def render_overview(
    path: Path, *, original_mime: str, max_pixels: int, max_bytes: int
) -> RenderedImage:
    image, fmt = _load_oriented(path)
    width, height = image.size
    original_bytes = path.stat().st_size
    if (
        original_mime in PASSTHROUGH_MIMES
        and width * height <= max_pixels
        and original_bytes <= max_bytes
    ):
        return RenderedImage(
            raw=path.read_bytes(),
            mime=original_mime,
            ext={"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}[original_mime],
            width=width,
            height=height,
            pixels=width * height,
            downscaled=False,
            from_original=True,
        )
    rgb = _resize_for_pixel_budget(_compose_rgb(image), max_pixels)
    raw, mime, ext = _encode_under_budget(rgb, prefer_png=(fmt == "PNG"), max_bytes=max_bytes)
    return RenderedImage(
        raw=raw,
        mime=mime,
        ext=ext,
        width=rgb.width,
        height=rgb.height,
        pixels=rgb.width * rgb.height,
        downscaled=rgb.width < width or rgb.height < height,
        from_original=False,
    )


def render_zoom(
    path: Path,
    *,
    grid: int,
    cell: int,
    max_pixels: int,
    max_bytes: int,
) -> dict[str, Any]:
    if grid not in (2, 3):
        raise ValueError("grid")
    count = grid * grid
    if not (1 <= cell <= count):
        raise ValueError("cell")
    image, fmt = _load_oriented(path)
    left = ((cell - 1) % grid) * image.width // grid
    right = (((cell - 1) % grid) + 1) * image.width // grid
    top = ((cell - 1) // grid) * image.height // grid
    bottom = (((cell - 1) // grid) + 1) * image.height // grid
    crop = image.crop((left, top, right, bottom))
    source_width, source_height = crop.size
    rgb = _resize_for_pixel_budget(_compose_rgb(crop), max_pixels)
    raw, mime, ext = _encode_under_budget(rgb, prefer_png=(fmt == "PNG"), max_bytes=max_bytes)
    return {
        "raw": raw,
        "mime": mime,
        "ext": ext,
        "grid": grid,
        "cell": cell,
        "row": (cell - 1) // grid + 1,
        "column": (cell - 1) % grid + 1,
        "source_size": [source_width, source_height],
        "width": rgb.width,
        "height": rgb.height,
        "downscaled": rgb.width < source_width or rgb.height < source_height,
    }
