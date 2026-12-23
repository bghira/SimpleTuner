"""Retained validation media shared by the event dock, job monitor and checkpoint gallery."""

import base64
import binascii
from io import BytesIO

from PIL import Image

from .callback_events import CallbackEvent
from .callback_presenter import CallbackPresenter

GALLERY_MAX_THUMBNAIL_PIXELS = 24_000_000
GALLERY_MAX_THUMBNAIL_SOURCE_BYTES = 32 * 1024 * 1024
THUMBNAIL_FORMATS = ("PNG", "JPEG", "WEBP", "GIF")

VALIDATION_MEDIA = {
    "image": {
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/webp": "webp",
        "image/jxl": "jxl",
        "image/gif": "gif",
    },
    "video": {"video/mp4": "mp4", "video/webm": "webm"},
    "audio": {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/flac": "flac"},
}
VALIDATION_SOURCES = {
    "image": ("images", CallbackPresenter._normalise_image_src),
    "video": ("videos", CallbackPresenter._normalise_video_src),
    "audio": ("audios", CallbackPresenter._normalise_audio_src),
}


def _source(item):
    return (item.get("src") or item.get("url")) if isinstance(item, dict) else item


def validation_url(item) -> str | None:
    source = _source(item)
    return source if isinstance(source, str) and source.startswith(("https://", "http://", "/api/", "//")) else None


def validation_source(item, normalize, *, preview=False):
    if url := validation_url(item):
        return url
    if preview:
        # Only the header is needed to identify an embedded attachment.
        source = _source(item)
        if isinstance(source, str):
            item = {**item, "src": source[:64]} if isinstance(item, dict) else source[:64]
    return normalize(item) or ""


def validation_media_type(source: str, kind: str) -> str:
    # Inspect only the data URI header. Attachment bodies are decoded on demand.
    header, separator, _ = source[:64].partition(",")
    if separator and header.startswith("data:") and header.endswith(";base64"):
        media_type = header[5:-7]
        if media_type in VALIDATION_MEDIA[kind]:
            return media_type
    return ""


def decode_validation_output(
    event: CallbackEvent, kind: str, output_index: int, *, thumbnail: bool = False
) -> tuple[bytes, str] | None:
    """Decode one inline attachment. Never dereference a path or URL from a callback."""
    if kind not in VALIDATION_SOURCES or (thumbnail and kind != "image"):
        return None
    attribute, normalize = VALIDATION_SOURCES[kind]
    items = getattr(event, attribute)
    if not 1 <= output_index <= len(items):
        return None
    source = validation_source(items[output_index - 1], normalize)
    if not (media_type := validation_media_type(source, kind)):
        return None

    try:
        content = base64.b64decode(source.partition(",")[2], validate=True)
    except (binascii.Error, ValueError):
        return None
    if thumbnail:
        preview = gallery_thumbnail(BytesIO(content), len(content), 256)
        return (preview, "image/jpeg") if preview is not None else None
    return content, media_type


def gallery_thumbnail(handle, size: int, max_edge: int) -> bytes | None:
    if size > GALLERY_MAX_THUMBNAIL_SOURCE_BYTES:
        return None
    try:
        # The JPEG XL plugin decodes before reporting dimensions.
        with Image.open(handle, formats=THUMBNAIL_FORMATS) as image:
            if image.width * image.height > GALLERY_MAX_THUMBNAIL_PIXELS:
                return None
            image.thumbnail((max_edge, max_edge))
            thumbnail = BytesIO()
            image.convert("RGB").save(thumbnail, format="JPEG", quality=80)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return thumbnail.getvalue()
