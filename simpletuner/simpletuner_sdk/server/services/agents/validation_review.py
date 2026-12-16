"""Prepare a bounded visual sample from a training job for an interactive agent."""

import asyncio
import base64
import binascii
from dataclasses import dataclass, field
from io import BytesIO
from itertools import chain, islice
from pathlib import Path
from typing import Literal, Self

from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..callback_events import EventType
from ..callback_service import get_default_callback_service
from ..checkpoints_service import CHECKPOINTS_SERVICE, GALLERY_PAGE_SIZE, CheckpointsServiceError
from ..cloud.auth.models import User
from ..cloud.base import JobType
from ..cloud.storage.job_repository import get_job_repository
from ..worker_checkpoint_service import (
    get_checkpoint_assets,
    get_checkpoint_job,
    get_worker_checkpoints,
    lead_checkpoint_worker,
)


class ReviewValidationImages(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    type: Literal["review_validation_images"]
    job_id: str | None = Field(default=None, min_length=1, max_length=160)
    checkpoint: str | None = Field(default=None, max_length=255, pattern=r"^checkpoint-[^/\\\x00-\x1f]+$")
    event_id: int | None = Field(default=None, ge=0)
    offset: int = Field(default=0, ge=0, le=1_000_000)

    @model_validator(mode="after")
    def one_source(self) -> Self:
        if self.event_id is not None and self.checkpoint:
            raise ValueError("Choose a validation event or a checkpoint")
        return self


@dataclass
class ImagePage:
    description: str
    samples: list[tuple[str, str | None]] = field(default_factory=list)
    next_offset: int | None = None


def _event_page(job_id, event_id, offset):
    events = (
        event
        for event in reversed(get_default_callback_service().stream_since(-1))
        if event.job_id == job_id and event.type == EventType.VALIDATION and (event_id is None or event.index <= event_id)
    )
    # Remote workers publish completed PNGs here, before a checkpoint necessarily exists.
    samples = ((event.index, i, data) for event in events for i, data in enumerate(event.images, 1))
    first = next(samples, None)
    if first is None or (event_id is not None and first[0] != event_id):
        return None
    batch = list(islice(chain([first], samples), offset, offset + GALLERY_PAGE_SIZE + 1))
    description = f"Run {job_id}, retained validations through event {first[0]}"
    if not batch:
        description += ". No images on this page."
    return ImagePage(
        description,
        [(f"event {index}, image {i}", data) for index, i, data in batch[:GALLERY_PAGE_SIZE]],
        offset + GALLERY_PAGE_SIZE if len(batch) > GALLERY_PAGE_SIZE else None,
    )


async def validation_page(action: dict, environment: str | None, user: User) -> ImagePage:
    repo = get_job_repository()
    if job_id := action.get("job_id"):
        job = await repo.get(job_id)
        if (
            not job
            or not job.can_access(user.id, user.has_permission("job.view.all"))
            or (job.metadata or {}).get("group_check")
        ):
            return ImagePage("Training run not found.")
    elif environment:
        job = await get_checkpoint_job(environment, user)
    else:
        active = [
            j
            for j in await repo.list_active_training_jobs()
            if j.provider != "captionflow" and j.can_access(user.id, user.has_permission("job.view.all"))
        ]
        if len(active) != 1:
            ids = ", ".join(j.job_id for j in active[:16])
            return ImagePage(
                f"Choose a run ID to review validation images: {ids}."
                if ids
                else "Select an environment or give a run ID to review validation images."
            )
        job = active[0]

    checkpoint = action.get("checkpoint")
    event_id = action.get("event_id")
    offset = action.get("offset", 0)
    if job and not checkpoint:
        page = await asyncio.to_thread(_event_page, job.job_id, event_id, offset)
        if page is not None:
            return page
    if event_id is not None:
        return ImagePage("This run has no retained images for that validation event.")
    environment = job.config_name if job else environment
    if not environment:
        return ImagePage("The run has no retained validation images or recorded checkpoint environment.")
    if job and not lead_checkpoint_worker(job) and (job.provider not in (None, "local") or job.job_type != JobType.LOCAL):
        return ImagePage("This provider has no checkpoint gallery for the run.")
    try:
        if not checkpoint:
            if job and lead_checkpoint_worker(job):
                names = await get_worker_checkpoints(job, names_only=True)
            elif job:
                names = await asyncio.to_thread(CHECKPOINTS_SERVICE.list_local_job_checkpoints, job, names_only=True)
            else:
                names = await asyncio.to_thread(CHECKPOINTS_SERVICE.list_environment_checkpoint_names, environment)
            if not names:
                if job is not None:
                    from ..cloudflare_media import fetch_r2_validation_gallery

                    r2_page = await fetch_r2_validation_gallery(
                        job.job_id,
                        offset=offset,
                        limit=GALLERY_PAGE_SIZE,
                        images_only=True,
                        include_inline_data=True,
                        user_id=user.id,
                    )
                    if r2_page and r2_page["assets"]:
                        description = f"Run {job.job_id}, Cloudflare R2 validation gallery"
                        return ImagePage(
                            description,
                            [(item["name"], item.get("data")) for item in r2_page["assets"]],
                            r2_page["next_offset"],
                        )
                return ImagePage("No retained validation images or checkpoints are available for this selection.")
            checkpoint = max(names, key=lambda entry: entry["step"])["name"]
        page = await get_checkpoint_assets(
            environment,
            user,
            checkpoint,
            job_id=job.job_id if job else None,
            offset=offset,
            limit=GALLERY_PAGE_SIZE,
            images_only=True,
        )
    except CheckpointsServiceError as exc:
        return ImagePage(exc.message)
    source = f"Run {job.job_id}" if job else f"Environment {environment}"
    description = f"{source}, output directory checkpoint {checkpoint}"
    if not page["assets"]:
        description += ". No images on this page."
        if not action.get("checkpoint") and len(names) > 1:
            previous = sorted(names, key=lambda entry: entry["step"], reverse=True)[1:5]
            description += " Earlier checkpoints: " + ", ".join(entry["name"] for entry in previous)
    return ImagePage(description, [(item["name"], item.get("data")) for item in page["assets"]], page["next_offset"])


def write_review_sheet(page: ImagePage, target: Path) -> str:
    """Decode only inline images. Never dereference a path or URL supplied by an event."""
    rows = []
    for label, data in page.samples:
        if not isinstance(data, str) or len(data) > 16 * 1024 * 1024:
            continue
        if data.startswith("data:"):
            header, _, data = data.partition(",")
            if not header.startswith("data:image/") or not header.endswith(";base64"):
                continue
        try:
            with Image.open(BytesIO(base64.b64decode(data, validate=True)), formats=("PNG", "JPEG", "WEBP", "GIF")) as image:
                if image.width * image.height > 24_000_000:
                    continue
                image.thumbnail((512, 512))
                rows.append((label, ImageOps.exif_transpose(image).convert("RGB")))
        except (ValueError, OSError, binascii.Error, Image.DecompressionBombError):
            continue
    description = page.description
    if rows:
        columns = min(2, len(rows))
        sheet = Image.new("RGB", (columns * 512, ((len(rows) + columns - 1) // columns) * 540), "#222222")
        draw = ImageDraw.Draw(sheet)
        for i, (label, image) in enumerate(rows):
            x, y = (i % columns) * 512, (i // columns) * 540
            sheet.paste(image, (x + (512 - image.width) // 2, y + (512 - image.height) // 2))
            draw.text((x + 8, y + 513), str(i + 1), fill="white", font_size=20)
            description += f"\n{i+1}. {label[:256]}"
        sheet.save(target, format="JPEG", quality=85)
    if len(rows) < len(page.samples):
        included = {name for name, _ in rows}
        missing = ", ".join(name[:256] for name, _ in page.samples if name not in included)
        description += f"\nPreview unavailable for: {missing}."
    if page.next_offset is not None:
        description += f"\nMore images available at offset {page.next_offset}."
    return description
