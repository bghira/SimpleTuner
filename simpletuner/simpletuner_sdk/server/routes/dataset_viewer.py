"""Dataset viewer and scan routes - browsing, thumbnails, caption validation,
filtering analysis, conditioning visualization, media preview, standalone scanning,
and cache operations (text embeds, VAE, conditioning)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from contextlib import contextmanager
from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field, conlist

from simpletuner.helpers.data_backend.resolutions import expand_dataset_resolutions
from simpletuner.helpers.metadata.preparation import DatasetViewChangedError
from simpletuner.simpletuner_sdk.server.services.cache_job_service import get_cache_service
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import get_current_user
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.dataset_scan_service import get_scan_service
from simpletuner.simpletuner_sdk.server.services.dataset_viewer_service import (
    AudioPreview,
    CaptionValidationResult,
    DatasetFileMutationUnavailable,
    DatasetFilePage,
    DatasetGraph,
    DatasetShardPage,
    DatasetSummary,
    DatasetViewChanged,
    DatasetViewerService,
    FilteredFilesReport,
    OrphanReport,
    ShardSamplePage,
    VideoPreview,
    ViewerThumbnailInfo,
)

router = APIRouter(prefix="/api/datasets", tags=["dataset_viewer"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_viewer_service() -> DatasetViewerService:
    from .datasets import _store

    return DatasetViewerService(plan_path=_store().path)


def _load_plan() -> List[Dict[str, Any]]:
    """Load the current dataset plan via the same store as the datasets module."""
    from .datasets import _store

    store = _store()
    datasets, _, _ = store.load()
    return expand_dataset_resolutions(datasets)


def _get_dataset_config_by_id(dataset_id: str) -> Optional[Dict[str, Any]]:
    """Lookup a single dataset config by ID from the current plan."""
    try:
        datasets = _load_plan()
    except ValueError:
        return None
    return next((d for d in datasets if d.get("id") == dataset_id), None)


def _require_dataset_config(dataset_id: str) -> Dict[str, Any]:
    """Return the config or raise 404."""
    config = _get_dataset_config_by_id(dataset_id)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found in plan")
    return config


def _get_global_config() -> Dict[str, Any]:
    """Get global training config values relevant to scanning, keyed without the CLI's ``--``."""
    try:
        from simpletuner.simpletuner_sdk.server.services.configs_service import ConfigsService

        config = ConfigsService().get_active_config().get("config", {})
    except Exception:
        return {}
    return {key.removeprefix("--"): value for key, value in config.items()}


# ---------------------------------------------------------------------------
# Viewer endpoints (Stage 1)
# ---------------------------------------------------------------------------


@router.get("/viewer/summary", response_model=DatasetSummary)
async def get_viewer_summary(dataset_id: str, _user: User = Depends(get_current_user)) -> DatasetSummary:
    """Summary of a dataset's cached bucket data."""
    return _get_viewer_service().get_dataset_summary(_require_dataset_config(dataset_id))


@router.get("/viewer/summaries")
async def get_viewer_summaries(
    _user: User = Depends(get_current_user),
) -> List[DatasetSummary]:
    """Summaries for all browsable datasets in the current plan."""
    try:
        datasets = _load_plan()
    except ValueError:
        return []

    service = _get_viewer_service()
    return [
        service.get_dataset_summary(ds)
        for ds in datasets
        if str(ds.get("dataset_type", "")).lower() not in ("text_embeds", "image_embeds")
    ]


@router.get("/viewer/shards", response_model=DatasetShardPage)
def get_viewer_source_shards(
    dataset_id: str,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    query: str = Query("", max_length=256),
    refresh: bool = False,
    _user: User = Depends(get_current_user),
) -> DatasetShardPage:
    """Page through source shards without preparing sample metadata."""
    config = _require_dataset_config(dataset_id)
    try:
        return _get_viewer_service().list_source_shards(
            config, _get_global_config(), limit=limit, offset=offset, query=query, refresh=refresh
        )
    except (NotImplementedError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ImportError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to read the source shard catalogue. Check the source and this server’s storage access.",
        ) from exc


@contextmanager
def _shard_sample_access():
    try:
        yield
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (NotImplementedError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ImportError, OSError) as exc:
        raise HTTPException(status_code=503, detail="Unable to read samples from this shard.") from exc


@router.get("/viewer/shard-samples", response_model=ShardSamplePage)
def get_viewer_shard_samples(
    dataset_id: str,
    shard_path: str,
    limit: int = Query(12, ge=1, le=24),
    offset: int = Query(0, ge=0),
    _user: User = Depends(get_current_user),
) -> ShardSamplePage:
    """Read a page of image previews from a shard in the active dataset."""
    config = _require_dataset_config(dataset_id)
    with _shard_sample_access():
        return _get_viewer_service().get_shard_samples(config, _get_global_config(), shard_path, offset=offset, limit=limit)


@router.get("/viewer/shard-preview", response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_viewer_shard_preview(
    dataset_id: str,
    shard_path: str,
    offset: int = Query(ge=0),
    _user: User = Depends(get_current_user),
) -> Response:
    """Render a larger JPEG preview for one sample in a source shard."""
    config = _require_dataset_config(dataset_id)
    with _shard_sample_access():
        image = _get_viewer_service().get_shard_preview(config, _get_global_config(), shard_path, offset=offset)
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/viewer/files", response_model=DatasetFilePage)
async def get_viewer_files(
    dataset_id: str,
    bucket_key: Optional[str] = None,
    limit: Annotated[int, Query(ge=0, le=1024)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> DatasetFilePage:
    """Paginated file listing from a dataset's bucket cache."""
    try:
        return _get_viewer_service().get_dataset_files(
            _require_dataset_config(dataset_id),
            bucket_key=bucket_key,
            limit=limit,
            offset=offset,
            view_revision=view_revision,
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/viewer/file-metadata")
def get_viewer_file_metadata(
    dataset_id: str, file_path: str, view_revision: Optional[str] = None, _user: User = Depends(get_current_user)
) -> Dict[str, Any]:
    """Per-file metadata from the metadata cache."""
    try:
        meta = _get_viewer_service().get_file_metadata(
            _require_dataset_config(dataset_id), file_path, view_revision=view_revision
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if meta is None:
        return {"path": file_path, "found": False}
    return {"found": True, **meta.model_dump()}


@router.get("/viewer/thumbnails", response_model=List[ViewerThumbnailInfo])
def get_viewer_thumbnails(
    dataset_id: str,
    bucket_key: Optional[str] = None,
    limit: Annotated[int, Query(ge=0, le=128)] = 24,
    offset: Annotated[int, Query(ge=0)] = 0,
    view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> List[ViewerThumbnailInfo]:
    """Thumbnails for files in a dataset bucket."""
    try:
        return _get_viewer_service().get_dataset_thumbnails(
            _require_dataset_config(dataset_id),
            bucket_key=bucket_key,
            limit=limit,
            offset=offset,
            view_revision=view_revision,
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/viewer/pixel-grid")
def get_viewer_pixel_grid(
    dataset_id: str, file_path: str, view_revision: Optional[str] = None, _user: User = Depends(get_current_user)
) -> Dict[str, Any]:
    try:
        result = _get_viewer_service().get_pixel_analysis(
            _require_dataset_config(dataset_id), file_path, view_revision=view_revision
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ImportError as exc:
        if exc.name != "trainingsample":
            raise
        raise HTTPException(status_code=503, detail="Pixel analysis requires TrainingSample 0.5 or later.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Image not available")
    return result


@router.get("/viewer/preview")
def get_viewer_preview(
    dataset_id: str,
    file_path: str,
    view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Preview images for the file detail modal.

    Returns original, intermediary (resized), and cropped images to
    simulate the TrainingSample.prepare() pipeline.
    """
    service = _get_viewer_service()
    config = _require_dataset_config(dataset_id)

    # Load metadata so the preview can simulate the crop pipeline
    try:
        meta = service.get_file_metadata(config, file_path, view_revision=view_revision)
        meta_dict = meta.model_dump() if meta else None
        result = service.get_image_preview(config, file_path, metadata=meta_dict, view_revision=view_revision)
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Image not available")
    return result


class SingleFileAction(BaseModel):
    dataset_id: str
    file_path: str
    view_revision: Optional[str] = None
    metadata_revision: Optional[str] = None


@contextmanager
def _viewer_file_action():
    try:
        yield
    except DatasetViewChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ImportError as exc:
        if exc.name != "trainingsample":
            raise
        raise HTTPException(status_code=503, detail="Pixel analysis requires TrainingSample 0.5 or later.") from exc
    except DatasetFileMutationUnavailable as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class CropCoordinatesUpdate(SingleFileAction):
    crop_coordinates: conlist(int, min_length=2, max_length=2)


@router.patch("/viewer/crop-coordinates")
async def update_viewer_crop_coordinates(
    request: CropCoordinatesUpdate, _user: User = Depends(get_current_user)
) -> Dict[str, Any]:
    """Update crop coordinates for a file and return a re-cropped preview."""
    service = _get_viewer_service()
    config = _require_dataset_config(request.dataset_id)

    with _viewer_file_action():
        edit = service.update_crop_coordinates(
            config,
            request.file_path,
            request.crop_coordinates,
            view_revision=request.view_revision,
            metadata_revision=request.metadata_revision,
        )
    if edit is None:
        raise HTTPException(status_code=404, detail="Metadata entry not found")

    result = service.get_image_preview(config, request.file_path, metadata=edit.record)

    return {
        "saved": True,
        "crop_coordinates": edit.record["crop_coordinates"],
        "cropped": result.get("cropped") if result else None,
        "metadata_revision": edit.revision,
    }


class BboxEntitiesUpdate(SingleFileAction):
    bbox_entities: Optional[List[Dict[str, Any]]] = None


@router.patch("/viewer/bbox-entities")
async def update_viewer_bbox_entities(
    request: BboxEntitiesUpdate, _user: User = Depends(get_current_user)
) -> Dict[str, Any]:
    """Update bounding box entities for a file in the metadata cache."""
    service = _get_viewer_service()
    config = _require_dataset_config(request.dataset_id)

    with _viewer_file_action():
        edit = service.update_bbox_entities(
            config,
            request.file_path,
            request.bbox_entities,
            view_revision=request.view_revision,
            metadata_revision=request.metadata_revision,
        )
    if edit is None:
        raise HTTPException(status_code=404, detail="Metadata entry not found")

    return {
        "saved": True,
        "bbox_entities": request.bbox_entities,
        "metadata_revision": edit.revision,
    }


def _captioning_install_command() -> str:
    try:
        import torch

        cuda_version = str(getattr(torch.version, "cuda", "") or "")
    except Exception:
        cuda_version = ""

    if cuda_version.startswith("13"):
        return "pip install 'simpletuner[cuda13,captioning]' --extra-index-url https://download.pytorch.org/whl/cu132"
    return "pip install 'simpletuner[captioning]'"


class CaptioningCapabilities(BaseModel):
    """CaptionFlow integration availability for the dataset captioning UI."""

    installed: bool = False
    ready: bool = False
    package: str = "caption-flow"
    module: str = "caption_flow"
    version: Optional[str] = None
    required_version: str = "0.5.0"
    install_command: str = Field(default_factory=_captioning_install_command)
    eligible_dataset_ids: list[str] = Field(default_factory=list)


class CaptioningJobRequest(BaseModel):
    dataset_id: str
    model: str = Field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    prompt: str = Field(
        default=(
            "You're a caption bot designed to output image descriptions. " "Describe what you see. Output only the caption."
        )
    )
    output_field: str = "captions"
    worker_count: int = Field(default=1, ge=1, le=32)
    batch_size: int = Field(default=8, ge=1, le=256)
    chunk_size: int = Field(default=256, ge=1, le=10000)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    gpu_memory_utilization: float = Field(default=0.92, ge=0.1, le=0.99)
    export_textfiles: bool = True
    no_wait: bool = False
    any_gpu: bool = True
    raw_config: Optional[str] = None


class CaptioningJobResponse(BaseModel):
    job_id: Optional[str]
    status: str
    allocated_gpus: Optional[List[int]] = None
    queue_position: Optional[int] = None
    reason: Optional[str] = None


def _version_at_least(version: Optional[str], required: str) -> bool:
    """Compare simple dotted package versions without importing packaging."""
    if not version:
        return False

    def _parts(value: str) -> List[int]:
        parts = []
        for token in value.split("."):
            numeric = ""
            for char in token:
                if not char.isdigit():
                    break
                numeric += char
            parts.append(int(numeric or 0))
        return parts

    current_parts = _parts(version)
    required_parts = _parts(required)
    length = max(len(current_parts), len(required_parts))
    current_parts.extend([0] * (length - len(current_parts)))
    required_parts.extend([0] * (length - len(required_parts)))
    return current_parts >= required_parts


@router.get("/captioning/capabilities", response_model=CaptioningCapabilities)
async def get_captioning_capabilities(_user: User = Depends(get_current_user)) -> CaptioningCapabilities:
    """Return whether optional CaptionFlow dependencies are available."""
    module_available = importlib.util.find_spec("caption_flow") is not None
    if not module_available:
        return CaptioningCapabilities(installed=False)

    try:
        version = importlib.metadata.version("caption-flow")
    except importlib.metadata.PackageNotFoundError:
        version = None

    from simpletuner.simpletuner_sdk.server.services.captionflow_job_service import resolve_captioning_dataset_source

    plan, _, _ = _cache_plan()
    eligible = []
    for config in plan:
        if not config.get("id"):
            continue
        try:
            resolve_captioning_dataset_source(config)
        except ValueError:
            continue
        eligible.append(config["id"])
    return CaptioningCapabilities(
        installed=True, ready=_version_at_least(version, "0.5.0"), version=version, eligible_dataset_ids=eligible
    )


@router.post("/captioning/jobs", response_model=CaptioningJobResponse)
async def start_captioning_job(
    request: CaptioningJobRequest, user: User = Depends(get_current_user)
) -> CaptioningJobResponse:
    """Start a CaptionFlow local GPU captioning job."""
    capabilities = await get_captioning_capabilities(user)
    if not capabilities.ready:
        raise HTTPException(
            status_code=409,
            detail=f"CaptionFlow {capabilities.required_version}+ is required. Install with {capabilities.install_command}",
        )

    config = _require_dataset_config(request.dataset_id)
    global_config = _get_global_config()

    from simpletuner.simpletuner_sdk.server.services.captionflow_job_service import start_captionflow_job

    try:
        result = start_captionflow_job(
            dataset_id=request.dataset_id,
            dataset_config=config,
            global_config=global_config,
            request_config=request.model_dump(),
            no_wait=request.no_wait,
            any_gpu=request.any_gpu,
            user_id=getattr(user, "id", None),
            org_id=getattr(user, "org_id", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return CaptioningJobResponse(
        job_id=result.job_id,
        status=result.status,
        allocated_gpus=result.allocated_gpus,
        queue_position=result.queue_position,
        reason=result.reason,
    )


@router.post("/viewer/rebuild-metadata")
async def rebuild_file_metadata(request: SingleFileAction, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Recalculate metadata for a single file using current dataset config."""
    service = _get_viewer_service()
    config = _require_dataset_config(request.dataset_id)
    global_config = _get_global_config()

    with _viewer_file_action():
        edit = service.rebuild_file_metadata(
            config,
            global_config,
            request.file_path,
            view_revision=request.view_revision,
            metadata_revision=request.metadata_revision,
        )
    if edit is None:
        raise HTTPException(status_code=404, detail="Could not rebuild metadata for this file")

    return {"rebuilt": True, "metadata": edit.record, "metadata_revision": edit.revision}


@router.post("/viewer/delete-vae-cache")
async def delete_vae_cache_file(request: SingleFileAction, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Delete the VAE cache file for a single image/video."""
    service = _get_viewer_service()
    try:
        plan = _load_plan()
    except ValueError:
        plan = []
    config = next((dataset for dataset in plan if dataset.get("id") == request.dataset_id), None)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{request.dataset_id}' not found in plan")
    with _viewer_file_action():
        return service.delete_vae_cache_file(
            config,
            request.file_path,
            view_revision=request.view_revision,
            metadata_revision=request.metadata_revision,
            global_config=_get_global_config(),
            dataset_plan=plan,
        )


# ---------------------------------------------------------------------------
# Caption validation (Stage 3)
# ---------------------------------------------------------------------------


@router.get("/viewer/caption-status", response_model=CaptionValidationResult)
async def get_viewer_caption_status(dataset_id: str, _user: User = Depends(get_current_user)) -> CaptionValidationResult:
    """Validate caption coverage for a dataset using its caption strategy."""
    return _get_viewer_service().get_caption_status(_require_dataset_config(dataset_id))


# ---------------------------------------------------------------------------
# Size filter analysis (Stage 4)
# ---------------------------------------------------------------------------


@router.get("/viewer/filter-summary")
async def get_viewer_filter_summary(dataset_id: str, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Filtering statistics from the bucket cache."""
    return _get_viewer_service().get_filtering_summary(_require_dataset_config(dataset_id))


@router.get("/viewer/filtered", response_model=FilteredFilesReport)
async def get_viewer_filtered_files(
    dataset_id: str,
    reason: Optional[str] = None,
    limit: Annotated[int, Query(ge=0, le=1024)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user: User = Depends(get_current_user),
) -> FilteredFilesReport:
    """Files that were filtered out by size/aspect ratio settings."""
    return _get_viewer_service().get_filtered_files(
        _require_dataset_config(dataset_id), reason=reason, limit=limit, offset=offset
    )


# ---------------------------------------------------------------------------
# Conditioning dataset visualization (Stage 5)
# ---------------------------------------------------------------------------


@router.get("/viewer/graph", response_model=DatasetGraph)
async def get_viewer_graph(_user: User = Depends(get_current_user)) -> DatasetGraph:
    """Dependency graph of all datasets."""
    try:
        datasets = _load_plan()
    except ValueError:
        return DatasetGraph()
    return _get_viewer_service().get_dataset_graph(datasets)


@router.get("/viewer/conditioning-pairs")
async def get_viewer_conditioning_pairs(
    source_id: str,
    conditioning_id: str,
    limit: Annotated[int, Query(ge=0, le=128)] = 12,
    offset: Annotated[int, Query(ge=0)] = 0,
    source_view_revision: Optional[str] = None,
    conditioning_view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Matched conditioning pairs between source and conditioning datasets."""
    try:
        return _get_viewer_service().get_conditioning_pairs(
            _require_dataset_config(source_id),
            _require_dataset_config(conditioning_id),
            limit=limit,
            offset=offset,
            source_view_revision=source_view_revision,
            conditioning_view_revision=conditioning_view_revision,
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/viewer/conditioning-match")
async def get_viewer_conditioning_match(
    dataset_id: str,
    file_path: str,
    view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> Optional[Dict[str, Any]]:
    """Find the conditioning image matching a source file."""
    try:
        datasets = _load_plan()
    except ValueError:
        return None
    config = _require_dataset_config(dataset_id)
    try:
        return _get_viewer_service().get_conditioning_file_match(
            config, datasets, file_path, view_revision=view_revision, global_config=_get_global_config()
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/viewer/conditioning-orphans", response_model=OrphanReport)
async def get_viewer_conditioning_orphans(
    source_id: str,
    conditioning_id: str,
    limit: Annotated[int, Query(ge=0, le=500)] = 500,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user: User = Depends(get_current_user),
) -> OrphanReport:
    """Orphaned files between source and conditioning datasets."""
    return _get_viewer_service().get_orphaned_files(
        _require_dataset_config(source_id),
        _require_dataset_config(conditioning_id),
        limit=limit,
        offset=offset,
    )


# ---------------------------------------------------------------------------
# Audio/Video preview (Stage 6)
# ---------------------------------------------------------------------------


@router.get("/viewer/video-preview", response_model=VideoPreview)
async def get_viewer_video_preview(
    dataset_id: str,
    file_path: str,
    frame_count: Annotated[int, Query(ge=1, le=16)] = 4,
    view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> VideoPreview:
    """Video preview with extracted frames."""
    try:
        return _get_viewer_service().get_video_preview(
            _require_dataset_config(dataset_id), file_path, frame_count=frame_count, view_revision=view_revision
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/viewer/audio-preview", response_model=AudioPreview)
async def get_viewer_audio_preview(
    dataset_id: str,
    file_path: str,
    view_revision: Optional[str] = None,
    _user: User = Depends(get_current_user),
) -> AudioPreview:
    """Audio preview with waveform."""
    try:
        return _get_viewer_service().get_audio_preview(
            _require_dataset_config(dataset_id), file_path, view_revision=view_revision
        )
    except DatasetViewChanged as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Standalone scan (Stage 2)
# ---------------------------------------------------------------------------


class ScanRequest(BaseModel):
    dataset_id: str
    force_rescan: bool = False
    clear_vae_cache: bool = False
    clear_conditioning_cache: bool = False
    plan_scope: Optional[str] = None


class ScanAllRequest(BaseModel):
    force_rescan: bool = False
    plan_scope: Optional[str] = None


@router.post("/scan")
async def start_dataset_scan(request: ScanRequest, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Start a metadata scan for a single dataset."""
    plan, global_config, scope = _cache_plan()
    if request.plan_scope is not None and request.plan_scope != scope:
        raise HTTPException(status_code=409, detail="The dataset plan changed. Refresh it before scanning.")
    config = next((dataset for dataset in plan if dataset.get("id") == request.dataset_id), None)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{request.dataset_id}' not found in plan")
    try:
        job_id = get_scan_service().scan_dataset(
            request.dataset_id,
            config,
            global_config,
            force_rescan=request.force_rescan,
            clear_vae_cache=request.clear_vae_cache,
            clear_conditioning_cache=request.clear_conditioning_cache,
            dataset_plan=plan,
            plan_scope=scope,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"job_id": job_id, "dataset_id": request.dataset_id, "plan_scope": scope}


@router.post("/scan/all")
async def start_scan_all(request: ScanAllRequest, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Queue all browsable datasets for sequential scanning."""
    datasets, global_config, scope = _cache_plan()
    if request.plan_scope is not None and request.plan_scope != scope:
        raise HTTPException(status_code=409, detail="The dataset plan changed. Refresh it before scanning.")
    browsable = [
        ds
        for ds in datasets
        if str(ds.get("dataset_type", "")).lower() not in ("text_embeds", "image_embeds", "conditioning_image_embeds")
        and not (ds.get("disabled") or ds.get("disable"))
    ]
    if not browsable:
        raise HTTPException(status_code=400, detail="No scannable datasets in plan")

    try:
        queue_id = get_scan_service().scan_all(
            browsable, global_config, force_rescan=request.force_rescan, dataset_plan=datasets, plan_scope=scope
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"queue_id": queue_id, "dataset_count": len(browsable), "plan_scope": scope}


@router.get("/scan/active")
async def get_active_scan(
    _user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Current active scan status, if any. Returns {active: false} when idle."""
    _, _, scope = _cache_plan()
    result = get_scan_service().get_active_status()
    if result is None or result["plan_scope"] != scope:
        return {"active": False, "plan_scope": scope}
    return {"active": True, **result}


@router.get("/scan/status")
async def get_scan_status_endpoint(job_id: str, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Status of a scan job."""
    _, _, scope = _cache_plan()
    result = get_scan_service().get_scan_status(job_id)
    if result is None or result["plan_scope"] != scope:
        raise HTTPException(status_code=404, detail=f"Scan job '{job_id}' not found")
    return result


@router.get("/scan/queue-status")
async def get_scan_queue_status(queue_id: str, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Status of a scan queue."""
    _, _, scope = _cache_plan()
    result = get_scan_service().get_queue_status(queue_id)
    if result is None or result["plan_scope"] != scope:
        raise HTTPException(status_code=404, detail=f"Scan queue '{queue_id}' not found")
    return result


@router.post("/scan/cancel")
async def cancel_scan(
    job_id: Optional[str] = None, queue_id: Optional[str] = None, _user: User = Depends(get_current_user)
) -> Dict[str, Any]:
    """Cancel the active scan and remaining queue."""
    _, _, scope = _cache_plan()
    return {"cancelled": get_scan_service().cancel_scan(job_id=job_id, queue_id=queue_id, plan_scope=scope)}


# ---------------------------------------------------------------------------
# Cache operations (text embeds, VAE, conditioning)
# ---------------------------------------------------------------------------


class CacheStartRequest(BaseModel):
    dataset_id: str
    cache_type: Literal["text_embeds", "vae", "conditioning"]
    plan_scope: Optional[str] = None


def _cache_plan():
    from .datasets import _store

    store = _store()
    try:
        plan, _, _ = store.load()
        plan = expand_dataset_resolutions(plan)
    except ValueError:
        plan = []
    config = _get_global_config()
    identity = json.dumps([str(store.path.resolve()), plan, config], sort_keys=True, default=str)
    return plan, config, hashlib.sha256(identity.encode()).hexdigest()


@router.get("/cache/capabilities")
async def get_cache_capabilities(_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Available cache types based on model family and dataset configuration."""
    datasets, global_config, scope = _cache_plan()
    model_family = global_config.get("model_family", "")

    from simpletuner.simpletuner_sdk.server.services.cache_job_service import CacheJobService

    return {"plan_scope": scope, **CacheJobService.get_capabilities(model_family, datasets, global_config)}


@router.post("/cache/start")
async def start_cache_job(request: CacheStartRequest, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Start a background cache job for a dataset."""
    plan, global_config, scope = _cache_plan()
    if request.plan_scope is not None and request.plan_scope != scope:
        raise HTTPException(status_code=409, detail="The dataset plan changed. Refresh it before preparing artifacts.")
    config = next((entry for entry in plan if entry.get("id") == request.dataset_id), None)
    if config is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{request.dataset_id}' not found in plan")
    service = get_cache_service()
    if request.cache_type != "conditioning":
        model_family = global_config.get("model_family", "")
        capabilities = service.get_capabilities(model_family, plan, global_config)
        available = capabilities["datasets"].get(request.dataset_id, {}).get(request.cache_type, {})
        if not available.get("prepare"):
            raise HTTPException(status_code=422, detail=available.get("reason") or "This dataset cannot prepare that cache.")
    try:
        job_id = service.start_cache_job(
            request.dataset_id,
            request.cache_type,
            config,
            global_config,
            dataset_plan=plan,
            plan_scope=scope,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"job_id": job_id, "dataset_id": request.dataset_id, "cache_type": request.cache_type}


@router.get("/cache/active")
async def get_active_cache_job(_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Current active cache job status, if any."""
    _, _, scope = _cache_plan()
    result = get_cache_service().get_active_status(plan_scope=scope)
    if result is None:
        return {"active": False}
    return {"active": True, **result}


@router.get("/cache/status")
async def get_cache_job_status(job_id: str, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Status of a cache job."""
    _, _, scope = _cache_plan()
    result = get_cache_service().get_job_status(job_id, plan_scope=scope)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Cache job '{job_id}' not found")
    return result


@router.post("/cache/cancel")
async def cancel_cache_job(job_id: Optional[str] = None, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """Cancel the active cache job."""
    _, _, scope = _cache_plan()
    return {"cancelled": get_cache_service().cancel(job_id=job_id, plan_scope=scope)}
