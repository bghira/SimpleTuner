"""HuggingFace Hub publishing routes for SimpleTuner WebUI."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, SecretStr

from simpletuner.helpers.data_backend.hub_credentials import token_names
from simpletuner.simpletuner_sdk.server.services.cloud.auth.middleware import get_current_user, require_permission
from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User
from simpletuner.simpletuner_sdk.server.services.publishing_service import PUBLISHING_SERVICE, PublishingServiceError

from ..services.cloud.auth.credential_encryption import encrypt_credential
from ..services.cloud.auth.user_store import UserStore
from ..services.dataset_credentials import PROVIDER

router = APIRouter(prefix="/api/publishing", tags=["publishing"])


class RepositoryCheckRequest(BaseModel):
    """Request model for repository availability check."""

    repo_id: str = Field(..., description="Repository ID in format 'username/repo-name'")


class RepositorySquashRequest(RepositoryCheckRequest, extra="forbid"):
    confirm_repo_id: str = Field(..., description="Retype the full repository ID to permanently replace main's history.")


class LicenseRequest(BaseModel):
    """Request model for getting license for a model family."""

    model_family: str = Field(..., description="Model family (e.g., flux, sdxl, sd3)")


class TokenSaveRequest(BaseModel):
    """Request model for saving HuggingFace token."""

    token: str = Field(..., description="HuggingFace access token", min_length=1)


def _call_service(func, *args, **kwargs):
    """Execute a service call and translate domain errors to HTTP errors."""
    try:
        return func(*args, **kwargs)
    except PublishingServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@router.get("/token/validate")
async def validate_token(_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """
    Validate the HuggingFace Hub token stored in ~/.cache/huggingface/token.

    Returns:
        Dictionary with validation status and user information.
    """
    return _call_service(PUBLISHING_SERVICE.validate_token)


@router.post("/repository/check")
async def check_repository(request: RepositoryCheckRequest, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """
    Check if a repository exists and is available for creation.

    Args:
        request: Repository check request with repo_id.

    Returns:
        Dictionary with repository availability status.
    """
    return _call_service(PUBLISHING_SERVICE.check_repository, request.repo_id)


@router.post("/repository/super-squash")
def super_squash_repository(
    request: RepositorySquashRequest, _user: User = Depends(require_permission("*"))
) -> Dict[str, str]:
    """Permanently replace a model repository's main branch history using the server's shared Hub token."""
    return _call_service(PUBLISHING_SERVICE.super_squash_repository, request.repo_id, request.confirm_repo_id)


@router.get("/namespaces")
async def get_namespaces(_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """
    Get available namespaces (user and organizations) for repository creation.

    Returns:
        Dictionary with username, organizations list, and combined namespaces.
    """
    return _call_service(PUBLISHING_SERVICE.get_user_organizations)


@router.post("/license")
async def get_license(request: LicenseRequest, _user: User = Depends(get_current_user)) -> Dict[str, str]:
    """
    Get appropriate license for a model family.

    Args:
        request: License request with model_family.

    Returns:
        Dictionary with license identifier.
    """
    license_id = PUBLISHING_SERVICE.get_license_for_model(request.model_family)
    return {"license": license_id, "model_family": request.model_family}


@router.post("/token/save")
async def save_token(request: TokenSaveRequest, _user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """
    Save HuggingFace Hub token to ~/.cache/huggingface/token.

    Args:
        request: Token save request with token string.

    Returns:
        Dictionary with validation status and user information.
    """
    return _call_service(PUBLISHING_SERVICE.save_token, request.token)


@router.post("/token/logout")
async def logout(_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    """
    Remove HuggingFace Hub token (logout).

    Returns:
        Dictionary with logout status.
    """
    return _call_service(PUBLISHING_SERVICE.logout)


class DatasetCredential(BaseModel):
    token: SecretStr


@router.get("/dataset-tokens")
async def list_dataset_tokens(user: User = Depends(get_current_user)):
    rows = await UserStore().list_provider_credentials(user.id, PROVIDER)
    return {"names": [row["credential_name"] for row in rows if row["is_active"]]}


def _validate_seat(name: str):
    try:
        token_names([name])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put("/dataset-tokens/{name}")
async def save_dataset_token(name: str, body: DatasetCredential, user: User = Depends(get_current_user)):
    _validate_seat(name)
    value = body.token.get_secret_value().strip()
    if not value or any(c.isspace() for c in value):
        raise HTTPException(400, "Enter a Hugging Face token")
    await UserStore().set_provider_credential(user.id, PROVIDER, name, encrypt_credential(value))
    return {"name": name}


@router.delete("/dataset-tokens/{name}")
async def delete_dataset_token(name: str, user: User = Depends(get_current_user)):
    _validate_seat(name)
    if not await UserStore().delete_provider_credential(user.id, PROVIDER, name):
        raise HTTPException(404, "Dataset credential not found")
    return {"name": name}
