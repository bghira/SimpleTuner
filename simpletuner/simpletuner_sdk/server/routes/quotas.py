"""Quota management endpoints for training.

NOTE: This module was moved from routes/cloud/quotas.py to become a top-level
global route, as quotas apply to all jobs, not just cloud jobs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..services.cloud.auth import QuotaAction, QuotaChecker, QuotaType, get_current_user, require_permission
from ..services.cloud.auth.models import User
from ..services.cloud.auth.user_store import UserStore
from .cloud._shared import get_job_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/quotas", tags=["quotas"])


# --- Request/Response Models ---


class QuotaRequest(BaseModel):
    """Request to create or update a quota."""

    quota_type: str
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    limit_value: float = Field(gt=0)
    action: str = "block"
    user_id: Optional[int] = None
    level_id: Optional[int] = None

    @model_validator(mode="after")
    def validate_scope(self):
        if self.quota_type == "local_gpus":
            raise ValueError("Set GPU limits on an organization")
        if self.user_id is not None and self.level_id is not None:
            raise ValueError("Choose either user_id or level_id")
        if not self.quota_type.startswith("cost_") and not self.limit_value.is_integer():
            raise ValueError("Count limits require a whole number")
        return self


class QuotaResponse(BaseModel):
    """Response for a single quota."""

    id: int
    quota_type: str
    limit_value: float
    action: str
    user_id: Optional[int] = None
    level_id: Optional[int] = None
    is_global: bool = False
    team_id: Optional[int] = None
    org_id: Optional[int] = None
    scope: str


class QuotaListResponse(BaseModel):
    """Response for listing quotas."""

    quotas: List[QuotaResponse]


class QuotaStatusResponse(BaseModel):
    """Response for quota status check."""

    quota_type: str
    limit: float
    current: float
    action: str
    is_exceeded: bool
    is_warning: bool
    percent_used: float
    message: Optional[str] = None
    source: str


class UserQuotasResponse(BaseModel):
    """Response for user quota status."""

    user_id: int
    statuses: List[QuotaStatusResponse]
    can_submit: bool
    blocking_reasons: List[str] = Field(default_factory=list)


# --- Endpoints ---


@router.get("", response_model=QuotaListResponse)
async def list_quotas(
    user: User = Depends(require_permission("quota.view")),
) -> QuotaListResponse:
    """List all configured quotas (global, level, and user-specific)."""
    user_store = UserStore()
    quotas = await user_store.list_all_quotas()

    return QuotaListResponse(quotas=[QuotaResponse.model_validate(q, from_attributes=True) for q in quotas])


@router.post("", response_model=QuotaResponse)
async def create_quota(
    request: QuotaRequest,
    user: User = Depends(require_permission("quota.manage")),
) -> QuotaResponse:
    """Create or update a quota.

    If user_id is set, applies to that specific user.
    If level_id is set, applies to all users with that level.
    If neither is set, this is a global default quota.
    """
    try:
        quota_type = QuotaType(request.quota_type)
    except ValueError:
        valid_types = [t.value for t in QuotaType]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid quota_type: {request.quota_type}. Valid types: {valid_types}",
        )

    try:
        action = QuotaAction(request.action)
    except ValueError:
        valid_actions = [a.value for a in QuotaAction]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid action: {request.action}. Valid actions: {valid_actions}",
        )

    user_store = UserStore()
    if request.user_id is not None and not await user_store.get_user(request.user_id):
        raise HTTPException(404, "User not found")
    if request.level_id is not None and not await user_store.get_level(request.level_id):
        raise HTTPException(404, "Level not found")
    quota_id = await user_store.set_quota(
        quota_type=quota_type,
        limit_value=request.limit_value,
        action=action,
        user_id=request.user_id,
        level_id=request.level_id,
    )

    return await get_quota(quota_id, user)


@router.get("/{quota_id:int}", response_model=QuotaResponse)
async def get_quota(
    quota_id: int,
    user: User = Depends(require_permission("quota.view")),
) -> QuotaResponse:
    """Get a specific quota by ID."""
    user_store = UserStore()
    quota = await user_store.get_quota(quota_id)

    if not quota:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Quota not found: {quota_id}",
        )

    return QuotaResponse.model_validate(quota, from_attributes=True)


@router.delete("/{quota_id:int}")
async def delete_quota(
    quota_id: int,
    user: User = Depends(require_permission("quota.manage")),
) -> Dict[str, Any]:
    """Delete a quota."""
    user_store = UserStore()
    success = await user_store.delete_quota(quota_id)

    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Quota not found: {quota_id}",
        )

    return {"success": True, "quota_id": quota_id}


@router.get("/types")
async def list_quota_types(
    user: User = Depends(require_permission("quota.view")),
) -> Dict[str, Any]:
    """List available quota types and actions."""
    return {
        "quota_types": [{"value": t.value, "description": _quota_type_description(t)} for t in QuotaType],
        "actions": [{"value": a.value, "description": _quota_action_description(a)} for a in QuotaAction],
    }


@router.get("/user/{user_id}", response_model=UserQuotasResponse)
async def get_user_quotas(
    user_id: int,
    user: User = Depends(require_permission("quota.view")),
) -> UserQuotasResponse:
    """Get current quota status for a user."""
    user_store = UserStore()
    job_store = get_job_store()

    target_user = await user_store.get_user(user_id)
    if not target_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User not found: {user_id}",
        )

    quota_checker = QuotaChecker(job_store, user_store)
    statuses = await quota_checker.check_all_quotas(user_id)
    can_submit, blocking_statuses = await quota_checker.can_submit_job(user_id)

    blocking_reasons = [
        s.message
        for s in blocking_statuses
        if s.message and s.is_exceeded and s.action in (QuotaAction.BLOCK, QuotaAction.REQUIRE_APPROVAL)
    ]

    return UserQuotasResponse(
        user_id=user_id,
        statuses=[
            QuotaStatusResponse(
                quota_type=s.quota_type.value,
                limit=s.limit_value,
                current=s.current_value,
                action=s.action.value,
                is_exceeded=s.is_exceeded,
                is_warning=s.is_warning,
                percent_used=s.percent_used,
                message=s.message,
                source=s.source,
            )
            for s in statuses
        ],
        can_submit=can_submit,
        blocking_reasons=blocking_reasons,
    )


@router.get("/me", response_model=UserQuotasResponse)
async def get_my_quotas(
    user: User = Depends(get_current_user),
) -> UserQuotasResponse:
    """Get current quota status for the authenticated user."""
    user_store = UserStore()
    job_store = get_job_store()

    quota_checker = QuotaChecker(job_store, user_store)
    statuses = await quota_checker.check_all_quotas(user.id)
    can_submit, blocking_statuses = await quota_checker.can_submit_job(user.id)

    blocking_reasons = [
        s.message
        for s in blocking_statuses
        if s.message and s.is_exceeded and s.action in (QuotaAction.BLOCK, QuotaAction.REQUIRE_APPROVAL)
    ]

    return UserQuotasResponse(
        user_id=user.id,
        statuses=[
            QuotaStatusResponse(
                quota_type=s.quota_type.value,
                limit=s.limit_value,
                current=s.current_value,
                action=s.action.value,
                is_exceeded=s.is_exceeded,
                is_warning=s.is_warning,
                percent_used=s.percent_used,
                message=s.message,
                source=s.source,
            )
            for s in statuses
        ],
        can_submit=can_submit,
        blocking_reasons=blocking_reasons,
    )


@router.post("/cost-estimate")
async def estimate_cost_impact(
    estimated_cost: float,
    user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Estimate the impact of a job on user quotas.

    Returns whether the job would exceed any quotas and what the
    new usage would be after the job completes.
    """
    user_store = UserStore()
    job_store = get_job_store()

    quota_checker = QuotaChecker(job_store, user_store)
    quotas = await quota_checker.get_effective_quotas(user.id)
    impacts = []
    would_exceed = False
    for key, days in ((QuotaType.COST_DAILY, 1), (QuotaType.COST_MONTHLY, 30)):
        quota = quotas.get(key)
        if not quota:
            continue
        usage = await job_store.spending.usage(days, user_id=user.id)
        projected = usage.spent + usage.reserved + estimated_cost
        for quota in quota.thresholds:
            limit = quota.limit_value
            exceeds = usage.spent >= limit or projected > limit
            if exceeds and quota.action in (QuotaAction.BLOCK, QuotaAction.REQUIRE_APPROVAL):
                would_exceed = True
            impacts.append(
                {
                    "quota_type": key.value,
                    "current": usage.spent,
                    "reserved": usage.reserved,
                    "after": projected,
                    "limit": limit,
                    "percent_before": round(100 * usage.spent / limit, 1) if limit else 0,
                    "percent_after": round(100 * projected / limit, 1) if limit else 0,
                    "would_exceed": exceeds,
                    "action": quota.action.value,
                }
            )

    return {
        "estimated_cost": estimated_cost,
        "would_exceed": would_exceed,
        "impacts": impacts,
    }


def _quota_type_description(qt: QuotaType) -> str:
    """Get human-readable description for quota type."""
    descriptions = {
        QuotaType.COST_MONTHLY: "Maximum USD spend per month",
        QuotaType.COST_DAILY: "Maximum USD spend per day",
        QuotaType.CONCURRENT_JOBS: "Maximum running jobs at once",
        QuotaType.JOBS_PER_DAY: "Maximum job submissions per day",
        QuotaType.JOBS_PER_HOUR: "Maximum job submissions per hour",
        QuotaType.LOCAL_GPUS: "Organization GPU ceiling",
    }
    return descriptions.get(qt, "")


def _quota_action_description(qa: QuotaAction) -> str:
    """Get human-readable description for quota action."""
    descriptions = {
        QuotaAction.BLOCK: "Block the action when quota is exceeded",
        QuotaAction.WARN: "Allow but show warning when quota is exceeded",
        QuotaAction.NOTIFY: "Allow and notify configured recipients",
        QuotaAction.REQUIRE_APPROVAL: "Require admin approval when quota is exceeded",
    }
    return descriptions.get(qa, "")
