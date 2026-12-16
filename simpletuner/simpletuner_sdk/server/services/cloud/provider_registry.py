"""Centralized provider registry.

This is the single source of truth for cloud provider definitions.
All provider metadata should be defined here and referenced elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ...utils.docs import docs_url


@dataclass
class ProviderDefinition:
    """Definition of a cloud provider."""

    id: str
    name: str
    description: str
    coming_soon: bool = False
    default_hardware: str = ""
    default_hardware_id: str = ""
    supports_job_submission: bool = True

    # Dynamic fields - set at runtime
    model: Optional[str] = None
    version: Optional[str] = None
    hardware: Optional[str] = None
    cost_per_hour: Optional[float] = None
    configured: bool = False
    billing_url: str | None = None
    guide_path: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "model": self.model,
            "version": self.version,
            "hardware": self.hardware or self.default_hardware,
            "cost_per_hour": self.cost_per_hour,
            "configured": self.configured,
            "coming_soon": self.coming_soon,
            "supports_job_submission": self.supports_job_submission,
            "billing_url": self.billing_url,
            "guide_url": docs_url(self.guide_path) if self.guide_path else None,
        }


# Provider definitions - the single source of truth
PROVIDER_DEFINITIONS: Dict[str, ProviderDefinition] = {
    "replicate": ProviderDefinition(
        id="replicate",
        name="Replicate",
        description="Run SimpleTuner on Replicate's cloud infrastructure",
        coming_soon=False,
        default_hardware="L40S (48GB)",
        default_hardware_id="gpu-l40s",
        billing_url="https://replicate.com/account/billing",
        guide_path="experimental/cloud/REPLICATE.md",
    ),
    "vast": ProviderDefinition(
        id="vast",
        name="Vast.ai",
        description="Find on-demand GPUs for SimpleTuner workers",
        supports_job_submission=False,
        billing_url="https://cloud.vast.ai/billing/",
        guide_path="experimental/cloud/#browse-vastai-gpus",
    ),
    "cloudflare": ProviderDefinition(
        id="cloudflare",
        name="Cloudflare",
        description="Connect Cloudflare R2 storage, Durable Objects worker relay, and Remote Access",
        supports_job_submission=False,
        billing_url="https://dash.cloudflare.com/",
    ),
    "simpletuner_io": ProviderDefinition(
        id="simpletuner_io",
        name="SimpleTuner.io",
        description="Managed cloud training by the SimpleTuner team",
        coming_soon=True,
        default_hardware="H100 / MI300X",
        default_hardware_id="gpu-standard",
    ),
}


def get_provider_ids() -> List[str]:
    """Get list of all provider IDs."""
    return list(PROVIDER_DEFINITIONS.keys())


def get_available_provider_ids() -> List[str]:
    """Get provider IDs that currently accept direct training submissions."""
    return [p.id for p in PROVIDER_DEFINITIONS.values() if p.supports_job_submission and not p.coming_soon]


def get_provider_definition(provider_id: str) -> Optional[ProviderDefinition]:
    """Get a provider definition by ID."""
    return PROVIDER_DEFINITIONS.get(provider_id)


def is_valid_provider(provider_id: str) -> bool:
    """Check if a provider ID is valid."""
    return provider_id in PROVIDER_DEFINITIONS


async def replicate_configured(user_id: int | None) -> bool:
    """Check the same personal and shared credentials for Run and Cloud."""
    from .credential_resolver import get_credential_resolver
    from .secrets import get_secrets_manager

    return await get_credential_resolver().get_replicate_credential_name(user_id) is not None or bool(
        get_secrets_manager().get_replicate_token()
    )


async def get_enriched_providers(user_id: int | None = None) -> List[Dict[str, Any]]:
    """Get all providers with dynamic runtime data.

    This enriches the static definitions with:
    - Configuration status (is API token set?)
    - Current model/version
    - Hardware info and costs
    """
    from ...routes.cloud._shared import get_job_store
    from .replicate_client import DEFAULT_MODEL, get_hardware_info_async, profile_rate
    from .replicate_profiles import (
        DEFAULT_REPLICATE_HARDWARE_PROFILE,
        get_replicate_hardware_profile,
        list_replicate_hardware_profiles,
    )
    from .secrets import get_secrets_manager

    store = get_job_store()
    providers = []

    for provider_id, definition in PROVIDER_DEFINITIONS.items():
        provider_data = definition.to_dict()

        if provider_id == "replicate":
            # Enrich with Replicate-specific data
            replicate_config = await store.get_provider_config("replicate")
            version_override = replicate_config.get("version_override")
            default_profile_id = replicate_config.get("hardware_profile") or DEFAULT_REPLICATE_HARDWARE_PROFILE
            try:
                default_profile = get_replicate_hardware_profile(default_profile_id)
            except ValueError:
                default_profile = get_replicate_hardware_profile(DEFAULT_REPLICATE_HARDWARE_PROFILE)

            hardware_info = await get_hardware_info_async(store)
            cost_per_hour = profile_rate(default_profile.id, hardware_info) * 3600
            profile_options = list_replicate_hardware_profiles()
            for option in profile_options:
                option["cost_per_second"] = profile_rate(option["id"], hardware_info)
                option["cost_per_hour"] = round(option["cost_per_second"] * 3600, 2)

            provider_data.update(
                {
                    "model": default_profile.model or DEFAULT_MODEL,
                    "version": version_override,
                    "hardware": default_profile.hardware_type,
                    "cost_per_hour": round(cost_per_hour, 2),
                    "configured": await replicate_configured(user_id),
                    "hardware_profile": default_profile.id,
                    "hardware_profiles": profile_options,
                }
            )

        if provider_id == "cloudflare":
            from ..cloudflare_config import get_cloudflare_config, get_saved_account_credential

            cf_config = await get_cloudflare_config(store)
            saved = await get_saved_account_credential(user_id)
            provider_data.update(
                {
                    "configured": saved is not None,
                    "account_id": saved[0] if saved is not None else cf_config["account_id"],
                    "default_worker_transport": cf_config["default_worker_transport"],
                }
            )

        if provider_id == "simpletuner_io":
            simpletuner_config = await store.get_provider_config("simpletuner_io")
            refresh_token = get_secrets_manager().get("SIMPLETUNER_IO_REFRESH_TOKEN")
            org_id = simpletuner_config.get("org_id")
            configured = bool(refresh_token and org_id)
            provider_data["configured"] = configured
            if configured:
                provider_data["coming_soon"] = False

        providers.append(provider_data)

    return providers
