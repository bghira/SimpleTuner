"""Credential resolution with user-specific override support.

Implements the credential lookup chain:
1. Per-user credentials (from database)
2. Global credentials (from SecretsManager)

This allows users to provide their own API keys while falling back
to shared/organization keys when not configured.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .auth.credential_encryption import CIPHERTEXT_PREFIX, decrypt_credential

if TYPE_CHECKING:
    from .auth.user_store import UserStore
    from .base import UnifiedJob

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplicateCredential:
    token: str = field(repr=False)
    name: str | None = None

    @property
    def source(self) -> str:
        return "user" if self.name is not None else "global"


class CredentialResolver:
    """Resolves provider credentials with user-specific override support."""

    # Well-known credential names
    REPLICATE_API_TOKEN = "api_token"
    HF_TOKEN = "api_token"

    def __init__(self, user_store: Optional["UserStore"] = None):
        """Initialize the resolver.

        Args:
            user_store: UserStore instance for per-user credentials.
                       If not provided, will use singleton.
        """
        self._user_store = user_store
        self._secrets = None

    def _get_user_store(self) -> "UserStore":
        """Get or create the user store."""
        if self._user_store is None:
            from .auth.user_store import UserStore

            self._user_store = UserStore()
        return self._user_store

    def _get_secrets_manager(self):
        """Get or create the secrets manager."""
        if self._secrets is None:
            from .secrets import get_secrets_manager

            self._secrets = get_secrets_manager()
        return self._secrets

    async def get_replicate_token(self, user_id: Optional[int] = None) -> Optional[str]:
        """Get Replicate API token with user override support.

        Args:
            user_id: Optional user ID for per-user credentials

        Returns:
            API token (user's if available, otherwise global), or None
        """
        credential = await self.resolve_replicate_credential(user_id)
        return credential.token if credential else None

    async def get_replicate_credential_name(self, user_id: int | None) -> str | None:
        """Select the explicit default or the sole active personal Replicate key."""
        if user_id is None:
            return None
        try:
            credentials = await self._get_user_store().list_provider_credentials(user_id, "replicate")
        except Exception as exc:
            logger.warning("Could not list Replicate credentials for user %s: %s", user_id, exc)
            return None
        names = [credential["credential_name"] for credential in credentials if credential["is_active"]]
        if self.REPLICATE_API_TOKEN in names:
            return self.REPLICATE_API_TOKEN
        return names[0] if len(names) == 1 else None

    async def resolve_replicate_credential(
        self, user_id: int | None = None, *, credential_name: str | None = None
    ) -> ReplicateCredential | None:
        name = credential_name if credential_name is not None else await self.get_replicate_credential_name(user_id)
        if name is not None:
            token = await self.get_credential("replicate", name, user_id=user_id)
            if token:
                return ReplicateCredential(token, name)
            if credential_name is None:
                return None
        if credential_name is None or credential_name == self.REPLICATE_API_TOKEN:
            token = self._get_secrets_manager().get("REPLICATE_API_TOKEN")
            if token:
                return ReplicateCredential(token)
        return None

    async def get_hf_token(self, user_id: Optional[int] = None) -> Optional[str]:
        """Get HuggingFace token with user override support.

        Args:
            user_id: Optional user ID for per-user credentials

        Returns:
            HF token (user's if available, otherwise global), or None
        """
        return await self.get_credential(
            provider="huggingface",
            credential_name=self.HF_TOKEN,
            user_id=user_id,
            global_key="HF_TOKEN",
        )

    async def get_worker_hf_token(self, user_id: int) -> str | None:
        """Only administrators can delegate the server's own Hub login to a training process."""
        from huggingface_hub import get_token

        user = await self._get_user_store().get_user(user_id, include_permissions=False)
        if not user or not user.is_active:
            return None
        if not user.is_admin:
            return await self.get_credential("huggingface", self.HF_TOKEN, user_id=user_id)
        return await self.get_hf_token(user_id) or get_token()

    async def get_credential(
        self,
        provider: str,
        credential_name: str,
        user_id: Optional[int] = None,
        global_key: Optional[str] = None,
    ) -> Optional[str]:
        """Get a credential with user override support.

        Lookup chain:
        1. User-specific credential (if user_id provided)
        2. Global credential from SecretsManager

        Args:
            provider: Provider name (e.g., "replicate", "huggingface")
            credential_name: Credential name (e.g., "api_token")
            user_id: Optional user ID for per-user lookup
            global_key: Optional key for global secrets lookup

        Returns:
            Credential value, or None if not found
        """
        # Try user-specific credential first
        if user_id is not None:
            try:
                user_store = self._get_user_store()
                user_cred = await user_store.get_provider_credential(
                    user_id=user_id,
                    provider=provider,
                    credential_name=credential_name,
                )
                if user_cred:
                    if user_cred.startswith(CIPHERTEXT_PREFIX):
                        user_cred = decrypt_credential(user_cred)
                    logger.debug("Using user-specific %s/%s credential for user %d", provider, credential_name, user_id)
                    # Update last_used timestamp
                    await user_store.mark_credential_used(user_id, provider, credential_name)
                    # Audit log credential usage
                    try:
                        from .audit import AuditEventType, audit_log

                        await audit_log(
                            AuditEventType.CREDENTIAL_USED,
                            f"Credential '{provider}/{credential_name}' used",
                            actor_id=user_id,
                            target_type="credential",
                            target_id=f"{provider}/{credential_name}",
                            details={"provider": provider, "credential_name": credential_name},
                        )
                    except Exception as audit_exc:
                        logger.debug("Failed to log credential usage: %s", audit_exc)
                    return user_cred
            except Exception as exc:
                logger.warning("Failed to get user credential %s/%s: %s", provider, credential_name, exc)

        # Fall back to global credential
        if global_key:
            secrets = self._get_secrets_manager()
            global_cred = secrets.get(global_key)
            if global_cred:
                logger.debug("Using global %s credential", global_key)
                return global_cred

        return None

    async def has_user_credential(
        self,
        user_id: int,
        provider: str,
        credential_name: str,
    ) -> bool:
        """Check if a user has a specific credential configured.

        Args:
            user_id: User ID
            provider: Provider name
            credential_name: Credential name

        Returns:
            True if user has the credential
        """
        try:
            user_store = self._get_user_store()
            creds = await user_store.list_provider_credentials(user_id, provider)
            return any(c["credential_name"] == credential_name and c["is_active"] for c in creds)
        except Exception:
            return False

    async def get_credential_source(
        self,
        provider: str,
        credential_name: str,
        user_id: Optional[int] = None,
        global_key: Optional[str] = None,
    ) -> Optional[str]:
        """Determine where a credential would come from.

        Args:
            provider: Provider name
            credential_name: Credential name
            user_id: Optional user ID
            global_key: Optional global secrets key

        Returns:
            "user", "global", or None if no credential available
        """
        if user_id is not None:
            if await self.has_user_credential(user_id, provider, credential_name):
                return "user"

        if global_key:
            secrets = self._get_secrets_manager()
            if secrets.get(global_key):
                return "global"

        return None


async def get_replicate_job_auth(job: UnifiedJob) -> dict[str, str]:
    """Use the saved key that submitted this job, never another account's key."""
    name = (job.metadata or {}).get("replicate_credential_name")
    if job.provider != "replicate" or name is None:
        return {}
    token = await get_credential_resolver().get_credential("replicate", name, job.user_id)
    if not token:
        raise RuntimeError("The saved Replicate credential for this job is no longer available.")
    return {"api_token": token}


# Singleton instance
_resolver: Optional[CredentialResolver] = None


def get_credential_resolver() -> CredentialResolver:
    """Get the global CredentialResolver instance."""
    global _resolver
    if _resolver is None:
        _resolver = CredentialResolver()
    return _resolver


def reset_credential_resolver() -> None:
    """Reset the global resolver (for testing)."""
    global _resolver
    _resolver = None
