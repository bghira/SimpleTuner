"""Resolve a job owner's selected Hub seats at dispatch, outside persisted job data."""

from simpletuner.helpers.data_backend.hub_credentials import DatasetCredentialError, config_names, token_env

from .cloud.auth.credential_encryption import decrypt_credential
from .cloud.auth.user_store import UserStore

PROVIDER = "huggingface_dataset"


async def dataset_token_environment(config, user_id):
    names = config_names(config)
    if not names or user_id is None:
        return {}
    store = UserStore()
    env = {}
    for name in names:
        ciphertext = await store.get_provider_credential(user_id, PROVIDER, name)
        if ciphertext is not None:
            try:
                env[token_env(name)] = decrypt_credential(ciphertext)
            except ValueError as exc:
                raise DatasetCredentialError(f"Unable to unlock the saved Hub credential for seat '{name}'") from exc
    return env
