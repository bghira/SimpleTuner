"""Cloudflare Artifacts repositories for Git Mirror."""

from __future__ import annotations

import re
from typing import Literal

from .cloudflare_config import get_saved_account_credential
from .cloudflare_tunnel import CloudflareDenied, TunnelError, api_client, api_request
from .git_repo_service import GitRepoError

NAME = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_REMOTE = re.compile(
    rf"https://(?P<account>[0-9a-f]{{32}})\.artifacts\.cloudflare\.net/git/(?P<namespace>{NAME})/(?P<repo>{NAME})\.git"
)


def parse_remote(remote: str | None) -> dict[str, str] | None:
    match = _REMOTE.fullmatch(remote or "")
    return match.groupdict() if match else None


async def _request(user_id: int, namespace: str, method: str, path: str, *, account: str, **kwargs) -> dict:
    try:
        saved = await get_saved_account_credential(user_id)
    except ValueError:
        raise GitRepoError("Could not read the saved token. Reconnect in Cloud → Cloudflare.", 409) from None
    if not saved:
        raise GitRepoError("Save a Cloudflare account in Cloud → Cloudflare first.", 409)
    account_id, token = saved
    if account != account_id:
        raise GitRepoError("This repository belongs to a different account. Check Cloud → Cloudflare.", 409)

    try:
        async with api_client(token) as client:
            base = f"accounts/{account_id}/artifacts/namespaces/{namespace}"
            response = await api_request(client, method, f"{base}/{path}", **kwargs)
    except CloudflareDenied:
        raise GitRepoError("Grant Artifacts Read and Edit to the token saved in Cloud → Cloudflare.", 403) from None
    except TunnelError as exc:
        raise GitRepoError(str(exc), 502) from None

    result = response.get("result")
    if not isinstance(result, dict):
        raise GitRepoError("Cloudflare returned invalid Artifacts data.", 502)
    return result


async def repository_remote(user_id: int, account: str, namespace: str, repo: str, create: bool, branch: str | None) -> str:
    if create:
        body = {"name": repo}
        if branch:
            body["default_branch"] = branch
        result = await _request(user_id, namespace, "POST", "repos", account=account, json=body)
    else:
        result = await _request(user_id, namespace, "GET", f"repos/{repo}", account=account)
    remote = result.get("remote")
    if not isinstance(remote, str) or parse_remote(remote) != {"account": account, "namespace": namespace, "repo": repo}:
        raise GitRepoError("Cloudflare returned an unexpected Git remote.", 502)
    return remote


async def git_token(user_id: int, account: str, namespace: str, repo: str, scope: Literal["read", "write"]) -> str:
    result = await _request(
        user_id, namespace, "POST", "tokens", account=account, json={"repo": repo, "scope": scope, "ttl": 300}
    )
    token = result.get("plaintext")
    if not isinstance(token, str) or not token or not token.isprintable():
        raise GitRepoError("Cloudflare returned an invalid Git token.", 502)
    return token
