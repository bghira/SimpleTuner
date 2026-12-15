"""Canonical model repository destinations for Hugging Face Hub publishing."""

from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

import httpx
from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError, validate_repo_id

_HUB_URL = "https://huggingface.co"
_HUB_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}


@dataclass(frozen=True)
class HubModelDestination:
    """A qualified Hub model repository, independent of the publishing credential."""

    repo_id: str

    @property
    def url(self) -> str:
        return f"{_HUB_URL}/{self.repo_id}"

    @classmethod
    def resolve(cls, value: str, *, token: str) -> "HubModelDestination":
        if not isinstance(value, str):
            raise ValueError("Use a Hugging Face model repo ID or its repository URL.")
        cleaned = value.strip()
        if cleaned.partition("/")[0].lower() in _HUB_HOSTS:
            cleaned = f"https://{cleaned}"
        try:
            parsed = urlsplit(cleaned)
            if parsed.scheme or parsed.netloc:
                if parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in _HUB_HOSTS:
                    raise ValueError
                repo_id = unquote(parsed.path).strip("/")
            else:
                repo_id = parsed.path.strip("/")
            validate_repo_id(repo_id)
        except ValueError:
            raise ValueError("Use a Hugging Face model repo ID or its repository URL.") from None

        if "/" not in repo_id:
            try:
                username = HfApi(endpoint=_HUB_URL).whoami(token=token).get("name")
            except (HfHubHTTPError, httpx.HTTPError, OSError, ValueError):
                raise ValueError(
                    "Could not resolve the Hub username for the publishing token. Use namespace/repo."
                ) from None
            if not isinstance(username, str) or not username or "/" in username:
                raise ValueError("The Hub publishing token does not identify a username. Use namespace/repo.")
            repo_id = f"{username}/{repo_id}"
            try:
                validate_repo_id(repo_id)
            except ValueError:
                raise ValueError("The Hub publishing token returned an invalid namespace. Use namespace/repo.") from None

        return cls(repo_id)


def displayable_output_url(value: str | None) -> str | None:
    """Discard legacy Hub links that name a repository without identifying its owner."""
    if value:
        try:
            parsed = urlsplit(value)
        except ValueError:
            return None
        if parsed.scheme in ("http", "https") and parsed.hostname in _HUB_HOSTS:
            if "/" not in unquote(parsed.path).strip("/"):
                return None
    return value
