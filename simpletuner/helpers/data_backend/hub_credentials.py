"""Named dataset credentials. Training configurations only carry seat names."""

import json
import os
import re
from functools import cached_property, wraps
from itertools import count
from threading import RLock

from huggingface_hub import constants

_OPTION = "hf_dataset_token_names"
_PREFIX = "SIMPLETUNER_HF_TOKEN_"
_lock = RLock()
_pools = {}


class DatasetCredentialError(ValueError):
    """A dataset seat could not be configured for this job."""


def token_names(value):
    if isinstance(value, str) and value.strip():
        try:
            value = json.loads(value)
        except ValueError:
            raise DatasetCredentialError("hf_dataset_token_names requires a JSON list of seat names") from None
    if value is None or value == "":
        return ()
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(name, str) and re.fullmatch("[a-z][a-z0-9_]{0,47}", name) and not name.startswith("hf_") for name in value
    ):
        raise DatasetCredentialError(
            "Use lowercase seat names with letters, digits and underscores in hf_dataset_token_names"
        )
    if len(set(value)) != len(value):
        raise DatasetCredentialError("hf_dataset_token_names contains a duplicate seat")
    return tuple(value)


def config_names(config):
    if isinstance(config, dict):
        return token_names(config.get(_OPTION, config.get("--" + _OPTION)))
    return token_names(getattr(config, _OPTION, None))


def token_env(name):
    return _PREFIX + name.upper()


class _Seats:
    def __init__(self, names, rank):
        self.tokens = []
        for name in names:
            token = os.environ.get(token_env(name), "").strip()
            if not token:
                raise DatasetCredentialError(f"Missing Hub credential for dataset seat '{name}' on this worker")
            self.tokens.append(token)
        self.rank = rank
        self.cursor = count(rank)

    def next_token(self):
        with _lock:
            return self.tokens[next(self.cursor) % len(self.tokens)]

    @cached_property
    def native(self):
        import webshart

        if not hasattr(webshart, "HubTokenPool"):
            raise ImportError("Dataset download seats require a Webshart build with HubTokenPool for native reads")
        return webshart.HubTokenPool(self.tokens, endpoint=constants.ENDPOINT, start_index=self.rank)


def _pool(names):
    key = (names, constants.ENDPOINT, os.getpid(), int(os.environ.get("RANK", "0")))
    with _lock:
        if key not in _pools:
            _pools[key] = _Seats(names, key[-1])
        return _pools[key]


def native_token(names, explicit=None):
    if not names or explicit is not None:
        return explicit
    with _lock:
        return _pool(names).native.handle


def request_token(names, url, explicit=None):
    if not names or explicit is not None:
        return explicit
    with _lock:
        return _pool(names).native.token_for(url)


class _DatasetToken(str):
    """A serializable credential reference understood by the Hub header builder."""

    def __new__(cls, names):
        _install_sdk_selector()
        obj = super().__new__(cls, "simpletuner-dataset:" + ",".join(names))
        obj.names = names
        return obj

    def __reduce__(self):
        return type(self), (self.names,)


def _install_sdk_selector():
    # datasets retains a single token for lazy reads. Select when the Hub SDK
    # builds headers so native Xet refreshes and HTTP retries keep the same seat.
    from huggingface_hub.utils import _headers

    with _lock:
        select = _headers.get_token_to_send
        if getattr(select, "_simpletuner_dataset_seats", False):
            return

        @wraps(select)
        def select_for_read(token):
            if isinstance(token, _DatasetToken):
                return _pool(token.names).next_token()
            return select(token)

        select_for_read._simpletuner_dataset_seats = True
        _headers.get_token_to_send = select_for_read


def sdk_token(names, explicit=None):
    return _DatasetToken(names) if names and explicit is None else explicit
