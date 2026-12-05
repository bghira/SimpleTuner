"""Bounded, node-local storage for rows prepared from immutable TAR shards."""

import json
import os
import re
import zlib
from hashlib import sha256

from filelock import FileLock

_CACHE_LIMIT = 1024**3
_PINNED_TAR = re.compile(r"^https?://[^?#]+/resolve/[0-9a-f]{40}/")


def pinned_tar(url):
    return isinstance(url, str) and _PINNED_TAR.match(url) is not None


def _atomic_write(path, payload):
    pending = path.with_suffix(path.suffix + ".pending")
    try:
        pending.write_bytes(payload)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _store_geometry(path, key, rows):
    geometry = []
    for bucket, ref, record in rows:
        fields = record.copy()
        if "json_metadata" in fields:
            del fields["json_metadata"]
            fields["_webshart_deferred_json"] = True
        geometry.append((bucket, ref, fields))
    data = json.dumps(geometry, separators=(",", ":")).encode()
    _atomic_write(path, key.encode() + b"\n" + zlib.compress(data, level=1))


def prepared_shard(root, identity, build, *, geometry_slot=None):
    """Reuse prepared geometry after its bulky sidecars leave the payload cache."""
    root.mkdir(parents=True, exist_ok=True)

    def digest(value):
        return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()

    key = digest(identity)
    path = root / (key + ".rows")
    # One compact geometry index per visited dataset shard, including across revisions.
    slot = digest(geometry_slot) if geometry_slot is not None else key
    geometry = root / (slot + ".geometry") if geometry_slot is not None else None
    with FileLock(root / (slot + ".lock")):
        indexed = False
        with FileLock(root / "publish.lock"):
            if path.is_file():
                compressed = path.read_bytes()
                path.touch()
            else:
                compressed = None
        if geometry is not None and geometry.is_file():
            with geometry.open("rb") as stream:
                indexed = stream.readline(65) == key.encode() + b"\n"
                if indexed and compressed is None:
                    return json.loads(zlib.decompress(stream.read())), {}
        if compressed is not None:
            rows, captions = json.loads(zlib.decompress(compressed))
            if geometry is not None and not indexed:
                _store_geometry(geometry, key, rows)
            return rows, captions

        rows, captions, complete = build()
        if not complete:
            return rows, captions
        if geometry is not None:
            _store_geometry(geometry, key, rows)
        payload = zlib.compress(json.dumps([rows, captions], separators=(",", ":")).encode(), level=1)
        if len(payload) <= _CACHE_LIMIT:
            with FileLock(root / "publish.lock"):
                entries = sorted((p.stat().st_mtime_ns, p.stat().st_size, p) for p in root.glob("*.rows"))
                used = sum(size for _, size, _ in entries) + len(payload)
                for _, size, old in entries:
                    if used <= _CACHE_LIMIT:
                        break
                    old.unlink()
                    used -= size
                _atomic_write(path, payload)
        return rows, captions
