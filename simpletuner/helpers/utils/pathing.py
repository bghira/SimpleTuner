import os
from urllib.parse import urlparse


def canonicalize_data_uri(path: str) -> str:
    """Repair URI identifiers that pathlib normalizes to a single slash."""
    if path.startswith("webshart:/") and not path.startswith("webshart://"):
        return f"webshart://{path[len('webshart:/') :]}"
    return path


def _is_uri(path: str) -> bool:
    if not isinstance(path, str):
        return False
    parsed = urlparse(path)
    return bool(parsed.scheme and parsed.netloc)


def data_path_root(root):
    """Multiple S3 prefixes share the bucket root, so keep their full object keys."""
    if isinstance(root, (list, tuple)):
        return root[0] if len(root) == 1 else ""
    return root


def normalize_data_path(path: str, root: str | list[str] | tuple[str, ...] | None = None) -> str:
    """Return a stable identifier for a dataset path, relative to root when possible."""
    if not isinstance(path, str):
        return ""

    path = canonicalize_data_uri(path)
    if _is_uri(path):
        return path

    root = data_path_root(root)
    if not root:
        candidate_path = os.path.normpath(path)
        return os.path.normcase(candidate_path)

    candidate_path = path
    if root and not os.path.isabs(candidate_path) and not _is_uri(root):
        candidate_path = os.path.join(root, candidate_path)

    abs_candidate = os.path.abspath(os.path.normpath(candidate_path))
    if root and not _is_uri(root):
        abs_root = os.path.abspath(os.path.normpath(root))
        try:
            rel_path = os.path.relpath(abs_candidate, abs_root)
            return os.path.normcase(rel_path)
        except ValueError:
            pass

    return os.path.normcase(abs_candidate)
