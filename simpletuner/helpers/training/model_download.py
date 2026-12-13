"""Forward Hugging Face Hub byte progress to the active model loading stage."""

from contextlib import contextmanager
from threading import Lock
from time import monotonic
from unittest.mock import patch

from huggingface_hub.utils.tqdm import tqdm as hub_tqdm


@contextmanager
def track_hub_downloads(label, report):
    # Diffusers and Transformers share the Hub's tqdm class, including in shard
    # download threads. Disabled terminal bars receive updates but don't advance n.
    init, update = hub_tqdm.__init__, hub_tqdm.update
    files = set()
    transfers = set()
    ready = received = 0
    last_report = None
    lock = Lock()

    def start(bar, *args, **kwargs):
        nonlocal ready
        init(bar, *args, **kwargs)
        name = kwargs.get("name") or ""
        if kwargs.get("unit") != "B" or name.removesuffix(".transfer") not in {
            "huggingface_hub.http_get",
            "huggingface_hub.xet_get",
            "huggingface_hub.snapshot_download",
        }:
            return
        with lock:
            if name.endswith(".transfer"):
                transfers.add(bar)
            else:
                files.add(bar)
                ready += bar.n

    def advance(bar, n=1):
        nonlocal ready, received, last_report
        result = update(bar, n)
        with lock:
            # Xet reports network and reconstructed bytes separately. Only the
            # latter have a known total, since transfers may be compressed.
            if bar in transfers:
                received += n
            elif bar in files:
                ready += n
            else:
                return result

            total = sum(item.total for item in files) if all(item.total is not None for item in files) else None
            if total and ready >= total:
                if last_report is not None:
                    report(label, None)
                    last_report = None
                return result
            now = monotonic()
            if last_report is not None and now - last_report < 1:
                return result
            last_report = now
            detail = hub_tqdm.format_sizeof(ready, "B")
            if total:
                detail += f" / {hub_tqdm.format_sizeof(total, 'B')}"
            if received:
                detail += f" ready · {hub_tqdm.format_sizeof(received, 'B')} received"
            else:
                detail += " downloaded"
            report(f"{label} · {detail}", 100 * ready / total if total else None)
        return result

    with patch.object(hub_tqdm, "__init__", start), patch.object(hub_tqdm, "update", advance):
        yield
