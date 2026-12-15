"""Check trainer field help against an existing Zensical build.

Run with the SimpleTuner environment after building the docs:
    python -m scripts.check_field_help_links site
"""

import argparse
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

from simpletuner.simpletuner_sdk.server.services.field_registry import field_registry
from simpletuner.simpletuner_sdk.server.utils.docs import DOCS_BASE_ENV, docs_url


class DocumentIds(HTMLParser):
    def __init__(self, page: Path):
        super().__init__()
        self.ids = Counter()
        self.feed(page.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        self.ids.update(value for name, value in attrs if name == "id" and value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site_dir", type=Path, help="Directory containing the built documentation")
    args = parser.parse_args()
    if not (args.site_dir / "index.html").is_file():
        parser.error("build the documentation before checking field links")

    # Ignore external links and use the same URL helper as the field template.
    with patch.dict("os.environ", {DOCS_BASE_ENV: "https://docs.invalid/"}):
        targets = {
            field.name: urlsplit(docs_url(field.documentation))
            for field in field_registry._fields.values()
            if field.documentation
        }

    pages = {}
    checked = 0
    broken = 0
    for field, url in sorted(targets.items()):
        if url.netloc != "docs.invalid":
            continue

        checked += 1
        path = Path(unquote(url.path.lstrip("/"))) / "index.html"
        fragment = unquote(url.fragment)
        if path not in pages:
            page = args.site_dir / path
            pages[path] = DocumentIds(page).ids if page.is_file() else None

        ids = pages[path]
        if ids is None:
            print(f"{field}: missing page {path}")
        elif fragment and ids[fragment] != 1:
            print(f"{field}: expected one #{fragment} in {path}, found {ids[fragment]}")
        else:
            continue
        broken += 1

    if not checked:
        parser.error("no local field help links found")
    print(f"Checked {checked} field help links, {broken} broken.")
    return int(broken > 0)


if __name__ == "__main__":
    raise SystemExit(main())
