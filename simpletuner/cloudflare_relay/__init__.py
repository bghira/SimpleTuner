"""Packaged Cloudflare Worker + SQLite Durable Objects relay source."""

from pathlib import Path

RELAY_PACKAGE_DIR = Path(__file__).resolve().parent
RELAY_WORKER_SCRIPT = RELAY_PACKAGE_DIR / "src" / "index.js"
RELAY_WRANGLER_TOML = RELAY_PACKAGE_DIR / "wrangler.toml"
