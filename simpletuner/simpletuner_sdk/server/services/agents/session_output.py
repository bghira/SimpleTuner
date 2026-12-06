"""Incremental decoding and credential redaction for merged CLI output."""

import codecs
import re
from urllib.parse import unquote

REDACTED = "[redacted]"
SECRET_NAMES = re.compile(r"TOKEN|API_KEY|AGENT_CREDENTIAL|SECRET|PASSWORD")
TOKEN_PREFIXES = ("stag_", "sk-proj-", "sk-ant-", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_")
TOKEN_BODY = re.compile(r"[A-Za-z0-9_-]*")


class SessionRedactor:
    def __init__(self, env):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.in_token = False
        values = {value for name, value in env.items() if value and SECRET_NAMES.search(name)}
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "CODEX_OSS_BASE_URL"):
            value = env.get(name, "")
            # URL credentials may be echoed either encoded or decoded.
            match = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*://)?([^/@\s]+)@", value)
            if match:
                _, _, password = match[1].partition(":")
                if password:
                    values.update((password, unquote(password)))
        self.values = sorted(values, key=len, reverse=True)
        self.prefixes = (*self.values, *TOKEN_PREFIXES)
        literals = [re.escape(value) for value in self.values]
        tokens = "|".join(map(re.escape, TOKEN_PREFIXES))
        self.pattern = re.compile("|".join([*literals, rf"(?P<token>(?:{tokens})[A-Za-z0-9_-]*)"]))

    def _pending_start(self, text):
        # Hold only a suffix that could become a credential when the next bytes arrive.
        cutoff = len(text)
        for prefix in self.prefixes:
            start = text.find(prefix[0], max(0, len(text) - len(prefix) + 1), cutoff)
            while start >= 0:
                if prefix.startswith(text[start:]):
                    cutoff = start
                    break
                start = text.find(prefix[0], start + 1, cutoff)
        return cutoff

    def feed(self, data, *, final=False):
        text = self.pending + self.decoder.decode(data, final=final)
        cutoff = len(text) if final else self._pending_start(text)
        parts = []
        position = 0
        if self.in_token:
            position = TOKEN_BODY.match(text).end()
            self.in_token = position == len(text)

        while position < cutoff:
            match = self.pattern.search(text, position)
            if not match or match.start() >= cutoff:
                tail = text[position:cutoff]
                if final:
                    # Preserve the legacy protection for a CLI that stops mid-credential.
                    for value in self.values:
                        for size in range(min(len(value) - 1, len(tail)), 3, -1):
                            if tail.endswith(value[:size]):
                                tail = tail[:-size] + REDACTED
                                break
                parts.append(tail)
                position = cutoff
                break
            parts.extend((text[position : match.start()], REDACTED))
            position = match.end()
            self.in_token = match.lastgroup == "token" and position == len(text)

        self.pending = text[position:]
        return "".join(parts)
