"""Text helpers for log output."""

import re

_ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    """Remove ANSI color codes from text."""
    return _ANSI_COLOR.sub("", text)


def new_log_lines(previous: list[str], current: list[str]) -> list[str]:
    """Drop the prefix already seen at the end of the previous rolling tail."""
    if not previous or not current:
        return current
    # Prefix lengths for a linear-time suffix/prefix match, including repeated log lines.
    prefix = [0] * len(current)
    matched = 0
    for index in range(1, len(current)):
        while matched and current[index] != current[matched]:
            matched = prefix[matched - 1]
        if current[index] == current[matched]:
            matched += 1
        prefix[index] = matched
    matched = 0
    for line in previous:
        while matched and (matched == len(current) or line != current[matched]):
            matched = prefix[matched - 1]
        if line == current[matched]:
            matched += 1
    return current[matched:]
