from dataclasses import dataclass
from typing import Any


@dataclass
class Change:
    name: str
    previous: Any
    value: Any
    state: Any
