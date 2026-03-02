from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RetrievalItem:
    modality: str
    id: str
    score: float
    document: str
    url: str | None
    file_path: str | None
    metadata: dict[str, Any]
