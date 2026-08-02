"""Benchmarks: segmentação (boundary F1) e identificação (music/segment accuracy)."""

from __future__ import annotations

import json
from pathlib import Path


def save_benchmark(results: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
