"""Benchmarks: segmentação (boundary F1) e identificação (segment accuracy).

Ambos suportam cache incremental: rodar de novo com o mesmo `-o`/`cache_path`
reaproveita os itens que já têm resultado salvo ali, só recalculando itens
novos (ou marcados via `force`/`force_items`). Ver `load_cached_items`.
"""

from __future__ import annotations

import json
from pathlib import Path


def save_benchmark(results: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_cached_items(cache_path: str | Path | None) -> dict[str, dict]:
    """
    Lê o dict `items` de um `results/*.json` anterior, se existir.

    Devolve `{}` se `cache_path` for `None`, o arquivo não existir, ou não for
    um JSON válido no formato esperado — um cache ilegível é tratado como
    ausente, não como erro (sempre seguro recalcular tudo).
    """
    if cache_path is None:
        return {}
    path = Path(cache_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    items = data.get("items")
    return items if isinstance(items, dict) else {}
