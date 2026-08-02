"""Descoberta do dataset.

Layout (genérico — nada de vocabulário de videogame):

    dataset/
    └── items/
        └── <item_id>/
            ├── video.mp4
            ├── references/*.mp3     ← catálogo daquele item
            └── ground_truth.json    ← schema de IdentificationResult
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mirbench.schemas import IdentificationResult

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".avi", ".mov")
REFERENCE_SUFFIXES = (".mp3", ".wav", ".flac", ".ogg", ".m4a")


@dataclass(frozen=True)
class Item:
    """Uma unidade de benchmark: um vídeo, seu catálogo e seu ground truth."""

    item_id: str
    root: Path

    @property
    def video_path(self) -> Path:
        for suffix in VIDEO_SUFFIXES:
            candidate = self.root / f"video{suffix}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"nenhum vídeo em {self.root}")

    @property
    def references_dir(self) -> Path:
        return self.root / "references"

    @property
    def ground_truth_path(self) -> Path:
        return self.root / "ground_truth.json"

    def reference_files(self) -> list[Path]:
        return sorted(
            p for p in self.references_dir.iterdir()
            if p.suffix.lower() in REFERENCE_SUFFIXES
        )

    def ground_truth(self) -> IdentificationResult:
        return IdentificationResult.load(self.ground_truth_path)


def _items_dir(root: str | Path) -> Path:
    """Aceita tanto `dataset/` quanto `dataset/items/`."""
    path = Path(root)
    if not path.exists():
        raise FileNotFoundError(f"dataset não encontrado: {path}")
    nested = path / "items"
    return nested if nested.is_dir() else path


def load_dataset(root: str | Path, item_ids: list[str] | None = None) -> list[Item]:
    """Lista os items do dataset, opcionalmente filtrando por id."""
    base = _items_dir(root)
    found = {p.name: Item(item_id=p.name, root=p) for p in sorted(base.iterdir()) if p.is_dir()}

    if item_ids is None:
        return list(found.values())

    missing = [i for i in item_ids if i not in found]
    if missing:
        raise ValueError(f"item(s) não encontrado(s) em {base}: {', '.join(missing)}")
    return [found[i] for i in item_ids]


def load_item(root: str | Path, item_id: str) -> Item:
    """Carrega um item específico."""
    return load_dataset(root, item_ids=[item_id])[0]
