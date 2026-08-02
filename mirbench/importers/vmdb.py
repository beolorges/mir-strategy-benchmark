"""Importa o dataset do TCC (`tcc/vmdb/dataset`) para o layout de mirbench.

Layout de origem:
    video/<slug>/<slug>_gameplay.mp4
    audio/<slug>/*.mp3
    validated/baseline_<slug>.json   [{"game_slug", "video_file", "audio_list": [...]}]

Layout de destino:
    items/<slug>/video.mp4
    items/<slug>/references/*.mp3
    items/<slug>/ground_truth.json   {"item_id", "video_file", "method", "segments": [...]}

Só slugs com `validated/baseline_<slug>.json` viram items — são os únicos com
ground truth para avaliar contra.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

VIDEO_SUBDIR = "video"
AUDIO_SUBDIR = "audio"
VALIDATED_SUBDIR = "validated"
BASELINE_PREFIX = "baseline_"


def _copy_or_link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "link":
        try:
            os.link(src, dst)
        except OSError:
            os.symlink(src, dst)
    else:
        raise ValueError(f"modo desconhecido: {mode!r} (use 'copy' ou 'link')")


def _map_ground_truth(baseline: dict, item_id: str) -> dict:
    return {
        "item_id": item_id,
        "video_file": "video.mp4",
        "method": "ground_truth",
        "segments": [
            {
                "start_time": entry["start_time"],
                "end_time": entry["end_time"],
                "duration": entry["duration"],
                "file": entry["file"],
            }
            for entry in baseline["audio_list"]
        ],
    }


def _discover_slugs(source: Path, only: list[str] | None) -> list[str]:
    validated_dir = source / VALIDATED_SUBDIR
    if not validated_dir.is_dir():
        raise FileNotFoundError(f"pasta de ground truth não encontrada: {validated_dir}")

    slugs = sorted(
        p.stem.removeprefix(BASELINE_PREFIX)
        for p in validated_dir.glob(f"{BASELINE_PREFIX}*.json")
    )
    if only is not None:
        slugs = [s for s in slugs if s in only]
    return slugs


def import_vmdb(
    source: str | Path,
    dest: str | Path,
    mode: str = "link",
    slugs: list[str] | None = None,
) -> list[str]:
    """
    Importa os items do dataset vmdb que têm ground truth validado.

    Devolve a lista de item_ids importados.
    """
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"dataset de origem não encontrado: {src}")

    dst_items = Path(dest) / "items"
    imported: list[str] = []

    for slug in _discover_slugs(src, slugs):
        video_dir = src / VIDEO_SUBDIR / slug
        audio_dir = src / AUDIO_SUBDIR / slug
        baseline_path = src / VALIDATED_SUBDIR / f"{BASELINE_PREFIX}{slug}.json"

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))[0]
        video_src = video_dir / baseline["video_file"]
        if not video_src.exists() or not audio_dir.is_dir():
            print(f"[SKIP] {slug}: vídeo ou referências não encontrados")
            continue

        item_dir = dst_items / slug
        _copy_or_link(video_src, item_dir / "video.mp4", mode)

        for audio_file in sorted(audio_dir.glob("*.mp3")):
            _copy_or_link(audio_file, item_dir / "references" / audio_file.name, mode)

        ground_truth = _map_ground_truth(baseline, item_id=slug)
        (item_dir / "ground_truth.json").write_text(
            json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        imported.append(slug)

    return imported
