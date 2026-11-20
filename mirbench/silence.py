"""Silêncio como uma faixa do catálogo.

Cada item ganha uma referência de silêncio digital (`references/silence.wav`) e o ground truth passa a cobrir todo o tempo
anotado: o que não é música vira um segmento com `file == SILENCE_FILE`. Assim os identificadores podem responder "silêncio"
como respondem qualquer faixa, e o pipeline mede segundo a segundo contra um GT sem lacunas.

- Só se preenche até o fim do último trecho anotado (o limite de avaliação do item não muda).
- Lacunas menores que `MIN_GAP_SEC` ficam sem segmento: são curtas demais para virar consulta, e `frame_labels` já dá a elas
  o rótulo de silêncio (`pipeline.NO_MUSIC == SILENCE_FILE`), então a nota é a mesma.
- O GT original é guardado em `ground_truth.no_silence.json` na primeira execução. Rodar de novo é idempotente: os segmentos de
  silêncio antigos são descartados e recalculados.

    python -m mirbench.silence --dataset D [--seconds 60] [--min-gap 1.0] [--dry-run]

Desde 18/11/2026 o dataset está no estado contrário (`--remove`): o GT só tem música e o tempo não anotado fica sem classe. A
pontuação não mudou com isso, porque `pipeline.frame_labels` já rotula como `SILENCE_FILE` o tempo que o GT não cobre.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

from mirbench.audio import write_wav
from mirbench.dataset import Item, load_dataset
from mirbench.schemas import IdentificationResult, LabeledSegment

SILENCE_FILE = "silence.wav"
SILENCE_SEC = 60.0
SILENCE_SR = 44100
MIN_GAP_SEC = 1.0
BACKUP_NAME = "ground_truth.no_silence.json"


def silence_gaps(segments: list[tuple[float, float]], min_gap: float = MIN_GAP_SEC) -> list[tuple[float, float]]:
    """Intervalos de `[0, fim do último trecho]` que nenhum trecho cobre, com ao menos `min_gap` segundos.

    Trechos sobrepostos entre si contam como uma cobertura só (a união).
    """
    gaps: list[tuple[float, float]] = []
    pos = 0.0
    for start, end in sorted(segments):
        if start - pos >= min_gap - 1e-9:
            gaps.append((round(pos, 3), round(start, 3)))
        pos = max(pos, end)
    return gaps


def fill_ground_truth(result: IdentificationResult, min_gap: float = MIN_GAP_SEC) -> IdentificationResult:
    """Cópia de `result` com um segmento `SILENCE_FILE` em cada lacuna; segmentos de silêncio anteriores são refeitos."""
    music = [s for s in result.segments if s.file != SILENCE_FILE]
    silence = [LabeledSegment(start_time=a, end_time=b, file=SILENCE_FILE, confidence=None)
               for a, b in silence_gaps([(s.start_time, s.end_time) for s in music], min_gap)]
    ordered = sorted([*music, *silence], key=lambda s: s.start_time)
    return result.model_copy(update={"segments": ordered})


def strip_silence(result: IdentificationResult) -> IdentificationResult:
    """Cópia de `result` sem os segmentos `SILENCE_FILE`: só a música anotada."""
    return result.model_copy(update={"segments": [s for s in result.segments if s.file != SILENCE_FILE]})


def write_silence_reference(path: str | Path, seconds: float = SILENCE_SEC, sr: int = SILENCE_SR) -> Path:
    """WAV de silêncio digital (amostras zero)."""
    return write_wav(np.zeros(int(round(seconds * sr)), dtype=np.float32), sr, path)


def add_silence_class(item: Item, seconds: float = SILENCE_SEC, min_gap: float = MIN_GAP_SEC, dry_run: bool = False) -> dict:
    """Cria `references/silence.wav` e regrava o GT do item. Devolve um resumo (segmentos e tempo de silêncio)."""
    original = item.ground_truth()
    filled = fill_ground_truth(original, min_gap)
    added = [s for s in filled.segments if s.file == SILENCE_FILE]
    summary = {"item": item.item_id, "silence_segments": len(added), "silence_sec": round(sum(s.duration for s in added), 3),
               "music_segments": len(filled.segments) - len(added)}
    if dry_run:
        return summary
    backup = item.root / BACKUP_NAME
    if not backup.exists():
        shutil.copyfile(item.ground_truth_path, backup)
    write_silence_reference(item.references_dir / SILENCE_FILE, seconds)
    filled.save(item.ground_truth_path)
    return summary


def remove_silence_class(item: Item, drop_reference: bool = False, dry_run: bool = False) -> dict:
    """Volta o GT do item a só música: os segmentos de silêncio saem e o tempo não anotado fica sem classe.

    `ground_truth.no_silence.json`, quando é igual ao GT resultante, era só uma cópia e é apagado. A referência
    `references/silence.wav` fica, a menos que `drop_reference`. Devolve um resumo do que saiu.
    """
    original = item.ground_truth()
    music = strip_silence(original)
    removed = [s for s in original.segments if s.file == SILENCE_FILE]
    summary = {"item": item.item_id, "silence_segments": len(removed), "silence_sec": round(sum(s.duration for s in removed), 3),
               "music_segments": len(music.segments)}
    if dry_run:
        return summary
    if removed:
        music.save(item.ground_truth_path)
    backup = item.root / BACKUP_NAME
    if backup.exists():
        spans = lambda r: [(s.start_time, s.end_time, s.file) for s in r.segments]  # noqa: E731
        if spans(IdentificationResult.load(backup)) == spans(music):
            backup.unlink()
    if drop_reference:
        (item.references_dir / SILENCE_FILE).unlink(missing_ok=True)
        (item.references_dir / ".nmfp_cache" / Path(SILENCE_FILE).with_suffix(".npy").name).unlink(missing_ok=True)   # embedding em cache
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mirbench.silence")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seconds", type=float, default=SILENCE_SEC, help="duração da referência de silêncio")
    parser.add_argument("--min-gap", type=float, default=MIN_GAP_SEC, help="menor lacuna (s) que vira segmento de silêncio")
    parser.add_argument("--remove", action="store_true", help="faz o contrário: tira os segmentos de silêncio do GT")
    parser.add_argument("--drop-reference", action="store_true", help="com --remove, apaga também references/silence.wav")
    parser.add_argument("--dry-run", action="store_true", help="só mostra o que mudaria")
    args = parser.parse_args(argv)
    total_n, total_s = 0, 0.0
    for item in load_dataset(args.dataset):
        if args.remove:
            s = remove_silence_class(item, args.drop_reference, args.dry_run)
        else:
            s = add_silence_class(item, args.seconds, args.min_gap, args.dry_run)
        total_n += s["silence_segments"]
        total_s += s["silence_sec"]
        print(f"{s['item']:42s} música {s['music_segments']:3d}  silêncio {s['silence_segments']:3d} ({s['silence_sec']:8.1f} s)")
    print(f"total: {total_n} segmentos de silêncio, {total_s / 3600:.3f} h" + (" (dry-run, nada gravado)" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
