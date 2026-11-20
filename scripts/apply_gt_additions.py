"""Acrescenta ao GT os segmentos de música listados em um arquivo de `docs/gt_revision/` e, se o GT do item tem segmentos de silêncio, refaz o silêncio.

    python scripts/apply_gt_additions.py --dataset D --additions docs/gt_revision/selfsim-gaps-2026-11-18.json [--dry-run]

O arquivo pode ter `additions` (trecho em lacuna do GT: não pode pisar em música anotada) e `replacements` (trecho que passa a ser
uma faixa, sobrescrevendo o que o GT tinha ali; os segmentos cruzados são recortados). A faixa precisa existir em `references/` e
uma sobra de música com menos de 1 s junto à borda de um recorte é absorvida pelo trecho novo e um vizinho da mesma faixa encostado
(até 0,05 s) é juntado a ele, para não criar fronteira no meio de uma música (o log mostra os dois casos);
qualquer erro aborta sem gravar nada. Antes de gravar, guarda `ground_truth.pre_<tag>.json` e `ground_truth.no_silence.pre_<tag>.json`
(`<tag>` é o nome do arquivo de adições sem a extensão). Rodar de novo com as mesmas adições é idempotente.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from mirbench.dataset import load_dataset
from mirbench.schemas import IdentificationResult, LabeledSegment
from mirbench.silence import BACKUP_NAME, SILENCE_FILE, fill_ground_truth


def overlaps_music(result: IdentificationResult, start: float, end: float) -> list[LabeledSegment]:
    return [s for s in result.segments if s.file != SILENCE_FILE and min(end, s.end_time) - max(start, s.start_time) > 1e-6]


def with_additions(result: IdentificationResult, additions: list[dict]) -> IdentificationResult:
    """Cópia de `result` (só música) com as adições; adição já presente (mesmos limites e faixa) é ignorada."""
    segments = [s for s in result.segments if s.file != SILENCE_FILE]
    for a in additions:
        if any(s.file == a["file"] and abs(s.start_time - a["start"]) < 1e-3 and abs(s.end_time - a["end"]) < 1e-3 for s in segments):
            continue
        clash = overlaps_music(result.model_copy(update={"segments": segments}), a["start"], a["end"])
        if clash:
            raise ValueError(f"{a['id']}: {a['item']} {a['start']}-{a['end']} já tem música anotada ({clash[0].file} "
                             f"{clash[0].start_time}-{clash[0].end_time})")
        segments.append(LabeledSegment(start_time=a["start"], end_time=a["end"], file=a["file"], confidence=None))
    return result.model_copy(update={"segments": sorted(segments, key=lambda s: s.start_time)})


MIN_PIECE_SEC = 1.0
JOIN_TOL_SEC = 0.05


def with_replacements(result: IdentificationResult, replacements: list[dict]) -> tuple[IdentificationResult, list[str]]:
    """Cópia de `result` (só música) em que cada `[start, end]` passa a ser um único segmento da faixa pedida.

    O que o GT tinha ali é sobrescrito: os segmentos que cruzam o trecho são recortados (ficam as sobras fora dele) e os que caem
    inteiros dentro dele somem. Devolve também uma linha por substituição com o que foi trocado, para o registro.
    """
    segments = [s for s in result.segments if s.file != SILENCE_FILE]
    log: list[str] = []
    for r in replacements:
        kept: list[LabeledSegment] = []
        replaced: list[str] = []
        start, end = r["start"], r["end"]
        for s in segments:
            if min(r["end"], s.end_time) - max(r["start"], s.start_time) <= 1e-6:
                kept.append(s)
                continue
            replaced.append(f"{s.file} {max(s.start_time, r['start']):.1f}-{min(s.end_time, r['end']):.1f}")
            # sobra de menos de 1 s junto à borda: é absorvida pelo trecho novo em vez de virar um segmento minúsculo
            if s.start_time < r["start"] - 1e-6:
                if r["start"] - s.start_time < MIN_PIECE_SEC:
                    start = min(start, s.start_time)
                else:
                    kept.append(LabeledSegment(start_time=s.start_time, end_time=r["start"], file=s.file, confidence=s.confidence))
            if s.end_time > r["end"] + 1e-6:
                if s.end_time - r["end"] < MIN_PIECE_SEC:
                    end = max(end, s.end_time)
                else:
                    kept.append(LabeledSegment(start_time=r["end"], end_time=s.end_time, file=s.file, confidence=s.confidence))
        # vizinho da mesma faixa encostado no trecho novo: é a mesma música, então vira um segmento só (sem fronteira falsa no meio)
        joined: list[str] = []
        for s in [s for s in kept if s.file == r["file"]]:
            if abs(s.end_time - start) < JOIN_TOL_SEC:
                start = s.start_time
            elif abs(s.start_time - end) < JOIN_TOL_SEC:
                end = s.end_time
            else:
                continue
            kept.remove(s)
            joined.append(f"{s.start_time:.1f}-{s.end_time:.1f}")
        kept.append(LabeledSegment(start_time=start, end_time=end, file=r["file"], confidence=None))
        segments = kept
        widened = f", limites ajustados para {start}-{end}" if (start, end) != (r["start"], r["end"]) else ""
        merged = f", juntado com {', '.join(joined)}" if joined else ""
        log.append(f"{r['id']}: {r['item']} {r['start']}-{r['end']} -> {r['file']} (antes: {', '.join(replaced) or 'lacuna'}{widened}{merged})")
    return result.model_copy(update={"segments": sorted(segments, key=lambda s: s.start_time)}), log


def short_pieces(result: IdentificationResult, limit: float = 1.0) -> list[LabeledSegment]:
    """Segmentos de música com menos de `limit` segundos (sobras de recortes, que viram consultas inúteis)."""
    return [s for s in result.segments if s.file != SILENCE_FILE and s.end_time - s.start_time < limit]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/apply_gt_additions.py")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--additions", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.additions).read_text(encoding="utf-8"))
    tag = Path(args.additions).stem
    adds_by_item: dict[str, list[dict]] = {}
    reps_by_item: dict[str, list[dict]] = {}
    for a in spec.get("additions", []):
        adds_by_item.setdefault(a["item"], []).append(a)
    for r in spec.get("replacements", []):
        reps_by_item.setdefault(r["item"], []).append(r)
    items = {i.item_id: i for i in load_dataset(args.dataset)}
    unknown = sorted((set(adds_by_item) | set(reps_by_item)) - set(items))
    if unknown:
        raise SystemExit(f"itens que não existem no dataset: {unknown}")
    plans, log = [], []
    for name in sorted(set(adds_by_item) | set(reps_by_item)):
        item = items[name]
        adds, reps = adds_by_item.get(name, []), reps_by_item.get(name, [])
        for a in [*adds, *reps]:
            if not (item.references_dir / a["file"]).exists():
                raise SystemExit(f"{a['id']}: faixa {a['file']} não existe em {item.references_dir}")
        music_only = with_additions(item.ground_truth(), adds)
        music_only, item_log = with_replacements(music_only, reps)
        log += item_log
        slivers = short_pieces(music_only)
        if slivers:
            raise SystemExit(f"{name}: sobras de música com menos de 1 s depois do recorte: "
                             f"{[(s.file, s.start_time, s.end_time) for s in slivers]}")
        had_silence = any(x.file == SILENCE_FILE for x in item.ground_truth().segments)
        plans.append((item, music_only, fill_ground_truth(music_only) if had_silence else music_only))
    for line in log:
        print(line)
    for item, music_only, final in plans:
        print(f"{item.item_id:42s} música {len(music_only.segments):3d}  silêncio {sum(1 for s in final.segments if s.file == SILENCE_FILE):3d}")
    if args.dry_run:
        print("(dry-run, nada gravado)")
        return 0
    for item, music_only, final in plans:
        for src, dst in ((item.ground_truth_path, item.root / f"ground_truth.pre_{tag}.json"),
                         (item.root / BACKUP_NAME, item.root / f"ground_truth.no_silence.pre_{tag}.json")):
            if src.exists() and not dst.exists():
                shutil.copyfile(src, dst)
        if final is not music_only:   # o dataset tem silêncio no GT: a cópia só de música acompanha
            music_only.save(item.root / BACKUP_NAME)
        final.save(item.ground_truth_path)
    print(f"gravado em {len(plans)} itens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
