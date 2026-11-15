"""Geração das tabelas de resultados do README a partir de `results/*.json`.

As três tabelas (segmentação, identificação, pipeline) ficam entre marcadores HTML no
README; `update_readme_tables` regrava só o que está entre eles, sem tocar no
resto do arquivo. Ver `mirbench update-readme` / `mirbench bench-all`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DEFAULT_RESULTS_DIR = "results"

SEGMENTATION_START = "<!-- mirbench:results:segmentation -->"
SEGMENTATION_END = "<!-- /mirbench:results:segmentation -->"
IDENTIFICATION_START = "<!-- mirbench:results:identification -->"
IDENTIFICATION_END = "<!-- /mirbench:results:identification -->"
PIPELINE_START = "<!-- mirbench:results:pipeline -->"
PIPELINE_END = "<!-- /mirbench:results:pipeline -->"

SEGMENTATION_WINDOWS = ("0.5s", "3.0s")


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "-"


def _load_results(results_dir: Path, prefix: str) -> list[dict]:
    entries = []
    for path in sorted(results_dir.glob(f"{prefix}_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        entries.append(data)
    return entries


def build_segmentation_table(results_dir: str | Path) -> str:
    """Tabela markdown de P/R/F1@0.5s e @3s por método, uma linha por
    `results/bench_segmentation_<método>.json`, ordenada por F1@3s decrescente."""
    entries = _load_results(Path(results_dir), "bench_segmentation")
    if not entries:
        return "_Nenhum resultado de segmentação encontrado em `results/`._"

    rows = []
    for data in entries:
        mean = data.get("mean", {})
        m05 = mean.get(SEGMENTATION_WINDOWS[0], {})
        m3 = mean.get(SEGMENTATION_WINDOWS[1], {})
        rows.append((
            data.get("method", "?"),
            m05.get("precision"), m05.get("recall"), m05.get("f1"),
            m3.get("precision"), m3.get("recall"), m3.get("f1"),
        ))
    rows.sort(key=lambda r: r[6] if r[6] is not None else -1.0, reverse=True)

    lines = [
        "| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |",
        "|---|---|---|---|---|---|---|",
    ]
    for method, p05, r05, f05, p3, r3, f3 in rows:
        lines.append(
            f"| `{method}` | {_fmt(p05)} | {_fmt(r05)} | {_fmt(f05)} | "
            f"{_fmt(p3)} | {_fmt(r3)} | {_fmt(f3)} |"
        )
    return "\n".join(lines)


def build_identification_table(results_dir: str | Path) -> str:
    """Tabela markdown de `segment_accuracy` por método, uma linha por
    `results/bench_identification_<método>.json`, ordenada por acurácia decrescente.
    Inclui coluna "Sep. fontes" quando algum resultado usa source_separation != "none"."""
    entries = _load_results(Path(results_dir), "bench_identification")
    if not entries:
        return "_Nenhum resultado de identificação encontrado em `results/`._"

    rows = [
        (
            data.get("method", "?"),
            data.get("source_separation", "none"),
            data.get("mean_segment_accuracy"),
        )
        for data in entries
    ]
    rows.sort(key=lambda r: r[2] if r[2] is not None else -1.0, reverse=True)

    has_sep = any(sep != "none" for _, sep, _ in rows)
    if has_sep:
        lines = ["| Método | Sep. fontes | segment_accuracy |", "|---|---|---|"]
        for method, sep, acc in rows:
            sep_label = f"`{sep}`" if sep != "none" else "—"
            lines.append(f"| `{method}` | {sep_label} | {_fmt(acc)} |")
    else:
        lines = ["| Método | segment_accuracy |", "|---|---|"]
        for method, _, acc in rows:
            lines.append(f"| `{method}` | {_fmt(acc)} |")
    return "\n".join(lines)


def build_pipeline_table(results_dir: str | Path) -> str:
    """Tabelas markdown do pipeline, a partir de `results/bench_pipeline_<seg>_<id>*.json`.

    Resultados de `frame_accuracy` (métrica padrão) e de `majority_vote_accuracy`
    ficam em tabelas separadas — são métricas diferentes e não se comparam —,
    cada uma ordenada pela pontuação decrescente. A tabela de majority traz a
    cobertura (fração de trechos respondidos) e o limiar `min_confidence`
    usado (`—` = sem abstenção)."""
    entries = _load_results(Path(results_dir), "bench_pipeline")
    if not entries:
        return "_Nenhum resultado de pipeline encontrado em `results/`._"

    frame = [d for d in entries if d.get("metric", "frame") not in ("majority", "selective")]
    majority = [d for d in entries if d.get("metric") == "majority"]
    selective = [d for d in entries if d.get("metric") == "selective"]

    parts = []
    if frame:
        parts.append(_pipeline_frame_table(frame))
    if majority:
        parts.append(_pipeline_majority_table(majority))
    if selective:
        parts.append(_pipeline_selective_table(selective))
    return "\n\n".join(parts)


def _pipeline_selective_table(entries: list[dict]) -> str:
    rows = [
        (
            d.get("seg_method", "?"), d.get("id_method", "?"), d.get("source_separation", "none"),
            d.get("min_confidence"), d.get("mean_selective_accuracy"), d.get("mean_loss_rate"),
            d.get("mean_confidence"), d.get("mean_frame_accuracy"),
        )
        for d in entries
    ]
    rows.sort(key=lambda r: (r[4] if r[4] is not None else -1.0), reverse=True)
    lines = [
        "**selective_accuracy** (grade de 1 s só sobre o tempo que passou pelo filtro de confiança; "
        "`perda` = fração do tempo descartada; `confiança` = confidence média do que ficou; "
        "`frame_accuracy` = a métrica padrão com o descarte; `limiar` = `min_confidence`, "
        "`—` = sem descarte)",
        "",
        "| Segmentador | Identificador | Sep. fontes | limiar | selective_accuracy | perda | confiança | frame_accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for seg, idn, sep, thr, acc, loss, conf, fa in rows:
        thr_label = "—" if thr is None else f"{thr:g}"
        lines.append(
            f"| `{seg}` | `{idn}` | {_sep_label(sep)} | {thr_label} | {_fmt(acc)} | {_fmt(loss)} | "
            f"{_fmt(conf)} | {_fmt(fa)} |"
        )
    return "\n".join(lines)


def _sep_label(sep: str) -> str:
    return sep if sep != "none" else "-"


def _pipeline_frame_table(entries: list[dict]) -> str:
    rows = [
        (
            d.get("seg_method", "?"), d.get("id_method", "?"),
            d.get("source_separation", "none"), d.get("mean_frame_accuracy"),
        )
        for d in entries
    ]
    rows.sort(key=lambda r: r[3] if r[3] is not None else -1.0, reverse=True)
    lines = ["| Segmentador | Identificador | Sep. fontes | frame_accuracy |", "|---|---|---|---|"]
    for seg, idn, sep, fa in rows:
        lines.append(f"| `{seg}` | `{idn}` | {_sep_label(sep)} | {_fmt(fa)} |")
    return "\n".join(lines)


def _pipeline_majority_table(entries: list[dict]) -> str:
    rows = [
        (
            d.get("seg_method", "?"), d.get("id_method", "?"),
            d.get("source_separation", "none"), d.get("min_confidence"),
            d.get("mean_majority_vote_accuracy"), d.get("mean_coverage"),
        )
        for d in entries
    ]
    rows.sort(key=lambda r: r[4] if r[4] is not None else -1.0, reverse=True)
    lines = [
        "**majority_vote_accuracy** (por trecho previsto; `cobertura` = fração de trechos "
        "respondidos; `limiar` = `min_confidence`, `—` = sem abstenção)",
        "",
        "| Segmentador | Identificador | Sep. fontes | limiar | majority_vote_accuracy | cobertura |",
        "|---|---|---|---|---|---|",
    ]
    for seg, idn, sep, thr, acc, cov in rows:
        thr_label = "—" if thr is None else f"{thr:g}"
        lines.append(
            f"| `{seg}` | `{idn}` | {_sep_label(sep)} | {thr_label} | {_fmt(acc)} | {_fmt(cov)} |"
        )
    return "\n".join(lines)


def _replace_between_markers(text: str, start: str, end: str, new_content: str) -> str:
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"marcador não encontrado no README: {start} ... {end}")
    return pattern.sub(f"{start}\n{new_content}\n{end}", text, count=1)


def update_readme_tables(
    readme_path: str | Path,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> None:
    """Regrava só o conteúdo entre os marcadores de resultados no README, a
    partir dos arquivos em `results_dir`. O resto do arquivo fica intocado."""
    path = Path(readme_path)
    text = path.read_text(encoding="utf-8")

    text = _replace_between_markers(
        text, SEGMENTATION_START, SEGMENTATION_END, build_segmentation_table(results_dir),
    )
    text = _replace_between_markers(
        text, IDENTIFICATION_START, IDENTIFICATION_END, build_identification_table(results_dir),
    )
    if PIPELINE_START in text:
        text = _replace_between_markers(
            text, PIPELINE_START, PIPELINE_END, build_pipeline_table(results_dir),
        )

    path.write_text(text, encoding="utf-8")
