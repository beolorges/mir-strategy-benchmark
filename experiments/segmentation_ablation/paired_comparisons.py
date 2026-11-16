"""Diferenças pareadas entre métodos, por item, com IC 95% por bootstrap sobre os itens.

Lê os valores por item de `results/bench_*.json` (nada é recalculado a partir do áudio) e gera a tabela
`mirbench:paper:paired` de `docs/results.md` (via `paper_tables`). Cada linha é `A - B` na mesma métrica, nos mesmos itens:

- F1@3 s: `results/bench_segmentation_<método>.json`, `items[<item>].windows["3.0s"].f1`.
- `segment_accuracy`: `results/bench_identification_<método>.json` (sem separação de fontes), `items[<item>].segment_accuracy`.
- `frame_accuracy`: `results/bench_pipeline_<seg>_<id>.json`, `items[<item>].frame_accuracy`.
- `majority_vote_accuracy`: `results/bench_pipeline_<seg>_<id>_majority.json` sem `--min-confidence`.
- `A*_C` (teto): `experiments/segmentation_ablation/results/ceiling_table.json`, `<segmentador>.<item>.a_track`.

IC: `evaluate.paired_bootstrap_ci` (10.000 reamostragens dos itens, semente 0). "a favor / contra": itens em que A é maior / menor
que B (empates, com diferença menor que 1e-9, não contam).

    python -m experiments.segmentation_ablation.paper_tables --readme docs/results.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.segmentation_ablation.evaluate import paired_bootstrap_ci

TIE = 1e-9
EXP_RESULTS = Path(__file__).resolve().parent / "results"

# (métrica, tipo, contexto, A, B). `contexto` é o segmentador ou o identificador fixo da comparação; vazio quando não há.
COMPARISONS: tuple[tuple[str, str, str, str, str], ...] = (
    ("F1@3 s", "seg", "", "energy", "fixed_grid"),
    ("F1@3 s", "seg", "", "self_similarity", "fixed_grid"),
    ("F1@3 s", "seg", "", "energy", "self_similarity"),
    ("F1@3 s", "seg", "", "gated_grid", "fixed_grid"),
    ("A*_C", "ceil", "", "gated_grid", "fixed_grid"),
    ("A*_C", "ceil", "", "gated_grid", "self_similarity"),
    ("A*_C", "ceil", "", "fixed_grid", "self_similarity"),
    ("A*_C", "ceil", "", "fixed_grid", "energy"),
    ("A*_C", "ceil", "", "self_similarity", "energy"),
    ("segment_accuracy", "ident", "", "nmfp", "dejavu_tuned"),
    ("segment_accuracy", "ident", "", "nmfp", "dejavu"),
    ("segment_accuracy", "ident", "", "dejavu_tuned", "dejavu"),
    ("segment_accuracy", "ident", "", "dejavu_tuned", "chroma"),
    ("segment_accuracy", "ident", "", "dejavu", "chroma"),
    ("segment_accuracy", "ident", "", "chroma", "encodec"),
    ("frame_accuracy", "pipe-seg", "nmfp", "gated_grid", "fixed_grid"),
    ("frame_accuracy", "pipe-seg", "nmfp", "gated_grid", "self_similarity"),
    ("frame_accuracy", "pipe-seg", "nmfp", "self_similarity", "fixed_grid"),
    ("frame_accuracy", "pipe-seg", "nmfp", "self_similarity", "energy"),
    ("frame_accuracy", "pipe-seg", "nmfp", "fixed_grid", "energy"),
    ("frame_accuracy", "pipe-seg", "dejavu_tuned", "self_similarity", "fixed_grid"),
    ("frame_accuracy", "pipe-seg", "dejavu_tuned", "self_similarity", "energy"),
    ("frame_accuracy", "pipe-seg", "chroma", "self_similarity", "fixed_grid"),
    ("frame_accuracy", "pipe-seg", "chroma", "self_similarity", "energy"),
    ("frame_accuracy", "pipe-id", "fixed_grid", "nmfp", "dejavu_tuned"),
    ("frame_accuracy", "pipe-id", "self_similarity", "nmfp", "dejavu_tuned"),
    ("frame_accuracy", "pipe-id", "energy", "nmfp", "dejavu_tuned"),
    ("frame_accuracy", "pipe-id", "gated_grid", "nmfp", "dejavu_tuned"),
    ("frame_accuracy", "pipe-id", "gated_grid", "nmfp", "dejavu"),
    ("frame_accuracy", "pipe-id", "gated_grid", "dejavu_tuned", "dejavu"),
    ("frame_accuracy", "pipe-id", "gated_grid", "dejavu_tuned", "encodec"),
    ("frame_accuracy", "pipe-id", "gated_grid", "encodec", "chroma"),
    ("frame_accuracy", "pipe-id", "gated_grid", "encodec", "imagebind"),
    ("frame_accuracy", "pipe-id", "fixed_grid", "nmfp", "chroma"),
    ("frame_accuracy", "pipe-id", "self_similarity", "nmfp", "chroma"),
    ("frame_accuracy", "pipe-id", "energy", "nmfp", "chroma"),
    ("majority_vote_accuracy", "pipe-seg", "nmfp", "self_similarity", "fixed_grid"),
    ("majority_vote_accuracy", "pipe-seg", "nmfp", "fixed_grid", "energy"),
    ("majority_vote_accuracy", "pipe-id", "self_similarity", "nmfp", "dejavu_tuned"),
    ("majority_vote_accuracy", "pipe-id", "fixed_grid", "nmfp", "dejavu_tuned"),
    ("majority_vote_accuracy", "pipe-id", "energy", "nmfp", "dejavu_tuned"),
)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def per_item(results_dir: Path, kind: str, metric: str, seg: str, ident: str, exp_dir: Path | None = None) -> dict[str, float]:
    """Valor por item de uma medida; `{}` quando o arquivo não existe."""
    if metric == "A*_C":
        data = _read((exp_dir or EXP_RESULTS) / "ceiling_table.json")
        return {i: v["a_track"] for i, v in (data or {}).get(seg, {}).items()}
    if metric == "F1@3 s":
        data = _read(results_dir / f"bench_segmentation_{seg}.json")
        return {i: v["windows"]["3.0s"]["f1"] for i, v in (data or {}).get("items", {}).items()}
    if metric == "segment_accuracy":
        data = _read(results_dir / f"bench_identification_{ident}.json")
        if data is None or data.get("source_separation", "none") != "none":
            return {}
        return {i: v["segment_accuracy"] for i, v in data["items"].items()}
    suffix = "_majority" if metric == "majority_vote_accuracy" else ""
    data = _read(results_dir / f"bench_pipeline_{seg}_{ident}{suffix}.json")
    if data is None or data.get("source_separation", "none") != "none" or data.get("min_confidence") is not None:
        return {}
    return {i: v[metric] for i, v in data["items"].items()}


def compute_rows(results_dir: str | Path, exp_dir: str | Path | None = None) -> list[dict]:
    results_dir = Path(results_dir)
    exp_dir = Path(exp_dir) if exp_dir else None
    rows = []
    for metric, kind, context, a, b in COMPARISONS:
        if kind == "pipe-id":
            va, vb = (per_item(results_dir, kind, metric, context, x) for x in (a, b))
            label, shown_context = f"`{a}` − `{b}`", f"sobre `{context}`"
        elif kind == "pipe-seg":
            va, vb = (per_item(results_dir, kind, metric, x, context) for x in (a, b))
            label, shown_context = f"`{a}` − `{b}`", f"com `{context}`"
        elif kind in ("seg", "ceil"):
            va, vb = (per_item(results_dir, kind, metric, x, "", exp_dir) for x in (a, b))
            label, shown_context = f"`{a}` − `{b}`", ""
        else:
            va, vb = (per_item(results_dir, kind, metric, "", x) for x in (a, b))
            label, shown_context = f"`{a}` − `{b}`", ""
        items = sorted(set(va) & set(vb))
        if not items:
            continue
        x, y = np.array([va[i] for i in items]), np.array([vb[i] for i in items])
        mean, lo, hi = paired_bootstrap_ci(x, y)
        d = x - y
        rows.append({"metric": metric, "context": shown_context, "comparison": label, "diff": mean, "lo": lo, "hi": hi,
                     "wins": int((d > TIE).sum()), "losses": int((d < -TIE).sum()), "n": len(items)})
    return rows


def md_paired(rows: list[dict]) -> str:
    def f(v: float) -> str:
        return f"{v:+.3f}".replace(".", ",").replace("-", "−")

    body = [[r["metric"], r["context"] or "—", r["comparison"], f(r["diff"]), f"{f(r['lo'])} a {f(r['hi'])}", f"{r['wins']} / {r['losses']}"]
            for r in rows]
    head = ["Medida", "Contexto", "Comparação (A − B)", "Diferença", "IC 95%", "a favor / contra"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body]
    n = rows[0]["n"] if rows else 0
    return "\n".join(lines) + f"\n\n(Itens por comparação: até {max((r['n'] for r in rows), default=n)}.)"
