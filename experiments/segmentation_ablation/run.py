"""Linha de comando da ablação do segmentador.

    python -m experiments.segmentation_ablation.run cache --dataset D [--parts gate foote] [--items A B] [--mem-cap-gb 9]
    python -m experiments.segmentation_ablation.run check --dataset D [--gate-only]
    python -m experiments.segmentation_ablation.run grid  --dataset D [--round {1,2}]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
from tqdm import tqdm

from experiments.segmentation_ablation import evaluate as ev
from experiments.segmentation_ablation.features import (
    PARTS, build_item_cache, cache_file, load_item_features,
)
from experiments.segmentation_ablation.memcap import apply_memory_cap
from experiments.segmentation_ablation.variants import (
    BASELINE, ItemFeatures, SegConfig, complexity, grid, grid_round2,
)
from mirbench.dataset import load_dataset

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_CACHE = HERE / ".feature_cache"
DEFAULT_RESULTS = HERE / "results"
ENERGY_ONLY = SegConfig(kernel="off")
PUBLISHED = (  # (nome, configuração equivalente, resultado publicado, usa Foote?)
    ("energy", ENERGY_ONLY, "bench_segmentation_energy.json", False),
    ("self_similarity", BASELINE, "bench_segmentation_self_similarity.json", True),
)


class ItemData:
    """Tudo o que a avaliação precisa de um item."""

    def __init__(self, item_id: str, feats: ItemFeatures, limit: float,
                 gt_pairs: list[tuple[float, float]], gt_triples: list[tuple[float, float, str]]):
        self.item_id, self.feats, self.limit = item_id, feats, limit
        self.gt_pairs, self.gt_triples = gt_pairs, gt_triples


def load_item_data(dataset: str | Path, cache_dir: str | Path, need_foote: bool = True,
                   item_ids: list[str] | None = None) -> list[ItemData]:
    data = []
    for item in load_dataset(dataset, item_ids=item_ids):
        feats, limit = load_item_features(cache_dir, item.item_id, need_foote=need_foote)
        gt = item.ground_truth().segments
        data.append(ItemData(
            item.item_id, feats, limit,
            [(s.start_time, s.end_time) for s in gt],
            [(s.start_time, s.end_time, s.file) for s in gt],
        ))
    return data


def run_grid(data: list[ItemData], configs: list[SegConfig], show_progress: bool = False) -> dict[str, np.ndarray]:
    """F1@0,5 s, F1@3 s e nº de trechos de cada configuração em cada item: matrizes `[n_configs, n_itens]`."""
    shape = (len(configs), len(data))
    f1_05, f1_3, n_seg = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=int)
    for j, d in enumerate(tqdm(data, disable=not show_progress, desc="itens")):
        for i, cfg in enumerate(configs):
            pred = d.feats.segment(cfg)
            scores = ev.item_scores(d.gt_pairs, pred, d.limit, windows=(0.5, 3.0))
            f1_05[i, j], f1_3[i, j], n_seg[i, j] = scores["0.5s"]["f1"], scores["3.0s"]["f1"], len(pred)
        d.feats.clear_similarity()
    return {"f1_05": f1_05, "f1_3": f1_3, "n_segments": n_seg}


def check_baseline(data: list[ItemData], results_dir: str | Path = REPO / "results",
                   include_foote: bool = True, tol: float = 2e-4) -> list[str]:
    """Compara a configuração-baseline com os resultados publicados, item a item. Lista de divergências."""
    if not data:
        return ["data vazio: nenhum item para comparar com o publicado"]
    problems: list[str] = []
    for name, cfg, filename, uses_foote in PUBLISHED:
        if uses_foote and not include_foote:
            continue
        published = json.loads((Path(results_dir) / filename).read_text(encoding="utf-8"))["items"]
        for item_id in sorted({d.item_id for d in data} - set(published)):
            problems.append(f"{name}: item {item_id} ausente no publicado")
        for item_id in sorted(set(published) - {d.item_id for d in data}):
            problems.append(f"{name}: item {item_id} ausente em data")
        for d in data:
            if d.item_id not in published:
                continue
            pred = d.feats.segment(cfg)
            scores = ev.item_scores(d.gt_pairs, pred, d.limit, windows=(0.5, 3.0))
            ref = published[d.item_id]
            if len(pred) != ref["pred_segments"]:
                problems.append(f"{name}/{d.item_id}: {len(pred)} trechos, publicado {ref['pred_segments']}")
            for window in ("0.5s", "3.0s"):
                got, want = scores[window]["f1"], ref["windows"][window]["f1"]
                if abs(got - want) > tol:
                    problems.append(f"{name}/{d.item_id} F1@{window}: {got:.4f}, publicado {want:.4f}")
            d.feats.clear_similarity()
    return problems


def diagnostics(data: list[ItemData], cfg: SegConfig) -> dict[str, float]:
    """Acerto a <= 3 s por tipo de fronteira (somado nos itens), teto do pipeline e nº de trechos."""
    hits = {"direto": [0, 0], "silencio": [0, 0]}
    ceilings, n_segments = [], 0
    for d in data:
        pred = d.feats.segment(cfg)
        n_segments += len(pred)
        for kind, (n, h) in ev.type_hits(d.gt_pairs, pred, d.limit, tol=3.0).items():
            hits[kind][0] += n
            hits[kind][1] += h
        ceilings.append(ev.oracle_ceiling(d.gt_triples, pred, d.limit))
        d.feats.clear_similarity()
    return {
        "direto_n": hits["direto"][0], "direto_acerto": hits["direto"][1] / max(hits["direto"][0], 1),
        "silencio_n": hits["silencio"][0], "silencio_acerto": hits["silencio"][1] / max(hits["silencio"][0], 1),
        "teto": float(np.mean(ceilings)), "trechos": n_segments,
    }


def tolerance_table(data: list[ItemData], cfg: SegConfig) -> dict[str, tuple[float, float, float]]:
    """`{"0.5s": (precisão, recall, F1), ...}`: média dos itens em cada tolerância de `evaluate.WINDOWS`."""
    rows: dict[str, list[tuple[float, float, float]]] = {f"{w}s": [] for w in ev.WINDOWS}
    for d in data:
        scores = ev.item_scores(d.gt_pairs, d.feats.segment(cfg), d.limit)
        for window, s in scores.items():
            rows[window].append((s["precision"], s["recall"], s["f1"]))
        d.feats.clear_similarity()
    return {w: tuple(float(x) for x in np.mean(v, axis=0)) for w, v in rows.items()}


def _describe(cfg: SegConfig) -> str:
    return " ".join(f"{f.name}={getattr(cfg, f.name)}" for f in fields(cfg))


def verdict(loio_3: np.ndarray, loio_05: np.ndarray, f1_3_energy: np.ndarray,
            f1_05_energy: np.ndarray) -> tuple[bool, tuple[float, float, float]]:
    """Regra pré-declarada: melhoria se o IC 95% de F1@3 s contra `energy` fica acima de zero
    e a média de F1@0,5 s (held-out) não cai abaixo de `energy`. Devolve `(melhoria, (média, inf, sup))`."""
    mean, lo, hi = ev.paired_bootstrap_ci(loio_3, f1_3_energy)
    return bool(lo > 0 and loio_05.mean() >= f1_05_energy.mean()), (mean, lo, hi)


CRITERION_LINES = {
    "f1_3": "Criterio de selecao: F1@3 s",
    "mean": "Criterio de selecao: media de F1@0,5 s e F1@3 s",
}
ROUND2_TITLE = "Relatório da ablação - rodada 2 (EXPLORATORIA)"
ROUND2_NOTES = [
    "Rodada exploratoria: a grade e o criterio de selecao foram escolhidos DEPOIS de ver os resultados da "
    "rodada 1; serve para gerar hipoteses, nao para confirmar.",
    "Selecao item a item pela media de F1@0,5 s e F1@3 s (na rodada 1 era so o F1@3 s).",
]


def build_report(data: list[ItemData], configs: list[SegConfig], res: dict[str, np.ndarray],
                 baseline_check: list[str] | None = None, *, candidate_configs: list[SegConfig] | None = None,
                 criterion: str = "f1_3", title: str = "Relatório da ablação",
                 extra_notes: list[str] | None = None) -> str:
    f1_05, f1_3 = res["f1_05"], res["f1_3"]
    index = {cfg: i for i, cfg in enumerate(configs)}
    e, b = index[ENERGY_ONLY], index[BASELINE]
    if candidate_configs is None:
        candidates = np.array([i for i, c in enumerate(configs) if c != ENERGY_ONLY])
    else:
        allowed = set(candidate_configs)
        candidates = np.array([i for i, c in enumerate(configs) if c in allowed])
    cx = np.array([complexity(configs[i]) for i in candidates])
    sel = ev.loio_select(f1_3[candidates], f1_05[candidates], cx, criterion=criterion)

    lines = [f"# {title}", ""]
    lines += ["## Referências (reprodução do baseline)", "",
              "| Configuração | F1@0,5 s | F1@3 s | trechos |", "|---|---|---|---|"]
    for name, i in (("energy (gate sozinho)", e), ("self_similarity (baseline)", b)):
        lines.append(f"| {name} | {f1_05[i].mean():.3f} | {f1_3[i].mean():.3f} | {int(res['n_segments'][i].sum())} |")
    lines += ["", CRITERION_LINES[criterion]]
    if baseline_check is None:
        lines += ["", "Reprodução do baseline publicado: NÃO VERIFICADA"]
    elif not baseline_check:
        lines += ["", f"Reprodução do baseline publicado: OK ({len(data)} itens)"]
    else:
        lines += ["", f"Reprodução do baseline publicado: DIVERGE ({len(baseline_check)} divergências)"]
        lines += [f"- {p}" for p in baseline_check[:5]]

    lines += ["", "## Validação deixando um item de fora", ""]
    loio_3, loio_05 = sel["f1_3"], sel["f1_05"]
    lines.append(f"F1@3 s = {loio_3.mean():.3f} · F1@0,5 s = {loio_05.mean():.3f} "
                 f"· escolha mais estável em {ev.selection_stability(sel['chosen']):.0%} das rodadas")
    # mesma ordenação e critério da validação (LOIO)
    top = ev.rank_order(f1_3[candidates].mean(axis=1), f1_05[candidates].mean(axis=1), cx, criterion)[:10]
    lines += ["", "Melhores configurações sobre todos os itens (otimista, sem validação):", "",
              "| # | F1@0,5 s | F1@3 s | configuração |", "|---|---|---|---|"]
    for rank, k in enumerate(top, 1):
        i = candidates[k]
        lines.append(f"| {rank} | {f1_05[i].mean():.3f} | {f1_3[i].mean():.3f} | {_describe(configs[i])} |")

    lines += ["", "## Contra as referências (diferença pareada por item, IC 95% por bootstrap)", ""]
    verdict_ok, energy_ci = verdict(loio_3, loio_05, f1_3[e], f1_05[e])
    for name, i in (("energy", e), ("self_similarity", b)):
        mean, lo, hi = energy_ci if name == "energy" else ev.paired_bootstrap_ci(loio_3, f1_3[i])
        lines.append(f"- F1@3 s contra `{name}`: {mean:+.3f} (IC {lo:+.3f} a {hi:+.3f})")
    lines += ["", f"**Veredito (regra da spec): {'MELHORIA' if verdict_ok else 'sem melhoria comprovada'}**"]

    lines += ["", "## Uma peça por vez a partir do baseline", "",
              "| Eixo | Valor | F1@0,5 s | F1@3 s | trechos |", "|---|---|---|---|---|"]
    for f in fields(BASELINE):
        for value in sorted({getattr(c, f.name) for c in configs} - {getattr(BASELINE, f.name)}):
            cfg = replace(BASELINE, **{f.name: value})
            if cfg in index and cfg != ENERGY_ONLY:
                i = index[cfg]
                lines.append(f"| {f.name} | {value} | {f1_05[i].mean():.3f} | {f1_3[i].mean():.3f} "
                             f"| {int(res['n_segments'][i].sum())} |")

    # `Counter.most_common` desempata pela ordem da primeira aparição em `chosen`
    most_chosen = configs[int(candidates[Counter(sel['chosen'].tolist()).most_common(1)[0][0]])]
    best_all = configs[int(candidates[top[0]])]
    lines += ["", "## Diagnóstico por tipo de fronteira (acerto a <= 3 s) e teto do pipeline", "",
              "| Configuração | diretas (n) | acerto | com silêncio (n) | acerto | teto | trechos |",
              "|---|---|---|---|---|---|---|"]
    for name, cfg in (("energy", ENERGY_ONLY), ("baseline", BASELINE),
                      ("escolha mais frequente", most_chosen), ("melhor em todos os itens", best_all)):
        g = diagnostics(data, cfg)
        lines.append(f"| {name} | {g['direto_n']} | {g['direto_acerto']:.0%} | {g['silencio_n']} "
                     f"| {g['silencio_acerto']:.0%} | {g['teto']:.3f} | {g['trechos']} |")
    lines += ["", f"Escolha mais frequente: `{_describe(most_chosen)}`"]

    lines += ["", "## Decomposição por tolerância (precisão / recall / F1, média dos itens)", "",
              "| Configuração | " + " | ".join(f"{w} s" for w in ev.WINDOWS) + " |",
              "|---|" + "---|" * len(ev.WINDOWS)]
    for name, cfg in (("energy", ENERGY_ONLY), ("baseline", BASELINE),
                      ("escolha mais frequente", most_chosen), ("melhor em todos os itens", best_all)):
        table = tolerance_table(data, cfg)
        cells = " | ".join("{:.2f} / {:.2f} / {:.2f}".format(*table[f"{w}s"]) for w in ev.WINDOWS)
        lines.append(f"| {name} | {cells} |")

    lines += ["", "## Notas", "",
              "- Fronteira 'direta' = folga <= 1 s até o trecho vizinho; uma folga entre 0 e 1 s gera duas fronteiras 'diretas'.",
              "- O IC por bootstrap trata as validações item a item como independentes, mas cada escolha "
              "compartilha 18 itens com as outras; o IC é um pouco otimista."]
    lines += [f"- {note}" for note in extra_notes or []]
    return "\n".join(lines) + "\n"


def _cmd_cache(args) -> int:
    if args.mem_cap_gb is not None and not apply_memory_cap(args.mem_cap_gb):
        print("erro: não foi possível aplicar o teto de memória pedido; nada foi calculado", file=sys.stderr)
        return 2
    items = load_dataset(args.dataset, item_ids=args.items)
    for item in tqdm(items, desc="cache"):
        try:
            done = build_item_cache(item, args.cache_dir, tuple(args.parts), force=args.force)
        except MemoryError:
            tqdm.write(f"{item.item_id}: MemoryError (teto de memória estourado); seguindo para o próximo item")
            gc.collect()
            continue
        tqdm.write(f"{item.item_id}: {', '.join(done) if done else 'já em cache'}")
    missing = [f"{i.item_id}.{p}" for i in items for p in args.parts if not cache_file(args.cache_dir, i.item_id, p).exists()]
    if missing:
        print("FALTAM (o processo pode ter estourado a memória):", ", ".join(missing), file=sys.stderr)
        return 1
    return 0


def _cmd_check(args) -> int:
    data = load_item_data(args.dataset, args.cache_dir, need_foote=not args.gate_only)
    problems = check_baseline(data, include_foote=not args.gate_only)
    for line in problems:
        print(line)
    print("baseline reproduzido" if not problems else f"{len(problems)} divergência(s)")
    return 1 if problems else 0


def _cmd_grid(args) -> int:
    data = load_item_data(args.dataset, args.cache_dir)
    baseline_check: list[str] | None = None
    if not args.skip_check:
        baseline_check = check_baseline(data)
        if baseline_check:
            for line in baseline_check:
                print(line)
            print(f"baseline publicado NÃO reproduzido ({len(baseline_check)} divergência(s)); "
                  "a grade não roda (use --skip-check para ignorar)", file=sys.stderr)
            return 1
    if args.round == 2:
        configs = [ENERGY_ONLY, BASELINE] + grid_round2()
        report_kwargs = dict(candidate_configs=grid_round2(), criterion="mean",
                             title=ROUND2_TITLE, extra_notes=list(ROUND2_NOTES))
        results_dir = args.results_dir if args.results_dir is not None else Path(DEFAULT_RESULTS) / "round2"
    else:
        configs = [ENERGY_ONLY] + grid()
        report_kwargs = {}
        results_dir = args.results_dir if args.results_dir is not None else DEFAULT_RESULTS
    res = run_grid(data, configs, show_progress=True)
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "grid.npz", **res)
    (out / "grid_configs.json").write_text(json.dumps([asdict(c) for c in configs], indent=1), encoding="utf-8")
    report = build_report(data, configs, res, baseline_check=baseline_check, **report_kwargs)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


def _positive_finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"número inválido: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"precisa ser finito e > 0, recebido {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # o console do Windows (cp1252) não tem tudo
    parser = argparse.ArgumentParser(prog="segmentation_ablation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("cache", "check", "grid"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True)
        p.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
        if name == "cache":
            p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
            p.add_argument("--items", nargs="+")
            p.add_argument("--mem-cap-gb", type=_positive_finite)
            p.add_argument("--force", action="store_true")
        if name == "check":
            p.add_argument("--gate-only", action="store_true", help="só `energy` (não precisa da parte foote)")
        if name == "grid":
            p.add_argument("--results-dir", default=None,
                           help="padrão: results/ (rodada 1) ou results/round2/ (rodada 2)")
            p.add_argument("--round", type=int, choices=(1, 2), default=1,
                           help="1: grade completa (1.200); 2: rodada exploratória (216, critério pela média)")
            p.add_argument("--skip-check", action="store_true",
                           help="não exige a reprodução do baseline publicado antes da grade")
    args = parser.parse_args(argv)
    return {"cache": _cmd_cache, "check": _cmd_check, "grid": _cmd_grid}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
