"""Avaliação da ablação: F1 de fronteiras, quebra por tipo de troca, teto do pipeline,
validação deixando um item de fora e bootstrap pareado.

Reusa as funções do próprio `mirbench` (mesma convenção de fronteiras e de rótulos do
benchmark) para os números baterem com os do README.
"""

from __future__ import annotations

import numpy as np

from mirbench.benchmark.pipeline import frame_accuracy, frame_labels, majority_gt_label
from mirbench.benchmark.segmentation import boundary_scores
from mirbench.schemas import Segment

WINDOWS = (0.5, 1.0, 3.0, 10.0)
DIRECT_GAP_SEC = 1.0  # folga máxima entre dois trechos de GT para a troca contar como "direta"


def to_segments(pairs: list[tuple[float, float]]) -> list[Segment]:
    return [Segment(start_time=s, end_time=e) for s, e in pairs if e > s]


def item_scores(
    gt_pairs: list[tuple[float, float]],
    pred_pairs: list[tuple[float, float]],
    limit: float,
    windows: tuple[float, ...] = WINDOWS,
) -> dict[str, dict[str, float]]:
    """P/R/F1 por tolerância, `{"0.5s": {"precision", "recall", "f1"}, ...}`."""
    return boundary_scores(to_segments(gt_pairs), to_segments(pred_pairs), windows, limit=limit)


def _clip(pairs: list[tuple[float, float]], limit: float) -> list[tuple[float, float]]:
    clipped = [(max(0.0, min(s, limit)), max(0.0, min(e, limit))) for s, e in pairs]
    return sorted((s, e) for s, e in clipped if e > s)


def boundary_points(pairs: list[tuple[float, float]], limit: float) -> np.ndarray:
    """Início e fim de cada trecho, recortados em [0, limit] (convenção do mir_eval)."""
    pts = {t for s, e in _clip(pairs, limit) for t in (s, e)}
    return np.array(sorted(pts))


def gt_boundary_types(gt_pairs: list[tuple[float, float]], limit: float) -> list[tuple[float, str]]:
    """Cada fronteira do GT como `(tempo, "direto" | "silencio")`.

    "direto": a folga até o trecho vizinho é <= DIRECT_GAP_SEC (troca de música sem pausa).
    Fronteiras no mesmo tempo (fim de um trecho = início do próximo) contam uma vez.
    """
    gts = _clip(gt_pairs, limit)
    out: list[tuple[float, str]] = []
    for i, (s, e) in enumerate(gts):
        prev_gap = s - gts[i - 1][1] if i > 0 else None
        next_gap = gts[i + 1][0] - e if i + 1 < len(gts) else None
        out.append((s, "direto" if prev_gap is not None and prev_gap <= DIRECT_GAP_SEC else "silencio"))
        out.append((e, "direto" if next_gap is not None and next_gap <= DIRECT_GAP_SEC else "silencio"))
    out.sort()
    deduped: list[tuple[float, str]] = []
    for t, kind in out:
        if deduped and abs(t - deduped[-1][0]) < 1e-6:
            continue
        deduped.append((t, kind))
    return deduped


def type_hits(
    gt_pairs: list[tuple[float, float]],
    pred_pairs: list[tuple[float, float]],
    limit: float,
    tol: float = 3.0,
) -> dict[str, tuple[int, int]]:
    """`{"direto": (n_fronteiras, n_acertos), "silencio": (...)}`: acerto = fronteira prevista a <= tol."""
    est = boundary_points(pred_pairs, limit)
    result = {"direto": [0, 0], "silencio": [0, 0]}
    for t, kind in gt_boundary_types(gt_pairs, limit):
        result[kind][0] += 1
        if len(est) and float(np.min(np.abs(est - t))) <= tol:
            result[kind][1] += 1
    return {k: (v[0], v[1]) for k, v in result.items()}


def oracle_ceiling(
    gt_triples: list[tuple[float, float, str]],
    pred_pairs: list[tuple[float, float]],
    limit: float,
) -> float:
    """`frame_accuracy` (grade de 1 s) se cada trecho previsto recebesse o rótulo de GT majoritário."""
    pred_triples = [(s, e, majority_gt_label(gt_triples, s, e)) for s, e in pred_pairs]
    return frame_accuracy(frame_labels(gt_triples, 1.0, limit), frame_labels(pred_triples, 1.0, limit))


def rank_order(m3: np.ndarray, m05: np.ndarray, complexity: np.ndarray, criterion: str = "f1_3") -> np.ndarray:
    """Índices das configurações da melhor para a pior, dadas as médias de F1@3 s (`m3`) e F1@0,5 s (`m05`).

    `criterion="f1_3"`: F1@3 s, depois F1@0,5 s, depois menor `complexity`.
    `criterion="mean"`: média de F1@0,5 s e F1@3 s, depois F1@3 s, depois menor `complexity`.
    As médias são arredondadas (9 casas) antes de comparar: empates reais.
    """
    if criterion not in ("f1_3", "mean"):
        raise ValueError(f"critério desconhecido: {criterion!r} (use 'f1_3' ou 'mean')")
    m3, m05 = np.round(m3, 9), np.round(m05, 9)
    if criterion == "f1_3":
        return np.lexsort((complexity, -m05, -m3))
    return np.lexsort((complexity, -m3, -np.round((m3 + m05) / 2, 9)))


def loio_select(f1_3: np.ndarray, f1_05: np.ndarray, complexity: np.ndarray,
                criterion: str = "f1_3") -> dict[str, np.ndarray]:
    """Validação deixando um item de fora, sobre matrizes `[n_configs, n_items]`.

    Para cada item `i`, escolhe a configuração melhor nos outros itens segundo `rank_order`
    (padrão: maior F1@3 s médio; desempate: maior F1@0,5 s, depois menor `complexity`)
    e devolve o F1 dela no item `i`.
    """
    n_items = f1_3.shape[1]
    chosen = np.empty(n_items, dtype=int)
    for i in range(n_items):
        keep = np.arange(n_items) != i
        chosen[i] = rank_order(f1_3[:, keep].mean(axis=1), f1_05[:, keep].mean(axis=1), complexity, criterion)[0]
    cols = np.arange(n_items)
    return {"chosen": chosen, "f1_3": f1_3[chosen, cols], "f1_05": f1_05[chosen, cols]}


def selection_stability(chosen: np.ndarray) -> float:
    """Fração das rodadas que escolheram a configuração mais frequente."""
    _, counts = np.unique(chosen, return_counts=True)
    return float(counts.max() / len(chosen))


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05,
) -> tuple[float, float, float]:
    """`(média, inferior, superior)` da diferença `a - b` por item, com IC por bootstrap sobre os itens."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (
        float(diff.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )
