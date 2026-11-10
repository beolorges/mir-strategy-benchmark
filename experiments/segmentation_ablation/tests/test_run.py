import json

import librosa
import numpy as np
import pytest

from experiments.segmentation_ablation import evaluate as ev
from experiments.segmentation_ablation.features import (
    compute_foote_arrays, compute_gate_arrays, item_features_from_arrays,
)
from experiments.segmentation_ablation.run import (
    ENERGY_ONLY, ItemData, build_report, check_baseline, diagnostics, run_grid,
)
from experiments.segmentation_ablation.variants import BASELINE, SegConfig
from mirbench.audio import SR
from tests.conftest import chord, silence

GT = [(0.0, 20.0, "a"), (20.0, 40.0, "b"), (42.0, 62.0, "c"), (62.0, 82.0, "d")]


@pytest.fixture(scope="module")
def data():
    y = np.concatenate([
        chord([261.63, 329.63, 392.0], 20), chord([369.99, 466.16, 554.37], 20), silence(2),
        chord([440.0, 554.37, 659.25], 20), chord([196.0, 246.94, 293.66], 20),
    ])
    clicks = librosa.clicks(times=np.arange(0.25, len(y) / SR, 0.5), sr=SR, length=len(y), click_duration=0.05)
    y = (y * 0.6 + clicks * 0.4).astype(np.float32)
    feats = item_features_from_arrays({**compute_gate_arrays(y, SR), "effective_limit": np.array(0.0)},
                                      compute_foote_arrays(y, SR))
    pairs = [(s, e) for s, e, _ in GT]
    return [ItemData(f"item{i}", feats, 82.0, pairs, GT) for i in range(4)]


CONFIGS = [ENERGY_ONLY, BASELINE, SegConfig(taper="gauss"), SegConfig(gate="G1"), SegConfig(kernel="16")]


def test_run_grid_shapes_and_ranges(data):
    res = run_grid(data, CONFIGS)
    assert res["f1_3"].shape == (len(CONFIGS), len(data))
    assert ((res["f1_3"] >= 0) & (res["f1_3"] <= 1)).all()
    assert (res["n_segments"] >= 1).all()
    # o Foote acrescenta cortes aos 20 s e 40 s que o gate sozinho não vê
    assert res["f1_3"][1].mean() > res["f1_3"][0].mean()


def test_run_grid_releases_the_similarity_matrices_after_each_item(data):
    run_grid(data, CONFIGS)
    assert all(not d.feats._similarity for d in data)       # ~72 MB por matriz: não acumular entre itens


def test_diagnostics_split_direct_and_silence_boundaries(data):
    g = diagnostics(data, BASELINE)
    assert g["direto_n"] == 4 * 2 and g["silencio_n"] == 4 * 4   # por item: 20 s e 62 s diretas; 0, 40, 42, 82 com pausa
    assert 0 <= g["teto"] <= 1 and g["trechos"] >= 4


def test_check_baseline_passes_against_its_own_numbers_and_flags_a_mismatch(data, tmp_path):
    def published(cfg):
        items = {}
        for d in data:
            pred = d.feats.segment(cfg)
            scores = ev.item_scores(d.gt_pairs, pred, d.limit, windows=(0.5, 3.0))
            items[d.item_id] = {"pred_segments": len(pred), "windows": scores}
        return {"items": items}

    (tmp_path / "bench_segmentation_energy.json").write_text(json.dumps(published(ENERGY_ONLY)))
    (tmp_path / "bench_segmentation_self_similarity.json").write_text(json.dumps(published(BASELINE)))
    assert check_baseline(data, results_dir=tmp_path) == []

    broken = published(BASELINE)
    broken["items"]["item0"]["pred_segments"] += 1
    (tmp_path / "bench_segmentation_self_similarity.json").write_text(json.dumps(broken))
    problems = check_baseline(data, results_dir=tmp_path)
    assert len(problems) == 1 and "item0" in problems[0]


def test_check_baseline_gate_only_skips_foote(data, tmp_path):
    items = {d.item_id: {"pred_segments": len(d.feats.segment(ENERGY_ONLY)),
                         "windows": ev.item_scores(d.gt_pairs, d.feats.segment(ENERGY_ONLY), d.limit, windows=(0.5, 3.0))}
             for d in data}
    (tmp_path / "bench_segmentation_energy.json").write_text(json.dumps({"items": items}))
    assert check_baseline(data, results_dir=tmp_path, include_foote=False) == []


def test_build_report_has_every_section_and_a_verdict(data):
    res = run_grid(data, CONFIGS)
    report = build_report(data, CONFIGS, res)
    for heading in ("Referências", "Validação deixando um item de fora", "Contra as referências",
                    "Uma peça por vez", "Diagnóstico por tipo de fronteira", "Decomposição por tolerância",
                    "Veredito"):
        assert heading in report
    assert "taper" in report and "kernel" in report
    report.encode("cp1252")        # o console do Windows imprime em cp1252: nada fora dele no relatório
