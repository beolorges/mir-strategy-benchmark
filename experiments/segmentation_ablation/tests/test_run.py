import json
from types import SimpleNamespace

import librosa
import numpy as np
import pytest

from experiments.segmentation_ablation import evaluate as ev
from experiments.segmentation_ablation import run as run_module
from experiments.segmentation_ablation.features import (
    cache_file, compute_foote_arrays, compute_gate_arrays, item_features_from_arrays, save_arrays,
)
from experiments.segmentation_ablation.run import (
    ENERGY_ONLY, ItemData, build_report, check_baseline, diagnostics, main, run_grid, verdict,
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
    assert "Fronteira 'direta' = folga <= 1 s até o trecho vizinho; uma folga entre 0 e 1 s gera duas fronteiras 'diretas'." in report
    assert ("O IC por bootstrap trata as validações item a item como independentes, mas cada escolha "
            "compartilha 18 itens com as outras; o IC é um pouco otimista.") in report
    report.encode("cp1252")        # o console do Windows imprime em cp1252: nada fora dele no relatório


def test_cache_stops_before_any_work_when_the_memory_cap_cannot_be_applied(monkeypatch, tmp_path):
    monkeypatch.setattr("experiments.segmentation_ablation.run.apply_memory_cap", lambda gb: False)
    cache = tmp_path / "cache"
    rc = main(["cache", "--dataset", str(tmp_path / "nao_existe"), "--cache-dir", str(cache), "--mem-cap-gb", "4"])
    assert rc == 2
    assert not cache.exists()                               # nada foi calculado nem gravado sem o teto


BASE_3 = np.linspace(0.2, 0.6, 20)                           # F1@3 s de energy, 20 itens
BASE_05 = np.linspace(0.3, 0.5, 20)                          # F1@0,5 s de energy, 20 itens


def test_verdict_true_when_ci_is_above_zero_and_held_out_f1_05_is_not_below_energy():
    ok, (mean, lo, hi) = verdict(BASE_3 + 0.1, BASE_05 + 0.02, BASE_3, BASE_05)
    assert ok is True and lo > 0 and mean == pytest.approx(0.1, abs=1e-9)


def test_verdict_false_when_f1_05_held_out_is_below_energy_even_with_a_positive_ci():
    ok, (_, lo, _) = verdict(BASE_3 + 0.1, BASE_05 - 0.02, BASE_3, BASE_05)
    assert lo > 0 and ok is False


def test_verdict_false_when_ci_includes_zero():
    alternating = np.where(np.arange(20) % 2 == 0, 0.1, -0.1)  # média zero, IC cruza zero
    ok, (_, lo, hi) = verdict(BASE_3 + alternating, BASE_05, BASE_3, BASE_05)
    assert lo < 0 < hi and ok is False


def test_verdict_true_at_the_boundary_when_f1_05_means_are_equal():
    ok, (_, lo, _) = verdict(BASE_3 + 0.1, BASE_05.copy(), BASE_3, BASE_05)
    assert lo > 0 and ok is True


def _published_files(data, tmp_path):
    for filename, cfg in (("bench_segmentation_energy.json", ENERGY_ONLY),
                          ("bench_segmentation_self_similarity.json", BASELINE)):
        items = {}
        for d in data:
            pred = d.feats.segment(cfg)
            items[d.item_id] = {"pred_segments": len(pred),
                                "windows": ev.item_scores(d.gt_pairs, pred, d.limit, windows=(0.5, 3.0))}
        (tmp_path / filename).write_text(json.dumps({"items": items}))
        for d in data:
            d.feats.clear_similarity()


def test_check_baseline_with_empty_data_is_a_problem(tmp_path):
    assert check_baseline([], results_dir=tmp_path, include_foote=False)


def test_check_baseline_flags_a_published_item_missing_from_data(data, tmp_path):
    _published_files(data, tmp_path)
    problems = check_baseline(data[:3], results_dir=tmp_path)
    assert any("item3" in p and "ausente em data" in p for p in problems)


def test_check_baseline_flags_a_data_item_missing_from_the_published_json(data, tmp_path):
    _published_files(data[:3], tmp_path)
    problems = check_baseline(data, results_dir=tmp_path)           # não levanta KeyError
    assert any("item3" in p and "ausente no publicado" in p for p in problems)


def _hand_made(best, n_items=4):
    """`configs` e matrizes de F1 feitas à mão: `best` é o índice da configuração melhor."""
    configs = [ENERGY_ONLY, BASELINE, SegConfig(taper="gauss"), SegConfig(gate="G1"), SegConfig(kernel="16")]
    base = np.array([0.2, 0.3, 0.35, 0.3, 0.25])
    f1_3 = np.tile(base[:, None], (1, n_items))
    f1_3[best] = 0.9
    return configs, {"f1_05": f1_3 * 0.5, "f1_3": f1_3, "n_segments": np.full((5, n_items), 5)}


def test_build_report_names_the_known_best_configuration(data):
    configs, res = _hand_made(3)                             # SegConfig(gate="G1") é a melhor, só ela
    report = build_report(data, configs, res)
    assert "Escolha mais frequente: `gate=G1 " in report
    rank1 = next(line for line in report.splitlines() if line.startswith("| 1 |"))
    assert "gate=G1 " in rank1 and "0.900" in rank1
    rank2 = next(line for line in report.splitlines() if line.startswith("| 2 |"))
    assert "gate=G1 " not in rank2


def test_build_report_breaks_ties_by_complexity(data):
    configs, res = _hand_made(1)
    res["f1_3"][2] = 0.9                                     # empata com o baseline (complexidade 0 contra 1)
    res["f1_05"][2] = res["f1_05"][1]
    report = build_report(data, configs, res)
    rank1 = next(line for line in report.splitlines() if line.startswith("| 1 |"))
    assert "taper=none" in rank1


def test_build_report_baseline_check_states(data):
    res = run_grid(data, CONFIGS)
    assert "Reprodução do baseline publicado: NÃO VERIFICADA" in build_report(data, CONFIGS, res)
    ok = build_report(data, CONFIGS, res, baseline_check=[])
    assert f"Reprodução do baseline publicado: OK ({len(data)} itens)" in ok
    bad = build_report(data, CONFIGS, res, baseline_check=["energy/item0: 3 trechos, publicado 4", "outro"])
    assert "Reprodução do baseline publicado: DIVERGE (2 divergências)" in bad
    assert "energy/item0: 3 trechos, publicado 4" in bad
    for report in (ok, bad):
        report.encode("cp1252")


def _grid_stubs(monkeypatch, problems):
    calls = {"run_grid": 0, "baseline_check": []}
    monkeypatch.setattr(run_module, "load_item_data", lambda *a, **k: [])
    monkeypatch.setattr(run_module, "check_baseline", lambda d, **k: problems)

    def fake_grid(data, configs, show_progress=False):
        calls["run_grid"] += 1
        return {"f1_05": np.zeros((1, 1)), "f1_3": np.zeros((1, 1)), "n_segments": np.zeros((1, 1), dtype=int)}

    def fake_report(data, configs, res, baseline_check=None):
        calls["baseline_check"].append(baseline_check)
        return "REPORT\n"

    monkeypatch.setattr(run_module, "run_grid", fake_grid)
    monkeypatch.setattr(run_module, "build_report", fake_report)
    monkeypatch.setattr(run_module, "grid", lambda: [])
    return calls


def test_grid_refuses_when_the_baseline_does_not_reproduce(monkeypatch, tmp_path, capsys):
    calls = _grid_stubs(monkeypatch, ["energy/item0: 3 trechos, publicado 4"])
    rc = main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--results-dir", str(tmp_path / "out")])
    assert rc == 1 and calls["run_grid"] == 0
    assert "energy/item0" in capsys.readouterr().out
    assert not (tmp_path / "out" / "report.md").exists()


def test_grid_skip_check_proceeds_and_marks_the_report_unverified(monkeypatch, tmp_path):
    calls = _grid_stubs(monkeypatch, ["energy/item0: 3 trechos, publicado 4"])
    rc = main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--results-dir", str(tmp_path / "out"),
               "--skip-check"])
    assert rc == 0 and calls["run_grid"] == 1 and calls["baseline_check"] == [None]


def test_grid_passes_a_clean_check_into_the_report(monkeypatch, tmp_path):
    calls = _grid_stubs(monkeypatch, [])
    rc = main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--results-dir", str(tmp_path / "out")])
    assert rc == 0 and calls["baseline_check"] == [[]]


@pytest.mark.parametrize("bad", ["0", "-2", "nan", "inf", "-inf", "abc"])
def test_mem_cap_gb_is_validated_by_argparse(bad, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["cache", "--dataset", str(tmp_path), "--mem-cap-gb", bad])
    assert exc.value.code == 2


def test_cache_continues_after_a_memory_error_and_reports_what_is_missing(monkeypatch, tmp_path, capsys):
    cache = tmp_path / "cache"
    items = [SimpleNamespace(item_id="bad"), SimpleNamespace(item_id="good")]
    processed = []

    def fake_build(item, cache_dir, parts, force=False):
        processed.append(item.item_id)
        if item.item_id == "bad":
            raise MemoryError
        for part in parts:
            save_arrays(cache_file(cache_dir, item.item_id, part), {"x": np.zeros(1)})
        return list(parts)

    monkeypatch.setattr(run_module, "load_dataset", lambda *a, **k: items)
    monkeypatch.setattr(run_module, "build_item_cache", fake_build)
    rc = main(["cache", "--dataset", "x", "--cache-dir", str(cache), "--parts", "gate"])
    out = capsys.readouterr()
    assert rc == 1 and processed == ["bad", "good"]
    assert "bad.gate" in out.err and "good.gate" not in out.err
    assert cache_file(cache, "good", "gate").exists()
