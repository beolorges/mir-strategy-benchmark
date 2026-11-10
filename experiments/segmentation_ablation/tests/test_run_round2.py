"""Rodada 2 (exploratória): relatório com candidatas e critério próprios, e a opção `--round` do `grid`."""

import json

import numpy as np
import pytest

from experiments.segmentation_ablation import run as run_module
from experiments.segmentation_ablation.run import ENERGY_ONLY, build_report, main
from experiments.segmentation_ablation.tests.test_run import data  # noqa: F401  (fixture do módulo de relatório)
from experiments.segmentation_ablation.variants import BASELINE, SegConfig, grid, grid_round2

BEST_F1_3 = SegConfig(kernel="16")      # melhor só em F1@3 s
BEST_MEAN = SegConfig(kernel="24")      # melhor na média dos dois F1
WORST = SegConfig(kernel="32")
CANDIDATES = [BEST_F1_3, BEST_MEAN, WORST]
TITLE = "Relatório da ablação - rodada 2 (EXPLORATORIA)"
NOTES = ["Primeira nota da rodada.", "Segunda nota da rodada."]


def _res_round2(n_items=5):
    """Matrizes à mão: as referências (energy, baseline) são as MELHORES, para provar que não entram no ranking."""
    configs = [ENERGY_ONLY, BASELINE, *CANDIDATES]
    f1_3 = np.tile(np.array([0.2, 0.95, 0.6, 0.5, 0.3])[:, None], (1, n_items))
    f1_05 = np.tile(np.array([0.2, 0.95, 0.0, 0.5, 0.3])[:, None], (1, n_items))
    return configs, {"f1_05": f1_05, "f1_3": f1_3, "n_segments": np.full((5, n_items), 5)}


def _top10_lines(report):
    return [line for line in report.splitlines() if line.startswith("| ") and line.split("|")[1].strip().isdigit()]


def test_round2_report_selects_among_candidates_by_the_mean_and_excludes_references(data):  # noqa: F811
    configs, res = _res_round2()
    report = build_report(data, configs, res, candidate_configs=CANDIDATES, criterion="mean",
                          title=TITLE, extra_notes=NOTES)
    assert "Escolha mais frequente: `gate=G0 kernel=24 " in report
    top = _top10_lines(report)
    assert len(top) == 3                                          # só as 3 candidatas; baseline e energy nunca
    assert "kernel=24 " in top[0] and "kernel=16 " in top[1] and "kernel=32 " in top[2]
    assert not any("kernel=off" in line or "kernel=4 " in line for line in top)
    assert "0.950" not in "\n".join(top)


def test_round2_report_has_title_criterion_line_notes_and_encodes_in_cp1252(data):  # noqa: F811
    configs, res = _res_round2()
    report = build_report(data, configs, res, baseline_check=[], candidate_configs=CANDIDATES,
                          criterion="mean", title=TITLE, extra_notes=NOTES)
    lines = report.splitlines()
    assert lines[0] == f"# {TITLE}"
    assert "Criterio de selecao: media de F1@0,5 s e F1@3 s" in lines
    assert "Criterio de selecao: F1@3 s" not in lines
    assert f"Reprodução do baseline publicado: OK ({len(data)} itens)" in report
    notes = report.split("## Notas")[1]
    for note in NOTES:
        assert f"- {note}" in notes
    assert notes.index("Fronteira 'direta'") < notes.index("O IC por bootstrap") < notes.index(f"- {NOTES[0]}")
    report.encode("cp1252")


def test_f1_3_criterion_on_the_same_candidates_picks_a_different_winner(data):  # noqa: F811
    configs, res = _res_round2()
    report = build_report(data, configs, res, candidate_configs=CANDIDATES, criterion="f1_3")
    assert "Escolha mais frequente: `gate=G0 kernel=16 " in report
    assert "Criterio de selecao: F1@3 s" in report.splitlines()


def test_round1_defaults_keep_every_section_and_candidates_exclude_only_energy(data):  # noqa: F811
    configs, res = _res_round2()
    report = build_report(data, configs, res)                     # na rodada 1 o baseline é candidato (e o melhor aqui)
    lines = report.splitlines()
    assert lines[0] == "# Relatório da ablação"
    assert "Criterio de selecao: F1@3 s" in lines
    for heading in ("Referências", "Validação deixando um item de fora", "Contra as referências",
                    "Uma peça por vez", "Diagnóstico por tipo de fronteira", "Decomposição por tolerância",
                    "Veredito"):
        assert heading in report
    top = _top10_lines(report)
    assert len(top) == 4 and "kernel=4 " in top[0]                # baseline + 3 candidatas, sem energy
    assert len([n for n in report.split("## Notas")[1].splitlines() if n.startswith("- ")]) == 2
    report.encode("cp1252")


def test_build_report_still_requires_the_reference_configs(data):  # noqa: F811
    configs, res = _res_round2()
    with pytest.raises(KeyError):
        build_report(data, configs[1:], {k: v[1:] for k, v in res.items()}, candidate_configs=CANDIDATES)


# ---------------------------------------------------------------- CLI `grid --round`

def _round_stubs(monkeypatch, tmp_path, problems=()):
    calls = {"configs": [], "report_kwargs": [], "check": 0}
    results = tmp_path / "default_results"
    monkeypatch.setattr(run_module, "DEFAULT_RESULTS", results)
    monkeypatch.setattr(run_module, "load_item_data", lambda *a, **k: [])

    def fake_check(d, **k):
        calls["check"] += 1
        return list(problems)

    def fake_run_grid(d, configs, show_progress=False):
        calls["configs"].append(list(configs))
        n = len(configs)
        return {"f1_05": np.zeros((n, 1)), "f1_3": np.zeros((n, 1)), "n_segments": np.zeros((n, 1), dtype=int)}

    def fake_report(d, configs, res, baseline_check=None, **kwargs):
        calls["report_kwargs"].append(kwargs)
        return "REPORT\n"

    monkeypatch.setattr(run_module, "check_baseline", fake_check)
    monkeypatch.setattr(run_module, "run_grid", fake_run_grid)
    monkeypatch.setattr(run_module, "build_report", fake_report)
    return calls, results


def test_grid_round2_runs_the_216_configs_plus_references_and_writes_under_round2(monkeypatch, tmp_path):
    calls, results = _round_stubs(monkeypatch, tmp_path)
    rc = main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--round", "2"])
    assert rc == 0
    (configs,) = calls["configs"]
    assert configs == [ENERGY_ONLY, BASELINE] + grid_round2() and len(configs) == 218
    out = results / "round2"
    assert (out / "report.md").read_text(encoding="utf-8") == "REPORT\n"
    assert (out / "grid.npz").exists()
    assert len(json.loads((out / "grid_configs.json").read_text(encoding="utf-8"))) == 218
    assert not (results / "report.md").exists()
    (kwargs,) = calls["report_kwargs"]
    assert kwargs["candidate_configs"] == grid_round2()
    assert kwargs["criterion"] == "mean"
    assert kwargs["title"] == "Relatório da ablação - rodada 2 (EXPLORATORIA)"
    assert kwargs["extra_notes"] == [
        "Rodada exploratoria: a grade e o criterio de selecao foram escolhidos DEPOIS de ver os resultados da "
        "rodada 1; serve para gerar hipoteses, nao para confirmar.",
        "Selecao item a item pela media de F1@0,5 s e F1@3 s (na rodada 1 era so o F1@3 s).",
    ]
    assert calls["check"] == 1                                    # o gate do baseline vale nas duas rodadas


def test_grid_round2_honours_an_explicit_results_dir(monkeypatch, tmp_path):
    calls, results = _round_stubs(monkeypatch, tmp_path)
    out = tmp_path / "meu_destino"
    assert main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--round", "2",
                 "--results-dir", str(out)]) == 0
    assert (out / "report.md").exists() and not (out / "round2").exists() and not results.exists()


def test_grid_round2_refuses_when_the_baseline_does_not_reproduce(monkeypatch, tmp_path):
    calls, results = _round_stubs(monkeypatch, tmp_path, problems=["energy/item0: 3 trechos, publicado 4"])
    assert main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--round", "2"]) == 1
    assert calls["configs"] == [] and not results.exists()
    assert main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--round", "2", "--skip-check"]) == 0
    assert len(calls["configs"]) == 1


def test_grid_round1_is_unchanged_by_default(monkeypatch, tmp_path):
    calls, results = _round_stubs(monkeypatch, tmp_path)
    assert main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path)]) == 0
    (configs,) = calls["configs"]
    assert configs == [ENERGY_ONLY] + grid() and len(configs) == 1201
    assert (results / "report.md").exists() and not (results / "round2").exists()
    assert calls["report_kwargs"] == [{}]                         # relatório da rodada 1: só os argumentos de sempre


@pytest.mark.parametrize("bad", ["3", "0", "x"])
def test_grid_round_other_than_1_or_2_is_rejected_by_argparse(bad, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["grid", "--dataset", "x", "--cache-dir", str(tmp_path), "--round", bad])
    assert exc.value.code == 2
