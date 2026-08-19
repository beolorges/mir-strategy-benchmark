import json

import pytest

from mirbench.benchmark.report import (
    IDENTIFICATION_END,
    IDENTIFICATION_START,
    SEGMENTATION_END,
    SEGMENTATION_START,
    build_identification_table,
    build_pipeline_table,
    build_segmentation_table,
    update_readme_tables,
)


def _write(path, name, data):
    (path / name).write_text(json.dumps(data), encoding="utf-8")


def test_build_segmentation_table_formats_and_sorts_by_f1_desc(tmp_path):
    _write(tmp_path, "bench_segmentation_energy.json", {
        "method": "energy",
        "mean": {"0.5s": {"precision": 0.1, "recall": 0.2, "f1": 0.14},
                  "3.0s": {"precision": 0.2, "recall": 0.4, "f1": 0.22}},
    })
    _write(tmp_path, "bench_segmentation_self_similarity.json", {
        "method": "self_similarity",
        "mean": {"0.5s": {"precision": 0.2, "recall": 0.4, "f1": 0.25},
                  "3.0s": {"precision": 0.3, "recall": 0.6, "f1": 0.38}},
    })

    table = build_segmentation_table(tmp_path)
    lines = table.splitlines()

    assert lines[0] == "| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |"
    # self_similarity (F1@3s=0.38) vem antes de energy (0.22)
    assert "self_similarity" in lines[2]
    assert "energy" in lines[3]
    assert "0.380" in lines[2]


def test_build_segmentation_table_empty_dir(tmp_path):
    table = build_segmentation_table(tmp_path)
    assert "results" in table.lower() or "nenhum" in table.lower()


def test_build_identification_table_sorted_by_accuracy_desc(tmp_path):
    _write(tmp_path, "bench_identification_dejavu.json", {
        "method": "dejavu", "mean_segment_accuracy": 0.0516,
    })
    _write(tmp_path, "bench_identification_encodec.json", {
        "method": "encodec", "mean_segment_accuracy": 0.3784,
    })

    table = build_identification_table(tmp_path)
    lines = table.splitlines()

    # sem source_separation: coluna simples
    assert lines[0] == "| Método | segment_accuracy |"
    assert "encodec" in lines[2]
    assert "dejavu" in lines[3]
    assert "0.378" in lines[2]


def test_build_identification_table_shows_sep_fontes_column(tmp_path):
    """Quando há resultado com source_separation != none, mostra coluna Sep. fontes."""
    _write(tmp_path, "bench_identification_chroma.json", {
        "method": "chroma", "source_separation": "none", "mean_segment_accuracy": 0.35,
    })
    _write(tmp_path, "bench_identification_chroma_cinematic.json", {
        "method": "chroma", "source_separation": "cinematic", "mean_segment_accuracy": 0.42,
    })

    table = build_identification_table(tmp_path)
    lines = table.splitlines()

    assert lines[0] == "| Método | Sep. fontes | segment_accuracy |"
    # cinematic (0.42) antes de none (0.35)
    assert "cinematic" in lines[2]
    assert "0.420" in lines[2]
    assert "—" in lines[3]   # none é exibido como —


def test_build_identification_table_empty_dir(tmp_path):
    table = build_identification_table(tmp_path)
    assert "results" in table.lower() or "nenhum" in table.lower()


README_FIXTURE = """# mirbench

Alguma prosa antes.

## Resultados

### Segmentação

{seg_start}
placeholder antigo de segmentação
{seg_end}

### Identificação

{id_start}
placeholder antigo de identificação
{id_end}

Prosa depois, não deve mudar.
""".format(
    seg_start=SEGMENTATION_START, seg_end=SEGMENTATION_END,
    id_start=IDENTIFICATION_START, id_end=IDENTIFICATION_END,
)


def test_update_readme_tables_only_replaces_marked_sections(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(README_FIXTURE, encoding="utf-8")

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    _write(results_dir, "bench_segmentation_energy.json", {
        "method": "energy",
        "mean": {"0.5s": {"precision": 0.1, "recall": 0.2, "f1": 0.14},
                  "3.0s": {"precision": 0.2, "recall": 0.4, "f1": 0.22}},
    })
    _write(results_dir, "bench_identification_dejavu.json", {
        "method": "dejavu", "mean_segment_accuracy": 0.05,
    })

    update_readme_tables(readme, results_dir=results_dir)

    updated = readme.read_text(encoding="utf-8")
    assert "Alguma prosa antes." in updated
    assert "Prosa depois, não deve mudar." in updated
    assert "placeholder antigo de segmentação" not in updated
    assert "placeholder antigo de identificação" not in updated
    assert "`energy`" in updated
    assert "`dejavu`" in updated


def test_update_readme_tables_raises_if_markers_missing(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# sem marcadores\n", encoding="utf-8")
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    with pytest.raises(ValueError, match="marcador"):
        update_readme_tables(readme, results_dir=results_dir)
