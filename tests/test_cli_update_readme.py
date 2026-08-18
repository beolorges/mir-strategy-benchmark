import json
import sys

from mirbench.benchmark.report import (
    IDENTIFICATION_END,
    IDENTIFICATION_START,
    SEGMENTATION_END,
    SEGMENTATION_START,
)
from mirbench.cli.main import main


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def test_update_readme_replaces_marked_tables(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text(
        f"# proj\n\n{SEGMENTATION_START}\nold\n{SEGMENTATION_END}\n\n"
        f"{IDENTIFICATION_START}\nold\n{IDENTIFICATION_END}\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "bench_identification_dejavu.json").write_text(
        json.dumps({"method": "dejavu", "mean_segment_accuracy": 0.5}), encoding="utf-8",
    )

    _run(monkeypatch, [
        "update-readme", "--readme", str(readme), "--results-dir", str(results_dir),
    ])

    updated = readme.read_text(encoding="utf-8")
    assert "old" not in updated
    assert "`dejavu`" in updated
