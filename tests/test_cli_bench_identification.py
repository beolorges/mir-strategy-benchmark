import json
import sys

import mirbench.benchmark.identification as ident_bench
from mirbench.cli.main import main
from mirbench.schemas import IdentificationResult, LabeledSegment


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def _fake_identify_item(item, method, limit=None):
    gt = item.ground_truth()
    return IdentificationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[
            LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=s.file)
            for s in gt.segments
        ],
    )


def test_bench_identification_writes_json(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    out = tmp_path / "bench.json"
    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "dejavu", "-o", str(out),
    ])

    payload = json.loads(out.read_text())
    assert payload["items_evaluated"] == 2
    assert payload["mean_music_accuracy"] == 1.0
    assert payload["mean_segment_accuracy"] == 1.0


def test_bench_identification_without_output_still_runs(dataset_root, monkeypatch, capsys):
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root), "--method", "dejavu",
    ])
    out = capsys.readouterr().out
    assert "music_accuracy=1.0" in out
