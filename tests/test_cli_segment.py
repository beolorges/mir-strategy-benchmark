import json
import sys

from mirbench.cli.main import main


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def test_segment_writes_expected_schema(two_tone_wav, tmp_path, monkeypatch, capsys):
    out = tmp_path / "segments.json"
    _run(monkeypatch, [
        "segment", "--video", str(two_tone_wav),
        "--method", "self_similarity", "-o", str(out),
    ])

    payload = json.loads(out.read_text())
    assert payload["method"] == "self_similarity"
    assert payload["video_file"] == two_tone_wav.name
    assert len(payload["segments"]) == 2
    for seg in payload["segments"]:
        assert set(seg) == {"start_time", "end_time", "duration"}


def test_segment_item_id_defaults_to_parent_dir_name(two_tone_wav, tmp_path, monkeypatch):
    out = tmp_path / "segments.json"
    _run(monkeypatch, [
        "segment", "--video", str(two_tone_wav),
        "--method", "self_similarity", "-o", str(out),
    ])
    payload = json.loads(out.read_text())
    assert payload["item_id"] == two_tone_wav.parent.name


def test_segment_item_id_can_be_overridden(two_tone_wav, tmp_path, monkeypatch):
    out = tmp_path / "segments.json"
    _run(monkeypatch, [
        "segment", "--video", str(two_tone_wav), "--item-id", "custom-id",
        "--method", "self_similarity", "-o", str(out),
    ])
    payload = json.loads(out.read_text())
    assert payload["item_id"] == "custom-id"


def test_segment_unknown_method_lists_choices(two_tone_wav, tmp_path, monkeypatch, capsys):
    import pytest

    out = tmp_path / "segments.json"
    with pytest.raises(SystemExit):
        _run(monkeypatch, [
            "segment", "--video", str(two_tone_wav),
            "--method", "not_a_real_method", "-o", str(out),
        ])
