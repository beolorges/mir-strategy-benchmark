import json
import sys

import mirbench.identification as identification
from mirbench.cli.main import main


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def _stub_identifier(y, sr, segments, references_dir):
    return [(f"ref_{i}.mp3", round(0.9 - 0.1 * i, 2)) for i in range(len(segments))]


def test_identify_only_adds_file_and_confidence(two_tone_wav, tmp_path, monkeypatch):
    monkeypatch.setitem(identification.IDENTIFIERS, "stub", _stub_identifier)

    seg_path = tmp_path / "segments.json"
    seg_payload = {
        "item_id": "x", "video_file": two_tone_wav.name, "method": "self_similarity",
        "segments": [
            {"start_time": 0.0, "end_time": 10.0, "duration": 10.0},
            {"start_time": 12.0, "end_time": 22.0, "duration": 10.0},
        ],
    }
    seg_path.write_text(json.dumps(seg_payload))

    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    out = tmp_path / "labels.json"
    _run(monkeypatch, [
        "identify", "--video", str(two_tone_wav),
        "--segments", str(seg_path), "--references", str(refs_dir),
        "--method", "stub", "-o", str(out),
    ])

    payload = json.loads(out.read_text())
    assert payload["method"] == "stub"
    assert payload["segments"] == [
        {"start_time": 0.0, "end_time": 10.0, "duration": 10.0,
         "file": "ref_0.mp3", "confidence": 0.9},
        {"start_time": 12.0, "end_time": 22.0, "duration": 10.0,
         "file": "ref_1.mp3", "confidence": 0.8},
    ]


def test_identify_forwards_prefilter_and_top_k_only_for_chroma(two_tone_wav, tmp_path, monkeypatch):
    captured = {}

    def _spy_identifier(y, sr, segments, references_dir, **kwargs):
        captured.update(kwargs)
        return [("ref.mp3", 0.5) for _ in segments]

    monkeypatch.setitem(identification.IDENTIFIERS, "chroma", _spy_identifier)

    seg_path = tmp_path / "segments.json"
    seg_path.write_text(json.dumps({
        "item_id": "x", "video_file": "v", "method": "m",
        "segments": [{"start_time": 0.0, "end_time": 1.0, "duration": 1.0}],
    }))
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    _run(monkeypatch, [
        "identify", "--video", str(two_tone_wav),
        "--segments", str(seg_path), "--references", str(refs_dir),
        "--method", "chroma", "--prefilter", "none", "--top-k", "3",
        "-o", str(tmp_path / "out.json"),
    ])

    assert captured == {"prefilter": "none", "top_k": 3}


def test_identify_unknown_method_exits(two_tone_wav, tmp_path, monkeypatch):
    import pytest

    seg_path = tmp_path / "segments.json"
    seg_path.write_text(json.dumps({
        "item_id": "x", "video_file": "v", "method": "m", "segments": [],
    }))
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    with pytest.raises(SystemExit):
        _run(monkeypatch, [
            "identify", "--video", str(two_tone_wav),
            "--segments", str(seg_path), "--references", str(refs_dir),
            "--method", "not_a_real_method", "-o", str(tmp_path / "out.json"),
        ])
