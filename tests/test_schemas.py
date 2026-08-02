import json

import pytest
from pydantic import ValidationError

from mirbench.schemas import (
    IdentificationResult,
    LabeledSegment,
    Segment,
    SegmentationResult,
    label_segments,
)


def test_duration_is_computed_when_absent():
    seg = Segment(start_time=1.75, end_time=33.92)
    assert seg.duration == pytest.approx(32.17)


def test_duration_is_preserved_when_given():
    """Se o arquivo trouxe uma duração, ela é respeitada — não recalculada."""
    seg = Segment(start_time=0.0, end_time=10.0, duration=9.5)
    assert seg.duration == 9.5


def test_end_must_be_after_start():
    with pytest.raises(ValidationError):
        Segment(start_time=10.0, end_time=10.0)
    with pytest.raises(ValidationError):
        Segment(start_time=10.0, end_time=5.0)


def test_segmentation_result_round_trip():
    payload = {
        "item_id": "donkey-kong-country",
        "video_file": "video.mp4",
        "method": "self_similarity",
        "segments": [
            {"start_time": 1.75, "end_time": 33.92, "duration": 32.17},
            {"start_time": 33.92, "end_time": 50.816, "duration": 16.896},
        ],
    }
    result = SegmentationResult.model_validate(payload)
    assert json.loads(result.model_dump_json()) == payload


def test_segmentation_result_has_no_file_field():
    """A saída da entrada 1 carrega só tempo — nunca rótulo."""
    result = SegmentationResult(
        item_id="x", video_file="v.mp4", method="m",
        segments=[Segment(start_time=0.0, end_time=1.0)],
    )
    assert "file" not in json.loads(result.model_dump_json())["segments"][0]


def test_label_segments_only_adds_file_and_confidence():
    """Invariante central: identify acrescenta `file`/`confidence` e não toca nos tempos."""
    seg_result = SegmentationResult.model_validate({
        "item_id": "dkc",
        "video_file": "video.mp4",
        "method": "self_similarity",
        "segments": [
            {"start_time": 1.75, "end_time": 33.92, "duration": 32.17},
            {"start_time": 81.5, "end_time": 141.5, "duration": 60.0},
            {"start_time": 149.376, "end_time": 310.4, "duration": 161.024},
        ],
    })

    identified = label_segments(
        seg_result,
        [("a.mp3", 0.9), ("b.mp3", 0.4), ("c.mp3", None)],
        method="dejavu",
    )

    before = json.loads(seg_result.model_dump_json())["segments"]
    after = json.loads(identified.model_dump_json())["segments"]

    assert len(before) == len(after)
    for original, labeled in zip(before, after):
        assert labeled.pop("file") in {"a.mp3", "b.mp3", "c.mp3"}
        labeled.pop("confidence")
        assert labeled == original


def test_label_segments_accepts_plain_string_labels():
    """Um rótulo sem confidence (str puro) vira confidence=None."""
    seg_result = SegmentationResult(
        item_id="x", video_file="v.mp4", method="m",
        segments=[Segment(start_time=0.0, end_time=1.0)],
    )
    identified = label_segments(seg_result, ["a.mp3"], method="dejavu")
    assert identified.segments[0].file == "a.mp3"
    assert identified.segments[0].confidence is None


def test_label_segments_carries_confidence_through():
    seg_result = SegmentationResult(
        item_id="x", video_file="v.mp4", method="m",
        segments=[Segment(start_time=0.0, end_time=1.0)],
    )
    identified = label_segments(seg_result, [("a.mp3", 0.73)], method="dejavu")
    assert identified.segments[0].confidence == 0.73


def test_label_segments_preserves_order_and_identity():
    seg_result = SegmentationResult(
        item_id="x", video_file="v.mp4", method="m",
        segments=[
            Segment(start_time=0.0, end_time=1.0),
            Segment(start_time=1.0, end_time=2.0),
        ],
    )
    identified = label_segments(seg_result, ["first.mp3", "second.mp3"], method="chroma")
    assert [s.file for s in identified.segments] == ["first.mp3", "second.mp3"]
    assert identified.item_id == "x"
    assert identified.video_file == "v.mp4"
    assert identified.method == "chroma"


def test_label_segments_rejects_length_mismatch():
    seg_result = SegmentationResult(
        item_id="x", video_file="v.mp4", method="m",
        segments=[Segment(start_time=0.0, end_time=1.0)],
    )
    with pytest.raises(ValueError, match="previsão"):
        label_segments(seg_result, ["a.mp3", "b.mp3"], method="dejavu")


def test_identification_result_round_trip():
    payload = {
        "item_id": "dkc",
        "video_file": "video.mp4",
        "method": "dejavu",
        "segments": [
            {"start_time": 1.75, "end_time": 33.92, "duration": 32.17,
             "file": "track_0001.mp3", "confidence": 0.87},
        ],
    }
    result = IdentificationResult.model_validate(payload)
    assert json.loads(result.model_dump_json()) == payload
    assert isinstance(result.segments[0], LabeledSegment)


def test_ground_truth_style_payload_without_confidence_defaults_to_none():
    """ground_truth.json (importado do vmdb) não tem `confidence` — deve continuar válido."""
    payload = {
        "item_id": "dkc", "video_file": "video.mp4", "method": "ground_truth",
        "segments": [{"start_time": 0.0, "end_time": 10.0, "duration": 10.0, "file": "a.mp3"}],
    }
    result = IdentificationResult.model_validate(payload)
    assert result.segments[0].confidence is None


def test_result_load_and_save(tmp_path):
    path = tmp_path / "segments.json"
    result = SegmentationResult(
        item_id="x", video_file="v.mp4", method="m",
        segments=[Segment(start_time=0.0, end_time=1.0)],
    )
    result.save(path)
    assert SegmentationResult.load(path) == result
