import numpy as np
import pytest
import soundfile as sf

from mirbench.identification import IDENTIFIERS
from mirbench.identification.chroma import identify_chroma

from .conftest import chord, silence

SR = 16000


@pytest.fixture
def chroma_catalog(tmp_path):
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    track_a = chord([261.63, 329.63, 392.00], 8.0, SR)   # C maior
    track_b = chord([369.99, 466.16, 554.37], 8.0, SR)   # F# maior — o mais distante de C
    sf.write(refs_dir / "track_a.wav", track_a, SR)
    sf.write(refs_dir / "track_b.wav", track_b, SR)

    video = np.concatenate([track_a, track_b])
    return refs_dir, video


def test_registered_under_chroma():
    assert IDENTIFIERS["chroma"] is identify_chroma


def test_identifies_each_segment_against_its_source_track(chroma_catalog):
    refs_dir, video = chroma_catalog
    segments = [(0.0, 8.0), (8.0, 16.0)]

    predictions = identify_chroma(video, SR, segments, refs_dir)

    labels = [label for label, _ in predictions]
    assert labels == ["track_a.wav", "track_b.wav"]


def test_confidence_is_pearson_correlation_in_valid_range(chroma_catalog):
    refs_dir, video = chroma_catalog
    predictions = identify_chroma(video, SR, [(0.0, 8.0)], refs_dir)

    label, confidence = predictions[0]
    assert label == "track_a.wav"
    assert -1.0 <= confidence <= 1.0
    assert confidence > 0.5  # correspondência exata deve correlacionar fortemente


def test_prefilter_none_matches_prefilter_onset_on_small_catalog(chroma_catalog):
    """Com um catálogo menor que top_k, o pré-filtro não teria efeito —
    os dois modos devem concordar."""
    refs_dir, video = chroma_catalog
    segments = [(0.0, 8.0), (8.0, 16.0)]

    with_prefilter = identify_chroma(video, SR, segments, refs_dir, prefilter="onset")
    without_prefilter = identify_chroma(video, SR, segments, refs_dir, prefilter="none")

    assert [label for label, _ in with_prefilter] == [label for label, _ in without_prefilter]


def test_unknown_prefilter_raises(chroma_catalog):
    refs_dir, video = chroma_catalog
    with pytest.raises(ValueError, match="prefilter"):
        identify_chroma(video, SR, [(0.0, 8.0)], refs_dir, prefilter="bogus")


def test_preserves_segment_order_and_count(chroma_catalog):
    refs_dir, video = chroma_catalog
    segments = [(8.0, 16.0), (0.0, 8.0), (0.0, 8.0)]

    predictions = identify_chroma(video, SR, segments, refs_dir)

    labels = [label for label, _ in predictions]
    assert len(predictions) == 3
    assert labels == ["track_b.wav", "track_a.wav", "track_a.wav"]


def test_too_short_segment_returns_unknown(chroma_catalog):
    refs_dir, video = chroma_catalog
    predictions = identify_chroma(video, SR, [(0.0, 0.1)], refs_dir)
    assert predictions == [("unknown", 0.0)]


def test_empty_catalog_returns_unknown(tmp_path):
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()
    video = chord([261.63, 329.63, 392.00], 4.0, SR)

    predictions = identify_chroma(video, SR, [(0.0, 4.0)], refs_dir)
    assert predictions == [("unknown", 0.0)]
