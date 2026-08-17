import numpy as np
import pytest
import soundfile as sf

from mirbench.identification import IDENTIFIERS

from .conftest import chord, has_imagebind, silence

pytestmark = pytest.mark.imagebind

SR = 16000


@pytest.fixture
def imagebind_catalog(tmp_path):
    if not has_imagebind():
        pytest.skip("imagebind não instalado (extra imagebind)")

    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    track_a = chord([98.0, 123.47, 146.83], 6.0, SR)
    rng = np.random.RandomState(0)
    track_b = (rng.randn(6 * SR).astype(np.float32) * 0.2)

    sf.write(refs_dir / "track_a.wav", track_a, SR)
    sf.write(refs_dir / "track_b.wav", track_b, SR)

    video = np.concatenate([track_a, track_b])
    return refs_dir, video


def test_registered_under_imagebind():
    from mirbench.identification.imagebind import identify_imagebind
    assert IDENTIFIERS["imagebind"] is identify_imagebind


def test_identifies_each_segment_against_its_source_track(imagebind_catalog):
    from mirbench.identification.imagebind import identify_imagebind

    refs_dir, video = imagebind_catalog
    segments = [(0.0, 6.0), (6.0, 12.0)]

    predictions = identify_imagebind(video, SR, segments, refs_dir)

    labels = [label for label, _ in predictions]
    assert labels == ["track_a.wav", "track_b.wav"]


def test_confidence_is_cosine_similarity_in_valid_range(imagebind_catalog):
    from mirbench.identification.imagebind import identify_imagebind

    refs_dir, video = imagebind_catalog
    predictions = identify_imagebind(video, SR, [(0.0, 6.0)], refs_dir)

    label, confidence = predictions[0]
    assert label == "track_a.wav"
    assert -1.0 <= confidence <= 1.0


def test_preserves_segment_order_and_count(imagebind_catalog):
    from mirbench.identification.imagebind import identify_imagebind

    refs_dir, video = imagebind_catalog
    segments = [(6.0, 12.0), (0.0, 6.0), (0.0, 6.0)]

    predictions = identify_imagebind(video, SR, segments, refs_dir)

    labels = [label for label, _ in predictions]
    assert len(predictions) == 3
    assert labels == ["track_b.wav", "track_a.wav", "track_a.wav"]


def test_long_query_segment_still_discriminates(tmp_path):
    """ImageBind amostra 3 clipes de 2s distribuídos ao longo da duração —
    diferente do Encodec, não deveria colapsar em trechos longos."""
    if not has_imagebind():
        pytest.skip("imagebind não instalado (extra imagebind)")
    from mirbench.identification.imagebind import identify_imagebind

    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    track_a = chord([98.0, 123.47, 146.83], 6.0, SR)
    rng = np.random.RandomState(0)
    track_b = (rng.randn(6 * SR).astype(np.float32) * 0.2)
    sf.write(refs_dir / "track_a.wav", track_a, SR)
    sf.write(refs_dir / "track_b.wav", track_b, SR)

    long_a = np.tile(track_a, 7)[: 40 * SR]
    long_b = np.tile(track_b, 7)[: 40 * SR]
    video = np.concatenate([long_a, long_b])

    predictions = identify_imagebind(video, SR, [(0.0, 40.0), (40.0, 80.0)], refs_dir)

    labels = [label for label, _ in predictions]
    assert labels == ["track_a.wav", "track_b.wav"]


def test_too_short_segment_returns_unknown(imagebind_catalog):
    from mirbench.identification.imagebind import identify_imagebind

    refs_dir, video = imagebind_catalog
    predictions = identify_imagebind(video, SR, [(0.0, 0.05)], refs_dir)
    assert predictions == [("unknown", 0.0)]


def test_empty_catalog_returns_unknown(tmp_path):
    if not has_imagebind():
        pytest.skip("imagebind não instalado (extra imagebind)")
    from mirbench.identification.imagebind import identify_imagebind

    refs_dir = tmp_path / "references"
    refs_dir.mkdir()
    video = chord([261.63, 329.63, 392.00], 4.0, SR)

    predictions = identify_imagebind(video, SR, [(0.0, 4.0)], refs_dir)
    assert predictions == [("unknown", 0.0)]
