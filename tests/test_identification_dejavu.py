import numpy as np
import pytest
import soundfile as sf

from mirbench.identification import IDENTIFIERS
from mirbench.identification.dejavu import identify_dejavu

from .conftest import has_dejavu_db

pytestmark = pytest.mark.docker

SR = 44100


def _rich_tone(freqs: list[float], seconds: float, seed: int) -> np.ndarray:
    """Várias senoides + ruído — dá ao Dejavu textura espectral suficiente
    para achar picos (um tom puro não fingerprinta bem)."""
    t = np.linspace(0.0, seconds, int(SR * seconds), endpoint=False)
    y = sum(0.3 * np.sin(2 * np.pi * f * t) for f in freqs)
    y = y + 0.05 * np.random.RandomState(seed).randn(len(t))
    return (y / np.max(np.abs(y))).astype(np.float32)


@pytest.fixture
def dejavu_catalog(tmp_path):
    if not has_dejavu_db():
        pytest.skip("MySQL do Dejavu não está acessível (rode `docker compose up -d`)")

    refs_dir = tmp_path / "references"
    refs_dir.mkdir()

    track_a = _rich_tone([220.0, 440.0, 660.0], 8.0, seed=0)
    track_b = _rich_tone([330.0, 550.0], 8.0, seed=1)
    sf.write(refs_dir / "track_a.wav", track_a, SR)
    sf.write(refs_dir / "track_b.wav", track_b, SR)

    # Vídeo sintético: 3s de A, 3s de B — cada trecho recortado exatamente
    # do respectivo trecho de referência, como um "query by example" real.
    video = np.concatenate([track_a[: 3 * SR], track_b[: 3 * SR]])
    return refs_dir, video


def test_registered_under_dejavu():
    assert IDENTIFIERS["dejavu"] is identify_dejavu


def test_identifies_each_segment_against_its_source_track(dejavu_catalog):
    refs_dir, video = dejavu_catalog
    segments = [(0.0, 3.0), (3.0, 6.0)]

    predictions = identify_dejavu(video, SR, segments, refs_dir)

    labels = [label for label, _ in predictions]
    assert labels == ["track_a.wav", "track_b.wav"]


def test_confident_matches_report_positive_confidence(dejavu_catalog):
    refs_dir, video = dejavu_catalog
    predictions = identify_dejavu(video, SR, [(0.0, 3.0)], refs_dir)

    label, confidence = predictions[0]
    assert label == "track_a.wav"
    assert 0.0 < confidence <= 1.0


def test_preserves_segment_order_and_count(dejavu_catalog):
    refs_dir, video = dejavu_catalog
    segments = [(3.0, 6.0), (0.0, 3.0), (0.0, 3.0)]

    predictions = identify_dejavu(video, SR, segments, refs_dir)

    labels = [label for label, _ in predictions]
    assert len(predictions) == 3
    assert labels == ["track_b.wav", "track_a.wav", "track_a.wav"]


def test_unmatched_segment_returns_unknown_with_zero_confidence(dejavu_catalog):
    refs_dir, video = dejavu_catalog
    silence = np.zeros(3 * SR, dtype=np.float32)

    predictions = identify_dejavu(silence, SR, [(0.0, 3.0)], refs_dir)

    assert predictions == [("unknown", 0.0)]
