"""Equivalência com os segmentadores atuais do mirbench e ida e volta do cache."""

import librosa
import numpy as np
import pytest

from experiments.segmentation_ablation.features import (
    cache_file, compute_foote_arrays, compute_gate_arrays, item_features_from_arrays,
    load_arrays, save_arrays,
)
from experiments.segmentation_ablation.variants import BASELINE, SegConfig
from mirbench.audio import SR
from mirbench.segmentation.energy import segment_energy
from mirbench.segmentation.self_similarity import _foote_novelty_times, segment_self_similarity
from tests.conftest import chord, silence


@pytest.fixture(scope="module")
def rhythmic_mix():
    """4 blocos de 20 s com acordes diferentes, uma pausa de 2 s e clique a 120 BPM por cima
    (o clique dá batidas ao rastreador e preenche a pausa: sobra uma região só)."""
    y = np.concatenate([
        chord([261.63, 329.63, 392.0], 20), chord([369.99, 466.16, 554.37], 20), silence(2),
        chord([440.0, 554.37, 659.25], 20), chord([196.0, 246.94, 293.66], 20),
    ])
    clicks = librosa.clicks(times=np.arange(0.25, len(y) / SR, 0.5), sr=SR, length=len(y), click_duration=0.05)
    return (y * 0.6 + clicks * 0.4).astype(np.float32)


@pytest.fixture(scope="module")
def mix_features(rhythmic_mix):
    gate = compute_gate_arrays(rhythmic_mix, SR)
    foote = compute_foote_arrays(rhythmic_mix, SR)
    return item_features_from_arrays({**gate, "effective_limit": np.array(0.0)}, foote)


def test_baseline_config_equals_self_similarity(rhythmic_mix, mix_features):
    assert mix_features.segment(BASELINE) == segment_self_similarity(rhythmic_mix, SR)
    assert mix_features.novelty_times(BASELINE) == _foote_novelty_times(rhythmic_mix, SR)
    assert len(mix_features.novelty_times(BASELINE)) >= 2     # o teste exercita Foote de verdade


def test_kernel_off_equals_energy(rhythmic_mix, mix_features):
    assert mix_features.segment(SegConfig(kernel="off")) == segment_energy(rhythmic_mix, SR)


@pytest.mark.parametrize("cfg", [
    SegConfig(taper="gauss"), SegConfig(feature="mfcc"), SegConfig(feature="both"),
    SegConfig(axis="fixed"), SegConfig(kernel="ms", peaks="P2"), SegConfig(gate="G4", kernel="16", peaks="P3"),
])
def test_every_axis_produces_ordered_non_overlapping_segments(mix_features, cfg):
    segments = mix_features.segment(cfg)
    assert segments, cfg
    for start, end in segments:
        assert start < end
    for (_, e0), (s1, _) in zip(segments, segments[1:]):
        assert e0 <= s1 + 1e-9


def test_cache_round_trip_is_atomic_and_exact(tmp_path, rhythmic_mix):
    arrays = {**compute_gate_arrays(rhythmic_mix, SR), "effective_limit": np.array(82.0)}
    path = cache_file(tmp_path, "item-x", "gate")
    save_arrays(path, arrays)
    assert path.exists() and not path.with_name(path.name + ".tmp").exists()
    loaded = load_arrays(path)
    assert loaded.keys() == arrays.keys()
    for key in arrays:
        assert np.array_equal(loaded[key], arrays[key])
