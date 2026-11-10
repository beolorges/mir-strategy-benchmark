"""Peças puras da ablação: grade, gate e novidade só pela diagonal."""

import librosa
import numpy as np
import pytest
from scipy.ndimage import convolve as ndimage_convolve

from experiments.segmentation_ablation.variants import (
    BASELINE, GATES, KERNEL_SEC, SegConfig, complexity, gate_regions, grid, grid_round2, novelty_diag,
)
from mirbench.audio import SR
from mirbench.segmentation._common import silence_boundaries
from tests.conftest import chord, silence


def _gate_arrays(y):
    frame_len = int(0.5 * SR)
    hop = frame_len // 2
    return (librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0],
            librosa.feature.spectral_flatness(y=y, n_fft=frame_len, hop_length=hop)[0])


def test_grid_has_the_1200_configurations_of_the_spec():
    configs = grid()
    assert len(configs) == 1200 and len(set(configs)) == 1200
    assert BASELINE in configs


def test_grid_round2_has_216_unique_configurations_in_the_declared_order():
    configs = grid_round2()
    assert len(configs) == 216 and len(set(configs)) == 216
    assert all(c.kernel in KERNEL_SEC for c in configs)
    assert {c.kernel for c in configs} == {"16", "24", "32"}
    assert {c.gate for c in configs} == {"G0", "G1", "G2"}
    assert {c.peaks for c in configs} == {"P0", "P1"}
    assert configs[0] == SegConfig("G0", "16", "none", "chroma", "beat", "P0")
    assert configs[1] == SegConfig("G0", "16", "none", "chroma", "beat", "P1")   # peaks varia mais rápido
    assert configs[-1] == SegConfig("G2", "32", "gauss", "both", "fixed", "P1")
    assert BASELINE not in {c for c in configs if c.kernel != "4"}


def test_round2_kernels_are_registered_and_round1_grid_is_unchanged():
    assert KERNEL_SEC["24"] == 24.0 and KERNEL_SEC["32"] == 32.0
    assert len(grid()) == 1200 and {c.kernel for c in grid()} == {"2", "4", "8", "16", "ms"}


def test_complexity_counts_non_baseline_fields():
    assert complexity(BASELINE) == 0
    assert complexity(SegConfig(gate="G1", taper="gauss")) == 2


@pytest.mark.parametrize("n,k", [(60, 3), (200, 8), (150, 2)])
def test_novelty_on_the_diagonal_equals_the_full_convolution(n, k):
    rng = np.random.default_rng(0)
    a = rng.random((n, n))
    sim = (a + a.T) / 2
    kernel = np.block([[np.ones((k, k)), -np.ones((k, k))], [-np.ones((k, k)), np.ones((k, k))]])
    full = np.diag(ndimage_convolve(sim, kernel, mode="constant", cval=0.0))
    assert np.allclose(full, novelty_diag(sim, k))


def test_gaussian_taper_keeps_the_peak_position_of_a_step():
    sim = np.zeros((80, 80))
    sim[:40, :40] = 1.0
    sim[40:, 40:] = 1.0
    plain = novelty_diag(sim, 8)
    tapered = novelty_diag(sim, 8, taper="gauss")
    assert int(np.argmax(plain)) == int(np.argmax(tapered)) == 39


def test_gate_g0_equals_silence_boundaries():
    y = np.concatenate([chord([261.63, 329.63, 392.0], 10), silence(2), chord([369.99, 466.16, 554.37], 10)])
    rms, flat = _gate_arrays(y)
    assert gate_regions(rms, flat, SR, GATES["G0"]) == silence_boundaries(y, SR)


def test_gate_closing_does_not_extend_the_edges_and_keeps_the_borders():
    frame_len = int(0.5 * SR)
    fps = SR / (frame_len // 2)                      # 4 quadros por segundo
    rms = np.zeros(80)
    rms[8:40] = 1.0                                  # música de 2 s a 10 s
    rms[43:80] = 1.0                                 # pausa de 3 quadros (0,75 s), música até o fim
    flat = np.zeros(80)
    regions = gate_regions(rms, flat, SR, GATES["G1"])
    # a pausa de 0,75 s é preenchida e as bordas não se mexem (nem a do fim do vetor)
    assert regions == [(8 / fps, 80 / fps)]
    legacy = gate_regions(rms, flat, SR, GATES["G0"])
    assert legacy[0][0] < 8 / fps                    # a dilatação antiga adianta o início em 1 quadro

    rms[43:47] = 0.0                                 # agora uma pausa de 4 quadros (1 s): nenhum dos dois preenche
    assert len(gate_regions(rms, flat, SR, GATES["G1"])) == 2
    assert len(gate_regions(rms, flat, SR, GATES["G0"])) == 2
