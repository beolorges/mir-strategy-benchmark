import numpy as np
import pytest

from mirbench.audio import SR, extract_audio, load_waveform, slice_waveform, write_wav

from .conftest import chord, requires_ffmpeg, sine


def test_load_waveform_is_mono_at_target_rate(wav_factory):
    path = wav_factory(sine(440.0, 2.0))
    y = load_waveform(path)
    assert y.ndim == 1
    assert len(y) == pytest.approx(2.0 * SR, rel=0.01)


def test_load_waveform_honours_duration(wav_factory):
    path = wav_factory(sine(440.0, 5.0))
    y = load_waveform(path, duration=2.0)
    assert len(y) == pytest.approx(2.0 * SR, rel=0.01)


def test_slice_waveform_extracts_the_right_window():
    y = np.concatenate([sine(440.0, 1.0), sine(880.0, 1.0)])
    second_half = slice_waveform(y, SR, 1.0, 2.0)
    assert len(second_half) == SR
    assert np.allclose(second_half, sine(880.0, 1.0), atol=1e-5)


def test_slice_waveform_clamps_to_bounds():
    y = sine(440.0, 1.0)
    assert len(slice_waveform(y, SR, -5.0, 99.0)) == len(y)
    assert len(slice_waveform(y, SR, 2.0, 3.0)) == 0


def test_write_wav_round_trips(tmp_path):
    y = chord([261.63, 329.63, 392.00], 1.0)
    path = write_wav(y, SR, tmp_path / "out.wav")
    assert path.exists()
    assert np.allclose(load_waveform(path), y, atol=1e-3)


@requires_ffmpeg
def test_extract_audio_from_video(tiny_video, tmp_path):
    wav = extract_audio(tiny_video, cache_dir=tmp_path / "cache")
    assert wav.suffix == ".wav"
    y = load_waveform(wav)
    assert len(y) == pytest.approx(4.0 * SR, rel=0.05)


@requires_ffmpeg
def test_extract_audio_is_cached(tiny_video, tmp_path):
    cache = tmp_path / "cache"
    first = extract_audio(tiny_video, cache_dir=cache)
    mtime = first.stat().st_mtime_ns
    second = extract_audio(tiny_video, cache_dir=cache)
    assert first == second
    assert second.stat().st_mtime_ns == mtime, "segunda chamada reextraiu o áudio"


def test_extract_audio_passes_through_wav(wav_factory, tmp_path):
    """Um WAV já é o formato de trabalho — não passa pelo ffmpeg."""
    path = wav_factory(sine(440.0, 1.0))
    assert extract_audio(path, cache_dir=tmp_path / "cache") == path


def test_extract_audio_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_audio(tmp_path / "nope.mp4", cache_dir=tmp_path / "cache")
