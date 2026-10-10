"""Fixtures de áudio sintético.

Nada aqui depende do dataset real: tudo é gerado em memória (senoides e silêncio),
para a suíte rodar em segundos.
"""

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mirbench.audio import SR  # noqa: E402  (fixtures acompanham o SR da biblioteca)


def has_dejavu_db() -> bool:
    """Testa se o MySQL do docker-compose (usado pelo Dejavu) está acessível."""
    host = os.environ.get("MIRBENCH_DB_HOST", "127.0.0.1")
    port = int(os.environ.get("MIRBENCH_DB_HOST_PORT", "3307"))
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


requires_docker_db = pytest.mark.docker


def has_torch() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def has_imagebind() -> bool:
    try:
        import imagebind  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def sine(freq: float, seconds: float, sr: int = SR, amplitude: float = 0.5) -> np.ndarray:
    """Senoide pura de `freq` Hz."""
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def chord(freqs: list[float], seconds: float, sr: int = SR) -> np.ndarray:
    """Soma de senoides — dá um croma com estrutura, ao contrário de um tom puro."""
    stacked = np.sum([sine(f, seconds, sr, amplitude=0.3) for f in freqs], axis=0)
    return (stacked / np.max(np.abs(stacked) + 1e-8) * 0.7).astype(np.float32)


def silence(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * seconds), dtype=np.float32)


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


requires_ffmpeg = pytest.mark.skipif(not has_ffmpeg(), reason="ffmpeg não encontrado no PATH")


@pytest.fixture
def wav_factory(tmp_path):
    """Escreve um array como WAV e devolve o caminho."""

    def _make(y: np.ndarray, name: str = "audio.wav", sr: int = SR) -> Path:
        path = tmp_path / name
        sf.write(path, y, sr)
        return path

    return _make


@pytest.fixture
def two_tone_wav(wav_factory):
    """10s de um acorde, 2s de silêncio, 10s de outro acorde bem distante."""
    y = np.concatenate([
        chord([261.63, 329.63, 392.00], 10.0),   # C maior
        silence(2.0),
        chord([369.99, 466.16, 554.37], 10.0),   # F# maior — o mais distante de C
    ])
    return wav_factory(y, "two_tone.wav")


@pytest.fixture
def tiny_video(tmp_path):
    """MP4 mínimo (vídeo preto + senoide) gerado pelo ffmpeg."""
    if not has_ffmpeg():
        pytest.skip("ffmpeg não encontrado no PATH")
    out = tmp_path / "video.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:r=5:d=4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4:sample_rate=44100",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(out),
        ],
        check=True,
    )
    return out


@pytest.fixture
def dataset_root(tmp_path, wav_factory):
    """Um dataset mínimo com dois items no layout novo."""
    root = tmp_path / "dataset"
    for item_id in ("item-a", "item-b"):
        item_dir = root / "items" / item_id
        refs = item_dir / "references"
        refs.mkdir(parents=True)
        (item_dir / "video.mp4").write_bytes(b"fake")
        sf.write(refs / "track_0001.wav", sine(440.0, 1.0), SR)
        sf.write(refs / "track_0002.wav", sine(880.0, 1.0), SR)
        ground_truth = {
            "item_id": item_id,
            "video_file": "video.mp4",
            "method": "ground_truth",
            "segments": [
                {"start_time": 0.0, "end_time": 10.0, "duration": 10.0,
                 "file": "track_0001.wav"},
            ],
        }
        (item_dir / "ground_truth.json").write_text(
            json.dumps(ground_truth, indent=2), encoding="utf-8"
        )
    return root
