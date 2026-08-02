"""Extração e manipulação de áudio.

Só demux: o áudio sai do container de vídeo como PCM mono 16 kHz e é usado como
está. Não há separação de fontes — o que chega aos métodos é a mistura completa
(música + efeitos + voz), igual ao que o TCC usava.
"""

from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np

SR = 16000
CACHE_DIRNAME = ".mirbench_cache"

# Formatos que já são áudio: dispensam o passo do ffmpeg.
_AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


def extract_audio(
    source: str | Path,
    cache_dir: str | Path | None = None,
    sr: int = SR,
) -> Path:
    """
    Demuxa `source` para um WAV mono `sr` Hz e devolve o caminho.

    O resultado é cacheado: chamar de novo com o mesmo vídeo não roda o ffmpeg
    outra vez, contanto que o WAV seja mais novo que o vídeo.
    """
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"arquivo não encontrado: {src}")
    if src.suffix.lower() in _AUDIO_SUFFIXES:
        return src

    cache = Path(cache_dir) if cache_dir is not None else src.parent / CACHE_DIRNAME
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{src.stem}_{sr}.wav"

    if out.exists() and out.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        return out

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg não encontrado no PATH — necessário para ler vídeo")

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src),
            "-vn", "-ac", "1", "-ar", str(sr),
            "-c:a", "pcm_s16le",
            str(out),
        ],
        check=True,
    )
    return out


def load_waveform(
    path: str | Path,
    sr: int = SR,
    duration: float | None = None,
) -> np.ndarray:
    """Carrega um arquivo de áudio como waveform mono float32."""
    import librosa  # import tardio: librosa custa ~2s para importar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(str(path), sr=sr, mono=True, duration=duration)
    return y


def slice_waveform(y: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    """Recorta [start, end) em segundos, truncando nos limites do sinal."""
    i = max(0, int(start * sr))
    j = min(len(y), int(end * sr))
    return y[i:j] if j > i else y[:0]


def write_wav(y: np.ndarray, sr: int, path: str | Path) -> Path:
    """Grava um waveform como WAV."""
    import soundfile as sf

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, y, sr)
    return out
