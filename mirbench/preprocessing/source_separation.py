"""Source separation via BandIt Plus (ZFTurbo/MSST).

Modelo cinemático música/voz/efeitos — ref [56] do artigo OSSL (ISMIR 2025).
Pré-requisito: clone do ZFTurbo/Music-Source-Separation-Training apontado por
MIRBENCH_MSS_DIR, com o extra `ossl` instalado.

Checkpoint e config são baixados automaticamente para ~/.cache/mirbench/
na primeira chamada.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

_BANDIT_SR   = 44100
_CONFIG_URL  = (
    "https://github.com/ZFTurbo/Music-Source-Separation-Training"
    "/releases/download/v.1.0.3/config_dnr_bandit_bsrnn_multi_mus64.yaml"
)
_CKPT_URL    = (
    "https://github.com/ZFTurbo/Music-Source-Separation-Training"
    "/releases/download/v.1.0.3/model_bandit_plus_dnr_sdr_11.47.chpt"
)
_CONFIG_NAME = "config_dnr_bandit_bsrnn_multi_mus64.yaml"
_CKPT_NAME   = "model_bandit_plus_dnr_sdr_11.47.chpt"


def _cache_dir() -> Path:
    d = Path.home() / ".cache" / "mirbench"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(url: str, dest: Path) -> None:
    print(f"[source_separation] baixando {dest.name} …")
    urllib.request.urlretrieve(url, dest)
    print(f"[source_separation] {dest.name} salvo em {dest}")


def _ensure_model() -> tuple[Path, Path]:
    d = _cache_dir()
    config = d / _CONFIG_NAME
    ckpt   = d / _CKPT_NAME
    if not config.exists():
        _download(_CONFIG_URL, config)
    if not ckpt.exists():
        _download(_CKPT_URL, ckpt)
    return config, ckpt


def stem_path(item_dir: str | Path, sep_type: str = "cinematic") -> Path:
    """Caminho canônico do stem pré-computado: <item_dir>/stems/music_<sep_type>.wav.

    O arquivo não precisa existir — essa função só devolve o caminho esperado,
    sem criar diretórios nem verificar existência.
    """
    return Path(item_dir) / "stems" / f"music_{sep_type}.wav"


def separate_music_stem(y: np.ndarray, sr: int) -> np.ndarray:
    """Separa o stem de música de `y`, devolvendo array à mesma taxa `sr`.

    Requer MIRBENCH_MSS_DIR apontando para o clone de ZFTurbo/MSST e o extra
    `ossl` instalado.  O checkpoint é baixado automaticamente na primeira
    chamada.
    """
    mss_dir = os.environ.get("MIRBENCH_MSS_DIR")
    if not mss_dir:
        raise RuntimeError(
            "MIRBENCH_MSS_DIR não definido. Clone "
            "https://github.com/ZFTurbo/Music-Source-Separation-Training "
            "e exporte MIRBENCH_MSS_DIR=<caminho>."
        )
    mss_dir = Path(mss_dir)
    if not (mss_dir / "inference.py").exists():
        raise RuntimeError(
            f"inference.py não encontrado em {mss_dir}. "
            "Verifique se MIRBENCH_MSS_DIR aponta para a raiz do clone MSST."
        )

    config, ckpt = _ensure_model()

    # Resample para 44100 Hz e converter para stereo (BandIt Plus espera isso)
    y_f = y.astype(np.float32)
    if sr != _BANDIT_SR:
        y_f = librosa.resample(y_f, orig_sr=sr, target_sr=_BANDIT_SR)
    stereo = np.stack([y_f, y_f], axis=1)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_wav = tmp / "input.wav"
        out_dir = tmp / "out"
        out_dir.mkdir()

        sf.write(in_wav, stereo, _BANDIT_SR)

        subprocess.run(
            [
                sys.executable,
                str(mss_dir / "inference.py"),
                "--model_type",       "bandit",
                "--config_path",      str(config),
                "--start_check_point", str(ckpt),
                "--input_folder",     str(tmp),
                "--store_dir",        str(out_dir),
                "--force_cpu",
            ],
            check=True,
            cwd=str(mss_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        music_wav = out_dir / "input" / "music.wav"
        y_music, _ = sf.read(music_wav)

    # Stereo → mono
    if y_music.ndim > 1:
        y_music = y_music.mean(axis=1)

    # Resample de volta para sr original
    y_music = y_music.astype(np.float32)
    if sr != _BANDIT_SR:
        y_music = librosa.resample(y_music, orig_sr=_BANDIT_SR, target_sr=sr)

    return y_music
