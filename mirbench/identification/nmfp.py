"""Identificação por fingerprinting acústico via Neural Audio FP.

Devido a conflitos de dependências, esta implementação atua como uma ponte.
O ambiente principal (ex: mirbench) escreve os recortes de áudio em disco temporário
e invoca o script oficial `extraction.py` rodando dentro do ambiente Conda 'afp'.

Configuração por variáveis de ambiente (sem caminhos fixos no código):

    MIRBENCH_NMFP_PYTHON      python do ambiente Conda 'afp' (ex: ~/anaconda3/envs/afp/bin/python)
    MIRBENCH_NMFP_CONFIG      config.yaml do modelo treinado (nmfp-triplet)
    MIRBENCH_NMFP_EXTRACTION  extraction.py do repositório neural-music-fp

A extração acontece em lotes (batch), anulando o overhead de carregamento do TensorFlow.
As referências são cacheadas em um diretório '.nmfp_cache' para não precisarem
ser re-extraídas em rodadas futuras.

https://arxiv.org/pdf/2506.22661
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

import numpy as np

from mirbench.audio import slice_waveform, write_wav

UNKNOWN_LABEL = "unknown"

ENV_PYTHON = "MIRBENCH_NMFP_PYTHON"
ENV_CONFIG = "MIRBENCH_NMFP_CONFIG"
ENV_EXTRACTION = "MIRBENCH_NMFP_EXTRACTION"

env = os.environ.copy()
env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
env["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
env["TF_CPP_MIN_LOG_LEVEL"] = "2"


@dataclass(frozen=True)
class NmfpSettings:
    python: str
    config: Path
    extraction: Path


def load_settings() -> NmfpSettings:
    """Lê as três variáveis de ambiente do nmfp; levanta RuntimeError listando as ausentes."""
    names = (ENV_PYTHON, ENV_CONFIG, ENV_EXTRACTION)
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise RuntimeError(
            "método 'nmfp' não configurado: defina " + ", ".join(missing)
            + " (ver README, seção 'Extra NMFP')."
        )
    return NmfpSettings(
        python=os.environ[ENV_PYTHON],
        config=Path(os.environ[ENV_CONFIG]),
        extraction=Path(os.environ[ENV_EXTRACTION]),
    )


def _match_sequence(q: np.ndarray, r: np.ndarray, stride: int = 1) -> float:
    """Calcula a maior similaridade de cosseno média alinhada temporalmente."""
    t_q, _ = q.shape
    t_r, _ = r.shape

    if t_r < t_q:
        r = np.tile(r, (int(np.ceil(t_q / t_r)) + 1, 1))
        t_r = r.shape[0]

    sim_matrix = np.dot(q, r.T)

    best_score = -1.0
    for k in range(0, t_r - t_q + 1, stride):
        window_score = float(np.trace(sim_matrix[:, k : k + t_q]) / t_q)
        if window_score > best_score:
            best_score = window_score

    return float(max(0.0, best_score))


def _load_references(
    references_dir: Path,
    config_path: Path,
    extraction_script: Path,
    python_exec: str,
) -> dict[str, np.ndarray]:
    """Extrai referências delegando diretamente ao Python do env 'afp'."""
    cache_dir = references_dir / ".nmfp_cache"

    if not cache_dir.exists() or not list(cache_dir.glob("*.npy")):
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extraindo referências para o cache usando '{python_exec}'...")

        with tempfile.TemporaryDirectory(prefix="nmfp_refs_tmp_") as tmp_refs:
            tmp_refs_path = Path(tmp_refs)
            
            for audio_path in sorted(references_dir.iterdir()):
                if audio_path.is_file() and audio_path.suffix != ".npy" and not audio_path.name.startswith("."):
                    out_path = tmp_refs_path / audio_path.name
                    subprocess.run([
                        "ffmpeg", "-hide_banner", "-loglevel", "error", 
                        "-y", "-i", str(audio_path), "-t", "60", str(out_path)
                    ], check=False)

            cmd = [
                python_exec,
                str(extraction_script),
                str(tmp_refs_path), str(config_path), str(cache_dir)
            ]

            res = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)

            # Valida por arquivos gerados em vez do código de saída da GPU
            generated_npy = list(cache_dir.glob("*.npy"))
            if not generated_npy:
                error_msg = (
                    f"Falha ao extrair referências (nenhum .npy gerado).\n"
                    f"Comando: {' '.join(cmd)}\n\n"
                    f"--- ERRO (stderr) ---\n{res.stderr}\n"
                    f"--- SAÍDA (stdout) ---\n{res.stdout}"
                )
                raise RuntimeError(error_msg)

    refs: dict[str, np.ndarray] = {}

    for audio_path in sorted(references_dir.iterdir()):
        if audio_path.is_file() and audio_path.suffix != ".npy" and not audio_path.name.startswith("."):
            npy_path = cache_dir / audio_path.with_suffix(".npy").name
            if npy_path.exists():
                emb = np.load(npy_path)
                norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
                emb_norm = (emb / norm).astype(np.float32)
                refs[audio_path.name] = emb_norm

    return refs


def identify_nmfp(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
) -> list[tuple[str, float]]:
    """Reconhece trechos utilizando o script original de Neural Audio Fingerprinting."""
    settings = load_settings()
    config_path, extraction_script = settings.config, settings.extraction

    refs = _load_references(references_dir, config_path, extraction_script, settings.python)
    if not refs:
        return [(UNKNOWN_LABEL, 0.0)] * len(segments)

    tqdm.write(f"Current references_dir {references_dir}")

    predictions: list[tuple[str, float]] = []

    with tempfile.TemporaryDirectory(prefix="nmfp_queries_") as scratch:
        scratch_path = Path(scratch)
        queries_in = scratch_path / "in"
        queries_out = scratch_path / "out"
        queries_in.mkdir()
        queries_out.mkdir()

        valid_segments = []
        for idx, (start, end) in enumerate(tqdm(segments, total=len(segments), desc="segments embeddings")):
            end = min(end, start + 60.0)
            seg = slice_waveform(y, sr, start, end)
            if len(seg) >= sr:
                write_wav(seg, sr, queries_in / f"{idx}.wav")
                valid_segments.append(idx)

        if not valid_segments:
            return [(UNKNOWN_LABEL, 0.0)] * len(segments)

        cmd = [
            settings.python,
            str(extraction_script),
            str(queries_in),
            str(config_path),
            str(queries_out)
        ]

        res = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)

        if not list(queries_out.glob("*.npy")):
            print("--- ERRO REAL (STDOUT) ---")
            print(res.stdout)
            print("--- ERRO REAL (STDERR) ---")
            print(res.stderr)
            raise RuntimeError("Nenhum embedding de query foi gerado.")

        for idx in tqdm(range(len(segments)), desc="searching"):
            if idx not in valid_segments:
                predictions.append((UNKNOWN_LABEL, 0.0))
                continue

            npy_path = queries_out / f"{idx}.npy"
            if not npy_path.exists():
                predictions.append((UNKNOWN_LABEL, 0.0))
                continue

            emb = np.load(npy_path)
            norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
            seg_embedding = (emb / norm).astype(np.float32)

            scores = {name: _match_sequence(seg_embedding, ref_emb) for name, ref_emb in refs.items()}
            best = max(scores, key=scores.__getitem__)
            predictions.append((best, scores[best]))

    return predictions