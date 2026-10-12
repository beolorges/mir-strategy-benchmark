#!/usr/bin/env bash
# Monta o ambiente do método `nmfp` (equivalente ao conda "afp" dos autores) dentro do WSL2, sem sudo.
#
# Por que WSL: o carregador de inferência do nmfp importa `essentia`, que não tem versão para Windows.
# Python 3.11 via `uv` (binário oficial da release do GitHub, com SHA-256 verificado) + TensorFlow 2.13 (CPU)
# com as versões do environment.yaml dos autores (https://github.com/raraz15/neural-music-fp).
#
# Uso (dentro do WSL):  bash scripts/nmfp/setup_wsl.sh
# Variável opcional:    NMFP_ENV_DIR (padrão: $HOME/nmfp)
set -euo pipefail

ENV_DIR="${NMFP_ENV_DIR:-$HOME/nmfp}"
mkdir -p "$ENV_DIR" "$HOME/.local/bin"
cd "$ENV_DIR"

if [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "[setup] baixando o uv (release oficial) e verificando o SHA-256"
  base="https://github.com/astral-sh/uv/releases/latest/download"
  curl -fsSL -o uv.tar.gz "$base/uv-x86_64-unknown-linux-gnu.tar.gz"
  curl -fsSL -o uv.tar.gz.sha256 "$base/uv-x86_64-unknown-linux-gnu.tar.gz.sha256"
  expected="$(cut -d' ' -f1 uv.tar.gz.sha256)"
  actual="$(sha256sum uv.tar.gz | cut -d' ' -f1)"
  [ "$expected" = "$actual" ] || { echo "[setup] SHA-256 divergente; abortando"; exit 1; }
  tar -xzf uv.tar.gz
  install -m 0755 uv-x86_64-unknown-linux-gnu/uv "$HOME/.local/bin/uv"
  install -m 0755 uv-x86_64-unknown-linux-gnu/uvx "$HOME/.local/bin/uvx"
fi
export PATH="$HOME/.local/bin:$PATH"

echo "[setup] instalando o Python 3.11"
uv python install 3.11
[ -x "$ENV_DIR/venv/bin/python" ] || uv venv --python 3.11 "$ENV_DIR/venv"

echo "[setup] instalando as dependências"
uv pip install --python "$ENV_DIR/venv/bin/python" \
  "tensorflow==2.13.0" "keras==2.13.1" "numpy==1.24.3" "protobuf==4.25.6" \
  "essentia==2.1b6.dev1110" soundfile pyyaml "pandas==2.1.4" matplotlib

"$ENV_DIR/venv/bin/python" - <<'PY'
import importlib.metadata as m
for p in ("tensorflow", "keras", "numpy", "essentia", "soundfile", "pandas"):
    print(" ", p, m.version(p))
PY
echo "[setup] OK: python do ambiente em $ENV_DIR/venv/bin/python"
