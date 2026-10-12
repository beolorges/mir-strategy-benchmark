#!/usr/bin/env bash
# Executa o `extraction.py` do nmfp dentro do WSL a pedido do mirbench (que roda no Windows).
#
# O mirbench chama (via nmfp_wsl.cmd):   <extraction.py> <dir_audios> <config.yaml> <dir_saida>
# Argumentos que sejam caminhos Windows (C:\... ou C:/...) são convertidos com `wslpath`.
#
# Variáveis opcionais:
#   NMFP_WSL_PYTHON   python do ambiente (padrão: $HOME/nmfp/venv/bin/python)
#   OMP_NUM_THREADS   threads de CPU (padrão: 8)
set -e
args=()
for a in "$@"; do
  if [[ "$a" =~ ^[A-Za-z]:[\\/] ]]; then
    args+=("$(wslpath -u "$a")")
  else
    args+=("$a")
  fi
done

export TF_CPP_MIN_LOG_LEVEL=2
# Em CPU a oneDNN troca o LayerNorm por _MklLayerNorm, que não aceita float16 (o modelo usa mixed_float16):
# sem isto só o primeiro arquivo de cada chamada é processado e o resto falha em silêncio.
export TF_ENABLE_ONEDNN_OPTS=0
export CUDA_VISIBLE_DEVICES=-1   # CPU: o TensorFlow 2.13 do WSL não enxerga a GPU sem CUDA 11.8 + cuDNN 8.6
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# Sem `exec`: o extraction.py chama os.setpgrp(), que falha com EPERM se o Python for líder de sessão.
# O script dos autores também encerra com SIGTERM no fim, mesmo em sucesso; quem valida é o mirbench (pelos .npy).
set +e
"${NMFP_WSL_PYTHON:-$HOME/nmfp/venv/bin/python}" "${args[@]}"
exit $?
