# Instalação e preparação

## Requisitos do sistema

| Dependência | Versão mínima | Observação |
|---|---|---|
| **Python** | 3.11 | Testado em 3.11.x; 3.12 não validado |
| **ffmpeg** | 6.x ou 7.x | Extração de áudio dos vídeos (`extract_audio`) |
| **Git** | — | Necessário para instalar `dejavu` e `imagebind` via git |
| **Docker** | — | Necessário apenas para o método `dejavu` (MySQL) |
| **NVIDIA GPU + CUDA** | CUDA 12.8+ (driver ≥ 520) | Opcional; acelera a separação de fontes BandIt Plus (extra `ossl`) de ~2h/item para ~10min/item. Sem GPU, o processamento ocorre em CPU. |

> **ffmpeg no PATH**: `mirbench` chama `ffmpeg` e `ffprobe` como subprocessos. Verifique com `ffmpeg -version`.

---

## Instalação

### 1. Instalar o pacote base (inclui ferramentas de desenvolvimento e testes)

```bash
pip install -e ".[dev]"
```

Instala: `pydantic`, `librosa`, `scipy`, `numpy`, `mir_eval`, `pytest`, `soundfile`.

### 2. Extras opcionais

Instale apenas os extras correspondentes aos métodos que pretende utilizar.

#### Extra `dejavu` — fingerprinting acústico

```bash
pip install -e ".[dejavu]"
pip install --no-deps "git+https://github.com/worldveil/dejavu.git@master"
```

> O pacote `dejavu` não é instalado como dependência normal porque seu `setup.py` fixa versões incompatíveis com Python 3.11 (`numpy==1.17.2`, `scipy==1.3.1`). O flag `--no-deps` ignora essas restrições — os componentes de que `mirbench` necessita funcionam com as versões atuais.

Requer também o MySQL em execução — consulte a seção [Configuração do banco de dados](#configuração-do-banco-de-dados--dejavu).

#### Extra `encodec` — embeddings acústicos

```bash
pip install -e ".[encodec]"
```

Instala: `torch>=2.0`, `transformers>=4.40`. O checkpoint `facebook/encodec_32khz` é baixado automaticamente do HuggingFace Hub no primeiro uso.

> Para utilizar GPU com `encodec` e `imagebind`, instale o PyTorch com suporte a CUDA **antes** dos extras:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
> ```
> Substitua `cu128` pela versão de CUDA correspondente ao seu driver (`cu121`, `cu124`, `cu126`, `cu128`). Verifique a versão do driver com `nvidia-smi`.

#### Extra `imagebind` — embeddings semânticos

```bash
pip install -e ".[imagebind]"
```

Instala: `imagebind` (via git, licença **CC-BY-NC 4.0** — apenas uso não-comercial), `setuptools<81`.

O checkpoint `imagebind_huge` (~4,5 GB) é baixado automaticamente no primeiro uso.

> `imagebind/data.py` importa `pkg_resources`, removido do `setuptools` a partir da versão 81. O extra já fixa `setuptools<81` para contornar isso.

#### Extra `ossl` — segmentação por eventos musicais (BandIt Plus + PANNs)

```bash
pip install -e ".[ossl]"
pip install --no-deps asteroid
pip install asteroid-filterbanks pb-bss-eval
```

> `asteroid` falha ao compilar a extensão C `pesq` no Python 3.11 e no Windows. Instale-o com `--no-deps` e adicione as sub-dependências necessárias separadamente, conforme indicado acima.

Clone o repositório MSST (Music Source Separation Training) e configure a variável de ambiente:

```bash
git clone --depth=1 https://github.com/ZFTurbo/Music-Source-Separation-Training $HOME/msst
export MIRBENCH_MSS_DIR=$HOME/msst   # Windows: $env:MIRBENCH_MSS_DIR = "$HOME\msst"
```

O checkpoint BandIt Plus (~142 MB) e o CSV de labels do AudioSet são baixados automaticamente em `~/.cache/mirbench/` no primeiro uso.

> **Windows**: `wget` não está disponível por padrão. O `mirbench` contorna isso usando `urllib.request.urlretrieve` para todos os downloads automáticos.

---

#### Extra `nmfp` — fingerprint neural

O método `nmfp` ([Neural Audio Fingerprint](https://arxiv.org/pdf/2506.22661)) roda num ambiente Conda
próprio (`afp`, com TensorFlow), separado do ambiente do `mirbench`, por conflito de dependências.
Siga o [processo de instalação do repositório original](https://github.com/raraz15/neural-music-fp#installation)
para criar esse ambiente. O repositório distribui o `extraction.py` e o modelo pré-treinado `nmfp-triplet` (~200 MB, licença AGPLv3, `./download-models.sh`; o `config.yaml` fica em `pretrained_models/nmfp-triplet/config.yaml`). Ajuste as dependências dentro do ambiente:

```
conda activate afp

# 1. Desinstale completamente o numpy e tensorflow atuais (rode duas vezes se necessário)
pip uninstall -y numpy tensorflow

# 2. Instale as versões que têm compatibilidade binária perfeita para Python 3.11
pip install tensorflow==2.15.0 numpy==1.26.4 pandas

# 3. Instale o cudnn
conda install -c conda-forge cudnn
```

Depois aponte o `mirbench` para esse ambiente com três variáveis de ambiente (não há caminhos fixos no código):

| Variável | O que é |
|---|---|
| `MIRBENCH_NMFP_PYTHON` | Python do ambiente `afp` (ex.: `~/anaconda3/envs/afp/bin/python`) |
| `MIRBENCH_NMFP_CONFIG` | `config.yaml` do modelo `nmfp-triplet` (ex.: `pretrained_models/nmfp-triplet/config.yaml`) |
| `MIRBENCH_NMFP_EXTRACTION` | `extraction.py` do clone de `neural-music-fp` |

Sem elas, `--method nmfp` falha com uma mensagem listando as que faltam.

**No Windows** o `essentia` (importado pelo carregador de inferência do `nmfp`) não tem versão nativa, então o ambiente `afp` roda dentro do WSL2 (Ubuntu), e o `mirbench` o chama por um wrapper que converte os caminhos:

```bash
# 1) dentro do WSL: Python 3.11 + TensorFlow 2.13 (CPU) + essentia, sem sudo (uv com SHA-256 verificado)
bash scripts/nmfp/setup_wsl.sh
```

```powershell
# 2) no Windows (PowerShell): aponte o mirbench para o wrapper e para os arquivos dos autores
$env:MIRBENCH_NMFP_PYTHON     = "$PWD\scripts\nmfp\nmfp_wsl.cmd"
$env:MIRBENCH_NMFP_CONFIG     = "C:\caminho\neural-music-fp\logs\nmfp\fma-nmfp_deg\checkpoint\nmfp-triplet\config.yaml"
$env:MIRBENCH_NMFP_EXTRACTION = "C:\caminho\neural-music-fp\extraction.py"
mirbench bench-identification --dataset ./dataset --method nmfp -o results/bench_identification_nmfp.json
```

Notas: (i) em CPU o TensorFlow usa a oneDNN, cujo `LayerNorm` não aceita `float16` — o wrapper define `TF_ENABLE_ONEDNN_OPTS=0`; sem isso só o primeiro arquivo de cada chamada é processado e o resultado vira `unknown` (a ponte agora falha com erro explícito se faltar algum embedding); (ii) o `extraction.py` termina com `SIGTERM` mesmo em sucesso, e com um único arquivo grava `<saída>.npy` ao lado da pasta (ambos tratados pela ponte); (iii) a execução sobre os 20 itens leva ~80 min em CPU e reproduz o resultado dos autores bit a bit. Os embeddings das referências
ficam em cache em `<references>/.nmfp_cache/`.

## Layout do dataset

```
dataset/
└── items/
    └── <item_id>/
        ├── video.mp4              ← vídeo de gameplay (qualquer codec suportado pelo ffmpeg)
        ├── references/
        │   ├── faixa_0001.mp3     ← catálogo de referência do item
        │   └── faixa_0002.mp3
        └── ground_truth.json      ← anotações no schema de IdentificationResult
```

`ground_truth.json` segue o mesmo schema produzido por `mirbench identify`:

```json
{
  "item_id": "meu-item",
  "video_file": "video.mp4",
  "method": "ground_truth",
  "segments": [
    {"start_time": 10.5, "end_time": 51.4, "duration": 40.9, "file": "faixa_0001.mp3"}
  ]
}
```

---

## Configuração do banco de dados — Dejavu

O método `dejavu` requer um servidor MySQL. O `docker-compose.yml` inclui uma configuração pronta:

```bash
docker compose up -d
```

Isso sobe um container MySQL 8.0 na porta **3307** (para não conflitar com instâncias locais na 3306). As credenciais padrão são configuráveis via variáveis de ambiente:

| Variável | Padrão |
|---|---|
| `MIRBENCH_DB_HOST` | `127.0.0.1` |
| `MIRBENCH_DB_HOST_PORT` | `3307` |
| `MIRBENCH_DB_USER` | `root` |
| `MIRBENCH_DB_PASSWORD` | `dejavu` |
| `MIRBENCH_DB_NAME` | `dejavu` |

O banco é inicializado automaticamente na primeira execução do `dejavu` — não é necessário criar tabelas manualmente.

> O `mirbench` limpa e re-fingerprinta o banco a cada item processado, portanto o banco não precisa ser persistido entre execuções do benchmark. Os dados do catálogo de referências ficam em `items/<id>/references/`.

---

## Adicionando cenários ao banco de dados

O banco de dados do Dejavu é reconstruído automaticamente a partir dos arquivos de referência do dataset a cada execução do benchmark — não há estado persistente a gerenciar entre runs.

Para adicionar um novo cenário (item) ao benchmark:

1. Crie o diretório `dataset/items/<novo-item-id>/`.
2. Coloque o vídeo em `video.mp4`.
3. Adicione as faixas de referência em `references/*.mp3` (ou `.wav`).
4. Crie o `ground_truth.json` com as anotações de tempo e rótulo.
5. Execute o benchmark normalmente — o cache incremental (`results/bench_*.json`) garante que apenas o novo item será processado:

```bash
mirbench bench-all --dataset ./dataset
```

O Dejavu re-fingerprinta o catálogo de cada item do zero no início de cada identificação, portanto não é necessário nenhum passo adicional de "registro" no banco.
