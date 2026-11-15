# mirbench

**Musical Retrieval Identification Benchmarking** — CLI para avaliação desacoplada de segmentação e identificação musical em vídeos de gameplay.

O projeto avalia duas etapas de forma independente, sem qualquer pós-processamento (sem merge de trechos):

1. **Segmentação** — recebe o vídeo e devolve os intervalos de troca de música (tempos, sem rótulo).
2. **Identificação** — recebe o vídeo e os tempos, e devolve os mesmos intervalos com um rótulo (`file`) e uma confiança (`confidence`) anexados.

A identificação é sempre avaliada sobre as fronteiras do *ground truth* (segmentação oráculo), isolando o erro de classificação do erro de fronteira.

---

## Sumário

- [Requisitos do sistema](#requisitos-do-sistema)
- [Instalação](#instalação)
- [Layout do dataset](#layout-do-dataset)
- [Configuração do banco de dados — Dejavu](#configuração-do-banco-de-dados--dejavu)
- [Adicionando cenários ao banco de dados](#adicionando-cenários-ao-banco-de-dados)
- [Uso](#uso)
- [Métodos](#métodos)
- [Métricas](#métricas)
- [Resultados](#resultados)
- [Reproduzindo os resultados](#reproduzindo-os-resultados)
- [Testes](#testes)

---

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

---

## Uso

### Rodada única (um item)

```bash
# Etapa 1 — segmentação
mirbench segment --video dataset/items/<item_id>/video.mp4 \
                 --method self_similarity \
                 -o segments.json

# Etapa 2 — identificação
mirbench identify --video dataset/items/<item_id>/video.mp4 \
                  --segments segments.json \
                  --references dataset/items/<item_id>/references \
                  --method chroma \
                  -o labels.json
```

### Benchmarks isolados

```bash
# Segmentação — boundary F-measure vs. ground truth
mirbench bench-segmentation --dataset ./dataset --method self_similarity
mirbench bench-segmentation --dataset ./dataset --method energy
mirbench bench-segmentation --dataset ./dataset --method music_events   # requer extra ossl

# Identificação — segment_accuracy vs. ground truth (sobre fronteiras oráculo)
mirbench bench-identification --dataset ./dataset --method chroma
mirbench bench-identification --dataset ./dataset --method encodec
mirbench bench-identification --dataset ./dataset --method imagebind
mirbench bench-identification --dataset ./dataset --method dejavu       # requer MySQL
mirbench bench-identification --dataset ./dataset --method nmfp         # requer o extra nmfp (variáveis MIRBENCH_NMFP_*)

# Com separação de fontes (requer extra ossl + stems pré-computados)
mirbench precompute-separation --dataset ./dataset
mirbench bench-identification --dataset ./dataset --method chroma --source-separation cinematic
```

### Pipeline end-to-end

```bash
mirbench bench-pipeline --dataset ./dataset \
                        --seg-method self_similarity \
                        --id-method chroma \
                        -o results/bench_pipeline_self_similarity_chroma.json
```

`bench-pipeline` mede `frame_accuracy` — o único número que avalia segmentação e identificação em conjunto. O identificador roda sobre as fronteiras produzidas pelo segmentador, então as duas etapas contribuem para o erro. Não é executado pelo `bench-all`; requer escolha explícita do par segmentador/identificador.

Para a métrica por trecho, use `--metric majority` (opcionalmente com `--min-confidence`, que habilita a abstenção e é registrado no JSON junto com a cobertura):

```bash
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method dejavu_tuned \
                        --metric majority -o results/bench_pipeline_fixed_grid_dejavu_tuned_majority.json
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method dejavu_tuned \
                        --metric majority --min-confidence 0.01 \
                        -o results/bench_pipeline_fixed_grid_dejavu_tuned_majority_conf001.json
```

O cache é ciente da métrica e do limiar: um item medido com outro `--min-confidence` é recalculado.

Para analisar os erros do pipeline (hubs, janelas mistas, sobre-segmentação, voto entre janelas vizinhas), use `--runs-dir`, que grava a predição de **cada trecho previsto** além do resumo:

```bash
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method nmfp \
                        -o results/bench_pipeline_fixed_grid_nmfp.json --runs-dir runs
# → runs/fixed_grid_nmfp.json  (com --metric majority: runs/fixed_grid_nmfp_majority.json)
```

O arquivo de detalhe traz, por item, `effective_limit_sec` e a lista `segments` com todos os trechos, inclusive `unknown`: `start_time`, `end_time`, `pred`, `confidence` (exatamente como saíram do segmentador e do identificador, sem arredondar nem mesclar), `gt` (rótulo de GT majoritário no intervalo, o mesmo de `--metric majority`), `correct` (`pred == gt`), `gt_purity` (fração da duração do trecho ocupada pelo `gt`; 0 se não há GT) e `gt_labels` (nº de rótulos de GT distintos que se sobrepõem ao trecho). O `-o` (resumo em `results/`, fonte das tabelas) não muda de formato nem de números. Como o cache de `-o` não guarda detalhe por trecho, com `--runs-dir` um item só é reaproveitado se já tiver detalhe gravado; os demais são recalculados. Detalhes de itens fora da rodada (`--items`) são preservados, e um detalhe gravado com outra `--source-separation` é descartado.

### Todos os métodos de uma vez

```bash
mirbench bench-all --dataset ./dataset
mirbench update-readme   # só regrava as tabelas a partir de results/*.json, sem rodar nada
```

#### Flags comuns

| Flag | Descrição |
|---|---|
| `-o <arquivo.json>` | Salva o resultado e serve de cache incremental em rodadas futuras |
| `--items <id> [<id>...]` | Processa apenas os itens especificados |
| `--force` | Ignora o cache e recalcula todos os itens |
| `--force-items <id> [<id>...]` | Recalcula apenas os itens especificados, mantendo o restante do cache |
| `--limit <segundos>` | Limita o áudio processado por item (padrão: 1800 s) |
| `--runs-dir <dir>` | (`bench-identification`) Grava também o detalhe por segmento (`gt`, `pred`, `correct`, `confidence`) em `<dir>/bench_identification_<método>.json`; recalcula todos os itens. (`bench-pipeline`) Grava o detalhe de cada trecho previsto em `<dir>/<seg>_<id>[_majority].json`; recalcula só os itens sem detalhe (ver "Pipeline end-to-end") |
| `--source-separation cinematic` | Aplica separação de fontes BandIt Plus ao áudio de consulta antes da identificação |

---

## Métodos

Nenhum método aplica pós-processamento (merge de trechos, confidence-guided merge, same-label merge, sandwich merge) — decisão de escopo deliberada para isolar a contribuição de cada técnica.

### Segmentação

| Método | Descrição | Custo relativo |
|---|---|---|
| `self_similarity` | Novidade de Foote (2000): gate de energia/planaridade espectral detecta regiões musicais; picos da função de novidade sobre a matriz de auto-similaridade de croma (sincronizada por batida) cortam as trocas dentro delas. | Alto — HPSS, batida e croma por região |
| `energy` | Ablação de `self_similarity`: apenas o gate de energia/planaridade espectral, sem a etapa de novidade. Quantifica a contribuição isolada da auto-similaridade. | Baixo — apenas RMS e planaridade |
| `music_events` | Pipeline OSSL (arXiv:2506.12573, §3.1): separação de fontes BandIt Plus → detecção de silêncio por energia de frame (janela 20 ms, passo 20 ms) → mesclagem de gaps ≤ 1 s → filtro de duração ≥ 10 s → filtro PANNs Cnn14 (P(Music) ≥ 0,3). Requer o extra `ossl` e `MIRBENCH_MSS_DIR`. | Muito alto — separação de fontes + PANNs |
| `fixed_grid` | Grade fixa: janelas de 10 s a partir de 0, sem análise de conteúdo (nenhuma detecção de silêncio, nenhum filtro de duração). Último trecho parcial mantido. Linha de base — não decide nada, só recorta. | Nenhum |
| `gated_grid` | Grade com lacuna nos silêncios: o gate de energia/planaridade do `energy` acha as regiões de música e, dentro de cada uma, cortam-se janelas de 10 s a partir do início da região; onde não há música não há trecho. Sobra da região: janela própria se ≥ 5 s, senão absorvida pela última. Sem análise de troca de faixa. Com classificador perfeito o teto de `frame_accuracy` sobe de 0,841 (`fixed_grid`) para 0,889 (`experiments/segmentation_ablation/results/ceiling_table.md`). | Nenhum |

### Identificação

| Método | Descrição | `confidence` |
|---|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — consulte `docker-compose.yml`. | `fingerprinted_confidence` do Dejavu: fração dos hashes da **faixa de referência** escolhida que casaram com o trecho, em [0, 1] (até 09/2026 usava-se o `input_confidence`, a fração dos hashes do trecho). |
| `dejavu_tuned` | `dejavu` com três constantes de fingerprint ajustadas para trilhas de jogos ([dataset-v2m](https://github.com/FelipeMarra/dataset-v2m-4-gameplay-videos-v1#tuning-dejavu)): `DEFAULT_FAN_VALUE` 15→10, `DEFAULT_AMP_MIN`→7, `PEAK_NEIGHBORHOOD_SIZE` 20→7. Mesma seleção de match (`matches[0]`, alinhamento temporal). | Idem `dejavu`. |
| `chroma` | Correlação de Pearson entre cromagramas CQT harmônicos contra o catálogo inteiro, com suporte a loop (testa múltiplas fases da referência). | Coeficiente de Pearson do candidato selecionado. |
| `encodec` | Embedding acústico via [Encodec](https://huggingface.co/facebook/encodec_32khz) (32 kHz): média temporal dos vetores contínuos do encoder (pré-quantização) dos primeiros 60 s do trecho e da referência, comparados por cosseno. Requer o extra `encodec`. | Similaridade de cosseno do candidato selecionado. |
| `imagebind` | Embedding semântico via [ImageBind](https://github.com/facebookresearch/ImageBind) (`imagebind_huge`, CC-BY-NC 4.0): 3 clipes de 2 s distribuídos ao longo do trecho (evita o colapso por embedding de segmentos longos que afeta o Encodec), comparados por cosseno. Requer o extra `imagebind`. | Similaridade de cosseno do candidato selecionado. |
| `nmfp` | Fingerprint neural ([Neural Audio FP](https://arxiv.org/pdf/2506.22661)), com o modelo `nmfp-triplet` (pré-treinado público dos autores, ~200 MB no [Zenodo](https://doi.org/10.5281/zenodo.15719945)): embeddings do trecho consultado (até 60 s) e das referências (primeiros 60 s) extraídos pelo repositório original num ambiente Conda separado; o candidato é o de maior similaridade de cosseno média alinhada no tempo. Requer o extra `nmfp`. | Similaridade de cosseno do melhor candidato. |

> `confidence` não é comparável entre métodos — cada um define sua própria escala.

---

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerâncias de 0,5 s e 3,0 s (padrão MIREX).
- **Identificação**: `segment_accuracy` — fração de trechos (por contagem) cujo rótulo previsto corresponde ao do ground truth. Medida sempre sobre as fronteiras do ground truth, isolando erros de classificação de erros de segmentação.
- **Pipeline** (`bench-pipeline`): `frame_accuracy` — fração de frames de 1 s nos quais o rótulo previsto pelo pipeline (segmentador + identificador) corresponde ao do ground truth. Frames não cobertos por nenhum segmento recebem o rótulo sentinela `__silence__`.
- **Pipeline, majority-vote** (`bench-pipeline --metric majority`): `majority_vote_accuracy` — por trecho **previsto**, acerta se o rótulo previsto é o do ground truth que mais tempo ocupa dentro do trecho (soma de sobreposição). Conta por trecho, não por tempo, e perdoa fronteiras imperfeitas; **não mede a cobertura** do que o pipeline deixou de prever. É complementar à `frame_accuracy`, não substituta, e os dois números não são comparáveis. Por padrão todo trecho conta (`unknown` conta como erro). Com `--min-confidence X`, trechos `unknown` ou com `confidence < X` viram abstenções (saem do cálculo) e o resultado traz `coverage`, a fração de trechos respondidos — sem olhar a cobertura, quem responde pouco pontua alto. A escala de `confidence` varia por método, então o limiar só vale dentro de um mesmo identificador.

---

## Resultados

Benchmark completo nos 20 itens validados do dataset (`results/bench_*.json`), regenerado em 10/2026 com o código desta versão: áudio a 44,1 kHz, primeiros 30 min de cada vídeo e stems `cinematic` regenerados a 44,1 kHz. O `nmfp` foi reproduzido com o ambiente descrito em *Extra `nmfp`*.

### Segmentação (boundary F-measure)

<!-- mirbench:results:segmentation -->
| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |
|---|---|---|---|---|---|---|
| `energy` | 0.412 | 0.312 | 0.312 | 0.632 | 0.461 | 0.466 |
| `self_similarity` | 0.231 | 0.376 | 0.243 | 0.370 | 0.577 | 0.387 |
| `fixed_grid` | 0.041 | 0.108 | 0.055 | 0.173 | 0.472 | 0.233 |
<!-- /mirbench:results:segmentation -->

Ambos os métodos de segmentação superam com folga a grade cega (`fixed_grid`, F1@3 s 0,233): `energy` +0,23 (IC 95% da diferença pareada, por bootstrap sobre os itens: +0,10 a +0,37) e `self_similarity` +0,15 (+0,11 a +0,20). Entre os dois, o gate de energia isolado (`energy`, 0,466) não é pior que a segmentação completa por auto-similaridade (`self_similarity`, 0,387): a diferença (+0,08, IC 95% de −0,02 a +0,18; 12 itens a favor, 8 contra) é indistinguível de zero com 20 itens. A novidade de Foote sobre o croma **sobre-segmenta** (1.398 cortes contra 746 reais) e o `energy` sub-segmenta (409). A conclusão anterior deste README — de que a auto-similaridade dobrava o F1 do gate de energia — vinha de uma medição do `energy` sobre o vídeo inteiro, enquanto o ground truth cobre só os 30 primeiros minutos, o que inflava os falsos positivos; ela foi refeita com o protocolo atual.

### Identificação (`segment_accuracy`, sobre as fronteiras do ground truth)

<!-- mirbench:results:identification -->
| Método | Sep. fontes | segment_accuracy |
|---|---|---|
| `nmfp` | — | 0.820 |
| `dejavu_tuned` | — | 0.731 |
| `dejavu` | `cinematic` | 0.714 |
| `dejavu` | — | 0.710 |
| `dejavu_tuned` | `cinematic` | 0.709 |
| `chroma` | — | 0.626 |
| `chroma` | `cinematic` | 0.624 |
| `encodec` | — | 0.444 |
| `encodec` | `cinematic` | 0.436 |
| `imagebind` | `cinematic` | 0.389 |
| `imagebind` | — | 0.329 |
<!-- /mirbench:results:identification -->

O fingerprint neural (`nmfp`, 0,82) lidera, seguido do fingerprinting exato (Dejavu: 0,71 sem ajuste, 0,73 com o ajuste do dataset-v2m) e do croma (0,63), todos bem à frente do Encodec (0,44) e do ImageBind (0,33). Essa distância reflete a diferença de estratégia: Dejavu e croma comparam o trecho consultado contra o catálogo inteiro, enquanto encodec e imagebind reduzem cada candidato a um único vetor por uma janela curta (60 s e três clipes de 2 s, respectivamente) — descartando parte da referência quando ela é mais longa que isso, o que é a norma no dataset (mediana de 71 s por faixa).

**Procedência das linhas.** Todas as linhas foram regeneradas em 10/2026 com o código desta versão e os stems `cinematic` a 44,1 kHz. O `dejavu` e o `dejavu_tuned` reproduziram exatamente os valores anteriores. O `nmfp` — rodado originalmente por Felipe Marra em 04/09/2026 (commit `c088a81`) — foi **reproduzido exatamente** (0,8199; 0 dos 20 itens e 0 das 746 previsões diferentes) com o modelo pré-treinado público `nmfp-triplet` dos autores (treinado em FMA, não nas trilhas deste dataset), o que descarta a hipótese de um modelo ajustado a estes jogos.

O ajuste `dejavu_tuned` (constantes de fingerprint do dataset-v2m) rende ~+2 pontos sobre o `dejavu` base (0,731 contra 0,710) — ganho pequeno e, com 20 itens, indistinguível de zero (IC 95% da diferença pareada de −0,02 a +0,05). Já o `nmfp` supera o `dejavu_tuned` por +0,09 (IC 95% de +0,02 a +0,17; 13 itens a favor, 5 contra). O `dejavu` não supera o croma de forma conclusiva (+0,08, IC 95% de −0,03 a +0,18), mas o `dejavu_tuned` sim (+0,11, de +0,01 a +0,18); o croma supera o Encodec (+0,18, de +0,06 a +0,31).

**Separação de fontes (linhas `cinematic`).** Diferença pareada entre a mesma configuração com e sem separação (IC 95% por bootstrap sobre os itens): `imagebind` **+0,060** (+0,018 a +0,104; melhora em 13 dos 20 itens), `dejavu_tuned` −0,023 (−0,061 a +0,006), `encodec` −0,008 (−0,080 a +0,052), `chroma` −0,002 (−0,037 a +0,029) e `dejavu` +0,004 (−0,029 a +0,032). Só o `imagebind` ganha de forma distinguível de zero; para os demais a separação de fontes não faz diferença mensurável — o que é esperado do fingerprinting por constellation map (o Dejavu já é resistente à mistura de fundo por construção) e do croma, que não depende do timbre da voz/efeitos. Os valores antigos desta seção (por exemplo, `encodec` −20%) vinham de comparar linhas medidas com configurações diferentes de código e de stems (16 kHz).

A pasta `runs/` guarda o **detalhe por segmento** (`gt`, `pred`, `correct`, `confidence`) de rodadas do `bench-identification --runs-dir` para `chroma`, `dejavu` e `nmfp`. Os números de `results/` são o resumo que alimenta as tabelas; `runs/` serve para analisar erros (por exemplo, itens em que todos os métodos ficam abaixo de 0,2). As rodadas de `chroma` e `dejavu` em `runs/` foram feitas a 44,1 kHz com o código do commit `acb80a3` e dão 0,626 e 0,718 de média, próximas dos 0,611 e 0,710 de `results/`; a do `nmfp` (0,820) vem do código do commit `c088a81`.

### Pipeline end-to-end (`frame_accuracy`, resolução de 1 s)

<!-- mirbench:results:pipeline -->
| Segmentador | Identificador | Sep. fontes | frame_accuracy |
|---|---|---|---|
| `gated_grid` | `nmfp` | - | 0.717 |
| `fixed_grid` | `nmfp` | - | 0.664 |
| `self_similarity` | `nmfp` | - | 0.656 |
| `self_similarity` | `dejavu_tuned` | - | 0.588 |
| `fixed_grid` | `dejavu_tuned` | - | 0.579 |
| `energy` | `nmfp` | - | 0.481 |
| `energy` | `dejavu_tuned` | - | 0.480 |
| `self_similarity` | `chroma` | - | 0.391 |
| `energy` | `chroma` | - | 0.388 |
| `fixed_grid` | `chroma` | - | 0.185 |

**majority_vote_accuracy** (por trecho previsto; `cobertura` = fração de trechos respondidos; `limiar` = `min_confidence`, `—` = sem abstenção)

| Segmentador | Identificador | Sep. fontes | limiar | majority_vote_accuracy | cobertura |
|---|---|---|---|---|---|
| `self_similarity` | `nmfp` | - | — | 0.723 | 1.000 |
| `fixed_grid` | `nmfp` | - | — | 0.702 | 1.000 |
| `self_similarity` | `dejavu_tuned` | - | — | 0.626 | 1.000 |
| `fixed_grid` | `dejavu_tuned` | - | — | 0.614 | 1.000 |
| `energy` | `nmfp` | - | — | 0.558 | 1.000 |
| `energy` | `dejavu_tuned` | - | — | 0.547 | 1.000 |

**selective_accuracy** (grade de 1 s só sobre o tempo que passou pelo filtro de confiança; `perda` = fração do tempo descartada; `confiança` = confidence média do que ficou; `frame_accuracy` = a métrica padrão com o descarte; `limiar` = `min_confidence`, `—` = sem descarte)

| Segmentador | Identificador | Sep. fontes | limiar | selective_accuracy | perda | confiança | frame_accuracy |
|---|---|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | - | 0.35 | 0.756 | 0.219 | 0.630 | 0.657 |
<!-- /mirbench:results:pipeline -->

O segmentador pesa mais que o identificador. Com a grade cega de 10 s (`fixed_grid`), o `nmfp` acerta o rótulo em **66,5%** do tempo (`frame_accuracy`) e **70,2%** dos trechos (`majority_vote_accuracy`); com o `self_similarity`, em **65,7%** e **72,3%**; com o `energy`, em 48,1% e 55,8%. O `self_similarity` e a grade são equivalentes (−0,008 de `frame_accuracy`, IC 95% de −0,07 a +0,06; +0,021 de `majority_vote_accuracy`, de −0,007 a +0,049), e ambos superam o `energy` (+0,18 de `frame_accuracy` nos dois casos; IC 95% de +0,10 a +0,26 para o `self_similarity`). A grade supera o `energy` por +0,18 de `frame_accuracy` (IC 95% de +0,07 a +0,31; melhor em 14 dos 20 itens) e +0,14 de `majority_vote_accuracy` (+0,05 a +0,26). Sobre o `self_similarity`, o `nmfp` supera o `dejavu_tuned` por +0,069 de `frame_accuracy` (IC 95% de −0,005 a +0,15, no limite) e +0,097 de `majority_vote_accuracy` (+0,02 a +0,19). O `nmfp` supera o `dejavu_tuned` sobre a grade por +0,085 de `frame_accuracy` (IC 95% de +0,02 a +0,17; 13 itens a favor, 7 contra) e +0,088 de `majority_vote_accuracy` (+0,02 a +0,18), mas **não** sobre o `energy` (+0,001, de −0,07 a +0,07, em `frame_accuracy`; +0,010, de −0,12 a +0,10, em `majority_vote_accuracy`): quando a segmentação erra muito, o ganho do identificador desaparece. Sobre o `chroma`, o `nmfp` ganha +0,48 com a grade (nos 20 itens), +0,27 com o `self_similarity` (+0,20 a +0,34) e +0,09 com o `energy` (+0,03 a +0,16): a correlação cromática precisa de janelas longas e desaba com os 10 s da grade (18,5%). As duas métricas do `nmfp` foram calculadas a partir de uma única identificação por item.

**`gated_grid` (grade só dentro das regiões de música).** Com o `nmfp`, `frame_accuracy` de 0,717 contra 0,664 da `fixed_grid` (+0,053, IC 95% da diferença pareada de +0,020 a +0,097; melhor em 14 dos 20 itens, pior em 5) e 0,656 do `self_similarity` (+0,061, de +0,027 a +0,099). O ganho vem de não rotular o tempo sem música: o teto com classificador perfeito sobe de 0,841 para 0,889 (`experiments/segmentation_ablation/results/ceiling_table.md`). O `clock-tower`, em que 86% do tempo não tem música anotada, contribui com +0,374; sem ele a diferença média é ≈ +0,037. Descartar janelas de baixa confiança **não** melhora a `frame_accuracy` (validação deixando um item de fora: −0,016, IC 95% de −0,048 a +0,000): a confiança do `nmfp` separa mal as janelas sem música (AUC 0,76) e só aumenta a precisão do que sobra (0,705 → 0,746 ao descartar 10% do tempo, com 91% da música retida; ver `experiments/segmentation_ablation/results/confidence_discard_gated_grid_nmfp.md`).

**Métrica seletiva (`--metric selective --min-confidence X`).** Etapa de abstenção por confiança no pipeline: trechos com `confidence < X` são descartados inteiros (sem merge) e a grade de 1 s é medida só sobre o tempo que ficou. Reporta o acerto do que ficou (`selective_accuracy`), a taxa de perda (fração do tempo sem resposta, que inclui o que o gate já deixava descoberto: 5,5% no `gated_grid`) e a confiança média do que ficou. Com `gated_grid` × `nmfp`, o acerto sobe de 0,700 (sem descarte) para 0,744 em X = 0,30 (perda 17,5%) e 0,760 em X = 0,40 (perda 28,0%), médias dos itens. A `frame_accuracy` com o descarte cai (0,717 → 0,674 → 0,639), porque o que sai é principalmente música certa: em X = 0,30 o tempo descartado é 57% música certa, 32% música errada e 11% sem música. A confiança média sobe com o limiar quase por construção (ver a tabela do relatório).

A escala da confiança do `nmfp` muda de jogo para jogo (mediana dos acertos de 0,23 no `bust-a-move` a 0,91 no `simcity`), e 58% dos acertos com confiança < 0,30 vêm só do `bust-a-move`. `experiments/segmentation_ablation/confidence_normalization.py` testa reescalar a confiança por jogo antes do corte (min-max, min-max robusta e ranking), sempre comparando à mesma perda total. Com o `gated_grid` × `nmfp`, a min-max por jogo dá +0,03 a +0,04 de acerto por tempo contra a confiança crua em perdas de 20% a 40% (IC 95% de +0,002 a +0,098 em 30%, e cruzando zero em 20%); a `frame_accuracy` continua sem melhorar (máximo 0,721 contra 0,717 sem descarte). Relatório em `experiments/segmentation_ablation/results/confidence_normalization_gated_grid_nmfp.md`.

O resultado não é uniforme entre os itens. A grade rotula **toda** janela de 10 s com alguma faixa e não tem como dizer "aqui não há música": em `clock-tower` (jogo de horror, música esparsa; 9 trechos no ground truth) ela fica em 0,13 de `frame_accuracy` com o `nmfp`, contra 0,51 do `energy`, que detecta o silêncio. Já o `energy` sub-segmenta vários itens, e o pipeline atribui **um rótulo por segmento**, de modo que um segmento longo que cobre várias faixas erra todas menos uma: `simcity` (1 segmento contra 21 no ground truth) fica em 0,03 com o `energy` e 0,90 com a grade; `super-mario-kart` (5 contra 76), em 0,05 e 0,81. Por isso a F1 de fronteiras não prediz o desempenho de ponta a ponta. Com o `dejavu_tuned`, o `self_similarity` (1.398 segmentos) fica em 58,8% — indistinguível da grade cega (+0,009, IC 95% de −0,05 a +0,07) e 0,11 acima do `energy` (+0,04 a +0,18) — e, com o `chroma`, em 39,1%, equivalente ao `energy` (+0,003) e **0,21 acima da grade** (+0,16 a +0,26). O `music_events` ainda não foi medido no pipeline.

Na métrica por trecho (`--metric majority`, sem limiar: todo trecho conta), `fixed_grid` × `dejavu_tuned` dá 0,614 contra 0,579 em `frame_accuracy`: cada janela de 10 s é julgada pelo rótulo dominante, então janelas que cruzam uma troca de faixa deixam de ser penalizadas pelo tempo da faixa minoritária. Os dois números respondem a perguntas diferentes (ver *Métricas*) e não devem ser lidos como um ganho do método. O mesmo vale para o `nmfp` (0,702 contra 0,665 com a grade; 0,723 contra 0,657 com o `self_similarity`; 0,558 contra 0,481 com o `energy`). Em todos a cobertura é 1,0 (sem limiar).

---

## Reproduzindo os resultados

As tabelas de resultados acima ficam entre marcadores HTML (`<!-- mirbench:results:* -->`) e são gerenciadas por código — **não edite os números manualmente**. Para reproduzir:

```bash
# Todos os benchmarks de segmentação e identificação (incremental — processa apenas itens ausentes do cache)
mirbench bench-all --dataset ./dataset

# Com separação de fontes (requer extra ossl)
mirbench precompute-separation --dataset ./dataset   # pré-computa stems BandIt Plus (~10 min/item com GPU)
mirbench bench-identification --dataset ./dataset --method chroma    --source-separation cinematic -o results/bench_identification_chroma_cinematic.json
mirbench bench-identification --dataset ./dataset --method encodec   --source-separation cinematic -o results/bench_identification_encodec_cinematic.json
mirbench bench-identification --dataset ./dataset --method imagebind --source-separation cinematic -o results/bench_identification_imagebind_cinematic.json
mirbench bench-identification --dataset ./dataset --method dejavu    --source-separation cinematic -o results/bench_identification_dejavu_cinematic.json

# Atualizar as tabelas do README a partir dos JSONs existentes
mirbench update-readme
```

O mecanismo de cache é incremental: cada `results/bench_*.json` armazena os resultados por item. Ao rodar novamente, apenas os itens ausentes do arquivo são processados — adicionar um novo item ao dataset implica recalcular apenas esse item. Para forçar recálculo completo: `--force`. Para recalcular itens específicos: `--force-items <id>`.

`bench-all` continua em frente caso um método falhe (por exemplo, Dejavu sem MySQL disponível), reportando as falhas ao final.

---

### Custo computacional medido

Medido numa máquina com 20 threads de CPU, 15,7 GB de RAM e uma RTX 3060 de 6 GB, sobre os 20 itens (30 min de áudio cada). Os valores são tempos de parede de uma rodada completa com `--force`.

| Etapa | Tempo | Pico de memória comprometida |
|---|---|---|
| Segmentação `fixed_grid` / `energy` | < 1 min | baixo |
| Segmentação `self_similarity` | ~70 min | ~10 GB |
| Identificação `dejavu` / `dejavu_tuned` (+ MySQL) | ~20 min cada | ~2 GB |
| Identificação `encodec` (GPU) | ~11 min | ~6 GB |
| Identificação `chroma` | ~108 min | ~5 GB |
| Identificação `imagebind` (GPU) | ~39 min | ~16 GB |
| Identificação `nmfp` (CPU, WSL2) | ~79 min | VM do WSL ≤ 7,6 GB |
| Separação de fontes BandIt Plus (GPU), 20 itens | ~194 min (~10 min/item) | ~15 GB |
| Pipeline `energy` × `dejavu_tuned` / × `chroma` | ~25 min / ~95 min | ~5 GB |
| Pipeline `self_similarity` × `dejavu_tuned` / × `chroma` | ~81 min / ~161 min | ~10 GB |
| Pipeline `fixed_grid` / `energy` × `nmfp` (duas métricas, uma identificação) | ~39 min / ~34 min | VM do WSL ≤ 7,6 GB |
| Pipeline `self_similarity` × `nmfp` (duas métricas, uma identificação) | ~94 min | ~11,5 GB (segmentação) |

Espaço em disco: o cache de áudio a 44,1 kHz (`<item>/.mirbench_cache/`) ocupa ~1,2 GB por item (~28 GB para os 20 itens), além dos stems (~150 MB por item). **Memória no Windows:** o limite real é a memória *comprometida* (RAM + arquivo de paginação), não a RAM física; um processo CUDA como o `imagebind` compromete ~16 GB sozinho. Rode **uma etapa pesada por vez** e feche navegadores antes das etapas de GPU.

## Testes

```bash
pytest                  # suíte completa, sem dependências externas
pytest -m docker        # inclui testes de integração do Dejavu (requer MySQL via docker compose up -d)
pytest -m torch         # inclui testes do Encodec (requer extra encodec)
pytest -m imagebind     # inclui testes do ImageBind (requer extra imagebind e checkpoint ~4,5 GB)
pytest -m ossl          # inclui testes de separação de fontes (requer extra ossl + MIRBENCH_MSS_DIR)
pytest experiments      # testes do harness de ablação (fora do `testpaths` padrão)
```

## Experimentos

`experiments/segmentation_ablation/` é um harness de pesquisa, **fora do pacote `mirbench`**: não registra métodos novos nem alimenta as tabelas de resultados acima. Ele ablaciona o gate de energia e a novidade de Foote do `self_similarity` (tamanho do kernel, features, janela, picos), com validação deixando um item de fora, e mede o teto do pipeline com rótulo oráculo.

```bash
# 1. Features por item (cache atômico em experiments/segmentation_ablation/.feature_cache/, ignorado pelo git)
python -m experiments.segmentation_ablation.run cache --dataset ./dataset --mem-cap-gb 12
# 2. Confere que o baseline do harness reproduz results/bench_segmentation_*.json
python -m experiments.segmentation_ablation.run check --dataset ./dataset
# 3. Grade pré-declarada (rodada 1: 1.200 configurações; --round 2: rodada exploratória de 216)
python -m experiments.segmentation_ablation.run grid --dataset ./dataset [--round 2]
# 4. Tetos com classificador perfeito por segmentador (A*_∅ e A*_C), composição dos trechos e razão pipeline/teto
python -m experiments.segmentation_ablation.ceiling_table --dataset ./dataset [--include-round2]
# 5. Simula o descarte de janelas de baixa confiança sobre o detalhe por trecho de um pipeline (runs/<seg>_<id>.json)
python -m experiments.segmentation_ablation.confidence_discard --dataset ./dataset --detail runs/gated_grid_nmfp.json
# 5b. Ablation: normaliza a confiança por jogo (min-max, robusta, ranking) antes do corte e compara à mesma perda
python -m experiments.segmentation_ablation.confidence_normalization --dataset ./dataset --detail runs/gated_grid_nmfp.json
# 6. Pipeline ponta a ponta com a melhor configuração da rodada 2 (precisa das variáveis MIRBENCH_NMFP_*)
python -m experiments.segmentation_ablation.pipeline_check run --dataset ./dataset
python -m experiments.segmentation_ablation.pipeline_check report --dataset ./dataset
```

Os relatórios ficam em `experiments/segmentation_ablation/results/` (`report.md` da rodada 1, `round2/report.md` e `pipeline_selfsim_nmfp/`). A rodada 2 é **exploratória**: a grade e o critério foram escolhidos depois de ver a rodada 1, então serve para gerar hipóteses, não para confirmá-las. Medida de memória: a etapa `cache` do `foote` compromete ~10 GB (teto aplicado por Job Object do Windows; ver `memcap.py`).
