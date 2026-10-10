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
para criar esse ambiente e obter o modelo treinado, e ajuste as dependências dentro dele:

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
| `MIRBENCH_NMFP_CONFIG` | `config.yaml` do modelo treinado (`nmfp-triplet`) |
| `MIRBENCH_NMFP_EXTRACTION` | `extraction.py` do clone de `neural-music-fp` |

Sem elas, `--method nmfp` falha com uma mensagem listando as que faltam. Os embeddings das referências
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

`--seg-method ground_truth` usa as fronteiras do próprio ground truth como entrada da identificação (nenhum segmentador roda): dá o **teto** do pipeline para um identificador — quanto ele erra quando a segmentação é perfeita, na mesma métrica. A diferença para o par real mede o custo da segmentação.

Para a métrica por trecho, use `--metric majority` (opcionalmente com `--min-confidence`, que habilita a abstenção e é registrado no JSON junto com a cobertura):

```bash
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method dejavu_tuned \
                        --metric majority -o results/bench_pipeline_fixed_grid_dejavu_tuned_majority.json
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method dejavu_tuned \
                        --metric majority --min-confidence 0.01 \
                        -o results/bench_pipeline_fixed_grid_dejavu_tuned_majority_conf001.json
```

O cache é ciente da métrica e do limiar: um item medido com outro `--min-confidence` é recalculado.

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
| `--runs-dir <dir>` | (`bench-identification`) Grava também o detalhe por segmento (`gt`, `pred`, `correct`, `confidence`) em `<dir>/bench_identification_<método>.json`; recalcula todos os itens |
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

### Identificação

| Método | Descrição | `confidence` |
|---|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — consulte `docker-compose.yml`. | Fração dos hashes do trecho que corresponderam à faixa identificada, em [0, 1]. |
| `dejavu_tuned` | `dejavu` com três constantes de fingerprint ajustadas para trilhas de jogos ([dataset-v2m](https://github.com/FelipeMarra/dataset-v2m-4-gameplay-videos-v1#tuning-dejavu)): `DEFAULT_FAN_VALUE` 15→10, `DEFAULT_AMP_MIN`→7, `PEAK_NEIGHBORHOOD_SIZE` 20→7. Mesma seleção de match (`matches[0]`, alinhamento temporal). | Idem `dejavu`. |
| `chroma` | Correlação de Pearson entre cromagramas CQT harmônicos contra o catálogo inteiro, com suporte a loop (testa múltiplas fases da referência). | Coeficiente de Pearson do candidato selecionado. |
| `encodec` | Embedding acústico via [Encodec](https://huggingface.co/facebook/encodec_32khz) (32 kHz): média temporal dos vetores contínuos do encoder (pré-quantização) dos primeiros 15 s do trecho, comparados por cosseno. Requer o extra `encodec`. | Similaridade de cosseno do candidato selecionado. |
| `imagebind` | Embedding semântico via [ImageBind](https://github.com/facebookresearch/ImageBind) (`imagebind_huge`, CC-BY-NC 4.0): 3 clipes de 2 s distribuídos ao longo do trecho (evita o colapso por embedding de segmentos longos que afeta o Encodec), comparados por cosseno. Requer o extra `imagebind`. | Similaridade de cosseno do candidato selecionado. |
| `nmfp` | Fingerprint neural ([Neural Audio FP](https://arxiv.org/pdf/2506.22661)): embeddings do trecho consultado (até 60 s) e das referências (primeiros 60 s) extraídos pelo repositório original num ambiente Conda separado; o candidato é o de maior similaridade de cosseno média alinhada no tempo. Requer o extra `nmfp`. | Similaridade de cosseno do melhor candidato. |

> `confidence` não é comparável entre métodos — cada um define sua própria escala.

---

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerâncias de 0,5 s e 3,0 s (padrão MIREX).
- **Identificação**: `segment_accuracy` — fração de trechos (por contagem) cujo rótulo previsto corresponde ao do ground truth. Medida sempre sobre as fronteiras do ground truth, isolando erros de classificação de erros de segmentação.
- **Pipeline** (`bench-pipeline`): `frame_accuracy` — fração de frames de 1 s nos quais o rótulo previsto pelo pipeline (segmentador + identificador) corresponde ao do ground truth. Frames não cobertos por nenhum segmento recebem o rótulo sentinela `__silence__`.
- **Pipeline, majority-vote** (`bench-pipeline --metric majority`): `majority_vote_accuracy` — por trecho **previsto**, acerta se o rótulo previsto é o do ground truth que mais tempo ocupa dentro do trecho (soma de sobreposição). Conta por trecho, não por tempo, e perdoa fronteiras imperfeitas; **não mede a cobertura** do que o pipeline deixou de prever. É complementar à `frame_accuracy`, não substituta, e os dois números não são comparáveis. Por padrão todo trecho conta (`unknown` conta como erro). Com `--min-confidence X`, trechos `unknown` ou com `confidence < X` viram abstenções (saem do cálculo) e o resultado traz `coverage`, a fração de trechos respondidos — sem olhar a cobertura, quem responde pouco pontua alto. A escala de `confidence` varia por método, então o limiar só vale dentro de um mesmo identificador.

---

## Resultados

Benchmark completo nos 20 itens validados do dataset (`results/bench_*.json`).

### Segmentação (boundary F-measure)

<!-- mirbench:results:segmentation -->
| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |
|---|---|---|---|---|---|---|
| `self_similarity` | 0.205 | 0.432 | 0.253 | 0.317 | 0.614 | 0.379 |
| `energy` | 0.125 | 0.293 | 0.140 | 0.228 | 0.443 | 0.225 |
<!-- /mirbench:results:segmentation -->

A auto-similaridade contribui de forma significativa: F1 aproximadamente o dobro em relação ao gate de energia isolado.

### Identificação (`segment_accuracy`, sobre as fronteiras do ground truth)

<!-- mirbench:results:identification -->
| Método | Sep. fontes | segment_accuracy |
|---|---|---|
| `nmfp` | — | 0.820 |
| `dejavu_tuned` | — | 0.731 |
| `dejavu` | — | 0.710 |
| `chroma` | `cinematic` | 0.630 |
| `chroma` | — | 0.611 |
| `dejavu` | `cinematic` | 0.605 |
| `encodec` | — | 0.378 |
| `imagebind` | `cinematic` | 0.369 |
| `encodec` | `cinematic` | 0.355 |
| `imagebind` | — | 0.328 |
<!-- /mirbench:results:identification -->

O fingerprint neural (`nmfp`, 0,82) lidera, seguido do fingerprinting exato (Dejavu: 0,71 sem ajuste, 0,73 com o ajuste do dataset-v2m) e do croma (0,61–0,63), todos bem à frente dos dois embeddings (encodec e imagebind, 0,33–0,38). Essa distância reflete a diferença de estratégia: Dejavu e croma comparam o trecho consultado contra o catálogo inteiro, enquanto encodec e imagebind reduzem cada candidato a um único vetor por uma janela curta (15 s e três clipes de 2 s, respectivamente) — descartando a maior parte da referência quando ela é mais longa que isso, o que é a norma no dataset (mediana de 71 s por faixa).

O ajuste `dejavu_tuned` (constantes de fingerprint do dataset-v2m) rende ~+2 pontos sobre o `dejavu` base — ganho pequeno neste dataset.

A separação de fontes ajuda o imagebind (+12,5%) e leva o croma a um ganho pequeno (+3,1%), mas piora encodec (−6,1%). Para o Dejavu a separação também não ajuda: fingerprinting por constellation map já é resistente a mistura de fundo por natureza (é assim que funciona sobre gravações de rádio/TV ruidosas no uso original), e o estágio de separação introduz artefatos próprios que custam mais do que ajudam. *(As linhas `cinematic` foram medidas antes da correção de retrieval top-1 do Dejavu; o delta exato de separação para o Dejavu será revisto num re-run.)*

A pasta `runs/` guarda o **detalhe por segmento** (`gt`, `pred`, `correct`, `confidence`) de rodadas do `bench-identification --runs-dir` para `chroma`, `dejavu` e `nmfp`. Os números de `results/` são o resumo que alimenta as tabelas; `runs/` serve para analisar erros (por exemplo, itens em que todos os métodos ficam abaixo de 0,2). As rodadas de `chroma` e `dejavu` em `runs/` foram feitas a 44,1 kHz com o código do commit `acb80a3` e dão 0,626 e 0,718 de média, próximas dos 0,611 e 0,710 de `results/`; a do `nmfp` (0,820) vem do código do commit `c088a81`.

### Pipeline end-to-end (`frame_accuracy`, resolução de 1 s)

<!-- mirbench:results:pipeline -->
| Segmentador | Identificador | Sep. fontes | frame_accuracy |
|---|---|---|---|
| `ground_truth` | `dejavu_tuned` | - | 0.768 |
| `fixed_grid` | `dejavu_tuned` | - | 0.579 |

**majority_vote_accuracy** (por trecho previsto; `cobertura` = fração de trechos respondidos; `limiar` = `min_confidence`, `—` = sem abstenção)

| Segmentador | Identificador | Sep. fontes | limiar | majority_vote_accuracy | cobertura |
|---|---|---|---|---|---|
| `fixed_grid` | `dejavu_tuned` | - | — | 0.614 | - |
<!-- /mirbench:results:pipeline -->

Com segmentação perfeita (`ground_truth`), o `dejavu_tuned` acerta o rótulo em 76,8% do tempo. Trocando a segmentação-oráculo pela grade cega de 10 s (`fixed_grid`), a acurácia cai para 57,9% — a segmentação custa **~19 pontos** de `frame_accuracy`.

O custo não é uniforme. Ele se concentra em itens com muito silêncio ou trechos curtos: `clock-tower` (jogo de horror, música esparsa) despenca de 0,99 para 0,13, porque a grade rotula **toda** janela de 10 s com alguma faixa e não tem como dizer "aqui não há música". Alguns itens até melhoram levemente com a grade (`f-zero`, `jurassic-park`, +0,08), onde o ground truth é esparso e a cobertura densa da grade acaba se alinhando melhor. Um segmentador que detecte silêncio (`self_similarity`, `music_events`) deve fechar boa parte dessa distância — comparação para um follow-up.

Na métrica por trecho (`--metric majority`, sem limiar: todo trecho conta), `fixed_grid` × `dejavu_tuned` dá 0,614 contra 0,579 em `frame_accuracy`: cada janela de 10 s é julgada pelo rótulo dominante, então janelas que cruzam uma troca de faixa deixam de ser penalizadas pelo tempo da faixa minoritária. Os dois números respondem a perguntas diferentes (ver *Métricas*) e não devem ser lidos como um ganho do método. Esse arquivo foi gerado antes de o JSON registrar `coverage`; no modo padrão a cobertura é 1,0 por definição.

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

## Testes

```bash
pytest                  # suíte completa, sem dependências externas
pytest -m docker        # inclui testes de integração do Dejavu (requer MySQL via docker compose up -d)
pytest -m torch         # inclui testes do Encodec (requer extra encodec)
pytest -m imagebind     # inclui testes do ImageBind (requer extra imagebind e checkpoint ~4,5 GB)
pytest -m ossl          # inclui testes de separação de fontes (requer extra ossl + MIRBENCH_MSS_DIR)
```
