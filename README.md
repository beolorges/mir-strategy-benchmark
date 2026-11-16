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

Benchmark completo nos **19 itens** validados do dataset (`results/bench_*.json`), com o **ground truth revisado à mão** (ver *Revisão do ground truth* abaixo) e o código desta versão: áudio a 44,1 kHz e primeiros 30 min de cada vídeo. O `harvest-moon` saiu das contas (seu GT estava incorreto e fica fora até ser refeito; a pasta está em `dataset\_excluded`), então todas as médias são sobre 19 itens. O `nmfp` foi reproduzido com o ambiente descrito em *Extra `nmfp`*. Todos os números desta seção — incluindo as diferenças pareadas, com IC 95% por bootstrap sobre os itens — foram recalculados depois da revisão do GT; os de versões anteriores (20 itens, GT original) não são comparáveis.

**Revisão do ground truth.** O GT foi revisado ouvindo os vídeos, a partir dos trechos que nenhum identificador acertava (detalhes em `docs/gt_revision/`). **Viés conhecido:** a revisão só olhou trechos que os métodos erravam, e em todos os casos a resposta dos métodos estava certa; os números sobem por construção e os jogos revisados deixam de ser uma medida independente dos modelos (não houve auditoria dos trechos que os métodos acertam). Não foram revisados `doom`, `f-zero`, `jurassic-park`, `clock-tower` e `street-fighter-ii`. O `harvest-moon` está fora até o GT ser refeito.

### Segmentação (boundary F-measure)

<!-- mirbench:results:segmentation -->
| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |
|---|---|---|---|---|---|---|
| `energy` | 0.432 | 0.325 | 0.326 | 0.659 | 0.474 | 0.483 |
| `self_similarity` | 0.240 | 0.387 | 0.252 | 0.383 | 0.587 | 0.397 |
| `gated_grid` | 0.105 | 0.366 | 0.150 | 0.218 | 0.682 | 0.306 |
| `fixed_grid` | 0.042 | 0.108 | 0.056 | 0.178 | 0.476 | 0.239 |
<!-- /mirbench:results:segmentation -->

Ambos os métodos de segmentação superam com folga a grade cega (`fixed_grid`, F1@3 s 0,239): `energy` +0,244 (IC 95% da diferença pareada, por bootstrap sobre os itens: +0,106 a +0,382; melhor em 14 dos 19 itens) e `self_similarity` +0,158 (+0,107 a +0,212; 18 a favor, 1 contra). Entre os dois, o gate de energia isolado (`energy`, 0,483) não é pior que a segmentação completa por auto-similaridade (`self_similarity`, 0,397): a diferença (+0,086, IC 95% de −0,013 a +0,189; 12 itens a favor, 7 contra) é indistinguível de zero com 19 itens. A novidade de Foote sobre o croma **sobre-segmenta** (1.326 cortes contra 729 reais) e o `energy` sub-segmenta (376). A `gated_grid` (grade de 10 s só dentro das regiões de música) fica em 0,306, +0,067 sobre a grade cega (+0,035 a +0,103; 15 a favor, 4 contra). A F1 de fronteiras só depende das fronteiras do GT, não dos rótulos.

### Identificação (`segment_accuracy`, sobre as fronteiras do ground truth)

<!-- mirbench:results:identification -->
| Método | segment_accuracy |
|---|---|
| `nmfp` | 0.918 |
| `dejavu_tuned` | 0.809 |
| `dejavu` | 0.787 |
| `chroma` | 0.698 |
| `encodec` | 0.490 |
| `imagebind` | 0.371 |
<!-- /mirbench:results:identification -->

O fingerprint neural (`nmfp`, 0,918) lidera, seguido do fingerprinting exato (Dejavu: 0,787 sem ajuste, 0,809 com o ajuste do dataset-v2m) e do croma (0,698), todos bem à frente do Encodec (0,490) e do ImageBind (0,371). Essa distância reflete a diferença de estratégia: Dejavu e croma comparam o trecho consultado contra o catálogo inteiro, enquanto encodec e imagebind reduzem cada candidato a um único vetor por uma janela curta (60 s e três clipes de 2 s, respectivamente) — descartando parte da referência quando ela é mais longa que isso, o que é a norma no dataset (mediana de 71 s por faixa).

**Procedência das linhas.** Os valores acima são a **repontuação** (`mirbench rescore`) das mesmas predições de antes contra o GT revisado, com `super-mario-world` e `mortal-kombat` reclassificados porque suas fronteiras de GT mudaram: segmentadores e identificadores nunca veem o GT, então revisar rótulos não exige rodar de novo. Antes da revisão (20 itens, GT original) os valores eram `nmfp` 0,820, `dejavu_tuned` 0,731, `dejavu` 0,710, `chroma` 0,626, `encodec` 0,444 e `imagebind` 0,329. O `nmfp` — rodado originalmente por Felipe Marra em 04/09/2026 (commit `c088a81`) — foi **reproduzido exatamente** com o GT original (0,8199; 0 dos 20 itens e 0 das 746 previsões diferentes) com o modelo pré-treinado público `nmfp-triplet` dos autores (treinado em FMA, não nas trilhas deste dataset), o que descarta a hipótese de um modelo ajustado a estes jogos.

O ajuste `dejavu_tuned` (constantes de fingerprint do dataset-v2m) rende ~+2 pontos sobre o `dejavu` base (0,809 contra 0,787) — ganho pequeno e, com 19 itens, indistinguível de zero (+0,022, IC 95% da diferença pareada de −0,021 a +0,054; 13 itens a favor, 2 contra). Já o `nmfp` supera o `dejavu_tuned` por +0,109 (IC 95% de +0,045 a +0,188; 14 itens a favor, 4 contra) e o `dejavu` base por +0,131 (+0,058 a +0,226). O `dejavu` não supera o croma de forma conclusiva (+0,088, IC 95% de −0,026 a +0,192), mas o `dejavu_tuned` sim (+0,111, de +0,012 a +0,191); o croma supera o Encodec (+0,208, de +0,078 a +0,349).

**Separação de fontes (linhas `cinematic`).** Não foi refeita com o GT revisado: as linhas `cinematic` (e seus detalhes em `runs/`) foram movidas para `results/stale_old_gt/` e `runs/stale_old_gt/` porque foram medidas com o GT original e 20 itens. Com aquele GT, a diferença pareada contra a mesma configuração sem separação foi: `imagebind` +0,060 (+0,018 a +0,104), `dejavu_tuned` −0,023 (−0,061 a +0,006), `encodec` −0,008 (−0,080 a +0,052), `chroma` −0,002 (−0,037 a +0,029) e `dejavu` +0,004 (−0,029 a +0,032): só o `imagebind` ganhava de forma distinguível de zero. Esses números ficam como indicação, não como resultado atual.

A pasta `runs/` guarda o **detalhe por segmento** (`gt`, `pred`, `correct`, `confidence`) das rodadas de identificação (`bench-identification --runs-dir`) e de pipeline (`bench-pipeline --runs-dir`, um arquivo por par segmentador × identificador). Os números de `results/` são o resumo que alimenta as tabelas; `runs/` serve para analisar erros e é o que o `mirbench rescore` usa para repontuar sem reclassificar.

### Pipeline end-to-end (`frame_accuracy`, resolução de 1 s)

<!-- mirbench:results:pipeline -->
| Segmentador | Identificador | Sep. fontes | frame_accuracy |
|---|---|---|---|
| `gated_grid` | `nmfp` | - | 0.799 |
| `fixed_grid` | `nmfp` | - | 0.743 |
| `self_similarity` | `nmfp` | - | 0.721 |
| `fixed_grid` | `dejavu_tuned` | - | 0.648 |
| `self_similarity` | `dejavu_tuned` | - | 0.646 |
| `energy` | `dejavu_tuned` | - | 0.519 |
| `energy` | `nmfp` | - | 0.515 |
| `self_similarity` | `chroma` | - | 0.432 |
| `energy` | `chroma` | - | 0.419 |
| `fixed_grid` | `chroma` | - | 0.201 |

**majority_vote_accuracy** (por trecho previsto; `cobertura` = fração de trechos respondidos; `limiar` = `min_confidence`, `—` = sem abstenção)

| Segmentador | Identificador | Sep. fontes | limiar | majority_vote_accuracy | cobertura |
|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | - | — | 0.811 | 1.000 |
| `self_similarity` | `nmfp` | - | — | 0.789 | 1.000 |
| `fixed_grid` | `nmfp` | - | — | 0.786 | 1.000 |
| `self_similarity` | `dejavu_tuned` | - | — | 0.688 | 1.000 |
| `fixed_grid` | `dejavu_tuned` | - | — | 0.687 | 1.000 |
| `energy` | `nmfp` | - | — | 0.589 | 1.000 |
| `energy` | `dejavu_tuned` | - | — | 0.589 | 1.000 |
| `energy` | `chroma` | - | — | 0.434 | 1.000 |
| `self_similarity` | `chroma` | - | — | 0.329 | 1.000 |
| `fixed_grid` | `chroma` | - | — | 0.212 | 1.000 |

**selective_accuracy** (grade de 1 s só sobre o tempo que passou pelo filtro de confiança; `perda` = fração do tempo descartada; `confiança` = confidence média do que ficou; `frame_accuracy` = a métrica padrão com o descarte; `limiar` = `min_confidence`, `—` = sem descarte)

| Segmentador | Identificador | Sep. fontes | limiar | selective_accuracy | perda | confiança | frame_accuracy |
|---|---|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | - | 0.35 | 0.844 | 0.229 | 0.624 | 0.732 |
<!-- /mirbench:results:pipeline -->

O segmentador pesa mais que o identificador. Com a grade cega de 10 s (`fixed_grid`), o `nmfp` acerta o rótulo em **74,3%** do tempo (`frame_accuracy`) e **78,6%** dos trechos (`majority_vote_accuracy`); com o `self_similarity`, em **72,1%** e **79,0%**; com o `energy`, em 51,5% e 58,9%. O `self_similarity` e a grade são equivalentes (−0,022 de `frame_accuracy`, IC 95% de −0,096 a +0,053; +0,003 de `majority_vote_accuracy`, de −0,039 a +0,042), e ambos superam o `energy` (+0,206 de `frame_accuracy` para o `self_similarity`, IC 95% de +0,121 a +0,298; +0,228 para a grade, de +0,092 a +0,372, melhor em 14 dos 19 itens; +0,198 de `majority_vote_accuracy` para a grade, de +0,081 a +0,331). Sobre o `self_similarity`, o `nmfp` supera o `dejavu_tuned` por +0,075 de `frame_accuracy` (IC 95% de −0,002 a +0,159, no limite) e +0,102 de `majority_vote_accuracy` (+0,016 a +0,204). O `nmfp` supera o `dejavu_tuned` sobre a grade por +0,095 de `frame_accuracy` (IC 95% de +0,025 a +0,185; 13 itens a favor, 6 contra) e +0,100 de `majority_vote_accuracy` (+0,025 a +0,191), mas **não** sobre o `energy` (−0,004, de −0,078 a +0,065, em `frame_accuracy`; +0,000, de −0,141 a +0,098, em `majority_vote_accuracy`): quando a segmentação erra muito, o ganho do identificador desaparece. Sobre o `chroma`, o `nmfp` ganha +0,543 com a grade (19 itens a favor de 19), +0,290 com o `self_similarity` (+0,212 a +0,364) e +0,097 com o `energy` (+0,034 a +0,166): a correlação cromática precisa de janelas longas e desaba com os 10 s da grade (20,1%). As duas métricas do `nmfp` foram calculadas a partir de uma única identificação por item. Todas as linhas de pipeline foram rodadas de novo ou repontuadas contra o GT revisado.

**`gated_grid` (grade só dentro das regiões de música).** Com o `nmfp`, `frame_accuracy` de 0,799 contra 0,743 da `fixed_grid` (+0,056, IC 95% da diferença pareada de +0,021 a +0,101; melhor em 15 dos 19 itens, pior em 4) e 0,721 do `self_similarity` (+0,078, de +0,033 a +0,130). O ganho vem de não rotular o tempo sem música: o teto com classificador perfeito sobe de 0,839 para 0,890 (`A*_C`; `experiments/segmentation_ablation/results/ceiling_table.md`). O `clock-tower`, em que a maior parte do tempo não tem música anotada, contribui com +0,374 (0,506 contra 0,132); sem ele a diferença média é +0,038 (+0,016 a +0,063). Descartar janelas de baixa confiança **não** melhora a `frame_accuracy` (validação deixando um item de fora: −0,016, IC 95% de −0,049 a +0,000): a confiança do `nmfp` separa razoavelmente as janelas sem música (AUC 0,786) e só aumenta a precisão do que sobra (0,794 → 0,839 ao descartar os 10% menos confiantes de cada item, com 91% da música retida; ver `experiments/segmentation_ablation/results/confidence_discard_gated_grid_nmfp.md`).

**Métrica seletiva (`--metric selective --min-confidence X`).** Etapa de abstenção por confiança no pipeline: trechos com `confidence < X` são descartados inteiros (sem merge) e a grade de 1 s é medida só sobre o tempo que ficou. Reporta o acerto do que ficou (`selective_accuracy`), a taxa de perda (fração do tempo sem resposta, que inclui o que o gate já deixava descoberto: 5,6% no `gated_grid`) e a confiança média do que ficou. Com `gated_grid` × `nmfp`, o acerto por tempo sobe de 0,794 (sem descarte) para 0,832 em X = 0,30 (perda 18,6%) e 0,870 em X = 0,40 (perda 29,7%). A `frame_accuracy` com o descarte cai (0,799 → 0,752 → 0,709), porque o descartado vira "sem música" e a cobertura da música do GT cai de 0,99 para 0,88 e 0,78. A confiança média sobe com o limiar quase por construção (ver a tabela do relatório).

A escala da confiança do `nmfp` muda de jogo para jogo (mediana dos acertos de 0,17 no `bust-a-move` a 0,88 no `simcity`), e 40% dos acertos com confiança < 0,30 (28 de 70) vêm só do `bust-a-move`. `experiments/segmentation_ablation/confidence_normalization.py` testa reescalar a confiança por jogo antes do corte (min-max, min-max robusta e ranking), sempre comparando à mesma perda total. Com o `gated_grid` × `nmfp`, a min-max por jogo dá +0,010 a +0,025 de acerto por tempo contra a confiança crua em perdas de 10% a 30% (IC 95% de −0,004 a +0,079 em 30%: **inclui zero**; a min-max robusta em 30% dá +0,028, de +0,000 a +0,073); a `frame_accuracy` continua sem melhorar de forma útil (0,799 sem descarte, 0,750 com min-max em 0,30 e, no melhor limiar da própria amostra, 0,804). Para um acerto-alvo, a normalização reduz a perda necessária: 0,90 de acerto exige descartar 37,5% do tempo com a confiança crua e 31,4% com a min-max (6,2 h de 9,1 h ficam). Relatório em `experiments/segmentation_ablation/results/confidence_normalization_gated_grid_nmfp.md`.

O resultado não é uniforme entre os itens. A grade rotula **toda** janela de 10 s com alguma faixa e não tem como dizer "aqui não há música": em `clock-tower` (jogo de horror, música esparsa; 9 trechos no ground truth) ela fica em 0,132 de `frame_accuracy` com o `nmfp`, contra 0,505 do `energy`, que detecta o silêncio. Já o `energy` sub-segmenta vários itens, e o pipeline atribui **um rótulo por segmento**, de modo que um segmento longo que cobre várias faixas erra todas menos uma: `simcity` (1 segmento contra 21 no ground truth) fica em 0,029 com o `energy` e 0,906 com a grade; `super-mario-kart` (5 contra 76), em 0,046 e 0,805. Por isso a F1 de fronteiras não prediz o desempenho de ponta a ponta. Com o `dejavu_tuned`, o `self_similarity` (1.326 segmentos) fica em 64,6% — indistinguível da grade cega (−0,002, IC 95% de −0,068 a +0,070) e 0,127 acima do `energy` (+0,050 a +0,201) — e, com o `chroma`, em 43,2%, equivalente ao `energy` (+0,013, de −0,072 a +0,109) e **0,231 acima da grade** (+0,176 a +0,289). O `music_events` ainda não foi medido no pipeline.

Na métrica por trecho (`--metric majority`, sem limiar: todo trecho conta), `fixed_grid` × `dejavu_tuned` dá 0,687 contra 0,648 em `frame_accuracy`: cada janela de 10 s é julgada pelo rótulo dominante, então janelas que cruzam uma troca de faixa deixam de ser penalizadas pelo tempo da faixa minoritária. Os dois números respondem a perguntas diferentes (ver *Métricas*) e não devem ser lidos como um ganho do método. O mesmo vale para o `nmfp` (0,786 contra 0,743 com a grade; 0,790 contra 0,721 com o `self_similarity`; 0,589 contra 0,515 com o `energy`; 0,811 contra 0,799 com a `gated_grid`). Em todos a cobertura é 1,0 (sem limiar).

### Tetos de oráculo e descarte por confiança (tabelas do paper)

As tabelas abaixo (e as versões em LaTeX do paper) são geradas por `python -m experiments.segmentation_ablation.paper_tables` a partir de `results/*.json` e de `experiments/segmentation_ablation/results/`, entre os marcadores `<!-- mirbench:paper:* -->`: **não edite os números à mão**.

<!-- mirbench:paper:ceiling -->
**Tetos com classificador perfeito** (`frame_accuracy`, média dos itens, IC 95% por bootstrap; `A*_∅` deixa o oráculo responder "sem música", `A*_C` obriga a nomear uma faixa)

| Segmentador | A*_∅ | A*_C | cobre a música | silêncio coberto | pureza | trechos/item |
|---|---|---|---|---|---|---|
| `fixed_grid` | 0.912 (0.890-0.934) | 0.839 (0.746-0.898) | 1.000 | 0.121 | 0.957 | 171.9 |
| `gated_grid` | 0.936 (0.913-0.956) | 0.890 (0.836-0.929) | 0.992 | 0.072 | 0.966 | 162.9 |
| `energy` | 0.727 (0.627-0.816) | 0.693 (0.597-0.782) | 0.992 | 0.072 | 0.737 | 19.8 |
| `self_similarity` | 0.866 (0.826-0.905) | 0.829 (0.774-0.877) | 0.966 | 0.066 | 0.912 | 69.8 |
<!-- /mirbench:paper:ceiling -->

<!-- mirbench:paper:min-confidence -->
**Descarte por confiança no pipeline `gated_grid` × `nmfp`** (19 itens; acerto e perda por tempo; a perda inclui o que o segmentador já deixa sem cobertura; confiança média na escala crua)

| confiança | limiar | acerto | perda | confiança média | frame_accuracy |
|---|---|---|---|---|---|
| sem filtro | — | 0.794 | 0.056 | 0.573 | 0.799 |
| raw confidence | 0.20 | 0.807 | 0.087 | 0.586 | 0.794 |
| raw confidence | 0.30 | 0.832 | 0.186 | 0.627 | 0.752 |
| raw confidence | 0.40 | 0.870 | 0.297 | 0.670 | 0.709 |
| raw confidence | 0.50 | 0.910 | 0.425 | 0.720 | 0.639 |
| raw confidence | 0.60 | 0.930 | 0.562 | 0.773 | 0.527 |
| per-game min-max | 0.20 | 0.843 | 0.160 | 0.612 | 0.783 |
| per-game min-max | 0.30 | 0.879 | 0.257 | 0.644 | 0.750 |
| per-game min-max | 0.40 | 0.912 | 0.369 | 0.685 | 0.687 |
| per-game min-max | 0.50 | 0.924 | 0.473 | 0.724 | 0.602 |
| per-game min-max | 0.60 | 0.939 | 0.585 | 0.772 | 0.507 |

**Acerto à mesma perda total** (diferença da min-max por jogo contra a confiança crua, IC 95% por bootstrap sobre os itens)

| perda | crua | min-max | diferença |
|---|---|---|---|
| 0.10 | 0.811 | 0.821 | +0.010 (-0.003 a +0.021) |
| 0.15 | 0.822 | 0.838 | +0.016 (-0.005 a +0.034) |
| 0.20 | 0.836 | 0.858 | +0.022 (-0.005 a +0.052) |
| 0.30 | 0.871 | 0.896 | +0.025 (-0.004 a +0.079) |
| 0.40 | 0.906 | 0.917 | +0.011 (-0.002 a +0.063) |
| 0.50 | 0.919 | 0.928 | +0.008 (-0.001 a +0.024) |
| 0.60 | 0.935 | 0.941 | +0.006 (-0.001 a +0.020) |

**Quanto descartar para chegar a um acerto-alvo** (perda total e horas que sobram, de 9.1 h)

| acerto-alvo | crua | min-max | min-max robusta |
|---|---|---|---|
| 0.80 | 0.066 (8.5 h) | 0.066 (8.5 h) | 0.069 (8.4 h) |
| 0.85 | 0.245 (6.8 h) | 0.178 (7.5 h) | 0.181 (7.4 h) |
| 0.90 | 0.375 (5.7 h) | 0.314 (6.2 h) | 0.303 (6.3 h) |
| 0.95 | 0.870 (1.2 h) | 0.763 (2.1 h) | 0.704 (2.7 h) |
<!-- /mirbench:paper:min-confidence -->

<!-- mirbench:paper:min-confidence-all -->
**Descarte por confiança em todos os pipelines** (acerto do tempo mantido, por tempo; sem corte = nada descartado por confiança; perda 0,30 compara a confiança crua com a min-max por jogo; as duas últimas colunas são a perda necessária com a min-max para chegar a 0,85 e 0,90 de acerto, e as horas que sobram; `--` = o alvo nunca é atingido)

| segmentador | identificador | acerto sem corte | perda sem corte | acerto cru @0,30 | acerto min-max @0,30 | perda p/ 0,85 | perda p/ 0,90 |
|---|---|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | 0.794 | 0.056 | 0.871 | 0.896 | 0.178 (7.5 h) | 0.314 (6.2 h) |
| `fixed_grid` | `nmfp` | 0.744 | 0.000 | 0.842 | 0.866 | 0.261 (6.7 h) | 0.432 (5.1 h) |
| `self_similarity` | `nmfp` | 0.724 | 0.085 | 0.756 | 0.790 | 0.466 (4.8 h) | 0.691 (2.8 h) |
| `fixed_grid` | `dejavu_tuned` | 0.650 | 0.000 | 0.780 | 0.710 | -- | -- |
| `self_similarity` | `dejavu_tuned` | 0.644 | 0.085 | 0.696 | 0.672 | -- | -- |
| `energy` | `dejavu_tuned` | 0.495 | 0.056 | 0.492 | 0.513 | -- | -- |
| `energy` | `nmfp` | 0.489 | 0.056 | 0.547 | 0.545 | -- | -- |
| `self_similarity` | `chroma` | 0.414 | 0.085 | 0.470 | 0.483 | -- | -- |
| `energy` | `chroma` | 0.394 | 0.056 | 0.501 | 0.460 | -- | -- |
| `fixed_grid` | `chroma` | 0.202 | 0.000 | 0.259 | 0.260 | -- | -- |
<!-- /mirbench:paper:min-confidence-all -->

**Onde o descarte por confiança compensa.** Só os pipelines com `nmfp` e uma segmentação razoável ganham algo: com o `gated_grid` × `nmfp`, o acerto do tempo mantido vai de 0,794 para 0,896 perdendo 30% do tempo (min-max por jogo; 0,871 com a confiança crua), e chega a 0,90 perdendo 31,4% (6,2 h de 9,1 h ficam). Com a `fixed_grid` × `nmfp` são necessários 43,2% (5,1 h) para o mesmo 0,90, e com o `self_similarity` × `nmfp` 69,1% (2,8 h). Nos pipelines com `dejavu_tuned`, `chroma` ou o `energy`, o descarte não leva o acerto a 0,85 em nenhuma perda, e no `dejavu_tuned` a min-max chega a ser pior que a confiança crua (0,710 contra 0,780 em 30% na grade). O ganho é sobretudo do acerto do que sobra: a `frame_accuracy` melhora pouco (no melhor limiar, escolhido na própria amostra e portanto otimista: `gated_grid` × `nmfp` 0,799 → 0,804; `fixed_grid` × `nmfp` 0,743 → 0,750), exceto nas grades cegas com identificadores mais fracos, em que descartar janelas sem música ajuda (`fixed_grid` × `dejavu_tuned` 0,648 → 0,691 com a min-max; `fixed_grid` × `chroma` 0,201 → 0,237 com a confiança crua). Os arquivos por pipeline estão em `experiments/segmentation_ablation/results/confidence_normalization_<segmentador>_<identificador>.{md,json}`.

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

# Depois de revisar o ground truth: repontuar runs/ e results/ com as predições já gravadas, sem reclassificar
# (falha sem gravar nada se as fronteiras do GT ou o limite de áudio de algum item mudaram: aí é preciso rodar o item de novo)
mirbench rescore --dataset ./dataset

# Tabelas do paper (LaTeX) e blocos de teto/descarte do README
python -m experiments.segmentation_ablation.ceiling_table --dataset ./dataset --include-round2
python -m experiments.segmentation_ablation.confidence_normalization --dataset ./dataset --detail runs/gated_grid_nmfp.json
python -m experiments.segmentation_ablation.paper_tables --tex-dir <pasta do paper>/tables --readme README.md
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

Rodada de pipelines de 15–16/11/2026 (19 itens, uma por vez, mesma máquina; `fixed_grid` / `energy` / `self_similarity`): × `nmfp` 40 / 34 / 94 min, × `dejavu_tuned` 41 / 34 / 92 min, × `chroma` 88 / 94 / 142 min. A segmentação `self_similarity` falhou uma vez por `ArrayMemoryError` na separação harmônica (HPSS) do librosa (um pico de memória comprometida; sem outra etapa pesada conhecida em paralelo) e passou ao ser refeita sozinha.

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
