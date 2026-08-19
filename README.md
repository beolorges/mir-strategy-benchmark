# mirbench

Musical Retrieval Identification Benchmarking CLI.

Duas etapas **desacopladas**, sem nenhum pós-processamento (sem merges de trechos):

1. **Segmentação** — recebe só o vídeo, devolve as trocas de música (tempos, sem rótulo).
2. **Identificação** — recebe o vídeo + os tempos, devolve os mesmos tempos com um rótulo (`file`) e uma confiança (`confidence`, opcional e específica de cada método) anexados.

Dois benchmarks separados avaliam cada etapa isoladamente. A identificação é sempre
medida sobre as fronteiras do *ground truth* (segmentação oráculo), para não misturar
erro de fronteira com erro de classificação.

## Instalação

```bash
pip install -e ".[dev]"
```

Para o método `dejavu` (identificação), veja `docker-compose.yml` e instale o extra
`dejavu` (ver seção abaixo). Para o método `encodec`, instale o extra `encodec`
(`torch`, `transformers`) — o checkpoint (`facebook/encodec_32khz`) é baixado
automaticamente do HuggingFace Hub no primeiro uso. Para o método `imagebind`,
instale o extra `imagebind` — o checkpoint (`imagebind_huge`, ~4.5GB) é baixado
automaticamente no primeiro uso. Duas ressalvas:
- Licença CC-BY-NC 4.0 (uso não-comercial) — confirme que se aplica ao seu caso.
- O extra já fixa `setuptools<81` (`imagebind/data.py` importa `pkg_resources`,
  removido do setuptools em versões recentes). Se o carregamento de áudio falhar com
  erro de `torchcodec`/bibliotecas nativas do FFmpeg, é porque `torchaudio.load`
  passou a depender do `torchcodec`, que em versões recentes só reconhece FFmpeg até
  a versão 6 — `mirbench.identification.imagebind` já contorna isso lendo os WAVs
  via `soundfile` em vez de deixar o ImageBind chamar `torchaudio.load` direto.

Para o método `music_events` (segmentação), instale o extra `ossl` e clone o repositório
[ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training),
apontando a variável `MIRBENCH_MSS_DIR` para o clone:

```bash
pip install -e ".[ossl]"
# instalar asteroid sem a extensão C pesq (que não compila no Python 3.11/Windows):
pip install --no-deps asteroid
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training $HOME/msst
export MIRBENCH_MSS_DIR=$HOME/msst
```

O `ossl` extra inclui o modelo BandIt Plus (separação de fontes), os checkpoints de
PANNs Cnn14 (~300MB, baixado automaticamente via `urllib` no primeiro uso) e todas as
suas dependências. Nota: `asteroid` deve ser instalado com `--no-deps` porque a extensão
C `pesq` não compila em Python 3.11/Windows; os demais componentes do asteroid que o
`ossl` usa são instalados normalmente.

## Layout do dataset

```
dataset/
└── items/
    └── <item_id>/
        ├── video.mp4
        ├── references/*.mp3      ← catálogo de referência daquele item
        └── ground_truth.json     ← schema de IdentificationResult
```

Para montar um dataset próprio, crie um diretório por item com essa estrutura.
`ground_truth.json` segue o mesmo schema que `mirbench identify` produz:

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

## Uso

```bash
# entrada 1 — segmentação (só vídeo)
mirbench segment --video dataset/items/<item_id>/video.mp4 \
                  --method self_similarity -o segments.json

# entrada 2 — identificação (vídeo + tempos)
mirbench identify --video dataset/items/<item_id>/video.mp4 \
                  --segments segments.json \
                  --references dataset/items/<item_id>/references \
                  --method dejavu -o labels.json    # ou chroma [--prefilter none] / encodec / imagebind

# benchmarks (um método por vez)
mirbench bench-segmentation   --dataset ./dataset --method self_similarity   # ou --method energy / music_events
mirbench bench-identification --dataset ./dataset --method dejavu       # ou chroma / encodec / imagebind

# benchmark end-to-end (segmentador × identificador → frame accuracy)
mirbench bench-pipeline --dataset ./dataset --seg-method music_events --id-method chroma \
                        -o results/bench_pipeline_music_events_chroma.json
# com separação de fontes na etapa de identificação também:
mirbench bench-pipeline --dataset ./dataset --seg-method self_similarity --id-method chroma \
                        --source-separation cinematic -o results/bench_pipeline_...json

# todos os métodos de uma vez + regrava as tabelas do README (incremental — ver "Reproduzindo")
mirbench bench-all      --dataset ./dataset
mirbench update-readme                                # só regrava as tabelas a partir de results/*.json
```

`bench-segmentation`/`bench-identification` aceitam `-o results/bench_<...>.json` para
salvar (e reusar como cache), `--items <id...>` para rodar só alguns itens, e
`--force`/`--force-items` para ignorar o cache. `bench-pipeline` tem os mesmos flags,
mais `--source-separation {none,cinematic}` para aplicar separação de fontes antes da
identificação. `bench-pipeline` **não** é executado pelo `bench-all` (os benchmarks de
segmentação e identificação isolados são suficientes para diagnóstico; o pipeline requer
escolha explícita de par). Detalhes na seção
[Reproduzindo](#reproduzindo-e-o-dataset-vai-crescer).

## Métodos

Nenhum método aqui aplica pós-processamento (merge de trechos, confidence-guided
merge, same-label merge, sandwich merge) — decisão de escopo deliberada, para isolar a
contribuição de cada técnica.

### Segmentação (recebe só o vídeo)

| Método | Descrição | Custo relativo |
|---|---|---|
| `self_similarity` | Segmentação por novidade (Foote, 2000): gate de energia/planaridade acha regiões musicais grosseiras, e picos da função de novidade sobre a matriz de auto-similaridade de croma (sincronizada por batida) cortam trocas de música dentro delas. | Alto — batida, HPSS e croma por região |
| `energy` | Ablação de `self_similarity`: só o gate de energia/planaridade (segmentação por energia/silêncio), sem a etapa de novidade. Mede quanto a auto-similaridade contribui isoladamente; nunca produz mais trechos que `self_similarity` no mesmo vídeo. | Baixo — só RMS/planaridade espectral |
| `music_events` | Pipeline OSSL (arXiv:2506.12573, §3.1): separação de fontes (BandIt Plus) → detecção de silêncio por energia de frame (win=20ms, step=20ms, weight=0.2) → mescla de gaps ≤ 1s → filtro de duração ≥ 10s → filtro PANNs AudioSet (P(Music) ≥ 0.3). Requer o extra `ossl` e `MIRBENCH_MSS_DIR`. | Muito alto — separação de fontes + PANNs (CPU) |

### Identificação (recebe vídeo + tempos)

| Método | Descrição | `confidence` |
|---|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — veja `docker-compose.yml`. | Fração dos hashes do trecho que bateram com a faixa escolhida, em [0, 1]. |
| `chroma` | Correlação de Pearson entre croma CQT harmônico (loop-aware — testa múltiplas fases da referência), com pré-filtro opcional por correlação de onset (`--prefilter onset\|none`, `--top-k`, ligado por padrão). | O próprio coeficiente de Pearson do candidato escolhido. |
| `encodec` | Embedding acústico via [Encodec](https://huggingface.co/facebook/encodec_32khz) (32kHz): média temporal dos vetores contínuos do encoder (pré-quantização) dos primeiros 15s do trecho e da referência, comparados por cosseno. Requer o extra `encodec` (`torch`, `transformers`). | O próprio cosseno do candidato escolhido. |
| `imagebind` | Embedding semântico via [ImageBind](https://github.com/facebookresearch/ImageBind) (`imagebind_huge`, CC-BY-NC 4.0): usa a própria amostragem de áudio do ImageBind (3 clipes de 2s distribuídos ao longo da duração, não só do início — evita o colapso por trecho longo que o Encodec tem), comparados por cosseno. Requer o extra `imagebind`. | O próprio cosseno do candidato escolhido. |

`confidence` não tem a mesma escala entre métodos — cada um define a sua.

Tanto `encodec` quanto `imagebind` têm desempenho bem variável por item: em alguns
catálogos discriminam bem (alta confidence, rótulos variados e corretos), em outros
colapsam numa única referência (às vezes uma que nem aparece no ground truth daquele
item) que atrai a maioria dos trechos, independente de sua duração ou conteúdo real.
Para o `encodec` isso foi testado com várias estratégias de agregação (média bruta,
recorte no início/meio do trecho, normalização por quadro, histograma de códigos
discretos) e o padrão de colapso persiste — não é um problema de como o trecho é
resumido. O `imagebind` evita a causa específica que gerava esse colapso no Encodec
(amostra o áudio inteiro, não só o começo), mas ainda assim mostra o mesmo tipo de
padrão em alguns itens (uma referência específica dominando com confidence alta,
mesmo estando errada). Até onde investigamos, isso parece ligado ao conteúdo
específico de cada jogo (times com muito efeito sonoro sobre a música, catálogos com
faixas nunca tocadas na janela avaliada), não a um parâmetro ajustável dos métodos.

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerância de
  0.5s e 3s.
- **Identificação**: `segment_accuracy` — fração de trechos (por contagem, não por
  tempo) cujo rótulo previsto bate com o do ground truth. Como a identificação sempre
  roda sobre as fronteiras do próprio ground truth, não existe noção de "segmentação
  errada" nem de "silêncio identificado corretamente" a medir aqui — só se o rótulo
  bateu ou não.
- **Pipeline** (`bench-pipeline`): `frame_accuracy` — fração de frames de 1 segundo
  nos quais o rótulo previsto pelo pipeline (segmentador + identificador) coincide com o
  do ground truth. Frames não cobertos por nenhum segmento (silêncio) recebem o rótulo
  sentinela `__silence__`. É o único número que avalia segmentação e identificação
  juntas, e é a métrica principal do paper OSSL (arXiv:2506.12573).

## Resultados

Benchmark completo nos 20 itens validados do dataset (`results/bench_*.json`).

### Segmentação (boundary F-measure)

<!-- mirbench:results:segmentation -->
| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |
|---|---|---|---|---|---|---|
| `self_similarity` | 0.205 | 0.432 | 0.253 | 0.317 | 0.614 | 0.379 |
| `energy` | 0.125 | 0.293 | 0.140 | 0.228 | 0.443 | 0.225 |
<!-- /mirbench:results:segmentation -->

A auto-similaridade contribui de forma clara: quase o dobro de F1 em relação ao gate de
energia sozinho.

### Identificação (`segment_accuracy`, sobre as fronteiras do ground truth)

<!-- mirbench:results:identification -->
| Método | Sep. fontes | segment_accuracy |
|---|---|---|
| `encodec` | — | 0.378 |
| `chroma` | `cinematic` | 0.376 |
| `imagebind` | `cinematic` | 0.369 |
| `encodec` | `cinematic` | 0.355 |
| `chroma` | — | 0.353 |
| `imagebind` | — | 0.328 |
| `dejavu` | `cinematic` | 0.070 |
| `dejavu` | — | 0.052 |
<!-- /mirbench:results:identification -->

Os três métodos baseados em similaridade (croma, embedding acústico, embedding
semântico) ficam próximos entre si (0.33–0.38) e muito acima do fingerprinting exato
do Dejavu — esperado, já que o Dejavu depende de casar hashes acústicos exatos, o que
degrada rápido em áudio de gameplay sem separação de fontes (música + efeitos + voz
misturados), enquanto os métodos de similaridade toleram melhor esse tipo de ruído.

### Pipeline end-to-end (`frame_accuracy`, 1-segundo)

<!-- mirbench:results:pipeline -->
_Nenhum resultado de pipeline encontrado em `results/`._
<!-- /mirbench:results:pipeline -->

### Reproduzindo (e o dataset vai crescer)

As três tabelas acima ficam entre marcadores HTML (`<!-- mirbench:results:* -->`) e são
regravadas por código — não edite os números à mão. Um comando roda todos os métodos e
atualiza as tabelas de segmentação e identificação:

```bash
mirbench bench-all --dataset ./dataset
```

Isso é **incremental**: cada `results/bench_*.json` serve de cache. Ao rodar de novo,
só itens ainda não presentes ali são recalculados — então acrescentar itens novos ao
dataset custa apenas o tempo desses itens, não uma nova rodada completa (que leva horas).
`bench-all` também segue em frente se um método falhar (ex.: Dejavu sem MySQL), reportando
as falhas no fim em vez de abortar tudo.

Para forçar recálculo: `--force` (tudo) ou, por benchmark individual, `--force-items <id...>`
(só os itens listados). Para só regravar as tabelas a partir dos JSONs existentes, sem
rodar nada: `mirbench update-readme`.

## Testes

```bash
pytest                 # suíte completa, sem Docker
pytest -m docker        # inclui os testes de integração do Dejavu (requer MySQL rodando)
```
