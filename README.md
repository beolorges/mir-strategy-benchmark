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
`dejavu` (ver seção abaixo).

## Layout do dataset

```
dataset/
└── items/
    └── <item_id>/
        ├── video.mp4
        ├── references/*.mp3      ← catálogo de referência daquele item
        └── ground_truth.json     ← schema de IdentificationResult
```

Importe a partir do dataset do TCC (`tcc/vmdb/dataset`):

```bash
mirbench import-vmdb --source ../tcc/vmdb/dataset --dest ./dataset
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
                  --method dejavu -o labels.json          # ou --method chroma [--prefilter none]

# benchmarks
mirbench bench-segmentation   --dataset ./dataset --method self_similarity   # ou --method energy
mirbench bench-identification --dataset ./dataset --method dejavu            # ou --method chroma
```

## Métodos

Nenhum método aqui aplica pós-processamento (merge de trechos, confidence-guided
merge, same-label merge, sandwich merge) — decisão de escopo deliberada, ao
contrário do pipeline completo do TCC. Isso torna os números mais baixos que os do
TCC em alguns casos, mas isola a contribuição de cada técnica.

### Segmentação (recebe só o vídeo)

| Método | Descrição | Custo relativo |
|---|---|---|
| `self_similarity` | Gate de energia/planaridade para achar regiões musicais + picos de novidade de Foote sobre a auto-similaridade de croma (sincronizada por batida) para cortar trocas de música dentro delas. | Alto — batida, HPSS e croma por região |
| `energy` | Ablação de `self_similarity`: só o gate de energia/planaridade, sem a etapa de auto-similaridade. Mede quanto a auto-similaridade contribui isoladamente; nunca produz mais trechos que `self_similarity` no mesmo vídeo. | Baixo — só RMS/planaridade espectral |

### Identificação (recebe vídeo + tempos)

| Método | Descrição | `confidence` |
|---|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — veja `docker-compose.yml`. | Fração dos hashes do trecho que bateram com a faixa escolhida, em [0, 1]. |
| `chroma` | Correlação de Pearson entre croma CQT harmônico (loop-aware — testa múltiplas fases da referência), com pré-filtro opcional por correlação de onset (`--prefilter onset\|none`, `--top-k`, ligado por padrão). | O próprio coeficiente de Pearson do candidato escolhido. |

`confidence` não tem a mesma escala entre métodos — cada um define a sua.

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerância de
  0.5s e 3s.
- **Identificação**: `music_accuracy` (tempo correto / tempo total de música no GT,
  pondera trechos longos mais que curtos) e `segment_accuracy` (trechos com rótulo
  certo / total de trechos, por contagem). Como a identificação sempre roda sobre as
  fronteiras do próprio ground truth, não existe noção de "silêncio identificado
  corretamente" aqui — por isso não há uma métrica equivalente ao `full_accuracy` do
  TCC (que fazia sentido lá porque o pipeline também segmentava).

## Testes

```bash
pytest                 # suíte completa, sem Docker
pytest -m docker        # inclui os testes de integração do Dejavu (requer MySQL rodando)
```
