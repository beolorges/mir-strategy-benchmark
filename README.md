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
automaticamente do HuggingFace Hub no primeiro uso.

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
                  --method dejavu -o labels.json          # ou chroma [--prefilter none] / encodec

# benchmarks
mirbench bench-segmentation   --dataset ./dataset --method self_similarity   # ou --method energy
mirbench bench-identification --dataset ./dataset --method dejavu            # ou chroma / encodec
```

## Métodos

Nenhum método aqui aplica pós-processamento (merge de trechos, confidence-guided
merge, same-label merge, sandwich merge) — decisão de escopo deliberada, para isolar a
contribuição de cada técnica.

### Segmentação (recebe só o vídeo)

| Método | Descrição | Custo relativo |
|---|---|---|
| `self_similarity` | Segmentação por novidade (Foote, 2000): gate de energia/planaridade acha regiões musicais grosseiras, e picos da função de novidade sobre a matriz de auto-similaridade de croma (sincronizada por batida) cortam trocas de música dentro delas. | Alto — batida, HPSS e croma por região |
| `energy` | Ablação de `self_similarity`: só o gate de energia/planaridade (segmentação por energia/silêncio), sem a etapa de novidade. Mede quanto a auto-similaridade contribui isoladamente; nunca produz mais trechos que `self_similarity` no mesmo vídeo. | Baixo — só RMS/planaridade espectral |

### Identificação (recebe vídeo + tempos)

| Método | Descrição | `confidence` |
|---|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — veja `docker-compose.yml`. | Fração dos hashes do trecho que bateram com a faixa escolhida, em [0, 1]. |
| `chroma` | Correlação de Pearson entre croma CQT harmônico (loop-aware — testa múltiplas fases da referência), com pré-filtro opcional por correlação de onset (`--prefilter onset\|none`, `--top-k`, ligado por padrão). | O próprio coeficiente de Pearson do candidato escolhido. |
| `encodec` | Embedding acústico via [Encodec](https://huggingface.co/facebook/encodec_32khz) (32kHz): média temporal dos vetores contínuos do encoder (pré-quantização) dos primeiros 15s do trecho e da referência, comparados por cosseno. Requer o extra `encodec` (`torch`, `transformers`). | O próprio cosseno do candidato escolhido. |

`confidence` não tem a mesma escala entre métodos — cada um define a sua.

O desempenho do `encodec` varia bastante por item — em alguns catálogos discrimina bem
(alta confidence, rótulos variados e corretos), em outros colapsa numa única
referência que nem aparece no ground truth daquele item, independente de como o trecho
é agregado (testado: média bruta, recorte no início/meio do trecho, normalização por
quadro, histograma de códigos discretos — o padrão de colapso persiste). Não é um
comportamento uniforme; até onde investigamos, parece ligado ao conteúdo específico de
cada jogo, não a um parâmetro ajustável do método.

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerância de
  0.5s e 3s.
- **Identificação**: `segment_accuracy` — fração de trechos (por contagem, não por
  tempo) cujo rótulo previsto bate com o do ground truth. Como a identificação sempre
  roda sobre as fronteiras do próprio ground truth, não existe noção de "segmentação
  errada" nem de "silêncio identificado corretamente" a medir aqui — só se o rótulo
  bateu ou não.

## Testes

```bash
pytest                 # suíte completa, sem Docker
pytest -m docker        # inclui os testes de integração do Dejavu (requer MySQL rodando)
```
