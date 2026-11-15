# Tetos por segmentador (classificador perfeito)

`frame_accuracy` em grade de 1 s, média dos itens (IC 95% por bootstrap sobre os itens).
`A*_∅`: o oráculo pode responder "sem música" quando o trecho não tem música. `A*_C`: tem de nomear uma faixa
(o que um identificador de conjunto fechado faz). `A*_∅ - A*_C` é a margem de detecção de música.

| Segmentador | A*_∅ | A*_C | cobre a música | silêncio coberto | pureza | música em trechos com 2+ faixas | trechos/item | mediana (s) | trechos < 10 s |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_grid` | 0.914 (0.893-0.934) | 0.841 (0.754-0.897) | 1.000 | 0.120 | 0.959 | 0.107 | 172.3 | 10.0 | 0.002 |
| `fixed_grid_5s` | 0.948 (0.933-0.962) | 0.860 (0.771-0.916) | 1.000 | 0.120 | 0.979 | 0.040 | 344.4 | 5.0 | 1.000 |
| `fixed_grid_20s` | 0.872 (0.842-0.901) | 0.810 (0.724-0.871) | 1.000 | 0.120 | 0.926 | 0.219 | 86.2 | 20.0 | 0.002 |
| `gated_grid` | 0.936 (0.915-0.956) | 0.889 (0.839-0.927) | 0.991 | 0.074 | 0.967 | 0.090 | 163.4 | 10.0 | 0.066 |
| `energy` | 0.735 (0.645-0.818) | 0.702 (0.614-0.785) | 0.991 | 0.074 | 0.751 | 0.629 | 20.4 | 32.2 | 0.166 |
| `self_similarity` | 0.871 (0.833-0.905) | 0.833 (0.781-0.878) | 0.964 | 0.068 | 0.920 | 0.320 | 69.9 | 11.8 | 0.403 |
| `self_similarity_round2_best` | 0.903 (0.873-0.932) | 0.858 (0.802-0.904) | 0.986 | 0.074 | 0.935 | 0.303 | 50.2 | 15.9 | 0.378 |
| `ground_truth` | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.006 | -0.005 | 0.994 | 0.032 | 37.2 | 18.0 | 0.333 |

Pureza = tempo na faixa majoritária / tempo de música dentro dos trechos. 'Música em trechos com 2+ faixas' é a fração do tempo coberto em trechos com 2+ faixas com sobreposição >= 1 s.

## Razão entre o pipeline real e o teto `A*_C`

| Segmentador | Identificador | A real | A*_C | A / A*_C |
|---|---|---|---|---|
| `fixed_grid` | `nmfp` | 0.664 | 0.841 | 0.790 |
| `fixed_grid` | `dejavu_tuned` | 0.579 | 0.841 | 0.688 |
| `fixed_grid` | `chroma` | 0.185 | 0.841 | 0.220 |
| `energy` | `nmfp` | 0.481 | 0.702 | 0.685 |
| `energy` | `dejavu_tuned` | 0.480 | 0.702 | 0.684 |
| `energy` | `chroma` | 0.388 | 0.702 | 0.552 |
| `self_similarity` | `nmfp` | 0.656 | 0.833 | 0.788 |
| `self_similarity` | `dejavu_tuned` | 0.588 | 0.833 | 0.706 |
| `self_similarity` | `chroma` | 0.391 | 0.833 | 0.469 |

## Segmentação perfeita (fronteiras do GT, teto 1,000)

| Identificador | frame_accuracy |
|---|---|
| `nmfp` | 0.787 |
| `dejavu_tuned` | 0.768 |
| `dejavu` | 0.793 |
| `chroma` | 0.682 |
| `encodec` | 0.486 |
| `imagebind` | 0.329 |
