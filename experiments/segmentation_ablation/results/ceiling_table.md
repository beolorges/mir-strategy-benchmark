# Tetos por segmentador (classificador perfeito)

`frame_accuracy` em grade de 1 s, média dos itens (IC 95% por bootstrap sobre os itens).
`A*_∅`: o oráculo pode responder "sem música" quando o trecho não tem música. `A*_C`: tem de nomear uma faixa
(o que um identificador de conjunto fechado faz). `A*_∅ - A*_C` é a margem de detecção de música.

| Segmentador | A*_∅ | A*_C | cobre a música | silêncio coberto | pureza | música em trechos com 2+ faixas | trechos/item | mediana (s) | trechos < 10 s |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_grid` | 0.912 (0.890-0.934) | 0.839 (0.746-0.898) | 1.000 | 0.121 | 0.957 | 0.111 | 171.9 | 10.0 | 0.002 |
| `fixed_grid_5s` | 0.946 (0.930-0.961) | 0.858 (0.765-0.917) | 1.000 | 0.121 | 0.978 | 0.042 | 343.6 | 5.0 | 1.000 |
| `fixed_grid_20s` | 0.868 (0.835-0.899) | 0.805 (0.714-0.869) | 1.000 | 0.121 | 0.921 | 0.227 | 86.1 | 20.0 | 0.002 |
| `gated_grid` | 0.936 (0.913-0.956) | 0.890 (0.836-0.929) | 0.992 | 0.072 | 0.966 | 0.094 | 162.9 | 10.0 | 0.066 |
| `energy` | 0.727 (0.627-0.816) | 0.693 (0.597-0.782) | 0.992 | 0.072 | 0.737 | 0.632 | 19.8 | 35.0 | 0.176 |
| `self_similarity` | 0.866 (0.826-0.905) | 0.829 (0.774-0.877) | 0.966 | 0.066 | 0.912 | 0.328 | 69.8 | 11.7 | 0.417 |
| `self_similarity_round2_best` | 0.903 (0.867-0.934) | 0.857 (0.797-0.905) | 0.987 | 0.072 | 0.931 | 0.302 | 48.8 | 16.2 | 0.383 |
| `ground_truth` | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.007 | -0.006 | 0.994 | 0.034 | 38.3 | 17.9 | 0.341 |

Pureza = tempo na faixa majoritária / tempo de música dentro dos trechos. 'Música em trechos com 2+ faixas' é a fração do tempo coberto em trechos com 2+ faixas com sobreposição >= 1 s.

## Razão entre o pipeline real e o teto `A*_C`

| Segmentador | Identificador | A real | A*_C | A / A*_C |
|---|---|---|---|---|
| `fixed_grid` | `nmfp` | 0.743 | 0.839 | 0.886 |
| `fixed_grid` | `dejavu_tuned` | 0.648 | 0.839 | 0.773 |
| `fixed_grid` | `chroma` | 0.201 | 0.839 | 0.239 |
| `gated_grid` | `nmfp` | 0.799 | 0.890 | 0.898 |
| `gated_grid` | `dejavu_tuned` | 0.694 | 0.890 | 0.780 |
| `gated_grid` | `dejavu` | 0.674 | 0.890 | 0.758 |
| `gated_grid` | `chroma` | 0.272 | 0.890 | 0.306 |
| `gated_grid` | `encodec` | 0.352 | 0.890 | 0.395 |
| `gated_grid` | `imagebind` | 0.222 | 0.890 | 0.250 |
| `energy` | `nmfp` | 0.515 | 0.693 | 0.744 |
| `energy` | `dejavu_tuned` | 0.519 | 0.693 | 0.750 |
| `energy` | `chroma` | 0.419 | 0.693 | 0.604 |
| `self_similarity` | `nmfp` | 0.721 | 0.829 | 0.870 |
| `self_similarity` | `dejavu_tuned` | 0.646 | 0.829 | 0.780 |
| `self_similarity` | `chroma` | 0.432 | 0.829 | 0.521 |

## Segmentação perfeita (fronteiras do GT, teto 1,000)

| Identificador | frame_accuracy |
|---|---|
| `nmfp` | 0.880 |
| `dejavu_tuned` | 0.831 |
| `dejavu` | 0.858 |
| `chroma` | 0.765 |
| `encodec` | 0.515 |
| `imagebind` | 0.366 |
