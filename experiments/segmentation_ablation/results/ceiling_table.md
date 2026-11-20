# Tetos por segmentador (classificador perfeito)

`A*`: `frame_accuracy` (grade de 1 s) de um oráculo que dá a cada trecho previsto o rótulo de GT que mais tempo o ocupa (música ou silêncio); média dos itens, IC 95% por bootstrap sobre os itens. As três perdas são frações da duração do item e somam `1 - A*`.

| Segmentador | A* | música não coberta | mistura silêncio-música | mistura de faixas | trechos/item |
|---|---|---|---|---|---|
| `fixed_grid` | 0.909 (0.886-0.930) | 0.000 | 0.052 | 0.039 | 171.9 |
| `fixed_grid_5s` | 0.945 (0.929-0.959) | 0.000 | 0.037 | 0.018 | 343.6 |
| `fixed_grid_20s` | 0.863 (0.831-0.894) | 0.000 | 0.063 | 0.075 | 86.1 |
| `gated_grid` | 0.933 (0.911-0.953) | 0.007 | 0.030 | 0.031 | 162.9 |
| `energy` | 0.717 (0.618-0.808) | 0.007 | 0.039 | 0.236 | 19.8 |
| `self_similarity` | 0.871 (0.831-0.907) | 0.030 | 0.031 | 0.068 | 69.8 |
| `ground_truth` | 1.000 (1.000-1.000) | 0.000 | 0.000 | 0.000 | 40.7 |

## Razão entre o pipeline real e o teto `A*`

| Segmentador | Identificador | A real | A* | A / A* |
|---|---|---|---|---|
| `fixed_grid` | `nmfp` | 0.754 | 0.909 | 0.830 |
| `fixed_grid` | `dejavu_tuned` | 0.654 | 0.909 | 0.720 |
| `fixed_grid` | `dejavu` | 0.635 | 0.909 | 0.699 |
| `fixed_grid` | `chroma` | 0.202 | 0.909 | 0.222 |
| `fixed_grid` | `encodec` | 0.310 | 0.909 | 0.341 |
| `fixed_grid` | `imagebind` | 0.174 | 0.909 | 0.192 |
| `gated_grid` | `nmfp` | 0.811 | 0.933 | 0.869 |
| `gated_grid` | `dejavu_tuned` | 0.701 | 0.933 | 0.752 |
| `gated_grid` | `dejavu` | 0.680 | 0.933 | 0.729 |
| `gated_grid` | `chroma` | 0.274 | 0.933 | 0.294 |
| `gated_grid` | `encodec` | 0.360 | 0.933 | 0.386 |
| `gated_grid` | `imagebind` | 0.225 | 0.933 | 0.241 |
| `energy` | `nmfp` | 0.519 | 0.717 | 0.724 |
| `energy` | `dejavu_tuned` | 0.524 | 0.717 | 0.730 |
| `energy` | `dejavu` | 0.530 | 0.717 | 0.738 |
| `energy` | `chroma` | 0.428 | 0.717 | 0.597 |
| `energy` | `encodec` | 0.274 | 0.717 | 0.382 |
| `energy` | `imagebind` | 0.189 | 0.717 | 0.263 |
| `self_similarity` | `nmfp` | 0.746 | 0.871 | 0.857 |
| `self_similarity` | `dejavu_tuned` | 0.654 | 0.871 | 0.751 |
| `self_similarity` | `dejavu` | 0.650 | 0.871 | 0.746 |
| `self_similarity` | `chroma` | 0.444 | 0.871 | 0.510 |
| `self_similarity` | `encodec` | 0.378 | 0.871 | 0.434 |
| `self_similarity` | `imagebind` | 0.258 | 0.871 | 0.296 |

## Segmentação perfeita (fronteiras do GT, teto 1,000)

| Identificador | frame_accuracy |
|---|---|
| `nmfp` | 0.903 |
| `dejavu_tuned` | 0.833 |
| `dejavu` | 0.861 |
| `chroma` | 0.762 |
| `encodec` | 0.527 |
| `imagebind` | 0.365 |
