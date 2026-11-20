# Normalização da confiança por jogo: gated_grid_dejavu_tuned

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.731 | 0.975 | 0.621 | 0.976 | 0.872–1.000 | 0.382 | 0.143 | 0.038 |
| min-max por jogo | 0.676 | 0.565 | 0.690 | 0.581 | 0.026–0.979 | 0.097 | 0.392 | 0.448 |
| min-max robusta (p5–p95) | 0.697 | 0.446 | 0.727 | 0.451 | 0.026–0.902 | 0.086 | 0.482 | 0.595 |
| ranking por jogo | 0.779 | 0.512 | 0.754 | 0.510 | 0.323–1.000 | 0.107 | 0.481 | 0.547 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.706 | 0.707 (+0.001; -0.022 a +0.006) | 0.696 (-0.010; -0.022 a +0.000) | 0.705 (-0.001; -0.007 a +0.001) |
| 0.15 | 0.732 | 0.724 (-0.008; -0.049 a +0.014) | 0.710 (-0.022; -0.046 a +0.002) | 0.730 (-0.002; -0.027 a +0.003) |
| 0.20 | 0.751 | 0.728 (-0.023; -0.075 a +0.019) | 0.729 (-0.022; -0.076 a +0.008) | 0.740 (-0.011; -0.053 a +0.003) |
| 0.30 | 0.788 | 0.718 (-0.070; -0.126 a +0.013) | 0.720 (-0.068; -0.131 a +0.010) | 0.736 (-0.052; -0.076 a +0.004) |
| 0.40 | 0.794 | 0.717 (-0.077; -0.195 a +0.019) | 0.713 (-0.081; -0.204 a +0.019) | 0.789 (-0.005; -0.070 a +0.009) |
| 0.50 | 0.791 | 0.693 (-0.098; -0.251 a +0.023) | 0.685 (-0.106; -0.261 a +0.017) | 0.780 (-0.011; -0.038 a +0.018) |
| 0.60 | 0.788 | 0.668 (-0.120; -0.261 a +0.025) | 0.659 (-0.129; -0.284 a +0.015) | 0.778 (-0.009; -0.045 a +0.028) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.997 (0.02 h) | — | — | — |
| 0.85 | — | — | — | — |
| 0.90 | — | — | — | — |
| 0.95 | — | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.003 | — | — | — |
| 0.85 | — | — | — | — |
| 0.90 | — | — | — | — |
| 0.95 | — | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 1.000 | 0.151 | 0.151 | 0.926 |
| capcoms-soccer-shootout | 1.000 | 0.279 | 0.279 | 0.440 |
| chrono-trigger | 1.000 | 0.956 | 0.421 | 0.421 |
| clock-tower | 0.953 | 0.930 | 0.902 | 0.838 |
| donkey-kong-country | 1.000 | 0.714 | 0.416 | 0.416 |
| doom | 1.000 | 0.263 | 0.497 | 0.497 |
| f-zero | 0.956 | 0.689 | 0.611 | 0.352 |
| final-fantasy-iv | 1.000 | 0.744 | 0.163 | 0.744 |
| front-mission-gun-hazard | 0.872 | 0.674 | 0.524 | 0.349 |
| jurassic-park | 1.000 | 0.026 | 0.026 | 1.000 |
| legend-of-zelda-the-a-link-to-the-past | 1.000 | 0.495 | 0.341 | 0.341 |
| mortal-kombat | 1.000 | 0.900 | 0.778 | 0.543 |
| simcity | 1.000 | 0.494 | 0.567 | 0.494 |
| star-fox | 1.000 | 0.431 | 0.431 | 0.431 |
| street-fighter-ii | 0.990 | 0.979 | 0.391 | 0.391 |
| super-mario-kart | 0.884 | 0.474 | 0.452 | 0.324 |
| super-mario-world | 0.890 | 0.617 | 0.617 | 0.323 |
| super-metroid | 0.993 | 0.737 | 0.518 | 0.368 |
| tetris-attack | 1.000 | 0.488 | 0.488 | 0.488 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| doom | 0.941 | — | 0.965 | 0.74 |
| final-fantasy-iv | 0.840 | — | 0.941 | 0.26 |
| simcity | 0.953 | — | 0.940 | 0.51 |
| front-mission-gun-hazard | 0.875 | 0.774 | 0.867 | 0.33 |
| super-metroid | 0.693 | 1.000 | 0.856 | 0.26 |
| capcoms-soccer-shootout | 0.848 | — | 0.835 | 0.72 |
| f-zero | 0.865 | 0.114 | 0.827 | 0.31 |
| clock-tower | 0.186 | 0.835 | 0.778 | 0.07 |
| chrono-trigger | 0.627 | — | 0.766 | 0.04 |
| star-fox | 0.728 | — | 0.750 | 0.57 |
| tetris-attack | 0.598 | — | 0.725 | 0.51 |
| legend-of-zelda-the-a-link-to-the-past | 0.725 | — | 0.721 | 0.51 |
| mortal-kombat | 0.644 | — | 0.707 | 0.10 |
| super-mario-world | 0.627 | 0.712 | 0.648 | 0.38 |
| donkey-kong-country | 0.720 | — | 0.610 | 0.29 |
| super-mario-kart | 0.624 | 0.909 | 0.603 | 0.53 |
| bust-a-move | 0.283 | — | 0.297 | 0.85 |
| jurassic-park | 0.272 | — | 0.272 | 0.97 |
| street-fighter-ii | 0.719 | 0.000 | 0.000 | 0.02 |
