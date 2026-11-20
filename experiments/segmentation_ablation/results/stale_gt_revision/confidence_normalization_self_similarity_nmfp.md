# Normalização da confiança por jogo: self_similarity_nmfp

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.772 | 0.360 | 0.787 | 0.367 | 0.027–0.969 | 0.575 | 0.579 | 0.688 |
| min-max por jogo | 0.846 | 0.445 | 0.837 | 0.451 | 0.178–0.811 | 0.601 | 0.570 | 0.617 |
| min-max robusta (p5–p95) | 0.864 | 0.513 | 0.870 | 0.519 | 0.272–0.862 | 0.634 | 0.526 | 0.549 |
| ranking por jogo | 0.812 | 0.389 | 0.805 | 0.391 | 0.314–0.585 | 0.570 | 0.582 | 0.664 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.730 | 0.729 (-0.000; -0.007 a +0.009) | 0.728 (-0.002; -0.010 a +0.006) | 0.731 (+0.001; -0.004 a +0.011) |
| 0.15 | 0.740 | 0.748 (+0.009; -0.004 a +0.027) | 0.744 (+0.005; -0.009 a +0.020) | 0.749 (+0.010; -0.003 a +0.023) |
| 0.20 | 0.748 | 0.765 (+0.017; -0.003 a +0.040) | 0.760 (+0.012; -0.007 a +0.035) | 0.769 (+0.021; +0.002 a +0.041) |
| 0.30 | 0.756 | 0.790 (+0.035; +0.000 a +0.073) | 0.790 (+0.034; -0.001 a +0.067) | 0.792 (+0.037; -0.007 a +0.070) |
| 0.40 | 0.803 | 0.837 (+0.034; -0.015 a +0.099) | 0.829 (+0.026; -0.010 a +0.081) | 0.811 (+0.008; -0.044 a +0.078) |
| 0.50 | 0.854 | 0.863 (+0.009; -0.009 a +0.072) | 0.865 (+0.011; -0.009 a +0.064) | 0.832 (-0.021; -0.060 a +0.042) |
| 0.60 | 0.874 | 0.880 (+0.006; -0.004 a +0.043) | 0.879 (+0.005; -0.005 a +0.034) | 0.853 (-0.022; -0.060 a +0.020) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.396 (5.47 h) | 0.326 (6.11 h) | 0.338 (6.00 h) | 0.329 (6.08 h) |
| 0.85 | 0.486 (4.65 h) | 0.466 (4.84 h) | 0.453 (4.96 h) | 0.574 (3.86 h) |
| 0.90 | 0.723 (2.51 h) | 0.691 (2.80 h) | 0.678 (2.92 h) | 0.852 (1.34 h) |
| 0.95 | 0.946 (0.49 h) | 0.969 (0.28 h) | 0.963 (0.34 h) | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.651 | 0.725 | 0.713 | 0.719 |
| 0.85 | 0.564 | 0.586 | 0.599 | 0.462 |
| 0.90 | 0.310 | 0.345 | 0.360 | 0.165 |
| 0.95 | 0.061 | 0.035 | 0.042 | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.969 | 0.379 | 0.628 | 0.379 |
| capcoms-soccer-shootout | 0.305 | 0.528 | 0.528 | 0.392 |
| chrono-trigger | 0.346 | 0.393 | 0.439 | 0.439 |
| clock-tower | 0.502 | 0.794 | 0.862 | 0.585 |
| donkey-kong-country | 0.509 | 0.519 | 0.519 | 0.331 |
| doom | 0.092 | 0.178 | 0.272 | 0.316 |
| f-zero | 0.568 | 0.649 | 0.724 | 0.373 |
| final-fantasy-iv | 0.247 | 0.247 | 0.283 | 0.373 |
| front-mission-gun-hazard | 0.312 | 0.473 | 0.508 | 0.358 |
| jurassic-park | 0.476 | 0.504 | 0.533 | 0.431 |
| legend-of-zelda-the-a-link-to-the-past | 0.121 | 0.307 | 0.368 | 0.340 |
| mortal-kombat | 0.211 | 0.277 | 0.473 | 0.436 |
| simcity | 0.027 | 0.437 | 0.527 | 0.401 |
| star-fox | 0.312 | 0.419 | 0.419 | 0.419 |
| street-fighter-ii | 0.759 | 0.811 | 0.811 | 0.408 |
| super-mario-kart | 0.214 | 0.280 | 0.396 | 0.314 |
| super-mario-world | 0.426 | 0.584 | 0.669 | 0.395 |
| super-metroid | 0.199 | 0.362 | 0.431 | 0.349 |
| tetris-attack | 0.384 | 0.420 | 0.472 | 0.384 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| jurassic-park | 0.931 | 0.993 | 0.993 | 0.50 |
| doom | 0.974 | 0.983 | 0.988 | 0.82 |
| f-zero | 0.958 | 0.979 | 0.975 | 0.35 |
| simcity | 0.649 | 0.663 | 0.961 | 0.56 |
| bust-a-move | 0.852 | 1.000 | 0.941 | 0.62 |
| front-mission-gun-hazard | 0.839 | 0.924 | 0.931 | 0.53 |
| mortal-kombat | 0.876 | 0.910 | 0.918 | 0.72 |
| tetris-attack | 0.899 | 0.891 | 0.900 | 0.58 |
| chrono-trigger | 0.729 | 0.834 | 0.899 | 0.61 |
| final-fantasy-iv | 0.766 | 0.871 | 0.871 | 0.75 |
| street-fighter-ii | 0.781 | 0.855 | 0.859 | 0.19 |
| legend-of-zelda-the-a-link-to-the-past | 0.733 | 0.757 | 0.794 | 0.69 |
| donkey-kong-country | 0.614 | 0.786 | 0.787 | 0.48 |
| super-metroid | 0.637 | 0.731 | 0.779 | 0.64 |
| capcoms-soccer-shootout | 0.551 | 0.703 | 0.740 | 0.47 |
| super-mario-kart | 0.650 | 0.665 | 0.711 | 0.72 |
| super-mario-world | 0.391 | 0.505 | 0.640 | 0.42 |
| star-fox | 0.652 | 0.655 | 0.628 | 0.58 |
| clock-tower | 0.203 | 0.247 | 0.596 | 0.21 |
