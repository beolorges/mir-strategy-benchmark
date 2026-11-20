# Normalização da confiança por jogo: gated_grid_dejavu

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.594 | 0.992 | 0.440 | 0.992 | 0.939–1.000 | 0.357 | 0.130 | 0.010 |
| min-max por jogo | 0.677 | 0.718 | 0.702 | 0.729 | 0.026–0.979 | 0.074 | 0.299 | 0.296 |
| min-max robusta (p5–p95) | 0.690 | 0.596 | 0.739 | 0.598 | 0.026–0.901 | 0.062 | 0.377 | 0.439 |
| ranking por jogo | 0.760 | 0.530 | 0.750 | 0.530 | 0.346–1.000 | 0.065 | 0.447 | 0.511 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.684 | 0.679 (-0.006; -0.020 a +0.000) | 0.676 (-0.009; -0.026 a +0.000) | 0.684 (-0.001; -0.004 a +0.000) |
| 0.15 | 0.710 | 0.698 (-0.012; -0.041 a +0.000) | 0.691 (-0.019; -0.046 a -0.001) | 0.708 (-0.002; -0.006 a +0.000) |
| 0.20 | 0.735 | 0.717 (-0.018; -0.070 a +0.006) | 0.706 (-0.029; -0.071 a +0.001) | 0.732 (-0.003; -0.008 a +0.003) |
| 0.30 | 0.775 | 0.732 (-0.043; -0.134 a +0.016) | 0.737 (-0.038; -0.130 a +0.011) | 0.774 (-0.001; -0.022 a +0.007) |
| 0.40 | 0.784 | 0.723 (-0.061; -0.185 a +0.017) | 0.725 (-0.059; -0.189 a +0.019) | 0.769 (-0.014; -0.046 a +0.010) |
| 0.50 | 0.789 | 0.720 (-0.068; -0.235 a +0.026) | 0.712 (-0.076; -0.246 a +0.025) | 0.753 (-0.035; -0.075 a +0.014) |
| 0.60 | 0.788 | 0.702 (-0.086; -0.296 a +0.036) | 0.690 (-0.098; -0.311 a +0.028) | 0.779 (-0.008; -0.073 a +0.031) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | — | — | — | — |
| 0.85 | — | — | — | — |
| 0.90 | — | — | — | — |
| 0.95 | — | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | — | — | — | — |
| 0.85 | — | — | — | — |
| 0.90 | — | — | — | — |
| 0.95 | — | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 1.000 | 0.842 | 0.842 | 0.842 |
| capcoms-soccer-shootout | 1.000 | 0.446 | 0.446 | 0.446 |
| chrono-trigger | 1.000 | 0.979 | 0.376 | 0.840 |
| clock-tower | 0.991 | 0.942 | 0.901 | 0.626 |
| donkey-kong-country | 1.000 | 0.858 | 0.527 | 0.527 |
| doom | 1.000 | 0.732 | 0.732 | 0.421 |
| f-zero | 0.972 | 0.868 | 0.694 | 0.413 |
| final-fantasy-iv | 1.000 | 0.626 | 0.626 | 0.626 |
| front-mission-gun-hazard | 0.939 | 0.779 | 0.663 | 0.377 |
| jurassic-park | 1.000 | 0.026 | 0.026 | 1.000 |
| legend-of-zelda-the-a-link-to-the-past | 1.000 | 0.652 | 0.652 | 0.473 |
| mortal-kombat | 1.000 | 0.934 | 0.869 | 0.551 |
| simcity | 1.000 | 0.506 | 0.628 | 0.506 |
| star-fox | 1.000 | 0.692 | 0.692 | 0.408 |
| street-fighter-ii | 0.979 | 0.969 | 0.497 | 0.497 |
| super-mario-kart | 1.000 | 0.586 | 0.553 | 0.346 |
| super-mario-world | 0.964 | 0.673 | 0.644 | 0.383 |
| super-metroid | 1.000 | 0.823 | 0.640 | 0.440 |
| tetris-attack | 1.000 | 0.919 | 0.348 | 0.348 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| doom | 0.886 | — | 0.979 | 0.27 |
| simcity | 0.953 | — | 0.949 | 0.49 |
| final-fantasy-iv | 0.836 | — | 0.941 | 0.37 |
| clock-tower | 0.186 | 0.588 | 0.933 | 0.06 |
| mortal-kombat | 0.599 | — | 0.909 | 0.07 |
| super-metroid | 0.660 | — | 0.906 | 0.18 |
| capcoms-soccer-shootout | 0.838 | — | 0.840 | 0.55 |
| front-mission-gun-hazard | 0.886 | 0.909 | 0.839 | 0.22 |
| legend-of-zelda-the-a-link-to-the-past | 0.706 | — | 0.835 | 0.35 |
| super-mario-kart | 0.683 | — | 0.733 | 0.41 |
| star-fox | 0.725 | — | 0.709 | 0.31 |
| super-mario-world | 0.576 | 0.703 | 0.694 | 0.33 |
| bust-a-move | 0.280 | — | 0.691 | 0.16 |
| f-zero | 0.865 | 0.000 | 0.605 | 0.13 |
| tetris-attack | 0.565 | — | 0.589 | 0.08 |
| donkey-kong-country | 0.693 | — | 0.569 | 0.14 |
| chrono-trigger | 0.635 | — | 0.514 | 0.02 |
| jurassic-park | 0.108 | — | 0.108 | 0.97 |
| street-fighter-ii | 0.694 | 0.000 | 0.000 | 0.03 |
