# Normalização da confiança por jogo: self_similarity_dejavu_tuned

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.677 | 0.804 | 0.749 | 0.809 | 0.389–1.000 | 0.410 | 0.252 | 0.212 |
| min-max por jogo | 0.666 | 0.461 | 0.697 | 0.466 | 0.106–0.908 | 0.241 | 0.461 | 0.587 |
| min-max robusta (p5–p95) | 0.667 | 0.367 | 0.695 | 0.373 | 0.107–0.859 | 0.217 | 0.518 | 0.682 |
| ranking por jogo | 0.686 | 0.445 | 0.677 | 0.444 | 0.313–0.763 | 0.227 | 0.478 | 0.613 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.651 | 0.650 (-0.001; -0.010 a +0.001) | 0.648 (-0.003; -0.010 a +0.000) | 0.649 (-0.002; -0.011 a +0.000) |
| 0.15 | 0.671 | 0.674 (+0.004; -0.025 a +0.009) | 0.662 (-0.009; -0.023 a +0.006) | 0.664 (-0.007; -0.026 a +0.003) |
| 0.20 | 0.685 | 0.682 (-0.003; -0.045 a +0.014) | 0.679 (-0.006; -0.042 a +0.011) | 0.671 (-0.014; -0.029 a +0.008) |
| 0.30 | 0.696 | 0.672 (-0.024; -0.077 a +0.022) | 0.672 (-0.025; -0.079 a +0.016) | 0.694 (-0.002; -0.030 a +0.019) |
| 0.40 | 0.698 | 0.674 (-0.024; -0.075 a +0.018) | 0.678 (-0.020; -0.077 a +0.019) | 0.688 (-0.010; -0.053 a +0.040) |
| 0.50 | 0.686 | 0.656 (-0.030; -0.083 a +0.017) | 0.672 (-0.014; -0.076 a +0.031) | 0.681 (-0.005; -0.072 a +0.056) |
| 0.60 | 0.676 | 0.662 (-0.014; -0.085 a +0.037) | 0.665 (-0.011; -0.087 a +0.048) | 0.682 (+0.006; -0.078 a +0.078) |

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
| bust-a-move | 1.000 | 0.542 | 0.161 | 0.542 |
| capcoms-soccer-shootout | 0.525 | 0.107 | 0.107 | 0.362 |
| chrono-trigger | 1.000 | 0.760 | 0.603 | 0.504 |
| clock-tower | 0.942 | 0.868 | 0.859 | 0.763 |
| donkey-kong-country | 1.000 | 0.403 | 0.266 | 0.313 |
| doom | 0.498 | 0.498 | 0.160 | 0.371 |
| f-zero | 0.389 | 0.145 | 0.145 | 0.354 |
| final-fantasy-iv | 1.000 | 0.352 | 0.352 | 0.731 |
| front-mission-gun-hazard | 0.559 | 0.416 | 0.363 | 0.363 |
| jurassic-park | 1.000 | 0.704 | 0.704 | 0.704 |
| legend-of-zelda-the-a-link-to-the-past | 1.000 | 0.433 | 0.372 | 0.372 |
| mortal-kombat | 1.000 | 0.908 | 0.740 | 0.427 |
| simcity | 0.711 | 0.533 | 0.389 | 0.314 |
| star-fox | 1.000 | 0.106 | 0.125 | 0.492 |
| street-fighter-ii | 0.852 | 0.307 | 0.307 | 0.412 |
| super-mario-kart | 0.437 | 0.322 | 0.295 | 0.322 |
| super-mario-world | 0.508 | 0.304 | 0.308 | 0.369 |
| super-metroid | 0.952 | 0.651 | 0.341 | 0.341 |
| tetris-attack | 1.000 | 0.491 | 0.491 | 0.383 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| doom | 0.970 | 0.987 | 0.987 | 0.50 |
| super-metroid | 0.711 | 1.000 | 0.973 | 0.35 |
| tetris-attack | 0.796 | — | 0.921 | 0.51 |
| simcity | 0.923 | 0.821 | 0.877 | 0.47 |
| jurassic-park | 0.463 | — | 0.822 | 0.30 |
| final-fantasy-iv | 0.745 | — | 0.758 | 0.65 |
| clock-tower | 0.188 | 0.865 | 0.744 | 0.13 |
| mortal-kombat | 0.744 | — | 0.738 | 0.09 |
| front-mission-gun-hazard | 0.791 | 0.669 | 0.733 | 0.58 |
| f-zero | 0.724 | 0.772 | 0.729 | 0.85 |
| chrono-trigger | 0.648 | — | 0.729 | 0.24 |
| street-fighter-ii | 0.643 | 0.910 | 0.689 | 0.69 |
| legend-of-zelda-the-a-link-to-the-past | 0.752 | — | 0.683 | 0.57 |
| capcoms-soccer-shootout | 0.654 | 0.581 | 0.646 | 0.89 |
| donkey-kong-country | 0.619 | — | 0.598 | 0.60 |
| super-mario-world | 0.493 | 0.459 | 0.479 | 0.70 |
| star-fox | 0.469 | — | 0.452 | 0.89 |
| super-mario-kart | 0.496 | 0.424 | 0.401 | 0.68 |
| bust-a-move | 0.245 | — | 0.276 | 0.46 |
