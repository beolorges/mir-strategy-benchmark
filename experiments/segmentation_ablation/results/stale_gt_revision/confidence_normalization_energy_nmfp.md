# Normalização da confiança por jogo: energy_nmfp

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.602 | 0.494 | 0.599 | 0.500 | 0.003–1.000 | 0.612 | 0.395 | 0.549 |
| min-max por jogo | 0.596 | 0.533 | 0.643 | 0.545 | 0.003–0.908 | 0.614 | 0.381 | 0.514 |
| min-max robusta (p5–p95) | 0.590 | 0.542 | 0.644 | 0.553 | 0.003–0.991 | 0.619 | 0.373 | 0.504 |
| ranking por jogo | 0.591 | 0.434 | 0.598 | 0.434 | 0.320–1.000 | 0.483 | 0.421 | 0.617 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.507 | 0.501 (-0.007; -0.019 a +0.007) | 0.503 (-0.004; -0.013 a +0.010) | 0.507 (+0.000; -0.012 a +0.021) |
| 0.15 | 0.523 | 0.514 (-0.009; -0.028 a +0.014) | 0.520 (-0.003; -0.021 a +0.018) | 0.529 (+0.006; -0.021 a +0.038) |
| 0.20 | 0.527 | 0.531 (+0.003; -0.032 a +0.017) | 0.539 (+0.012; -0.022 a +0.026) | 0.551 (+0.024; -0.021 a +0.058) |
| 0.30 | 0.547 | 0.545 (-0.002; -0.046 a +0.033) | 0.551 (+0.005; -0.041 a +0.038) | 0.564 (+0.017; -0.049 a +0.103) |
| 0.40 | 0.575 | 0.556 (-0.019; -0.073 a +0.040) | 0.568 (-0.007; -0.076 a +0.049) | 0.585 (+0.010; -0.094 a +0.122) |
| 0.50 | 0.608 | 0.576 (-0.032; -0.103 a +0.045) | 0.578 (-0.029; -0.110 a +0.047) | 0.606 (-0.002; -0.136 a +0.149) |
| 0.60 | 0.658 | 0.620 (-0.039; -0.114 a +0.040) | 0.609 (-0.049; -0.120 a +0.038) | 0.606 (-0.052; -0.185 a +0.185) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.977 (0.21 h) | — | — | 0.902 (0.89 h) |
| 0.85 | 0.981 (0.17 h) | — | — | 0.916 (0.76 h) |
| 0.90 | 0.985 (0.14 h) | — | — | — |
| 0.95 | 0.998 (0.02 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.026 | — | — | 0.108 |
| 0.85 | 0.021 | — | — | 0.093 |
| 0.90 | 0.017 | — | — | — |
| 0.95 | 0.002 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 1.000 | 0.702 | 0.702 | 0.351 |
| capcoms-soccer-shootout | 0.754 | 0.333 | 0.333 | 0.333 |
| chrono-trigger | 0.320 | 0.320 | 0.412 | 0.412 |
| clock-tower | 0.488 | 0.801 | 0.801 | 0.569 |
| donkey-kong-country | 0.641 | 0.673 | 0.641 | 0.456 |
| doom | 0.010 | 0.471 | 0.471 | 0.471 |
| f-zero | 0.826 | 0.908 | 0.991 | 0.356 |
| final-fantasy-iv | 0.250 | 0.607 | 0.588 | 0.523 |
| front-mission-gun-hazard | 0.168 | 0.168 | 0.168 | 0.341 |
| jurassic-park | 0.226 | 0.226 | 0.226 | 0.358 |
| legend-of-zelda-the-a-link-to-the-past | 0.053 | 0.086 | 0.086 | 0.320 |
| mortal-kombat | 0.312 | 0.701 | 0.701 | 0.384 |
| simcity | 0.003 | 0.003 | 0.003 | 1.000 |
| star-fox | 0.779 | 0.779 | 0.779 | 0.374 |
| street-fighter-ii | 0.823 | 0.884 | 0.823 | 0.484 |
| super-mario-kart | 0.995 | 0.659 | 0.659 | 0.364 |
| super-mario-world | 0.691 | 0.691 | 0.737 | 0.325 |
| super-metroid | 0.311 | 0.506 | 0.538 | 0.445 |
| tetris-attack | 0.840 | 0.840 | 0.840 | 0.382 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| f-zero | 0.727 | 0.946 | 1.000 | 0.09 |
| jurassic-park | 0.859 | 0.993 | 0.993 | 0.77 |
| doom | 0.990 | 0.990 | 0.981 | 0.53 |
| mortal-kombat | 0.690 | 0.800 | 0.957 | 0.30 |
| chrono-trigger | 0.808 | 0.938 | 0.938 | 0.68 |
| bust-a-move | 0.381 | — | 0.924 | 0.30 |
| street-fighter-ii | 0.515 | 0.849 | 0.858 | 0.12 |
| front-mission-gun-hazard | 0.763 | 0.787 | 0.787 | 0.83 |
| star-fox | 0.545 | 0.702 | 0.702 | 0.22 |
| tetris-attack | 0.697 | 0.637 | 0.637 | 0.16 |
| clock-tower | 0.211 | 0.254 | 0.619 | 0.20 |
| final-fantasy-iv | 0.392 | 0.456 | 0.573 | 0.39 |
| legend-of-zelda-the-a-link-to-the-past | 0.552 | 0.562 | 0.560 | 0.91 |
| super-metroid | 0.352 | 0.489 | 0.559 | 0.49 |
| donkey-kong-country | 0.268 | 0.415 | 0.456 | 0.33 |
| super-mario-world | 0.345 | 0.329 | 0.329 | 0.31 |
| capcoms-soccer-shootout | 0.190 | 0.050 | 0.282 | 0.67 |
| super-mario-kart | 0.043 | 0.556 | 0.034 | 0.34 |
| simcity | 0.027 | 0.027 | 0.027 | 1.00 |
