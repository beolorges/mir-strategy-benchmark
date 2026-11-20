# Normalização da confiança por jogo: energy_chroma

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.739 | 0.747 | 0.604 | 0.745 | 0.059–1.000 | 0.437 | 0.293 | 0.283 |
| min-max por jogo | 0.472 | 0.684 | 0.501 | 0.684 | 0.003–0.958 | 0.348 | 0.255 | 0.339 |
| min-max robusta (p5–p95) | 0.510 | 0.630 | 0.545 | 0.633 | 0.003–0.958 | 0.331 | 0.290 | 0.405 |
| ranking por jogo | 0.478 | 0.423 | 0.475 | 0.420 | 0.322–1.000 | 0.290 | 0.353 | 0.627 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.410 | 0.404 (-0.006; -0.025 a +0.004) | 0.400 (-0.010; -0.026 a +0.000) | 0.409 (-0.001; -0.016 a +0.008) |
| 0.15 | 0.429 | 0.416 (-0.013; -0.046 a +0.006) | 0.407 (-0.022; -0.049 a -0.002) | 0.425 (-0.004; -0.031 a +0.014) |
| 0.20 | 0.450 | 0.423 (-0.027; -0.063 a +0.005) | 0.414 (-0.036; -0.069 a -0.005) | 0.442 (-0.008; -0.046 a +0.017) |
| 0.30 | 0.501 | 0.460 (-0.041; -0.098 a -0.001) | 0.444 (-0.057; -0.108 a -0.008) | 0.456 (-0.045; -0.091 a +0.011) |
| 0.40 | 0.546 | 0.463 (-0.082; -0.147 a -0.002) | 0.458 (-0.088; -0.153 a -0.004) | 0.480 (-0.066; -0.127 a -0.000) |
| 0.50 | 0.585 | 0.516 (-0.069; -0.210 a +0.024) | 0.509 (-0.076; -0.217 a +0.013) | 0.507 (-0.078; -0.143 a +0.013) |
| 0.60 | 0.611 | 0.507 (-0.104; -0.318 a +0.023) | 0.499 (-0.112; -0.311 a +0.010) | 0.577 (-0.034; -0.162 a +0.051) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.938 (0.56 h) | — | — | — |
| 0.85 | 0.961 (0.36 h) | — | — | — |
| 0.90 | 0.988 (0.11 h) | — | — | — |
| 0.95 | 0.992 (0.07 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.068 | — | — | — |
| 0.85 | 0.043 | — | — | — |
| 0.90 | 0.014 | — | — | — |
| 0.95 | 0.009 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 1.000 | 0.926 | 0.427 | 0.371 |
| capcoms-soccer-shootout | 1.000 | 0.579 | 0.579 | 0.333 |
| chrono-trigger | 0.402 | 0.675 | 0.418 | 0.418 |
| clock-tower | 0.861 | 0.852 | 0.759 | 0.576 |
| donkey-kong-country | 0.948 | 0.910 | 0.910 | 0.414 |
| doom | 0.751 | 0.418 | 0.657 | 0.418 |
| f-zero | 0.349 | 0.613 | 0.529 | 0.349 |
| final-fantasy-iv | 0.736 | 0.736 | 0.736 | 0.353 |
| front-mission-gun-hazard | 0.734 | 0.758 | 0.758 | 0.427 |
| jurassic-park | 0.059 | 0.551 | 0.551 | 0.358 |
| legend-of-zelda-the-a-link-to-the-past | 0.861 | 0.861 | 0.861 | 0.452 |
| mortal-kombat | 0.472 | 0.523 | 0.578 | 0.392 |
| simcity | 1.000 | 0.003 | 0.003 | 1.000 |
| star-fox | 0.958 | 0.958 | 0.958 | 0.385 |
| street-fighter-ii | 0.892 | 0.804 | 0.804 | 0.349 |
| super-mario-kart | 1.000 | 0.701 | 0.701 | 0.364 |
| super-mario-world | 0.851 | 0.742 | 0.742 | 0.334 |
| super-metroid | 0.520 | 0.629 | 0.558 | 0.322 |
| tetris-attack | 0.766 | 0.766 | 0.503 | 0.370 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| jurassic-park | 0.912 | 0.943 | 0.991 | 0.45 |
| front-mission-gun-hazard | 0.729 | 0.866 | 0.954 | 0.24 |
| chrono-trigger | 0.683 | 0.920 | 0.913 | 0.32 |
| final-fantasy-iv | 0.318 | 0.878 | 0.878 | 0.26 |
| f-zero | 0.799 | 0.911 | 0.875 | 0.39 |
| legend-of-zelda-the-a-link-to-the-past | 0.466 | 0.868 | 0.868 | 0.14 |
| super-metroid | 0.438 | 0.638 | 0.724 | 0.37 |
| street-fighter-ii | 0.370 | 0.838 | 0.691 | 0.20 |
| doom | 0.742 | 0.962 | 0.573 | 0.58 |
| super-mario-world | 0.395 | 0.390 | 0.537 | 0.26 |
| star-fox | 0.166 | 0.347 | 0.347 | 0.04 |
| bust-a-move | 0.331 | — | 0.269 | 0.07 |
| donkey-kong-country | 0.153 | 0.000 | 0.247 | 0.09 |
| clock-tower | 0.165 | 0.240 | 0.226 | 0.15 |
| mortal-kombat | 0.243 | 0.236 | 0.223 | 0.48 |
| super-mario-kart | 0.102 | — | 0.171 | 0.30 |
| tetris-attack | 0.300 | 0.015 | 0.015 | 0.23 |
| simcity | 0.013 | — | 0.013 | 1.00 |
| capcoms-soccer-shootout | 0.055 | — | 0.000 | 0.42 |
