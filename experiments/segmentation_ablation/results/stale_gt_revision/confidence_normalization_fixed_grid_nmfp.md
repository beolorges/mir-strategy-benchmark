# Normalização da confiança por jogo: fixed_grid_nmfp

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.786 | 0.138 | 0.794 | 0.133 | 0.006–0.844 | 0.607 | 0.711 | 0.889 |
| min-max por jogo | 0.845 | 0.250 | 0.833 | 0.249 | 0.078–0.439 | 0.637 | 0.705 | 0.805 |
| min-max robusta (p5–p95) | 0.872 | 0.302 | 0.856 | 0.307 | 0.106–0.628 | 0.654 | 0.694 | 0.757 |
| ranking por jogo | 0.847 | 0.301 | 0.847 | 0.301 | 0.300–0.308 | 0.645 | 0.662 | 0.749 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.776 | 0.787 (+0.011; -0.007 a +0.024) | 0.788 (+0.012; -0.007 a +0.023) | 0.790 (+0.014; -0.005 a +0.026) |
| 0.15 | 0.790 | 0.805 (+0.015; -0.007 a +0.042) | 0.811 (+0.021; -0.002 a +0.044) | 0.808 (+0.018; -0.006 a +0.041) |
| 0.20 | 0.803 | 0.826 (+0.023; -0.005 a +0.060) | 0.833 (+0.030; -0.001 a +0.066) | 0.822 (+0.019; -0.014 a +0.052) |
| 0.30 | 0.842 | 0.866 (+0.024; -0.004 a +0.084) | 0.871 (+0.029; +0.001 a +0.091) | 0.847 (+0.005; -0.040 a +0.065) |
| 0.40 | 0.875 | 0.892 (+0.017; -0.005 a +0.064) | 0.895 (+0.020; -0.002 a +0.064) | 0.864 (-0.011; -0.060 a +0.039) |
| 0.50 | 0.905 | 0.921 (+0.016; -0.006 a +0.049) | 0.924 (+0.018; -0.002 a +0.048) | 0.883 (-0.022; -0.081 a +0.027) |
| 0.60 | 0.933 | 0.938 (+0.006; -0.002 a +0.043) | 0.936 (+0.003; -0.007 a +0.043) | 0.896 (-0.036; -0.101 a +0.016) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.192 (7.32 h) | 0.136 (7.83 h) | 0.129 (7.89 h) | 0.124 (7.94 h) |
| 0.85 | 0.317 (6.19 h) | 0.261 (6.70 h) | 0.236 (6.92 h) | 0.318 (6.19 h) |
| 0.90 | 0.479 (4.73 h) | 0.432 (5.14 h) | 0.431 (5.15 h) | 0.629 (3.36 h) |
| 0.95 | 0.883 (1.06 h) | 0.766 (2.12 h) | 0.685 (2.86 h) | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.829 | 0.887 | 0.895 | 0.901 |
| 0.85 | 0.729 | 0.788 | 0.815 | 0.718 |
| 0.90 | 0.574 | 0.625 | 0.627 | 0.403 |
| 0.95 | 0.133 | 0.265 | 0.356 | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.844 | 0.189 | 0.344 | 0.300 |
| capcoms-soccer-shootout | 0.011 | 0.306 | 0.306 | 0.300 |
| chrono-trigger | 0.210 | 0.323 | 0.346 | 0.300 |
| clock-tower | 0.056 | 0.439 | 0.628 | 0.300 |
| donkey-kong-country | 0.111 | 0.278 | 0.339 | 0.300 |
| doom | 0.122 | 0.322 | 0.328 | 0.300 |
| f-zero | 0.061 | 0.100 | 0.122 | 0.300 |
| final-fantasy-iv | 0.133 | 0.189 | 0.194 | 0.300 |
| front-mission-gun-hazard | 0.161 | 0.239 | 0.250 | 0.300 |
| jurassic-park | 0.100 | 0.167 | 0.200 | 0.300 |
| legend-of-zelda-the-a-link-to-the-past | 0.044 | 0.189 | 0.294 | 0.300 |
| mortal-kombat | 0.026 | 0.189 | 0.352 | 0.301 |
| simcity | 0.006 | 0.078 | 0.106 | 0.300 |
| star-fox | 0.224 | 0.403 | 0.330 | 0.302 |
| street-fighter-ii | 0.021 | 0.236 | 0.452 | 0.308 |
| super-mario-kart | 0.111 | 0.322 | 0.350 | 0.300 |
| super-mario-world | 0.111 | 0.294 | 0.278 | 0.300 |
| super-metroid | 0.061 | 0.178 | 0.283 | 0.300 |
| tetris-attack | 0.121 | 0.287 | 0.321 | 0.304 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| doom | 0.968 | 0.977 | 0.990 | 0.68 |
| jurassic-park | 0.909 | 0.977 | 0.981 | 0.83 |
| f-zero | 0.929 | 0.957 | 0.975 | 0.90 |
| simcity | 0.906 | 0.907 | 0.955 | 0.92 |
| super-mario-kart | 0.805 | 0.871 | 0.917 | 0.68 |
| front-mission-gun-hazard | 0.762 | 0.875 | 0.914 | 0.76 |
| tetris-attack | 0.766 | 0.828 | 0.909 | 0.71 |
| capcoms-soccer-shootout | 0.892 | 0.898 | 0.908 | 0.69 |
| bust-a-move | 0.832 | 1.000 | 0.903 | 0.81 |
| final-fantasy-iv | 0.751 | 0.854 | 0.875 | 0.81 |
| street-fighter-ii | 0.760 | 0.768 | 0.855 | 0.76 |
| donkey-kong-country | 0.708 | 0.747 | 0.825 | 0.72 |
| super-mario-world | 0.672 | 0.717 | 0.787 | 0.71 |
| chrono-trigger | 0.606 | 0.714 | 0.781 | 0.68 |
| star-fox | 0.692 | 0.769 | 0.772 | 0.60 |
| legend-of-zelda-the-a-link-to-the-past | 0.689 | 0.721 | 0.768 | 0.81 |
| mortal-kombat | 0.692 | 0.708 | 0.768 | 0.81 |
| super-metroid | 0.652 | 0.666 | 0.703 | 0.82 |
| clock-tower | 0.132 | 0.140 | 0.235 | 0.56 |
