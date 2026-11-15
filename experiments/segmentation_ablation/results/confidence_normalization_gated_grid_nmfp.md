# Normalização da confiança por jogo: gated_grid_nmfp

20 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.729 | 0.178 | 0.744 | 0.175 | 0.008–0.911 | 0.634 | 0.674 | 0.882 |
| min-max por jogo | 0.785 | 0.256 | 0.774 | 0.256 | 0.064–0.667 | 0.652 | 0.680 | 0.817 |
| min-max robusta (p5–p95) | 0.808 | 0.312 | 0.811 | 0.314 | 0.108–0.845 | 0.674 | 0.663 | 0.768 |
| ranking por jogo | 0.789 | 0.342 | 0.788 | 0.342 | 0.302–0.570 | 0.671 | 0.615 | 0.725 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.718 | 0.729 (+0.011; -0.002 a +0.024) | 0.726 (+0.008; -0.005 a +0.023) | 0.727 (+0.009; -0.004 a +0.023) |
| 0.15 | 0.723 | 0.743 (+0.020; -0.003 a +0.044) | 0.747 (+0.024; -0.002 a +0.041) | 0.748 (+0.025; -0.002 a +0.042) |
| 0.20 | 0.734 | 0.765 (+0.031; -0.000 a +0.063) | 0.763 (+0.029; +0.000 a +0.055) | 0.762 (+0.028; -0.002 a +0.055) |
| 0.30 | 0.765 | 0.805 (+0.041; +0.002 a +0.098) | 0.804 (+0.039; +0.006 a +0.086) | 0.782 (+0.018; -0.024 a +0.072) |
| 0.40 | 0.794 | 0.829 (+0.036; +0.002 a +0.093) | 0.823 (+0.029; -0.003 a +0.085) | 0.797 (+0.004; -0.046 a +0.066) |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.911 | 0.122 | 0.383 | 0.338 |
| capcoms-soccer-shootout | 0.028 | 0.336 | 0.397 | 0.308 |
| chrono-trigger | 0.319 | 0.370 | 0.370 | 0.409 |
| clock-tower | 0.426 | 0.667 | 0.845 | 0.570 |
| donkey-kong-country | 0.120 | 0.264 | 0.331 | 0.308 |
| doom | 0.131 | 0.237 | 0.293 | 0.309 |
| f-zero | 0.091 | 0.113 | 0.176 | 0.315 |
| final-fantasy-iv | 0.133 | 0.178 | 0.206 | 0.358 |
| front-mission-gun-hazard | 0.144 | 0.194 | 0.217 | 0.338 |
| harvest-moon | 0.027 | 0.241 | 0.279 | 0.322 |
| jurassic-park | 0.120 | 0.197 | 0.203 | 0.322 |
| legend-of-zelda-the-a-link-to-the-past | 0.041 | 0.149 | 0.243 | 0.310 |
| mortal-kombat | 0.146 | 0.199 | 0.355 | 0.381 |
| simcity | 0.008 | 0.064 | 0.108 | 0.306 |
| star-fox | 0.236 | 0.404 | 0.365 | 0.331 |
| street-fighter-ii | 0.085 | 0.315 | 0.335 | 0.325 |
| super-mario-kart | 0.158 | 0.274 | 0.280 | 0.302 |
| super-mario-world | 0.114 | 0.286 | 0.236 | 0.320 |
| super-metroid | 0.086 | 0.213 | 0.322 | 0.327 |
| tetris-attack | 0.177 | 0.304 | 0.327 | 0.339 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| doom | 0.980 | 0.990 | 0.996 | 0.76 |
| jurassic-park | 0.936 | 0.992 | 0.992 | 0.80 |
| f-zero | 0.936 | 0.967 | 0.979 | 0.89 |
| simcity | 0.900 | 0.900 | 0.945 | 0.94 |
| bust-a-move | 0.913 | 1.000 | 0.936 | 0.88 |
| street-fighter-ii | 0.776 | 0.790 | 0.927 | 0.69 |
| super-mario-kart | 0.809 | 0.903 | 0.909 | 0.73 |
| front-mission-gun-hazard | 0.793 | 0.876 | 0.903 | 0.81 |
| tetris-attack | 0.800 | 0.861 | 0.897 | 0.70 |
| mortal-kombat | 0.842 | 0.864 | 0.883 | 0.80 |
| chrono-trigger | 0.665 | 0.815 | 0.845 | 0.63 |
| final-fantasy-iv | 0.741 | 0.783 | 0.811 | 0.82 |
| donkey-kong-country | 0.676 | 0.730 | 0.808 | 0.74 |
| star-fox | 0.704 | 0.800 | 0.789 | 0.60 |
| super-mario-world | 0.633 | 0.664 | 0.737 | 0.71 |
| super-metroid | 0.710 | 0.714 | 0.718 | 0.79 |
| legend-of-zelda-the-a-link-to-the-past | 0.496 | 0.513 | 0.550 | 0.85 |
| clock-tower | 0.212 | 0.228 | 0.393 | 0.33 |
| capcoms-soccer-shootout | 0.398 | 0.399 | 0.382 | 0.66 |
| harvest-moon | 0.088 | 0.088 | 0.076 | 0.76 |
