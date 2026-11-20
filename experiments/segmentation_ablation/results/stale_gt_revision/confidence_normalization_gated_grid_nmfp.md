# Normalização da confiança por jogo: gated_grid_nmfp

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.832 | 0.186 | 0.830 | 0.183 | 0.008–0.911 | 0.627 | 0.752 | 0.877 |
| min-max por jogo | 0.879 | 0.257 | 0.864 | 0.257 | 0.064–0.667 | 0.644 | 0.750 | 0.820 |
| min-max robusta (p5–p95) | 0.902 | 0.314 | 0.900 | 0.315 | 0.108–0.845 | 0.667 | 0.727 | 0.770 |
| ranking por jogo | 0.884 | 0.343 | 0.876 | 0.343 | 0.302–0.570 | 0.663 | 0.677 | 0.727 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.811 | 0.821 (+0.010; -0.003 a +0.021) | 0.816 (+0.005; -0.007 a +0.018) | 0.817 (+0.006; -0.007 a +0.018) |
| 0.15 | 0.822 | 0.838 (+0.016; -0.005 a +0.034) | 0.840 (+0.018; -0.007 a +0.033) | 0.840 (+0.018; -0.007 a +0.034) |
| 0.20 | 0.836 | 0.858 (+0.022; -0.005 a +0.052) | 0.857 (+0.020; -0.006 a +0.044) | 0.857 (+0.021; -0.006 a +0.044) |
| 0.30 | 0.871 | 0.896 (+0.025; -0.004 a +0.079) | 0.899 (+0.028; +0.000 a +0.073) | 0.877 (+0.006; -0.030 a +0.053) |
| 0.40 | 0.906 | 0.917 (+0.011; -0.002 a +0.063) | 0.913 (+0.008; -0.003 a +0.059) | 0.893 (-0.013; -0.055 a +0.032) |
| 0.50 | 0.919 | 0.928 (+0.008; -0.001 a +0.024) | 0.929 (+0.009; -0.003 a +0.020) | 0.904 (-0.015; -0.061 a +0.020) |
| 0.60 | 0.935 | 0.941 (+0.006; -0.001 a +0.020) | 0.942 (+0.007; -0.006 a +0.022) | 0.920 (-0.015; -0.056 a +0.024) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.066 (8.47 h) | 0.066 (8.46 h) | 0.069 (8.44 h) | 0.068 (8.44 h) |
| 0.85 | 0.245 (6.85 h) | 0.178 (7.45 h) | 0.181 (7.42 h) | 0.176 (7.47 h) |
| 0.90 | 0.375 (5.67 h) | 0.314 (6.22 h) | 0.303 (6.32 h) | 0.466 (4.84 h) |
| 0.95 | 0.870 (1.18 h) | 0.763 (2.15 h) | 0.704 (2.68 h) | 0.924 (0.69 h) |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.985 | 0.985 | 0.981 | 0.983 |
| 0.85 | 0.813 | 0.884 | 0.880 | 0.884 |
| 0.90 | 0.697 | 0.764 | 0.775 | 0.585 |
| 0.95 | 0.147 | 0.268 | 0.334 | 0.085 |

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
| simcity | 0.908 | 0.908 | 0.954 | 0.94 |
| tetris-attack | 0.839 | 0.907 | 0.946 | 0.70 |
| bust-a-move | 0.913 | 1.000 | 0.936 | 0.88 |
| front-mission-gun-hazard | 0.816 | 0.902 | 0.930 | 0.81 |
| street-fighter-ii | 0.776 | 0.790 | 0.927 | 0.69 |
| chrono-trigger | 0.712 | 0.874 | 0.909 | 0.63 |
| super-mario-kart | 0.809 | 0.903 | 0.909 | 0.73 |
| capcoms-soccer-shootout | 0.891 | 0.899 | 0.903 | 0.66 |
| mortal-kombat | 0.853 | 0.875 | 0.895 | 0.80 |
| final-fantasy-iv | 0.810 | 0.850 | 0.881 | 0.82 |
| donkey-kong-country | 0.696 | 0.754 | 0.829 | 0.74 |
| star-fox | 0.715 | 0.814 | 0.807 | 0.60 |
| super-mario-world | 0.659 | 0.693 | 0.765 | 0.71 |
| legend-of-zelda-the-a-link-to-the-past | 0.696 | 0.709 | 0.750 | 0.85 |
| super-metroid | 0.710 | 0.714 | 0.718 | 0.79 |
| clock-tower | 0.212 | 0.228 | 0.393 | 0.33 |
