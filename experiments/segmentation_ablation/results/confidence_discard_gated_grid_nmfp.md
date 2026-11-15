# Descarte por confiança: gated_grid_nmfp

20 itens, 3268 janelas; 0.053 das janelas não têm música no GT.
AUC da confiança como detector de música: 0.763; como detector de acerto (só janelas com música): 0.625.
Confiança mediana: sem música 0.381, com música certas 0.634, erradas 0.499.

Sem descarte: frame_accuracy 0.717, precisão do retido 0.705, cobre a música 0.991.

## Limiar global de confiança

| limiar | tempo descartado | frame_accuracy | precisão | cobre a música | silêncio descartado |
|---|---|---|---|---|---|
| 0.108 | 0.055 | 0.717 | 0.705 | 0.991 | 0.384 |
| 0.189 | 0.075 | 0.716 | 0.713 | 0.974 | 0.425 |
| 0.220 | 0.103 | 0.707 | 0.718 | 0.949 | 0.475 |
| 0.243 | 0.130 | 0.693 | 0.721 | 0.921 | 0.500 |
| 0.268 | 0.149 | 0.685 | 0.723 | 0.904 | 0.527 |
| 0.290 | 0.167 | 0.679 | 0.728 | 0.886 | 0.553 |
| 0.318 | 0.196 | 0.665 | 0.733 | 0.856 | 0.573 |
| 0.369 | 0.243 | 0.652 | 0.746 | 0.815 | 0.655 |
| 0.405 | 0.290 | 0.637 | 0.760 | 0.772 | 0.737 |
| 0.438 | 0.337 | 0.624 | 0.778 | 0.732 | 0.830 |
| 0.523 | 0.433 | 0.565 | 0.797 | 0.628 | 0.870 |
| 0.591 | 0.528 | 0.494 | 0.804 | 0.524 | 0.906 |

Validação deixando um item de fora: frame_accuracy 0.701 contra 0.717 sem descarte; diferença pareada -0.016 (IC 95% -0.048 a +0.000). Melhor limiar em amostra (otimista): 0.108, frame_accuracy 0.717.

## Descarte relativo por item (os q% menos confiantes, por tempo)

| q | frame_accuracy | precisão | cobre a música | silêncio descartado |
|---|---|---|---|---|
| 0.00 | 0.717 | 0.705 | 0.991 | 0.384 |
| 0.05 | 0.716 | 0.726 | 0.953 | 0.470 |
| 0.10 | 0.707 | 0.746 | 0.908 | 0.540 |
| 0.15 | 0.692 | 0.761 | 0.863 | 0.602 |
| 0.20 | 0.668 | 0.769 | 0.815 | 0.641 |
| 0.30 | 0.618 | 0.789 | 0.718 | 0.722 |
| 0.40 | 0.558 | 0.800 | 0.620 | 0.792 |
| 0.50 | 0.493 | 0.810 | 0.520 | 0.845 |

Referência: descartar exatamente as janelas sem música: frame_accuracy 0.764, precisão 0.742.
