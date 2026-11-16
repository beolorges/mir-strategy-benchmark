# Descarte por confiança: gated_grid_nmfp

19 itens, 3096 janelas; 0.052 das janelas não têm música no GT.
AUC da confiança como detector de música: 0.786; como detector de acerto (só janelas com música): 0.749.
Confiança mediana: sem música 0.375, com música certas 0.623, erradas 0.370.

Sem descarte: frame_accuracy 0.799, precisão do retido 0.794, cobre a música 0.992.

## Limiar global de confiança

| limiar | tempo descartado | frame_accuracy | precisão | cobre a música | silêncio descartado |
|---|---|---|---|---|---|
| 0.108 | 0.056 | 0.799 | 0.794 | 0.992 | 0.400 |
| 0.188 | 0.076 | 0.798 | 0.804 | 0.976 | 0.443 |
| 0.218 | 0.104 | 0.789 | 0.812 | 0.950 | 0.487 |
| 0.240 | 0.132 | 0.776 | 0.818 | 0.922 | 0.515 |
| 0.261 | 0.150 | 0.767 | 0.822 | 0.905 | 0.542 |
| 0.285 | 0.169 | 0.760 | 0.828 | 0.887 | 0.567 |
| 0.313 | 0.198 | 0.746 | 0.836 | 0.857 | 0.586 |
| 0.362 | 0.244 | 0.727 | 0.850 | 0.814 | 0.652 |
| 0.396 | 0.292 | 0.711 | 0.868 | 0.773 | 0.746 |
| 0.428 | 0.338 | 0.696 | 0.888 | 0.734 | 0.848 |
| 0.506 | 0.433 | 0.634 | 0.913 | 0.632 | 0.899 |
| 0.579 | 0.530 | 0.552 | 0.924 | 0.528 | 0.936 |

Validação deixando um item de fora: frame_accuracy 0.783 contra 0.799 sem descarte; diferença pareada -0.016 (IC 95% -0.049 a +0.000). Melhor limiar em amostra (otimista): 0.108, frame_accuracy 0.799.

## Descarte relativo por item (os q% menos confiantes, por tempo)

| q | frame_accuracy | precisão | cobre a música | silêncio descartado |
|---|---|---|---|---|
| 0.00 | 0.799 | 0.794 | 0.992 | 0.400 |
| 0.05 | 0.796 | 0.816 | 0.955 | 0.490 |
| 0.10 | 0.786 | 0.839 | 0.911 | 0.563 |
| 0.15 | 0.767 | 0.855 | 0.866 | 0.623 |
| 0.20 | 0.740 | 0.865 | 0.817 | 0.662 |
| 0.30 | 0.680 | 0.883 | 0.720 | 0.739 |
| 0.40 | 0.612 | 0.895 | 0.621 | 0.803 |
| 0.50 | 0.539 | 0.907 | 0.521 | 0.854 |

## Métrica seletiva (`bench-pipeline --metric selective`)

Grade de 1 s só sobre o tempo mantido. `acerto` = `selective_accuracy`, `perda` = fração do tempo descartada, `confiança média` = confidence média do que ficou. Colunas `mean_*`: média dos itens; `por tempo`: agregado de todos os frames. `frame_accuracy` é a métrica padrão com o descarte (o descartado vira sem música) e `música coberta` a fração da música do GT que ainda tem resposta.

| limiar | acerto (itens) | perda (itens) | confiança média (itens) | acerto (por tempo) | perda (por tempo) | confiança média (por tempo) | frame_accuracy | música coberta |
|---|---|---|---|---|---|---|---|---|
| — | 0.783 | 0.057 | 0.571 | 0.794 | 0.056 | 0.573 | 0.799 | 0.990 |
| 0.2 | 0.796 | 0.086 | 0.580 | 0.806 | 0.086 | 0.586 | 0.794 | 0.965 |
| 0.25 | 0.815 | 0.140 | 0.594 | 0.820 | 0.143 | 0.610 | 0.770 | 0.917 |
| 0.3 | 0.830 | 0.183 | 0.608 | 0.832 | 0.186 | 0.627 | 0.752 | 0.877 |
| 0.35 | 0.844 | 0.229 | 0.624 | 0.847 | 0.234 | 0.646 | 0.732 | 0.833 |
| 0.4 | 0.854 | 0.293 | 0.660 | 0.870 | 0.297 | 0.670 | 0.709 | 0.780 |
| 0.45 | 0.896 | 0.367 | 0.692 | 0.898 | 0.370 | 0.698 | 0.679 | 0.716 |
| 0.5 | 0.907 | 0.422 | 0.709 | 0.910 | 0.425 | 0.720 | 0.639 | 0.659 |
| 0.55 | 0.916 | 0.488 | 0.732 | 0.917 | 0.490 | 0.745 | 0.586 | 0.588 |
| 0.6 | 0.928 | 0.562 | 0.757 | 0.930 | 0.562 | 0.772 | 0.527 | 0.511 |

Referência: descartar exatamente as janelas sem música: frame_accuracy 0.845, precisão 0.835.
