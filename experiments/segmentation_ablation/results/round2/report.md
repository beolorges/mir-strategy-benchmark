# Relatório da ablação - rodada 2 (EXPLORATORIA)

## Referências (reprodução do baseline)

| Configuração | F1@0,5 s | F1@3 s | trechos |
|---|---|---|---|
| energy (gate sozinho) | 0.312 | 0.466 | 409 |
| self_similarity (baseline) | 0.243 | 0.387 | 1398 |

Criterio de selecao: media de F1@0,5 s e F1@3 s

Reprodução do baseline publicado: OK (20 itens)

## Validação deixando um item de fora

F1@3 s = 0.478 · F1@0,5 s = 0.312 · escolha mais estável em 65% das rodadas

Melhores configurações sobre todos os itens (otimista, sem validação):

| # | F1@0,5 s | F1@3 s | configuração |
|---|---|---|---|
| 1 | 0.330 | 0.521 | gate=G2 kernel=32 taper=gauss feature=both axis=fixed peaks=P0 |
| 2 | 0.328 | 0.519 | gate=G2 kernel=32 taper=gauss feature=mfcc axis=fixed peaks=P0 |
| 3 | 0.326 | 0.520 | gate=G2 kernel=24 taper=gauss feature=mfcc axis=fixed peaks=P0 |
| 4 | 0.330 | 0.516 | gate=G2 kernel=24 taper=gauss feature=both axis=fixed peaks=P0 |
| 5 | 0.326 | 0.517 | gate=G2 kernel=32 taper=gauss feature=both axis=beat peaks=P0 |
| 6 | 0.324 | 0.513 | gate=G2 kernel=32 taper=gauss feature=mfcc axis=beat peaks=P0 |
| 7 | 0.321 | 0.515 | gate=G2 kernel=24 taper=gauss feature=both axis=beat peaks=P0 |
| 8 | 0.319 | 0.516 | gate=G2 kernel=24 taper=gauss feature=mfcc axis=beat peaks=P0 |
| 9 | 0.321 | 0.512 | gate=G2 kernel=16 taper=none feature=mfcc axis=fixed peaks=P0 |
| 10 | 0.318 | 0.515 | gate=G2 kernel=16 taper=none feature=both axis=beat peaks=P0 |

## Contra as referências (diferença pareada por item, IC 95% por bootstrap)

- F1@3 s contra `energy`: +0.012 (IC -0.064 a +0.079)
- F1@3 s contra `self_similarity`: +0.091 (IC +0.028 a +0.146)

**Veredito (regra da spec): sem melhoria comprovada**

## Uma peça por vez a partir do baseline

| Eixo | Valor | F1@0,5 s | F1@3 s | trechos |
|---|---|---|---|---|
| kernel | 16 | 0.281 | 0.451 | 722 |
| kernel | 24 | 0.302 | 0.464 | 564 |
| kernel | 32 | 0.301 | 0.464 | 530 |

## Diagnóstico por tipo de fronteira (acerto a <= 3 s) e teto do pipeline

| Configuração | diretas (n) | acerto | com silêncio (n) | acerto | teto | trechos |
|---|---|---|---|---|---|---|
| energy | 593 | 20% | 620 | 58% | 0.735 | 409 |
| baseline | 593 | 48% | 620 | 67% | 0.871 | 1398 |
| escolha mais frequente | 593 | 45% | 620 | 79% | 0.903 | 1004 |
| melhor em todos os itens | 593 | 45% | 620 | 79% | 0.903 | 1004 |

Escolha mais frequente: `gate=G2 kernel=32 taper=gauss feature=both axis=fixed peaks=P0`

## Decomposição por tolerância (precisão / recall / F1, média dos itens)

| Configuração | 0.5 s | 1.0 s | 3.0 s | 10.0 s |
|---|---|---|---|---|
| energy | 0.41 / 0.31 / 0.31 | 0.57 / 0.41 / 0.42 | 0.63 / 0.46 / 0.47 | 0.77 / 0.53 / 0.55 |
| baseline | 0.23 / 0.38 / 0.24 | 0.31 / 0.48 / 0.32 | 0.37 / 0.58 / 0.39 | 0.47 / 0.71 / 0.49 |
| escolha mais frequente | 0.32 / 0.41 / 0.33 | 0.41 / 0.51 / 0.42 | 0.52 / 0.64 / 0.52 | 0.59 / 0.73 / 0.60 |
| melhor em todos os itens | 0.32 / 0.41 / 0.33 | 0.41 / 0.51 / 0.42 | 0.52 / 0.64 / 0.52 | 0.59 / 0.73 / 0.60 |

## Notas

- Fronteira 'direta' = folga <= 1 s até o trecho vizinho; uma folga entre 0 e 1 s gera duas fronteiras 'diretas'.
- O IC por bootstrap trata as validações item a item como independentes, mas cada escolha compartilha 18 itens com as outras; o IC é um pouco otimista.
- Rodada exploratoria: a grade e o criterio de selecao foram escolhidos DEPOIS de ver os resultados da rodada 1; serve para gerar hipoteses, nao para confirmar.
- Selecao item a item pela media de F1@0,5 s e F1@3 s (na rodada 1 era so o F1@3 s).
