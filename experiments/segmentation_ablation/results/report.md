# Relatório da ablação

## Referências (reprodução do baseline)

| Configuração | F1@0,5 s | F1@3 s | trechos |
|---|---|---|---|
| energy (gate sozinho) | 0.312 | 0.466 | 409 |
| self_similarity (baseline) | 0.243 | 0.387 | 1398 |

Reprodução do baseline publicado: OK (20 itens)

## Validação deixando um item de fora

F1@3 s = 0.480 · F1@0,5 s = 0.274 · escolha mais estável em 70% das rodadas

Melhores configurações sobre todos os itens (otimista, sem validação):

| # | F1@0,5 s | F1@3 s | configuração |
|---|---|---|---|
| 1 | 0.285 | 0.519 | gate=G0 kernel=16 taper=gauss feature=mfcc axis=fixed peaks=P0 |
| 2 | 0.275 | 0.517 | gate=G0 kernel=16 taper=gauss feature=mfcc axis=beat peaks=P0 |
| 3 | 0.318 | 0.515 | gate=G2 kernel=16 taper=none feature=both axis=beat peaks=P0 |
| 4 | 0.294 | 0.514 | gate=G0 kernel=16 taper=gauss feature=both axis=fixed peaks=P0 |
| 5 | 0.295 | 0.514 | gate=G4 kernel=16 taper=gauss feature=mfcc axis=fixed peaks=P0 |
| 6 | 0.279 | 0.513 | gate=G0 kernel=16 taper=none feature=both axis=beat peaks=P0 |
| 7 | 0.320 | 0.513 | gate=G2 kernel=16 taper=gauss feature=mfcc axis=fixed peaks=P0 |
| 8 | 0.284 | 0.513 | gate=G4 kernel=16 taper=gauss feature=mfcc axis=beat peaks=P0 |
| 9 | 0.321 | 0.512 | gate=G2 kernel=16 taper=none feature=mfcc axis=fixed peaks=P0 |
| 10 | 0.311 | 0.511 | gate=G2 kernel=16 taper=none feature=mfcc axis=beat peaks=P0 |

## Contra as referências (diferença pareada por item, IC 95% por bootstrap)

- F1@3 s contra `energy`: +0.014 (IC -0.081 a +0.107)
- F1@3 s contra `self_similarity`: +0.093 (IC +0.042 a +0.141)

**Veredito (regra da spec): sem melhoria comprovada**

## Uma peça por vez a partir do baseline

| Eixo | Valor | F1@0,5 s | F1@3 s | trechos |
|---|---|---|---|---|
| gate | G1 | 0.258 | 0.375 | 1375 |
| gate | G2 | 0.279 | 0.396 | 1622 |
| gate | G3 | 0.276 | 0.389 | 1672 |
| gate | G4 | 0.229 | 0.386 | 1379 |
| kernel | 16 | 0.281 | 0.451 | 722 |
| kernel | 2 | 0.193 | 0.351 | 1958 |
| kernel | 8 | 0.235 | 0.392 | 1152 |
| kernel | ms | 0.261 | 0.413 | 1052 |
| taper | gauss | 0.222 | 0.373 | 1636 |
| feature | both | 0.221 | 0.391 | 2031 |
| feature | mfcc | 0.225 | 0.400 | 1817 |
| axis | fixed | 0.236 | 0.385 | 1407 |
| peaks | P1 | 0.238 | 0.381 | 1157 |
| peaks | P2 | 0.211 | 0.365 | 2148 |
| peaks | P3 | 0.195 | 0.355 | 1789 |

## Diagnóstico por tipo de fronteira (acerto a <= 3 s) e teto do pipeline

| Configuração | diretas (n) | acerto | com silêncio (n) | acerto | teto | trechos |
|---|---|---|---|---|---|---|
| energy | 593 | 20% | 620 | 58% | 0.735 | 409 |
| baseline | 593 | 48% | 620 | 67% | 0.871 | 1398 |
| escolha mais frequente | 593 | 52% | 620 | 76% | 0.911 | 1042 |
| melhor em todos os itens | 593 | 52% | 620 | 76% | 0.911 | 1042 |

Escolha mais frequente: `gate=G0 kernel=16 taper=gauss feature=mfcc axis=fixed peaks=P0`

## Decomposição por tolerância (precisão / recall / F1, média dos itens)

| Configuração | 0.5 s | 1.0 s | 3.0 s | 10.0 s |
|---|---|---|---|---|
| energy | 0.41 / 0.31 / 0.31 | 0.57 / 0.41 / 0.42 | 0.63 / 0.46 / 0.47 | 0.77 / 0.53 / 0.55 |
| baseline | 0.23 / 0.38 / 0.24 | 0.31 / 0.48 / 0.32 | 0.37 / 0.58 / 0.39 | 0.47 / 0.71 / 0.49 |
| escolha mais frequente | 0.28 / 0.36 / 0.29 | 0.40 / 0.52 / 0.42 | 0.50 / 0.64 / 0.52 | 0.58 / 0.74 / 0.60 |
| melhor em todos os itens | 0.28 / 0.36 / 0.29 | 0.40 / 0.52 / 0.42 | 0.50 / 0.64 / 0.52 | 0.58 / 0.74 / 0.60 |

## Notas

- Fronteira 'direta' = folga <= 1 s até o trecho vizinho; uma folga entre 0 e 1 s gera duas fronteiras 'diretas'.
- O IC por bootstrap trata as validações item a item como independentes, mas cada escolha compartilha 18 itens com as outras; o IC é um pouco otimista.
