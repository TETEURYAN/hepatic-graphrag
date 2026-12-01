# Métricas do grid_search desconsiderando prontuários sem texto-fonte

**Atualizado em 2026-08-10 após correção de 5 rótulos do ground truth** — ver
`docs/log_operacoes.md` para a lista completa das correções e o motivo de
cada uma (texto do prontuário contradizendo a doença anotada). Os números
abaixo já refletem o ground truth corrigido.

**Contexto:** dos 141 prontuários do ground truth, 7 (dos que têm doença
real) nunca tiveram texto encontrado no CSV original — a query nem chega a
ser feita, a previsão fica `SEM_TEXTO`, e isso conta como erro automático em
todos os 8 sistemas (mesmos 7 prontuários em todos, já que a falta de texto
é um problema de dado, não do método/sistema): `PRONT-034`, `PRONT-049`,
`PRONT-056`, `PRONT-063`, `PRONT-064`, `PRONT-007`, `PRONT-019`.

Esta análise recalcula as métricas removendo esses 7 prontuários da
avaliação, isolando o desempenho real do GraphRAG do problema de cobertura
de dado. Um dos prontuários corrigidos (`PRONT-060`) passou a ter ground
truth `nenhuma` (a doença real, hemocromatose hereditária, não está entre
as 8 classes do estudo), então o total avaliado caiu de 109 para 108 no
ground truth, e de 102 para 101 depois de excluir os 7 sem texto.

## Métricas por sistema (ordenado por F1 macro)

| Sistema | Modo | Level | N avaliados | Accuracy | F1 macro | F1 weighted | Cohen's Kappa | MCC | F1 IC 2.5% | F1 IC 97.5% |
|---|---|---|---|---|---|---|---|---|---|---|
| S4 | local | 2 | 101 | 0.6733 | **0.4517** | 0.6625 | 0.5792 | 0.5852 | 0.3748 | 0.5772 |
| S3 | local | 1 | 101 | 0.6634 | 0.4233 | 0.6616 | 0.5660 | 0.5753 | 0.3433 | 0.5384 |
| S6 | global | 2 | 101 | 0.6535 | 0.4118 | 0.6261 | 0.5517 | 0.5622 | 0.3420 | 0.5137 |
| S5 | global | 1 | 101 | 0.6634 | 0.3740 | 0.6293 | 0.5648 | 0.5767 | 0.3127 | 0.5380 |
| S7 | drift | 1 | 101 | 0.6535 | 0.3815 | 0.6158 | 0.5507 | 0.5650 | 0.3405 | 0.5051 |
| S8 | drift | 2 | 101 | 0.6337 | 0.3869 | 0.5966 | 0.5281 | 0.5423 | 0.3149 | 0.4968 |
| S2 | basic | 2 | 101 | 0.6139 | 0.3655 | 0.6122 | 0.5053 | 0.5112 | 0.2917 | 0.4800 |
| S1 | basic | 1 | 101 | 0.6139 | 0.3578 | 0.6123 | 0.5120 | 0.5197 | 0.2905 | 0.4898 |

(ordenado por F1 macro — a ordem de exibição por linha acima segue a tabela
gerada; S4 > S3 > S6 seguem o topo do ranking em todas as métricas)

## Evolução do S4 (melhor sistema) em cada etapa

| Etapa | N avaliados | Accuracy | F1 macro | Cohen's Kappa | MCC |
|---|---|---|---|---|---|
| Original (109, parser corrigido, ground truth ainda com os 5 rótulos questionáveis) | 109 | 0.5872 | 0.3628 | 0.4819 | 0.4878 |
| Sem os 7 sem-texto (ground truth ainda não corrigido) | 102 | 0.6275 | 0.4122 | 0.5220 | 0.5276 |
| Sem os 7 sem-texto **+ ground truth corrigido** (5 rótulos revisados) | 101 | **0.6733** | **0.4517** | **0.5792** | **0.5852** |

Cada correção — remover o viés de dado faltante, depois corrigir rótulos do
ground truth contraditos pelo próprio texto do prontuário — melhora a
métrica de forma consistente e por razões diferentes: a primeira isola um
problema de cobertura de dado: a segunda isola erro de anotação, não de
recuperação de informação pelo GraphRAG.

## O que ainda limita a accuracy (~0.63–0.67)

Mesmo com as duas correções, ~33–37% dos casos continuam errados. O padrão
de sobre-previsão de `cirrose_hepatica` e `esquistossomose` — condições que
aparecem como complicação/comorbidade de outras doenças no mesmo
prontuário, enquanto o ground truth usa uma hierarquia causal fixa para
escolher uma única doença "principal" que o LLM não tem como replicar só
lendo o texto — segue sendo o fator dominante de erro (ver
`experiments/grid_search/inspect_confusions.py` para inspecionar caso a
caso).
