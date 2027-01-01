# Estrutura do pacote

O `tucoopy` é dividido em subpacotes, cada um com uma responsabilidade bem definida. Esta página explica o papel de cada um e as regras que mantêm a organização do código. Se você quer apenas saber de onde importar uma função, veja o [mapa da API](api.md).

## Subpacotes

| Subpacote | Conteúdo |
|---|---|
| `tucoopy.base` | estruturas fundamentais: os jogos (`Game`) e as coalizões como máscaras de bits (`Coalition`) |
| `tucoopy.games` | geradores de jogos clássicos |
| `tucoopy.solutions` | soluções que devolvem uma única alocação, como Shapley e Banzhaf |
| `tucoopy.geometry` | conjuntos de alocações e operações geométricas, como o cálculo dos vértices do núcleo |
| `tucoopy.power` | índices de poder para votações e outros jogos simples |
| `tucoopy.structured` | cálculos que usam a estrutura do jogo e servem para centenas de jogadores |
| `tucoopy.properties` | verificação de propriedades, como convexidade e balanceamento |
| `tucoopy.transforms` | transformações e outras representações, como os dividendos de Harsanyi |
| `tucoopy.uncertainty` | conclusões sobre jogos em que faltam valores |
| `tucoopy.diagnostics` | explicações sobre uma alocação ou um conjunto |
| `tucoopy.io` | leitura e escrita de JSON, no formato compartilhado com o projeto em JavaScript |
| `tucoopy.viz` | gráficos com Matplotlib |
| `tucoopy.backends` | adaptadores para dependências opcionais, como HiGHS e NumPy |

## Regras de importação

O código interno deve importar cada nome do módulo em que ele está definido. Os nomes públicos são reexportados em apenas dois lugares:

- no `__init__.py` de cada subpacote, como `tucoopy.geometry.__init__`;
- no `tucoopy/__init__.py`, que reúne alguns nomes de uso frequente.

Não crie módulos que sirvam apenas de atalho para outros, como seria um `tucoopy/core.py`. Eles fazem com que a mesma função tenha vários endereços e dificultam a navegação pelo código.
