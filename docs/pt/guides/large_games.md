# Trabalhando com jogos grandes

O número de coalizões dobra a cada novo jogador, e a figura do simplex só pode ser desenhada com até quatro. Para jogos maiores, convém trocar os cálculos exatos por estimativas e as figuras por tabelas.

## Usar a estrutura do jogo

Se o jogo vem de custos, dívidas, pesos ou ligações entre jogadores, talvez não seja preciso percorrer as coalizões. A página [Jogos com estrutura](../library/structured.md) mostra os casos que podem ser resolvidos com centenas de jogadores.

## Estimar em vez de calcular

A função `shapley_value_sample` estima o valor de Shapley sorteando ordens de chegada dos jogadores e devolve também o erro padrão, com o qual você pode avaliar a precisão do resultado. Quando um cálculo exato for indispensável, consulte os tempos medidos em [Desempenho e limites](performance.md).

## Exportar tabelas em vez de geometria

Quando o jogo tem mais jogadores do que `max_players`, a função `build_analysis` deixa de exportar os conjuntos geométricos e inclui um resumo no campo `analysis.bundle`. A interface pode então apresentar tabelas e listas sem precisar fazer cálculos adicionais.

```py
from tucoopy import Game
from tucoopy.io import build_analysis

g = Game.from_coalitions(
    n_players=6,
    values={(): 0.0, (0,1,2,3,4,5): 10.0},
    player_labels=[f"P{i+1}" for i in range(6)],
)

analysis = build_analysis(g, max_players=4, include_bundle=True)
print(analysis["bundle"]["game_summary"])
```

## O que esperar no JSON

- Os campos `analysis.sets` e `analysis.solutions` podem ser omitidos quando $n$ é maior que `max_players`.
- O campo `analysis.meta.skipped` informa o motivo da omissão, por exemplo `n=6 > max_players=4`.
- O campo `analysis.bundle` contém o resumo do jogo e observações sobre como interpretar os limites.

Se o jogo tiver no máximo `bundle_max_players` jogadores e o valor de todas as coalizões for conhecido, o resumo pode incluir ainda as seguintes tabelas:

- `analysis.bundle.tables.players`: números que descrevem cada jogador;
- `analysis.bundle.tables.power_indices`: índices de poder, apenas para jogos simples;
- `analysis.bundle.tables.tau_vectors`: os vetores usados no cálculo do valor tau;
- `analysis.bundle.tables.approx_solutions.shapley`: uma estimativa do valor de Shapley por amostragem, com o erro padrão em `stderr`.
