# tucoopy (Python)

<p class="centered-logo">
  <img src="assets/logo.png" width="320" alt="tucoopy">
</p>

`tucoopy` é uma biblioteca Python para a **teoria dos jogos cooperativos com utilidade transferível (TU)**. Com ela você descreve quanto cada grupo de participantes consegue gerar ao cooperar e calcula diferentes formas de dividir esse valor.

A biblioteca oferece:

- geradores de jogos clássicos, como votações ponderadas, a divisão do custo de um aeroporto e a partilha de um patrimônio em uma falência;
- conceitos de solução, como o valor de Shapley, o valor de Banzhaf, o nucleolus, o valor tau e o ponto de Gately;
- conjuntos de alocações que podem ser calculados e desenhados, como o núcleo, o ε-núcleo, o least-core, o kernel, o conjunto de barganha e o conjunto de Weber;
- índices de poder para votações;
- exportação de **especificações de animação em JSON**, lidas pelo renderizador `tucoopjs`.

## Por onde começar

- [Começando](guides/quickstart.md) mostra a instalação e os primeiros cálculos.
- [Escolhendo uma solução](guides/choose_solution.md) ajuda a encontrar o método adequado à sua pergunta.
- [Teoria](theory/index.md) explica os conceitos desde o início, com exemplos, demonstrações e exercícios.
- [Geometria](library/geometry.md) apresenta os conjuntos de alocações disponíveis.
- [Especificação de animação](guides/animation_spec.md) descreve o JSON consumido pelo renderizador em JavaScript.
- [Referência da API](reference/index.md) documenta cada função e cada classe.
- [Roadmap](project/roadmap.md) e [Como contribuir](project/contributions.md) tratam do desenvolvimento do projeto.

## Exemplo mínimo

```py
from tucoopy import Game
from tucoopy.solutions import shapley_value

g = Game.from_value_function(n_players=3, value_fn=lambda S: float(len(S)))
print(shapley_value(g))  # [1.0, 1.0, 1.0]
```

## Princípios do projeto

O `tucoopy` dá prioridade à correção dos resultados e à clareza dos diagnósticos, e não ao desempenho máximo. Como o número de coalizões cresce exponencialmente, muitas rotinas foram pensadas para jogos com poucos jogadores.

A API também é pequena de propósito: o pacote principal expõe apenas o essencial, e o restante está organizado em subpacotes. Da mesma forma, as dependências mais pesadas são opcionais e só precisam ser instaladas por quem usa os recursos correspondentes:

| Extra | Biblioteca | O que habilita |
|---|---|---|
| `tucoopy[lp]` | `SciPy` | métodos de programação linear: least-core, nucleolus, balanceamento, conjunto de barganha |
| `tucoopy[lp_alt]` | `PuLP` | uma alternativa ao SciPy para programação linear |
| `tucoopy[fast]` | `NumPy` | kernel e prekernel |
| `tucoopy[viz]` | `Matplotlib` | gráficos simples para jogos com 2 ou 3 jogadores |
