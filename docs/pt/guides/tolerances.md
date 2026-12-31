# Tolerâncias numéricas

O computador guarda a maioria dos números decimais com um pequeno erro de arredondamento. Em Python, por exemplo, `0.1 + 0.2` não é exatamente `0.3`. Por isso, as funções que comparam pagamentos com os valores do jogo aceitam uma tolerância, o parâmetro `tol`.

## O que `tol` significa

A tolerância é uma quantia absoluta, **na mesma unidade dos valores do jogo**. Se o jogo estiver em reais, `tol=0.01` aceita diferenças de até um centavo.

O valor padrão, `1e-9` na maioria das funções, serve apenas para absorver erros de arredondamento. Aumente a tolerância quando a própria alocação tiver sido arredondada. Ao dividir 100 igualmente entre três jogadores, com duas casas decimais, sobra um centavo:

```py
from tucoopy import Game
from tucoopy.diagnostics import is_efficient
from tucoopy.geometry import Core

g = Game.from_coalitions(n_players=3, values={7: 100.0})
x = [33.33, 33.33, 33.33]

is_efficient(g, x)            # False: os pagamentos somam 99,99
is_efficient(g, x, tol=0.02)  # True
Core(g).contains(x, tol=0.02)  # True
```

## Jogos com valores grandes

O erro de arredondamento cresce com o tamanho dos números. Perto de um bilhão, uma soma pode ter um erro de `1e-7`, maior que a tolerância padrão. Por isso, a biblioteca acrescenta a `tol` uma pequena margem, proporcional ao tamanho dos valores:

$$
\text{margem} = \text{tol} + 10^{-11} \cdot \text{escala}.
$$

A escala é o maior valor absoluto que participa da comparação. Em um jogo com valores próximos de $10^9$, a margem é de cerca de $0{,}01$. Em um jogo com valores próximos de $100$, ela fica em torno de $10^{-9}$ e não faz diferença na prática.

Com `tol=0`, não há margem, e a comparação é exata. Isso só é útil quando todos os números são inteiros ou somas de potências de dois:

```py
h = Game.from_coalitions(n_players=2, values={3: 0.3})

is_efficient(h, [0.1, 0.2])         # True
is_efficient(h, [0.1, 0.2], tol=0)  # False: 0.1 + 0.2 é um pouco maior que 0.3
```

## Jogos com valores muito pequenos

A margem só aumenta a tolerância. Se todos os valores do jogo forem próximos de `tol` ou menores, qualquer comparação será aceita, e as respostas perdem o sentido. Nesse caso, mude a unidade do jogo (de milhões para milhares, por exemplo) ou passe um `tol` menor.

## Métodos de programação linear

O nucleolus, o least-core, o modiclus e o teste de balanceamento usam um solver de programação linear, que tem suas próprias tolerâncias, em geral próximas de `1e-7`. Antes de chamar o solver, o `tucoopy` divide os dados por uma potência de dois, de modo que o maior número fique próximo de 1. Assim, a precisão do resultado é relativa ao tamanho do jogo, e mudar a unidade não muda a solução.

Na prática, os resultados costumam ser bem mais precisos, mas não conte com mais de 7 algarismos corretos. Ao conferir o resultado de um desses métodos, use um `tol` que leve isso em conta.

## Valores padrão

| Onde | `tol` padrão |
|---|---:|
| Maioria das funções, dos conjuntos e dos poliedros | `1e-9` |
| Kernel, prekernel e conjunto de barganha | `1e-8` |
| Amostragem do conjunto de imputações | `1e-12` |

As constantes estão em [`tucoopy.base.config`](../reference/base/config.md), e a margem é calculada em [`tucoopy.base.tolerance`](../reference/base/tolerance.md).
