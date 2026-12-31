# Começando

## Instalação

A instalação básica não traz nenhuma dependência pesada e já permite construir jogos e calcular boa parte das soluções:

```bash
pip install tucoopy
```

Alguns recursos dependem de outras bibliotecas, que podem ser instaladas como extras:

- Métodos baseados em programação linear, como o least-core, o nucleolus, o teste de balanceamento e o conjunto de barganha:
  ```bash
  pip install "tucoopy[lp]"
  ```
- Uma alternativa ao SciPy para programação linear (PuLP):
  ```bash
  pip install "tucoopy[lp_alt]"
  ```
- Rotinas que usam NumPy, como o kernel e o prekernel:
  ```bash
  pip install "tucoopy[fast]"
  ```
- Gráficos simples em Matplotlib para jogos com 2 ou 3 jogadores:
  ```bash
  pip install "tucoopy[viz]"
  ```

## Construir um jogo

Para definir um jogo, informe o número de jogadores e o valor de cada coalizão. As coalizões são escritas como tuplas com os índices dos jogadores, que começam em 0:

```py
from tucoopy import Game

g = Game.from_coalitions(
    n_players=3,
    values={
        (): 0.0,
        (0,): 1.0,
        (1,): 1.2,
        (2,): 0.8,
        (0, 1): 2.8,
        (0, 2): 2.2,
        (1, 2): 2.0,
        (0, 1, 2): 4.0,
    },
)
```

Internamente, a biblioteca guarda cada coalizão como uma máscara de bits, mas você não precisa se preocupar com isso para usar as funções principais.

## Calcular uma solução

Com o jogo pronto, basta chamar o método desejado:

```py
from tucoopy.solutions import shapley_value

phi = shapley_value(g)
print(phi)
```

O resultado traz o pagamento de cada jogador, na ordem dos índices. Para conhecer os outros métodos, veja [Escolhendo uma solução](choose_solution.md).

## Gerar uma especificação de animação

O `tucoopy` também pode exportar o jogo e suas soluções para um arquivo JSON. O [`tucoopjs`](https://brennobarbosa.github.io/tucoopjs/pt/guides/python/) lê o jogo desse arquivo para desenhá-lo no navegador:

```py
from tucoopy.io.animation_spec import build_animation_spec

spec = build_animation_spec(
    g,
    series_id="shapley",
    allocations=[phi] * 60,
    dt=1 / 30,
    series_description="Valor de Shapley (estático).",
    include_analysis=True,
)
print(spec.to_json())
```

Os detalhes do formato estão em [Especificação de animação](animation_spec.md), e a pasta `examples/` do repositório contém outros programas prontos para executar.
