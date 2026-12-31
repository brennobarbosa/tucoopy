# Classes de jogos e propriedades

Alguns conceitos de solução só têm boas garantias em certas classes de jogos.
`tucoopy.properties` traz verificadores para as mais comuns.

| Propriedade | Condição | Função |
|---|---|---|
| Monótono | $S \subseteq T \Rightarrow v(S) \le v(T)$ | `is_monotone` |
| Superaditivo | $v(S \cup T) \ge v(S) + v(T)$ para $S, T$ disjuntas | `is_superadditive` |
| Convexo | $v(S \cup T) + v(S \cap T) \ge v(S) + v(T)$ | `is_convex` |
| Essencial | $v(N) > \sum_i v(\{i\})$ | `is_essential` |
| Balanceado | o núcleo é não vazio (Bondareva-Shapley) | `balancedness_check` |
| Simples | $v(S) \in \{0, 1\}$ | `is_simple_game` |

## Como se relacionam

- Todo jogo convexo é superaditivo.
- Todo jogo convexo é balanceado, e seu valor de Shapley pertence ao núcleo.
- Um jogo superaditivo ainda pode ter núcleo vazio.

## Exemplo

```python
from tucoopy import Game
from tucoopy.properties import is_convex, is_superadditive

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0, (0, 1, 2): 3.0},
)
print(is_superadditive(g), is_convex(g))  # True True
```

A maioria das verificações enumera pares de coalizões e por isso aceita um limite `max_players`.
`balancedness_check` resolve um programa linear e precisa de um backend de LP.
