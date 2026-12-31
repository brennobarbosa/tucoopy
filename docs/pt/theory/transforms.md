# Decomposição e transformações

Os jogos com jogadores $N$ formam um espaço vetorial de dimensão $2^n - 1$, com uma coordenada por coalizão não vazia. Escolher bem a base desse espaço simplifica várias demonstrações, inclusive a da unicidade do [valor de Shapley](shapley_value.md).

---

## Jogos de unanimidade

!!! note "Definição"
    Para $\emptyset \ne T \subseteq N$, o **jogo de unanimidade** $u_T$ é

    $$
    u_T(S) = \begin{cases} 1 & \text{se } T \subseteq S, \\ 0 & \text{caso contrário.} \end{cases}
    $$

O valor só aparece quando **todos** os membros de $T$ estão presentes.

!!! abstract "Teorema"
    Os jogos de unanimidade formam uma base. Todo jogo se escreve de modo único como

    $$
    v = \sum_{\emptyset \ne T \subseteq N} d(T)\, u_T,
    \qquad
    d(T) = \sum_{S \subseteq T} (-1)^{\lvert T\rvert-\lvert S\rvert}\, v(S).
    $$

??? note "Demonstração"
    São $2^n - 1$ jogos em um espaço dessa dimensão, então basta mostrar que são linearmente independentes. Suponha $\sum_T c_T u_T = 0$ com algum $c_T \ne 0$, e escolha $T_0$ minimal entre as coalizões com coeficiente não nulo. Avaliando em $T_0$, só contribuem os $T \subseteq T_0$, e entre eles apenas $T_0$ tem coeficiente não nulo. Logo $c_{T_0} = 0$, contradição.

    Para a fórmula, avalie a decomposição em $S$: $v(S) = \sum_{T \subseteq S} d(T)$. A inversão de Möbius dessa relação é a expressão de $d(T)$. $\blacksquare$

---

## Dividendos de Harsanyi

Os coeficientes $d(T)$ são os **dividendos de Harsanyi**. Eles medem o valor que surge em $T$ e que nenhum subgrupo de $T$ explica:

$$
d(T) = v(T) - \sum_{\emptyset \ne S \subsetneq T} d(S).
$$

No [exemplo do gasoduto](tu_games.md), os jogadores sozinhos valem 0. Então

$$
d(\{1,2\}) = 80, \quad d(\{1,3\}) = 60, \quad d(\{2,3\}) = 70, \quad
d(N) = 100 - (80+60+70) = -110.
$$

O dividendo negativo da grande coalizão diz que os pares, somados, prometem mais do que existe. O valor de Shapley divide cada dividendo igualmente entre os membros:

$$
\varphi_i(v) = \sum_{T \ni i} \frac{d(T)}{\lvert T\rvert},
\qquad
\varphi_1 = \frac{80}{2} + \frac{60}{2} - \frac{110}{3} = \frac{100}{3}.
$$

```python
from tucoopy import Game
from tucoopy.solutions import shapley_value
from tucoopy.transforms import harsanyi_dividends

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0,): 0.0, (1,): 0.0, (2,): 0.0,
            (0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
d = harsanyi_dividends(pipeline)
print(d[0b011], d[0b101], d[0b110], d[0b111])  # 80.0 60.0 70.0 -110.0
print([round(xi, 2) for xi in shapley_value(pipeline)])  # [33.33, 38.33, 28.33]
```

---

## O jogo dual

!!! note "Definição"
    O **dual** de $v$ é $v^*(S) = v(N) - v(N \setminus S)$.

Enquanto $v(S)$ é o que $S$ garante sozinha, $v^*(S)$ é o que sobra para $S$ depois que os demais recebem o que garantem. É o quanto $S$ pode **impedir** que os outros obtenham.

- O dual do dual é o jogo original: $v^{**} = v$.
- Uma alocação eficiente está no núcleo de $v$ se, e somente se, $x(S) \le v^*(S)$ para toda $S$. O núcleo tem, portanto, um piso ($v$) e um teto ($v^*$).
- O valor de Shapley é o mesmo nos dois jogos.

??? note "Demonstração dos dois últimos itens"
    Se $x(N) = v(N)$, então $x(N \setminus S) \ge v(N \setminus S)$ equivale a $x(S) \le v(N) - v(N \setminus S) = v^*(S)$. Percorrendo todas as coalizões, as duas famílias de restrições são a mesma.

    Para Shapley, a contribuição de $i$ no dual ao entrar em $S$ é $v(N \setminus S) - v(N \setminus (S \cup \{i\}))$, isto é, sua contribuição em $v$ ao entrar em $N \setminus (S \cup \{i\})$. Inverter a ordem de chegada leva uma na outra, e a média sobre todas as ordens não muda. $\blacksquare$

O [modiclus](nucleolus.md#variantes) usa $v$ e $v^*$ ao mesmo tempo.

---

## Subjogos

O **subjogo** em $S$ mantém apenas as coalizões contidas em $S$. Ele descreve a situação em que os demais jogadores nunca existiram. Compare com o [jogo reduzido](reduced_games.md), em que os demais saem **depois** de receber sua parte.

---

## Cooperação restrita: Myerson

Nem todos conseguem conversar com todos. Dado um grafo de comunicação $g$ entre os jogadores, a **restrição de Myerson** atribui a uma coalizão a soma dos valores de suas componentes conexas:

$$
v^g(S) = \sum_{C \in S/g} v(C).
$$

O **valor de Myerson** é o valor de Shapley de $v^g$. No gasoduto, suponha que as empresas 1 e 3 só se comuniquem por meio da empresa 2:

```python
from tucoopy.solutions import myerson_value

x = myerson_value(pipeline, edges=[(0, 1), (1, 2)]).x
print([round(xi, 2) for xi in x])  # [23.33, 58.33, 18.33]
```

A empresa 2 passa de 38,33 para 58,33. Nada mudou no que ela produz: o que subiu foi o valor de sua posição como intermediária.

Veja [a página da biblioteca](../library/transforms.md) para os módulos.
