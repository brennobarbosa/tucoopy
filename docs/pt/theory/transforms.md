# Decomposição e transformações

Os jogos com um mesmo conjunto de jogadores $N$ formam um espaço vetorial de dimensão $2^n - 1$, com uma coordenada para cada coalizão não vazia. Assim como em outros problemas de álgebra linear, uma boa escolha de base simplifica muitas contas. Ela é a peça central, por exemplo, da demonstração de que o [valor de Shapley](shapley_value.md) é único.

---

## Jogos de unanimidade

!!! note "Definição"
    Para $\emptyset \ne T \subseteq N$, o **jogo de unanimidade** $u_T$ é

    $$
    u_T(S) = \begin{cases} 1 & \text{se } T \subseteq S, \\ 0 & \text{caso contrário.} \end{cases}
    $$

Nesse jogo, o valor só aparece quando **todos** os membros de $T$ estão presentes, e a participação dos demais jogadores é irrelevante.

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

Os coeficientes $d(T)$ são chamados de **dividendos de Harsanyi**. Cada um mede a parte do valor de $T$ que não pode ser explicada por nenhum de seus subgrupos:

$$
d(T) = v(T) - \sum_{\emptyset \ne S \subsetneq T} d(S).
$$

No [exemplo das três empresas que constroem um gasoduto](tu_games.md), nenhuma empresa gera valor sozinha. Os dividendos dos pares são, portanto, os próprios valores dos pares, e obtemos

$$
d(\{1,2\}) = 80, \quad d(\{1,3\}) = 60, \quad d(\{2,3\}) = 70, \quad
d(N) = 100 - (80+60+70) = -110.
$$

O dividendo negativo da grande coalizão indica que os pares, somados, prometem mais do que existe para dividir. O valor de Shapley divide cada dividendo igualmente entre os membros da coalizão correspondente. Para a empresa 1, por exemplo,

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

Enquanto $v(S)$ é o que a coalizão $S$ garante sozinha, $v^*(S)$ é o que sobra para ela depois que os demais jogadores recebem o que garantem. Também podemos interpretá-lo como o valor que $S$ consegue **impedir** que os outros obtenham sem ela.

O jogo dual tem três propriedades úteis:

- O dual do dual é o jogo original, ou seja, $v^{**} = v$.
- Uma alocação eficiente está no núcleo de $v$ se, e somente se, $x(S) \le v^*(S)$ para toda $S$. Assim, o que cada coalizão recebe no núcleo tem um piso, dado por $v$, e um teto, dado por $v^*$.
- O valor de Shapley é o mesmo nos dois jogos.

??? note "Demonstração dos dois últimos itens"
    Se $x(N) = v(N)$, então $x(N \setminus S) \ge v(N \setminus S)$ equivale a $x(S) \le v(N) - v(N \setminus S) = v^*(S)$. Percorrendo todas as coalizões, as duas famílias de restrições são a mesma.

    Para Shapley, a contribuição de $i$ no dual ao entrar em $S$ é $v(N \setminus S) - v(N \setminus (S \cup \{i\}))$, isto é, sua contribuição em $v$ ao entrar em $N \setminus (S \cup \{i\})$. Inverter a ordem de chegada leva uma na outra, e a média sobre todas as ordens não muda. $\blacksquare$

O [modiclus](modiclus.md) é um exemplo de solução que usa $v$ e $v^*$ ao mesmo tempo.

---

## Subjogos

O **subjogo** em $S$ mantém apenas as coalizões contidas em $S$ e descreve a situação em que os demais jogadores nunca existiram. Ele não deve ser confundido com o [jogo reduzido](reduced_games.md), em que os demais saem **depois** de receber sua parte.

---

## Cooperação restrita: o valor de Myerson

Em muitas situações, nem todos conseguem negociar diretamente com todos. Podemos representar as ligações existentes por um grafo de comunicação $g$ entre os jogadores. A **restrição de Myerson** atribui a cada coalizão a soma dos valores de suas componentes conexas, isto é, dos grupos cujos membros conseguem se comunicar dentro dela:

$$
v^g(S) = \sum_{C \in S/g} v(C).
$$

O **valor de Myerson** é o valor de Shapley do jogo $v^g$. No exemplo das três empresas, suponha que as empresas 1 e 3 só possam se comunicar por meio da empresa 2:

```python
from tucoopy.solutions import myerson_value

x = myerson_value(pipeline, edges=[(0, 1), (1, 2)]).x
print([round(xi, 2) for xi in x])  # [23.33, 58.33, 18.33]
```

O pagamento da empresa 2 sobe de 38,33 para 58,33, embora nada tenha mudado no que ela é capaz de produzir. O aumento vem de sua posição como intermediária, sem a qual as outras duas não conseguem cooperar.

Os módulos correspondentes estão descritos na [página da biblioteca](../library/transforms.md).
