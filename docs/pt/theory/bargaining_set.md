# Conjunto de barganha e kernel

O núcleo elimina um acordo assim que alguma coalizão pode melhorar. Mas uma ameaça só é séria se resistir a uma resposta. O **conjunto de barganha** formaliza essa conversa de objeções e contraobjeções.

Nesta página, $x$ é sempre uma imputação, e $e(S,x) = v(S) - x(S)$ é o [excesso](notation.md) de $S$.

---

## Objeções e contraobjeções

!!! note "Definição"
    Sejam $k \ne l$ jogadores.

    - Uma **objeção** de $k$ contra $l$ em $x$ é um par $(P, y)$ com $k \in P$, $l \notin P$, $y(P) = v(P)$ e $y_i > x_i$ para todo $i \in P$.
    - Uma **contraobjeção** de $l$ é um par $(Q, z)$ com $l \in Q$, $k \notin Q$, $z(Q) = v(Q)$, $z_i \ge x_i$ para todo $i \in Q$ e $z_i \ge y_i$ para todo $i \in P \cap Q$.

    Uma objeção sem contraobjeção é **justificada**. O **conjunto de barganha** $\mathcal{M}$ reúne as imputações em que ninguém tem objeção justificada.

Em palavras:

- **$k$:** "Posso formar $P$ sem você, e todos lá ganham mais."
- **$l$:** "E eu posso formar $Q$ sem você, mantendo o que meus parceiros têm e igualando o que você ofereceu a eles."

Se o núcleo existe, está contido em $\mathcal{M}$: sem excesso positivo não há sequer objeção.

!!! example "Divisão igual no gasoduto"
    O núcleo do [gasoduto](tu_games.md) é vazio. Tome $x = (33{,}3;\; 33{,}3;\; 33{,}3)$.

    A empresa 1 objeta contra a 3: forma $\{1,2\}$, que vale 80, e propõe $y = (38, 42)$. Para responder, a empresa 3 precisa de $\{2,3\}$, dando pelo menos 42 à empresa 2 e guardando 33,3 para si. São 75,3, mas $v(\{2,3\}) = 70$. Sozinha, vale 0.

    A objeção é justificada, e a divisão igual não pertence ao conjunto de barganha.

---

## O kernel

O kernel resume essa disputa em um número por par de jogadores.

!!! note "Definição"
    O **excedente** de $k$ contra $l$ em $x$ é

    $$
    s_{kl}(x) = \max\{e(S,x) : k \in S,\; l \notin S\}.
    $$

    O **kernel** $\mathcal{K}$ é o conjunto das imputações em que, para todo par $k \ne l$,

    $$
    s_{kl}(x) > s_{lk}(x) \;\Rightarrow\; x_l = v(\{l\}).
    $$

    O **prekernel** exige $s_{kl}(x) = s_{lk}(x)$ para todo par e dispensa a racionalidade individual.

$s_{kl}$ é o máximo que $k$ pode ganhar, ou o mínimo que perde, ao agir sem $l$. No kernel essas forças se equilibram. A única exceção é o jogador que já recebe só o que garante sozinho: dele não há o que tirar.

!!! example "Equilíbrio no gasoduto"
    Em $x = (33{,}3;\; 43{,}3;\; 23{,}3)$, os três pares têm o mesmo excesso, $10/3$. Entre quaisquer dois jogadores, cada um ameaça o outro por meio do terceiro com a mesma força. Esse ponto está no kernel.

---

## Como os conceitos se encaixam

!!! abstract "Teorema (Davis–Maschler)"
    $\mathcal{K} \subseteq \mathcal{M}$.

??? note "Demonstração"
    Sejam $x \in \mathcal{K}$ e $(P,y)$ uma objeção de $k$ contra $l$. Se $x_l = v(\{l\})$, o jogador $l$ responde sozinho, com $Q = \{l\}$.

    Caso contrário, $s_{lk}(x) \ge s_{kl}(x)$. Seja $Q$ uma coalizão que atinge $s_{lk}(x)$. Então $e(Q,x) \ge s_{kl}(x) \ge e(P,x)$. O jogador $l$ precisa pagar $y$ em $P \cap Q$ e pelo menos $x$ em $Q \setminus P$. Como $y(P) = v(P)$ e $y > x$ em $P \setminus Q$, que contém $k$,

    $$
    y(P \cap Q) = v(P) - y(P \setminus Q) < v(P) - x(P \setminus Q).
    $$

    Somando $x(Q \setminus P)$ aos dois lados e usando $v(P) = e(P,x) + x(P)$,

    $$
    y(P \cap Q) + x(Q \setminus P) < e(P,x) + x(Q) \le e(Q,x) + x(Q) = v(Q).
    $$

    O valor de $Q$ cobre esses pagamentos. Dando a sobra a $l$, obtém-se uma contraobjeção. $\blacksquare$

!!! abstract "Teorema (Schmeidler, 1969)"
    O [nucleolus](nucleolus.md) pertence ao kernel. Portanto, se há imputações, o kernel e o conjunto de barganha são não vazios.

??? note "Demonstração"
    Seja $x$ o nucleolus e suponha $s_{kl}(x) > s_{lk}(x)$ com $x_l > v(\{l\})$. Transfira uma quantia pequena $\delta > 0$ de $l$ para $k$.

    Os excessos das coalizões que contêm ambos, ou nenhum, não mudam. Os das que contêm $k$ mas não $l$ diminuem. Os das que contêm $l$ mas não $k$ aumentam, mas para $\delta$ pequeno continuam abaixo de $s_{kl}(x) - \delta$. Assim, entre as coalizões com excesso pelo menos $s_{kl}(x)$, nenhuma piora, ao menos uma melhora, e nenhuma outra alcança esse nível. A lista ordenada de excessos diminui lexicograficamente, o que contradiz a escolha de $x$. $\blacksquare$

Resumindo:

$$
\text{nucleolus} \in \mathcal{K} \subseteq \mathcal{M},
\qquad
C(v) \subseteq \mathcal{M}.
$$

O conjunto de barganha existe mesmo quando o núcleo é vazio, e essa foi a motivação de Aumann e Maschler (1964). Em [jogos convexos](convex_games.md), $\mathcal{M}$ coincide com o núcleo.

---

## No código

```python
from tucoopy import Game
from tucoopy.geometry import BargainingSet, KernelSet
from tucoopy.solutions import nucleolus

pipeline = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 100.0},
)
equal = [100 / 3] * 3
nuc = nucleolus(pipeline).x

print(BargainingSet(pipeline).contains(equal), KernelSet(pipeline).contains(equal))  # False False
print(BargainingSet(pipeline).contains(nuc), KernelSet(pipeline).contains(nuc))  # True True

w = BargainingSet(pipeline).check(equal).witness
print(w.i, w.j)  # 0 2: o jogador 0 tem uma objeção justificada contra o 2
```

A verificação do conjunto de barganha é uma busca limitada, pensada para poucos jogadores. Encontrar uma objeção justificada prova que o ponto está fora. Não encontrar nenhuma é indício forte, não demonstração.

!!! info "Estruturas de coalizão"
    Na literatura, esses conceitos costumam ser definidos para qualquer partição dos jogadores em coalizões. Aqui supomos que a grande coalizão se formou, como faz a biblioteca.
