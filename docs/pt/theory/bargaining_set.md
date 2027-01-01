# Conjunto de barganha e kernel

O núcleo descarta um acordo assim que alguma coalizão consegue mais por conta própria. Na prática, porém, uma ameaça só é convincente se os jogadores ameaçados não tiverem como responder a ela. O **conjunto de barganha** leva isso em conta, analisando objeções e as respostas possíveis.

Nesta página, $x$ é sempre uma imputação, e $e(S,x) = v(S) - x(S)$ é o [excesso](notation.md) de $S$.

---

## Objeções e contraobjeções

!!! note "Definição"
    Sejam $k \ne l$ jogadores.

    - Uma **objeção** de $k$ contra $l$ em $x$ é um par $(P, y)$ com $k \in P$, $l \notin P$, $y(P) = v(P)$ e $y_i > x_i$ para todo $i \in P$.
    - Uma **contraobjeção** de $l$ é um par $(Q, z)$ com $l \in Q$, $k \notin Q$, $z(Q) = v(Q)$, $z_i \ge x_i$ para todo $i \in Q$ e $z_i \ge y_i$ para todo $i \in P \cap Q$.

    Uma objeção sem contraobjeção é **justificada**. O **conjunto de barganha** $\mathcal{M}$ reúne as imputações em que ninguém tem objeção justificada.

Podemos imaginar a definição como um diálogo. O jogador $k$ diz a $l$: "Posso formar a coalizão $P$ sem você, e todos nela ganharão mais do que agora." Para neutralizar a ameaça, $l$ precisa responder: "Eu também posso formar uma coalizão $Q$ sem você. Nela, ninguém recebe menos do que recebe hoje, e cubro a oferta que você fez aos jogadores que estão nas duas."

Toda alocação do núcleo pertence a $\mathcal{M}$, pois, quando nenhuma coalizão tem excesso positivo, nem sequer é possível fazer uma objeção.

!!! example "Dividir igualmente resiste às objeções?"
    No [exemplo das três empresas que constroem um gasoduto](tu_games.md), o núcleo é vazio. Suponha que elas decidam dividir os 100 em partes iguais, isto é, $x = (33{,}3;\; 33{,}3;\; 33{,}3)$.

    A empresa 1 pode fazer uma objeção contra a 3: ela forma a coalizão $\{1,2\}$, que vale 80, e propõe $y = (40, 40)$, com 40 para cada uma. Para responder, a empresa 3 teria de formar $\{2,3\}$, pagando pelo menos 40 à empresa 2 e ficando com pelo menos 33,3. Isso exigiria 73,3, mas $v(\{2,3\}) = 70$. Sozinha, a empresa 3 também não consegue manter o que recebe, pois vale 0.

    A objeção é, portanto, justificada, e a divisão igual não pertence ao conjunto de barganha.

O desenho mostra as objeções como uma conversa. Arraste o ponto para testar outras divisões e escolha na lista a disputa que você quer acompanhar. O conjunto de barganha deste jogo tem uma única divisão, marcada em azul, e a área vermelha reúne as divisões em que a objeção escolhida fica sem resposta:

<div
  data-drawing="bargaining"
  data-python-game="pipeline"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 80, "13": 60, "23": 70, "123": 100}}'
></div>

---

## O kernel

O kernel resume a disputa entre dois jogadores comparando a maior ameaça que cada um pode fazer ao outro.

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

O número $s_{kl}(x)$ é o máximo que $k$ pode esperar ganhar, ou o mínimo que terá de perder, ao cooperar com outros jogadores sem a participação de $l$. No kernel, essas forças se equilibram para todos os pares. A única exceção ocorre quando $l$ já recebe apenas o que garante sozinho, porque nesse caso não há mais nada que $k$ possa exigir.

!!! example "Uma divisão em que as ameaças se equilibram"
    Voltemos às três empresas do exemplo anterior. Na alocação $x = (33{,}3;\; 43{,}3;\; 23{,}3)$, os três pares de empresas têm o mesmo excesso, $10/3$. Assim, em qualquer disputa entre duas empresas, cada uma pode ameaçar a outra aliando-se à terceira, e as duas ameaças têm a mesma força. Essa alocação está no kernel.

O desenho chega a essa alocação a partir de qualquer outra. A cada passo, um jogador passa parte do que recebe a outro, até que as ameaças entre os dois fiquem iguais. Essas transferências foram estudadas por Stearns (1968), que mostrou que elas sempre levam ao kernel. Arraste o anel para mudar o início:

<div
  data-drawing="kernel"
  data-python-game="pipeline"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 80, "13": 60, "23": 70, "123": 100}}'
></div>

Com três jogadores, o kernel é sempre uma única alocação, o nucleolus. Com mais jogadores, ele pode ter várias, e o início passa a fazer diferença.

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

Em resumo, temos as relações

$$
\text{nucleolus} \in \mathcal{K} \subseteq \mathcal{M},
\qquad
C(v) \subseteq \mathcal{M}.
$$

A segunda delas mostra a vantagem que motivou Aumann e Maschler (1964) a propor o conjunto de barganha: ele contém o núcleo e continua não vazio mesmo quando o núcleo não existe. Nos [jogos convexos](convex_games.md), $\mathcal{M}$ coincide com o núcleo.

---

## O conjunto de barganha de Mas-Colell

Há dois conjuntos de barganha clássicos. O que vimos até aqui é o de Davis e Maschler, em que a disputa é sempre entre **dois jogadores**: $k$ ameaça $l$, e $l$ precisa responder sem a ajuda de $k$. Mas-Colell (1989) propôs outro, em que a disputa é entre **coalizões**, e ninguém é acusado em particular.

!!! note "Definição"
    Seja $x$ uma alocação eficiente.

    - Uma **objeção** é um par $(P, y)$ com $y(P) = v(P)$ e $y_i \ge x_i$ para todo $i \in P$, com pelo menos uma desigualdade estrita.
    - Uma **contraobjeção** é um par $(Q, z)$ com $z(Q) = v(Q)$, $z_i \ge y_i$ para todo $i \in P \cap Q$ e $z_i \ge x_i$ para todo $i \in Q \setminus P$, com pelo menos uma desigualdade estrita.

    O **conjunto de barganha de Mas-Colell** $\mathcal{MB}$ reúne as alocações em que toda objeção tem contraobjeção.

A diferença está em quem pode responder. Aqui, qualquer coalizão $Q$ serve, até mesmo uma que inclua quem fez a objeção. Como é mais fácil responder, menos objeções são justificadas, e o conjunto tende a ser maior.

!!! example "Três sócios e uma maioria"
    Ana, Bia e Caio dividem 60, e quaisquer dois deles já conseguem os 60 sem o terceiro. Considere a divisão $x = (10, 25, 25)$.

    Ana faz uma objeção contra Bia: forma $\{\text{Ana}, \text{Caio}\}$ e propõe ficar com 24 e pagar 36 para Caio.

    - **Davis–Maschler.** Bia precisa responder sem Ana. Com Caio, teria de pagar 36 e ficar com 25, o que soma 61. A objeção é justificada, e $x \notin \mathcal{M}$.
    - **Mas-Colell.** Bia pode procurar a própria Ana. As duas dispõem de 60, e bastam 24 para Ana e 25 para Bia. A objeção tem resposta. O mesmo acontece com todas as outras, e $x \in \mathcal{MB}$.

    Neste jogo, $\mathcal{M}$ contém apenas a divisão igual, $(20, 20, 20)$. Já $\mathcal{MB}$ contém, entre as imputações, todas aquelas em que ninguém recebe 30 ou mais.

??? note "Demonstração"
    **Davis–Maschler.** Suponha $x_1 < x_2$. O jogador 1 propõe a 3 a quantia $y_3 = 60 - x_2 + \varepsilon$ e fica com $y_1 = x_2 - \varepsilon$, que é maior que $x_1$ para $\varepsilon$ pequeno. Além disso, $y_3 > 60 - x_2 \ge x_3$. Para responder com 3, o jogador 2 precisaria de $x_2 + y_3 = 60 + \varepsilon$. Sozinho, ele vale $0 < x_2$. A objeção é justificada. Pela simetria, em $\mathcal{M}$ todos recebem o mesmo, e a divisão igual pertence a ele porque é o nucleolus.

    **Mas-Colell.** Só uma dupla $\{i,j\}$ pode fazer uma objeção $(\{i,j\}, y)$. O terceiro jogador, $k$, responde com $i$ quando $y_i + x_k < 60$, e com $j$ quando $y_j + x_k < 60$. A objeção é justificada exatamente quando $y_i \ge 60 - x_k$ e $y_j \ge 60 - x_k$. Como $y_i + y_j = 60$, existe uma objeção assim se, e somente se, $2(60 - x_k) \le 60$, isto é, $x_k \ge 30$. $\blacksquare$

O que se sabe sobre a relação entre os dois:

- Ambos contêm o núcleo, pois nele não há objeções.
- $\mathcal{MB}$ contém o prekernel em qualquer jogo TU, e por isso nunca é vazio (Mas-Colell, 1989).
- Nos jogos superaditivos, $\mathcal{M} \subseteq \mathcal{MB}$. Sem a superaditividade, a inclusão pode falhar (Holzman, 2001).

O nome do artigo de Mas-Colell, "um teorema de equivalência", vem de outro resultado: em uma economia de trocas com um contínuo de participantes, o seu conjunto de barganha coincide com as alocações de equilíbrio de mercado. É a versão, para objeções com resposta, do teorema de Aumann sobre o núcleo.

Na biblioteca, a classe `BargainingSet` verifica o conjunto de Davis e Maschler, e `MasColellBargainingSet` verifica este.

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

O jogo da maioria, do exemplo acima:

```python
from tucoopy.geometry import MasColellBargainingSet

majority = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 60.0, (1, 2): 60.0, (0, 1, 2): 60.0},
)
x = [10, 25, 25]
print(BargainingSet(majority).contains(x), MasColellBargainingSet(majority).contains(x))  # False True

w = MasColellBargainingSet(majority).check([0, 20, 40]).witness
print(w.coalition, w.y)  # 3 [30.0, 30.0, 0.0]
```

A coalizão 3 é $\{0, 1\}$ em binário. Se cada um dos seus jogadores ficar com 30, o jogador 2 não tem nada melhor a oferecer a nenhum dos dois.

As duas verificações percorrem todas as coalizões. Por isso são exatas, a menos de arredondamento, mas só servem para poucos jogadores: até 4 por padrão em `BargainingSet` e até 8 em `MasColellBargainingSet`. O parâmetro `n_max` muda o limite.

!!! info "Estruturas de coalizão"
    Na literatura, esses conceitos costumam ser definidos para qualquer partição dos jogadores em coalizões. Aqui supomos que a grande coalizão se formou, como faz a biblioteca.
