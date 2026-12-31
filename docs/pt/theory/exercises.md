# Exercícios

Estes exercícios retomam os principais resultados das páginas anteriores. Procure resolver cada um antes de abrir a solução. Os marcados com ★ pedem uma demonstração mais longa.

---

## Jogos e núcleo

**1.** Três jogadores valem 0 sozinhos, e cada par vale 60. Para quais valores $t = v(N)$ o jogo é superaditivo e tem núcleo vazio?

??? success "Solução"
    A superaditividade exige $t \ge 60 + 0$. Pelo [teorema de Bondareva–Shapley](balancedness.md), o núcleo é não vazio exatamente quando $\frac12(60+60+60) = 90 \le t$. O jogo é, portanto, superaditivo e tem núcleo vazio para $60 \le t < 90$.

**2.** No [exemplo das três empresas que constroem um gasoduto](tu_games.md), mantenha os valores dos pares. Qual é o menor valor de $v(N)$ que torna o núcleo não vazio? Qual é o núcleo nesse caso?

??? success "Solução"
    A condição é $v(N) \ge \frac12(80+60+70) = 105$. Quando $v(N)=105$, a soma das três restrições dos pares já é uma igualdade, e por isso cada uma delas também vale com igualdade. Logo $x_1 = 105 - 70 = 35$, $x_2 = 105 - 60 = 45$ e $x_3 = 105 - 80 = 25$. O núcleo contém apenas o ponto $(35, 45, 25)$.

**3.** Mostre que um jogador nulo recebe 0 em qualquer alocação do núcleo.

??? success "Solução"
    Seja $i$ nulo e $x$ no núcleo. Então $x_i \ge v(\{i\}) = 0$. Além disso, $x(N \setminus \{i\}) \ge v(N \setminus \{i\}) = v(N) = x(N)$, logo $x_i \le 0$.

**4.** Mostre que $C(v) + C(w) \subseteq C(v+w)$ e dê um exemplo em que a inclusão é estrita.

??? success "Solução"
    Se $x \in C(v)$ e $y \in C(w)$, então $(x+y)(N) = (v+w)(N)$ e $(x+y)(S) \ge v(S) + w(S)$ para toda $S$. Portanto, $x+y$ está no núcleo de $v+w$.

    Para a inclusão estrita, seja $v$ a maioria simples de três jogadores, com núcleo vazio, e $w$ o jogo com $w(N) = 1$ e valor 0 nas demais coalizões. Como $C(v)$ é vazio, a soma $C(v)+C(w)$ também é. No jogo $v+w$, por outro lado, os pares valem 1 e $N$ vale 2, de modo que $(2/3, 2/3, 2/3)$ está no núcleo.

---

## Convexidade

**5.** Seja $v(S) = f(\lvert S\rvert)$ com $f(0) = 0$. Quando $v$ é convexo? O que acontece se $v(S) = \lvert S\rvert^2$?

??? success "Solução"
    A contribuição marginal ao entrar em $S$ é $f(\lvert S\rvert+1) - f(\lvert S\rvert)$. Pela [caracterização por contribuições marginais](game_classes.md#convexidade), $v$ é convexo se, e somente se, essas diferenças são não decrescentes.

    Para $f(k) = k^2$, essa diferença é $2k+1$, que cresce com $k$, e o jogo é convexo. Por simetria e eficiência, o valor de Shapley dá $n^2/n = n$ a cada jogador e, pela convexidade, está no núcleo.

**6.** Descreva o núcleo e o valor de Shapley do jogo de unanimidade $u_T$.

??? success "Solução"
    $u_T$ é um jogo simples em que os jogadores com veto são exatamente os de $T$. Pelo [teorema do veto](simple_games.md#o-nucleo-e-o-poder-de-veto), $C(u_T) = \{x \ge 0 : x(T) = 1,\; x_i = 0 \text{ fora de } T\}$. O valor de Shapley é $1/\lvert T\rvert$ para cada membro de $T$ e 0 para os demais, ou seja, é o centro do núcleo.

---

## Votação

**7.** Calcule o índice de Shapley–Shubik de $[5;\, 3, 2, 2, 1]$. O núcleo é vazio?

??? success "Solução"
    Chame os jogadores de $A, B, C, D$. As coalizões vencedoras minimais são $\{A,B\}$, $\{A,C\}$ e $\{B,C,D\}$.

    - $D$ é pivô apenas ao entrar em $\{B,C\}$: $\frac{2!\,1!}{4!} = \frac1{12}$.
    - $B$ é pivô ao entrar em $\{A\}$, $\{A,D\}$ ou $\{C,D\}$, com peso $\frac1{12}$ em cada caso, o que dá $\frac14$ no total. Por simetria, $C$ também tem $\frac14$.
    - $A$ fica com o restante: $1 - \frac1{12} - \frac12 = \frac5{12}$.

    Ninguém pertence às três coalizões minimais, logo não há veto e o núcleo é vazio.

**8.** Mostre que um jogo simples é próprio e forte se, e somente se, $v = v^*$.

??? success "Solução"
    Como $v^*(S) = 1 - v(N \setminus S)$, a igualdade $v = v^*$ significa que $v(S) + v(N \setminus S) = 1$ para toda $S$, isto é, que exatamente uma entre $S$ e $N \setminus S$ vence. Que vença no máximo uma é a definição de jogo próprio, e que vença pelo menos uma é a de jogo forte.

---

## Soluções pontuais

**9.** Dois jogadores têm uma luva esquerda cada um, e o terceiro tem uma direita. Um par de luvas vale 1. Calcule o valor de Shapley e compare com o núcleo.

??? success "Solução"
    O jogador 1 só contribui quando chega imediatamente depois do 3 e antes do 2, isto é, na ordem $3,1,2$: $\varphi_1 = 1/6$. Por simetria $\varphi_2 = 1/6$, e por eficiência $\varphi_3 = 2/3$.

    O núcleo é $\{(0,0,1)\}$. De fato, $x_1 + x_3 \ge 1$ força $x_2 = 0$, e $x_2 + x_3 \ge 1$ força $x_1 = 0$.

**10.** Três credores têm a receber 100, 200 e 300, mas o patrimônio disponível é de apenas 200. Para esse caso, o [Talmude](nucleolus.md#o-problema-do-talmude) prescreve a divisão $(50, 75, 75)$. Confira que cada par de credores reparte o que recebeu como as duas pessoas que disputam uma peça de roupa: cada uma cede o que não reivindica, e o restante é dividido ao meio.

??? success "Solução"
    - **Credores 1 e 2** receberam 125 juntos. O credor 1 reivindica 100 e, portanto, concede 25 ao outro. O credor 2 reivindica tudo. Os 100 disputados são divididos ao meio, e o resultado é $(50,\; 25+50) = (50, 75)$.
    - **Credores 1 e 3** também receberam 125, e a mesma conta leva a $(50, 75)$.
    - **Credores 2 e 3** receberam 150 juntos. Como ambos reivindicam tudo, a divisão é $(75, 75)$.

**11.** ★ Três aviões exigem pistas de custo $c_1 \le c_2 \le c_3$, e $c(S) = \max_{i \in S} c_i$. Mostre que o valor de Shapley cobra de cada avião $c_1/3$ pelo primeiro trecho, $(c_2 - c_1)/2$ dos aviões 2 e 3 pelo segundo, e $c_3 - c_2$ do avião 3 pelo último.

??? success "Solução"
    Escreva $c = c_1 a + (c_2 - c_1)\, b + (c_3 - c_2)\, d$. Nessa soma, $a(S) = 1$ se $S \ne \emptyset$, $b(S) = 1$ se $S$ contém 2 ou 3, e $d(S) = 1$ se $S$ contém 3. Nos demais casos, esses jogos valem 0. Para verificar a igualdade, basta examinar qual é o maior índice em $S$.

    Em $a$, os três jogadores são simétricos, e cada um recebe $1/3$. Em $b$, o jogador 1 é nulo e os outros dois são simétricos, o que dá $(0, \frac12, \frac12)$. Em $d$, apenas o jogador 3 não é nulo, e o valor é $(0,0,1)$. Pela aditividade, basta somar as três contribuições com seus coeficientes. O mesmo argumento vale para $n$ aviões.

**12.** ★ Mostre que, em jogos de dois jogadores com $v(N) \ge v(\{1\}) + v(\{2\})$, o valor de Shapley, o nucleolus e o único ponto do kernel coincidem.

??? success "Solução"
    *Shapley.* A média das duas ordens é $\varphi_1 = \frac12\bigl[v(\{1\}) + v(N) - v(\{2\})\bigr]$, que é a solução padrão.

    *Kernel.* A única coalizão que contém 1 mas não 2 é $\{1\}$, logo $s_{12} = v(\{1\}) - x_1$ e $s_{21} = v(\{2\}) - x_2$. Se $s_{12} > s_{21}$, o kernel exige $x_2 = v(\{2\})$, isto é, $s_{21} = 0$. Então $s_{12} > 0$, o que contradiz $x_1 \ge v(\{1\})$. O caso oposto é análogo. Portanto $s_{12} = s_{21}$, o que, com eficiência, dá a solução padrão.

    *Nucleolus.* O nucleolus sempre pertence ao kernel, que neste caso tem um único ponto.

---

## Conferindo com a biblioteca

As respostas numéricas de alguns exercícios podem ser conferidas assim:

```python
from tucoopy import Game
from tucoopy.games import airport_game, glove_game, weighted_voting_game
from tucoopy.geometry import Core
from tucoopy.power import shapley_shubik_index
from tucoopy.solutions import shapley_value

rounded = lambda x: [round(xi, 3) for xi in x]

# Exercício 2
g = Game.from_coalitions(n_players=3, values={(0, 1): 80.0, (0, 2): 60.0, (1, 2): 70.0, (0, 1, 2): 105.0})
print({tuple(rounded(x)) for x in Core(g).vertices()})  # {(35.0, 45.0, 25.0)}

# Exercício 7
print(rounded(shapley_shubik_index(weighted_voting_game([3, 2, 2, 1], quota=5))))
# [0.417, 0.25, 0.25, 0.083]

# Exercício 9
print(rounded(shapley_value(glove_game([1, 1, 0], [0, 0, 1]))))  # [0.167, 0.167, 0.667]

# Exercício 11, com custos 1, 2 e 4 (valores negativos são custos)
print(rounded(shapley_value(airport_game([1, 2, 4]))))  # [-0.333, -0.833, -2.833]
```
