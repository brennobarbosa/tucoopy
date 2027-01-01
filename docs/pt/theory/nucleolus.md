# O nucleolus

O [least-core](set_solutions.md) torna a pior reclamação tão pequena quanto possível, mas ainda pode deixar várias alocações empatadas. O nucleolus continua do ponto em que ele parou: entre as alocações restantes, reduz a segunda pior reclamação, depois a terceira, e assim por diante, até que reste uma única alocação.

---

## Definição

Para uma imputação $x$, seja $\theta(x)$ a lista dos excessos $e(S,x) = v(S) - x(S)$ de todas as coalizões, em ordem **decrescente**. Comparamos duas dessas listas como palavras em um dicionário: na primeira posição em que elas diferem, é menor a que tem o menor número.

!!! note "Definição"
    O **nucleolus** é a imputação $x$ tal que $\theta(x)$ é lexicograficamente mínima. O **prenucleolus** faz o mesmo entre todas as alocações eficientes, sem exigir $x_i \ge v(\{i\})$.

Trata-se de uma ideia igualitária aplicada a grupos, pois a prioridade é sempre melhorar a situação da coalizão mais insatisfeita.

!!! abstract "Teorema (Schmeidler, 1969)"
    Se o conjunto de imputações é não vazio, o nucleolus existe e é único. Se o núcleo é não vazio, o nucleolus pertence a ele.

??? note "Demonstração"
    **Existência.** O conjunto de imputações é compacto e cada coordenada de $\theta$ é contínua. Minimize a primeira coordenada, depois a segunda no conjunto de minimizadores, e assim por diante. Em cada passo o conjunto que resta é compacto e não vazio.

    **Unicidade.** Suponha dois minimizadores $x \ne y$, com $\theta(x) = \theta(y)$, e seja $z = \frac12(x+y)$, também uma imputação. Liste as coalizões na ordem dos excessos em $z$. Como $e(S,z) = \frac12 (e(S,x) + e(S,y))$, temos $\theta(z) = \frac12(a + b)$, em que $a$ e $b$ são as entradas de $\theta(x)$ e $\theta(y)$ rearranjadas nessa ordem.

    Um rearranjo nunca é lexicograficamente maior que a lista decrescente. Logo $\theta(z)$ é no máximo $\theta(x)$, com igualdade apenas se $a = b = \theta(x)$. Como $x$ é mínimo, vale a igualdade. Então $e(S,x) = e(S,y)$ para toda $S$. Tomando $S = \{i\}$, vem $x = y$, contradição.

    **Núcleo.** Se existe $x$ no núcleo, nenhum excesso em $x$ é positivo. O maior excesso no nucleolus não é maior que o de $x$, portanto também não é positivo. $\blacksquare$

---

## Fazendo à mão

Considere o jogo em que $v(\{1,2\})=60$, $v(\{1,3\})=40$, $v(\{2,3\})=20$ e $v(N)=100$, com valor 0 para os jogadores sozinhos.

**Passo 1: a pior reclamação.** Os excessos de $\{1,2\}$ e $\{3\}$ são $60 - (x_1+x_2)$ e $-x_3$. Como a soma dos dois é sempre $60 - 100 = -40$, o maior deles é pelo menos $-20$. Esse valor é atingido quando $x_3 = 20$ e $x_1 + x_2 = 80$, o que já determina o pagamento do jogador 3.

**Passo 2: a segunda pior.** Com $x_3 = 20$ fixo, restam os seguintes excessos:

| Coalizão | Excesso |
|---|---|
| $\{1,3\}$ | $20 - x_1$ |
| $\{2,3\}$ | $-x_2$ |
| $\{1\}$ | $-x_1$ |
| $\{2\}$ | $-x_2$ |

Os maiores são $20 - x_1$ e $-x_2$. Como diminuir um deles aumenta o outro, o melhor é igualá-los, o que ocorre quando $x_1 = x_2 + 20$. Junto com $x_1 + x_2 = 80$, isso dá $x = (50, 30, 20)$, e a segunda pior reclamação vale $-30$.

O desenho repete esses passos. Cada rodada diminui o maior excesso permitido, até que nenhuma divisão atenda todas as coalizões:

<div
  data-drawing="nucleolus"
  data-python-game="g"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 60, "13": 40, "23": 20, "123": 100}}'
></div>

O algoritmo da biblioteca segue o mesmo raciocínio. Ele resolve uma sequência de programas lineares e, em cada um, fixa as coalizões cujo excesso não pode mais ser reduzido.

<div data-python data-packages="highspy" data-archive="/tucoopy/pt/python/tucoopy.zip"></div>

```python
from tucoopy import Game
from tucoopy.solutions import nucleolus

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
)
result = nucleolus(g)
print([round(xi, 6) for xi in result.x])  # [50.0, 30.0, 20.0]
print([round(level, 6) for level in result.levels])  # [-20.0, -30.0]
```

Mude um valor do jogo, por exemplo de 60 para 80, e execute o exemplo de novo: o desenho acima também muda.

---

## Como reconhecer o nucleolus

Verificar diretamente a definição exigiria comparar $x$ com todas as outras alocações. Kohlberg (1971) encontrou um teste muito mais simples, que utiliza as [coleções balanceadas](balancedness.md).

!!! abstract "Teorema (critério de Kohlberg, versão para o prenucleolus)"
    Seja $x$ eficiente e, para cada $\alpha$, seja $\mathcal{D}(\alpha, x)$ o conjunto das coalizões próprias não vazias com $e(S,x) \ge \alpha$. Então $x$ é o prenucleolus se, e somente se, toda coleção $\mathcal{D}(\alpha,x)$ não vazia é balanceada.

A razão é a seguinte: quando as coalizões mais insatisfeitas formam uma coleção balanceada, qualquer transferência que ajude uma delas prejudica alguma outra, e não há como melhorar a situação do conjunto.

Vamos aplicar o teste à alocação $x = (50, 30, 20)$, que calculamos acima:

- $\mathcal{D}(-20, x) = \{\{1,2\}, \{3\}\}$ é uma partição e, portanto, é balanceada.
- $\mathcal{D}(-30, x)$ acrescenta $\{1,3\}$, $\{2,3\}$ e $\{2\}$. A coleção é balanceada com pesos $\frac12$ para $\{1,2\}$ e $\{1,3\}$, e $\frac14$ para $\{3\}$, $\{2,3\}$ e $\{2\}$.
- $\mathcal{D}(-50, x)$ contém todas as coalizões próprias e também é balanceada.

O critério confirma que $x$ é o prenucleolus. Como o jogo é superaditivo, o prenucleolus é individualmente racional e coincide com o nucleolus.

A biblioteca faz esse teste com `verify_nucleolus`. Quando a alocação não é o nucleolus, a resposta inclui as coalizões que podem ser atendidas e uma transferência que ajuda todas elas:

```python
from tucoopy.solutions import exact_nucleolus, verify_nucleolus

print(bool(verify_nucleolus(g, [50, 30, 20])))  # True

check = verify_nucleolus(g, [40, 30, 30])
print(check.coalitions, check.direction)  # [3] [1.0, 0.0, -1.0]
```

Na divisão $(40, 30, 30)$, a coalizão $\{1,2\}$, de máscara 3, é a mais insatisfeita. A transferência indicada tira do jogador 3 e dá ao jogador 1.

As contas são feitas com números racionais. Se a alocação também estiver em frações, como a que `exact_nucleolus(g)` devolve, use `tol=0`: a resposta passa a ser uma prova, sem nenhum erro de arredondamento.

---

## O problema do Talmude

Um homem morre devendo 100, 200 e 300 a três credores, e o patrimônio que deixa não cobre as dívidas. O Talmude prescreve, para três tamanhos de patrimônio, divisões que durante séculos pareceram não seguir uma regra única:

| Patrimônio | Credor de 100 | Credor de 200 | Credor de 300 |
|---|---|---|---|
| 100 | 33⅓ | 33⅓ | 33⅓ |
| 200 | 50 | 75 | 75 |
| 300 | 50 | 100 | 150 |

A primeira linha é uma divisão igual, a terceira é proporcional às dívidas, e a segunda não parece ser nem uma coisa nem outra. Aumann e Maschler (1985) mostraram que as três são o **nucleolus** do [jogo de falência](convex_games.md#onde-aparecem) correspondente:

```python
from tucoopy.games import bankruptcy_game

for estate in (100, 200, 300):
    x = nucleolus(bankruptcy_game(estate, [100, 200, 300])).x
    print(estate, [round(xi, 2) for xi in x])
# 100 [33.33, 33.33, 33.33]
# 200 [50.0, 75.0, 75.0]
# 300 [50.0, 100.0, 150.0]
```

Veja como se chega à segunda linha, com um patrimônio de 200:

<div
  data-drawing="nucleolus"
  data-game='{"players": ["1", "2", "3"], "v": {"23": 100, "123": 200}}'
></div>

A explicação está em outra passagem do Talmude, sobre duas pessoas que disputam uma peça de roupa. Cada uma concede à outra a parte que não reivindica, e o restante, que ambas disputam, é dividido ao meio. As divisões da tabela são as únicas em que **cada par de credores** reparte segundo essa regra o total que os dois receberam. É a mesma ideia de consistência dos [jogos reduzidos](reduced_games.md).

---

## Outras propriedades

- Pertence sempre ao [kernel e ao conjunto de barganha](bargaining_set.md).
- Varia continuamente com os valores de $v$.
- **Não é monótono.** Se $v(N)$ aumenta e nada mais muda, algum jogador pode passar a receber menos. O valor de Shapley não tem esse defeito.

### Variantes

No **nucleolus per capita** (`per_capita_nucleolus`), o excesso é dividido pelo número de jogadores da coalizão. No **proporcional** (`proportional_nucleolus`), é dividido por $v(S)$. O **de ruptura** (`disruption_nucleolus`) compara o que os outros perderiam se a coalizão saísse com o que ela própria perderia (Littlechild e Vaidya, 1976).

O **prenucleolus** (`prenucleolus`) é definido da mesma forma, mas sem exigir a racionalidade individual. É essa a versão caracterizada por axiomas.

O **[modiclus](modiclus.md)** (`modiclus`) minimiza lexicograficamente as diferenças $e(S,x) - e(T,x)$ entre pares de coalizões. Dessa forma, considera tanto o que uma coalizão consegue por conta própria quanto o que ela pode impedir (Sudhölter, 1997).
