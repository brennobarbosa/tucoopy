# Comparação das soluções

Um conceito de solução seleciona uma alocação, ou um conjunto de alocações, segundo alguma ideia de justiça ou de estabilidade. Esta página resume os principais e aponta para as páginas em que cada um é estudado em detalhe. Se você procura uma recomendação prática, veja [Escolhendo uma solução](../guides/choose_solution.md).

## Valor de Shapley

O valor de Shapley paga a cada jogador sua contribuição marginal média, considerando todas as ordens em que os jogadores podem chegar.

!!! note "Definição"
    $$\varphi_i(v) = \sum_{S \subseteq N\setminus\{i\}} \frac{|S|!(n-|S|-1)!}{n!}\,\bigl(v(S\cup\{i\})-v(S)\bigr).$$

Ele existe para todo jogo e é sempre eficiente, mas pode ficar fora do núcleo. Os axiomas, a demonstração e um exemplo calculado à mão estão em [O valor de Shapley](shapley_value.md).

## Valor de Banzhaf

O valor de Banzhaf também é uma média de contribuições marginais, com a diferença de que todas as coalizões dos outros jogadores têm o mesmo peso:

$$\beta_i(v) = \frac{1}{2^{n-1}} \sum_{S \subseteq N\setminus\{i\}} \bigl(v(S\cup\{i\})-v(S)\bigr).$$

Em geral, a soma dos valores não é $v(N)$. A versão normalizada corrige isso por meio de uma mudança de escala.

## Nucleolus

O excesso $e(S,x) = v(S) - x(S)$ mede a reclamação da coalizão $S$ diante da alocação $x$. O nucleolus ordena as reclamações da maior para a menor e escolhe a imputação em que essa lista é lexicograficamente mínima. Suas principais propriedades são:

- existe e é único sempre que há imputações;
- pertence ao núcleo sempre que o núcleo é não vazio;
- pertence sempre ao kernel e ao conjunto de barganha.

Há duas variantes importantes. O **prenucleolus** dispensa a racionalidade individual, e o **modiclus** considera também o que cada coalizão pode bloquear, comparando as reclamações de todos os pares de coalizões.

As demonstrações, um cálculo passo a passo e o problema do Talmude estão em [O nucleolus](nucleolus.md). O modiclus tem [página própria](modiclus.md).

## Kernel e conjunto de barganha

Esses dois conceitos analisam as disputas entre pares de jogadores.

No **kernel**, a força de $i$ contra $j$ é medida pelo maior excesso de uma coalizão que contém $i$, mas não $j$. Uma alocação pertence ao kernel quando essas forças se equilibram para todos os pares, exceto quando o jogador ameaçado já recebe apenas o que garante sozinho.

No **conjunto de barganha**, $i$ faz uma objeção a $j$ propondo um acordo melhor do qual $j$ não participa. Uma alocação pertence ao conjunto quando $j$ consegue responder a todas as objeções desse tipo.

Os três conceitos estão relacionados:

$$\text{nucleolus} \in \text{kernel} \subseteq \text{conjunto de barganha}$$

As definições completas e os exemplos estão em [Conjunto de barganha e kernel](bargaining_set.md).

## Valor tau e ponto de Gately

Ambos partem do pagamento de utopia $M_i = v(N) - v(N\setminus\{i\})$, que é o quanto a grande coalizão perde quando $i$ sai e, portanto, o máximo que ele pode esperar receber.

O **valor tau** é o ponto eficiente no segmento que liga os direitos mínimos dos jogadores aos seus pagamentos de utopia. Ele está definido para os jogos quase-balanceados.

O **ponto de Gately** compara, para cada jogador, o que os outros perderiam com sua saída e o que ele próprio perderia. A alocação escolhida é aquela em que essa razão é a mesma para todos.

## Um jogo, várias respostas

```python
from tucoopy import Game
from tucoopy.solutions import gately_point, nucleolus, shapley_value, tau_value

g = Game.from_coalitions(
    n_players=3,
    values={(0, 1): 60.0, (0, 2): 40.0, (1, 2): 20.0, (0, 1, 2): 100.0},
)

for name, x in [
    ("Shapley", shapley_value(g)),
    ("Nucleolus", nucleolus(g).x),
    ("Tau", tau_value(g)),
    ("Gately", gately_point(g).x),
]:
    print(name, [round(xi, 2) for xi in x])
# Shapley [43.33, 33.33, 23.33]
# Nucleolus [50.0, 30.0, 20.0]
# Tau [44.44, 33.33, 22.22]
# Gately [44.44, 33.33, 22.22]
```

Todas essas soluções favorecem o jogador 0, que participa dos pares mais valiosos, mas em graus diferentes. O valor tau e o ponto de Gately coincidem neste jogo, o que não acontece em geral.

Para saber quais princípios cada solução respeita, veja a tabela em [Soluções e axiomas](axioms.md#quem-satisfaz-o-que).
