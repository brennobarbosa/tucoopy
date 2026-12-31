# Conceitos de solução (visão geral)

Um conceito de solução escolhe uma alocação, ou um conjunto delas, segundo alguma ideia de justiça ou estabilidade. Esta página resume a ideia por trás de cada um. Para um guia prático, veja [Escolhendo uma solução](../guides/choose_solution.md).

## Valor de Shapley

!!! note "Definição"
    A contribuição marginal média do jogador $i$ sobre todas as ordens de chegada:

    $$\varphi_i(v) = \sum_{S \subseteq N\setminus\{i\}} \frac{|S|!(n-|S|-1)!}{n!}\,\bigl(v(S\cup\{i\})-v(S)\bigr).$$

Sempre existe e é sempre eficiente, mas pode ficar fora do núcleo.

Axiomas, demonstração e exemplo à mão: [O valor de Shapley](shapley_value.md).

## Valor de Banzhaf

Também é uma média de contribuições marginais, mas toda coalizão dos outros jogadores conta igual:

$$\beta_i(v) = \frac{1}{2^{n-1}} \sum_{S \subseteq N\setminus\{i\}} \bigl(v(S\cup\{i\})-v(S)\bigr).$$

Em geral não soma $v(N)$. A versão normalizada é reescalada para somar.

## Nucleolus

O excesso $e(S,x) = v(S) - x(S)$ mede a reclamação da coalizão $S$. O nucleolus ordena todas as reclamações da maior para a menor e escolhe a imputação em que essa lista é lexicograficamente mínima.

- É único sempre que o conjunto de imputações é não vazio.
- Pertence ao núcleo sempre que o núcleo é não vazio.
- Sempre pertence ao kernel e ao conjunto de barganha.

O **prenucleolus** dispensa a racionalidade individual. O **modiclus** também considera o que cada coalizão pode bloquear, comparando as reclamações de todos os pares de coalizões.

Demonstrações, cálculo passo a passo e o problema do Talmude: [O nucleolus](nucleolus.md). O modiclus tem [página própria](modiclus.md).

## Kernel e conjunto de barganha

Ambos olham para pares de jogadores.

- **Kernel**: a maior ameaça de $i$ contra $j$ é o maior excesso de uma coalizão que contém $i$ mas não $j$. No kernel as ameaças se equilibram, a menos que o jogador ameaçado já receba apenas seu valor individual.
- **Conjunto de barganha**: $i$ faz uma objeção a $j$ propondo um acordo melhor sem $j$. Uma alocação pertence ao conjunto se $j$ consegue responder a toda objeção desse tipo.

$$\text{nucleolus} \in \text{kernel} \subseteq \text{conjunto de barganha}$$

Definições completas e exemplos: [Conjunto de barganha e kernel](bargaining_set.md).

## Valor tau e ponto de Gately

Ambos usam o pagamento de utopia $M_i = v(N) - v(N\setminus\{i\})$, o que se perde quando $i$ sai.

- **Valor tau**: o ponto eficiente no segmento entre os direitos mínimos e os pagamentos de utopia. Definido para jogos quase-balanceados.
- **Ponto de Gately**: dá a todos a mesma razão entre o que os outros perderiam e o que o próprio jogador perderia ao sair.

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

Todas favorecem o jogador 0, que participa dos pares mais valiosos, mas não no mesmo grau. Tau e Gately coincidem neste jogo; em geral, não coincidem.

Para saber quais princípios cada uma respeita, veja a tabela em [Soluções e axiomas](axioms.md#quem-satisfaz-o-que).
