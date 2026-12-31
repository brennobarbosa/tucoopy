# Jogos incompletos

Ana, Bia e Caio querem abrir uma empresa. Sozinho, nenhum deles ganha nada. Ana e Bia já trabalharam juntas e ganharam 60. Um estudo indica que os três ganhariam 100. Quanto valeria a dupla formada por Ana e Caio? E por Bia e Caio? Ninguém sabe, porque essas duplas nunca existiram.

Essa é a situação normal. Um jogo com $n$ jogadores tem $2^n - 1$ valores, e na prática conhecemos poucos deles. Ainda assim, é possível tirar conclusões.

---

## Extensões

!!! note "Definição"
    Um **jogo incompleto** $(N, \mathcal{K}, v)$ dá o valor $v(S)$ apenas das coalizões $S$ de uma coleção $\mathcal{K}$, com $\emptyset \in \mathcal{K}$ e $v(\emptyset) = 0$. Dada uma classe de jogos, uma **extensão** é um jogo completo dessa classe que tem os mesmos valores em $\mathcal{K}$.

A ideia vem de Willson (1993). A classe representa o que supomos sobre os valores que faltam:

| Suposição | O que ela diz |
|---|---|
| Monotonicidade | uma coalizão vale pelo menos tanto quanto qualquer parte dela |
| Superaditividade | duas coalizões separadas valem, juntas, pelo menos a soma do que valem sozinhas |
| Convexidade | quanto maior o grupo, mais um novo jogador acrescenta a ele |

Sem nenhuma suposição, os valores que faltam poderiam ser quaisquer números, e não haveria o que concluir.

Quando os valores de cada coalizão são limitados, o menor e o maior valor entre todas as extensões formam o **jogo inferior** $\underline{v}$ e o **jogo superior** $\overline{v}$.

---

## O caso superaditivo

Se juntar esforços nunca atrapalha, uma coalizão vale pelo menos o que obtém ao se dividir em grupos conhecidos. E, dentro de um grupo conhecido $T$, ela não pode valer tanto a ponto de não sobrar para os demais o mínimo que eles garantem.

!!! abstract "Teorema"
    Suponha que $\mathcal{K}$ contém $N$ e todos os jogadores individuais, e seja $\underline{v}(S)$ a maior soma $v(S_1) + \dots + v(S_k)$ entre as partições de $S$ em coalizões de $\mathcal{K}$. Existe uma extensão superaditiva se, e somente se, $\underline{v}(T) \le v(T)$ para toda $T \in \mathcal{K}$. Nesse caso, $\underline{v}$ é o jogo inferior, e o jogo superior é

    $$
    \overline{v}(S) = \min_{T \in \mathcal{K},\; T \supseteq S} \bigl( v(T) - \underline{v}(T \setminus S) \bigr).
    $$

??? note "Demonstração"
    **Jogo inferior.** Em uma extensão $w$, a superaditividade dá $w(S) \ge v(S_1) + \dots + v(S_k)$ para toda partição de $S$ em coalizões conhecidas, logo $w(S) \ge \underline{v}(S)$. Em particular, $v(T) \ge \underline{v}(T)$ para $T \in \mathcal{K}$. Reciprocamente, suponha que essa condição vale. A partição de $T$ em um único grupo mostra que $\underline{v}(T) \ge v(T)$, portanto $\underline{v}$ coincide com $v$ em $\mathcal{K}$. Além disso, juntar uma partição de $S$ com uma de $S'$ dá uma partição de $S \cup S'$, e por isso $\underline{v}$ é superaditivo. Assim, $\underline{v}$ é uma extensão, e a menor de todas.

    **Jogo superior.** Sejam $w$ uma extensão e $T \supseteq S$ conhecida. Então $v(T) \ge w(S) + w(T \setminus S) \ge w(S) + \underline{v}(T \setminus S)$, o que dá $w(S) \le \overline{v}(S)$. Falta mostrar que o limite é atingido. Se $S \notin \mathcal{K}$, inclua $S$ entre as coalizões conhecidas, com valor $\overline{v}(S)$. A condição da primeira parte continua valendo:

    - uma partição de $T \in \mathcal{K}$ que usa $S$ soma no máximo $\overline{v}(S) + \underline{v}(T \setminus S) \le v(T)$;
    - uma partição de $S$ soma no máximo $\underline{v}(S)$, e $\underline{v}(S) + \underline{v}(T \setminus S) \le \underline{v}(T) = v(T)$ para toda $T \supseteq S$ conhecida, logo $\underline{v}(S) \le \overline{v}(S)$.

    Portanto, existe uma extensão em que $S$ vale $\overline{v}(S)$. $\blacksquare$

Na empresa do exemplo, cada dupla desconhecida pode valer de 0 a 100:

```python
from tucoopy.uncertainty import IncompleteGame, value_bounds

known = {(0,): 0, (1,): 0, (2,): 0, (0, 1): 60, (0, 1, 2): 100}
game = IncompleteGame(3, known, assume="superadditive")
bounds = value_bounds(game)
print(bounds.lower)  # [0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 100.0]
print(bounds.upper)  # [0.0, 0.0, 0.0, 60.0, 0.0, 100.0, 100.0, 100.0]
```

Cada limite é atingido por alguma extensão, mas em geral não todos ao mesmo tempo: o jogo superior pode não ser superaditivo.

---

## Que acordos são estáveis?

Uma alocação está no núcleo quando nenhuma coalizão vale mais do que recebe. Se faltam valores, há três respostas possíveis: ela está no núcleo **sempre**, **em alguns casos** ou **nunca**.

!!! abstract "Teorema"
    Seja $x$ uma alocação com $x(N) = v(N)$.

    1. $x$ está no núcleo de todas as extensões se, e somente se, $x(S) \ge \overline{v}(S)$ para toda $S$.
    2. No caso superaditivo do teorema anterior, $x$ está no núcleo de alguma extensão se, e somente se, $x(S) \ge v(S)$ para toda $S \in \mathcal{K}$.

??? note "Demonstração"
    **1.** Se $x(S) \ge \overline{v}(S)$ para toda $S$, então $x(S) \ge w(S)$ em qualquer extensão $w$. Reciprocamente, se $x(S) < \overline{v}(S)$ para alguma $S$, a extensão em que $S$ atinge o limite superior tem $w(S) > x(S)$.

    **2.** Se $x$ está no núcleo de uma extensão, ela respeita os valores conhecidos. Reciprocamente, se $x(S) \ge v(S)$ para toda $S$ conhecida, some essas desigualdades nos grupos da melhor partição de uma coalizão qualquer $S$: o resultado é $x(S) \ge \underline{v}(S)$. Logo, $x$ está no núcleo de $\underline{v}$, que é uma extensão. $\blacksquare$

As alocações do primeiro tipo formam o núcleo do jogo superior. É a parte do acordo que não depende do que ainda não se sabe.

```python
from tucoopy.uncertainty import check_stability

check = check_stability(game, [40, 40, 20])
print(check.stable)      # sometimes
print(check.coalitions)  # [5, 6]
```

A divisão (40, 40, 20) é estável em alguns casos. As coalizões 5 (Ana e Caio) e 6 (Bia e Caio) são as que decidem a questão, e a lista mostra **quais valores vale a pena descobrir**.

---

## Supor mais ou descobrir mais

Há duas formas de reduzir a dúvida. A primeira é supor mais. Se o jogo for convexo, Caio acrescenta a Ana, no máximo, o que acrescenta a Ana e Bia juntas, que é $100 - 60 = 40$. As duplas desconhecidas passam a valer no máximo 40, e a mesma divisão se torna estável em todos os casos:

```python
convex = IncompleteGame(3, known, assume="convex")
print(check_stability(convex, [40, 40, 20]).stable)  # always
```

A segunda é descobrir mais. Suponha que Ana e Caio façam um teste e ganhem 40. O método `reveal` acrescenta esse valor ao jogo, e `shapley_bounds` mostra entre que limites está o valor de Shapley de cada um:

| O que se sabe | Ana | Bia | Caio |
|---|---|---|---|
| Superaditivo | 10 a 60 | 10 a 60 | 13,3 a 46,7 |
| Superaditivo, e Ana e Caio ganham 40 | 16,7 a 50 | 30 a 46,7 | 20 a 36,7 |
| Convexo | 30 a 50 | 30 a 50 | 13,3 a 26,7 |
| Convexo, e Ana e Caio ganham 40 | 36,7 a 50 | 30 a 36,7 | 20 a 26,7 |

Experimente as duas no desenho. A área mais escura tem as divisões estáveis em todos os casos, e a clara, as que dependem dos valores que faltam:

<div
  data-drawing="incomplete"
  data-game='{"players": ["Ana", "Bia", "Caio"], "v": {"Ana,Bia": 60, "Ana,Caio": null, "Bia,Caio": null, "Ana,Bia,Caio": 100}}'
></div>

O valor de Shapley é uma soma ponderada dos valores das coalizões, e por isso cada limite é o ótimo de um programa linear cujas variáveis são os valores que faltam.

!!! warning "A conclusão vale o que vale a suposição"
    Os valores conhecidos podem contradizer uma suposição, e `has_extension` avisa quando isso acontece. Eles não podem confirmá-la. Antes de supor convexidade, vale pensar se há motivo para que grupos maiores aproveitem melhor cada novo participante.

---

## Outras formas de incerteza

Aqui, cada valor existe e é o mesmo para todos, mas não foi medido. Há outros modelos, que respondem a outras perguntas:

- **Jogos intervalares**: o valor de cada coalizão é um intervalo, e as soluções também são intervalos (Branzei et al., 2010).
- **Jogos estocásticos**: o valor de cada coalizão depende do acaso.
- **Informação privada**: cada jogador sabe algo que os outros não sabem, e as coalizões decidem com base nessa informação (Ieong e Shoham, 2008).

Grabisch e Lorenzini (2026) comparam os modelos dos dois últimos tipos. Para jogos incompletos em outras classes, veja Černý et al. (2024). As obras citadas estão nas [referências](../project/references.md).
