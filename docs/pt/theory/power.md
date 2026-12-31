# Índices de poder

Em uma votação, ter muitos votos não é o mesmo que ter muito poder. O que importa é a frequência com que um participante consegue **mudar o resultado**, e é isso que um índice de poder procura medir.

!!! note "Definição"
    O jogador $i$ é **crítico** em uma coalizão vencedora $S \ni i$ se $S \setminus \{i\}$ é perdedora.

---

## Os dois índices clássicos

O índice de **Shapley–Shubik** imagina que os jogadores declaram apoio a uma proposta um após o outro, em ordem aleatória. Em cada ordem, exatamente um jogador é o **pivô**, isto é, aquele cuja chegada transforma uma coalizão perdedora em vencedora. O índice de $i$ é a fração das $n!$ ordens em que ele é o pivô:

$$
\varphi_i = \sum_{\substack{S \ni i \\ i \text{ crítico em } S}} \frac{(\lvert S\rvert-1)!\,(n-\lvert S\rvert)!}{n!}.
$$

Essa expressão é o próprio valor de Shapley, calculado em um jogo simples.

O índice de **Banzhaf** não considera nenhuma ordem. Ele supõe que cada um dos outros jogadores vota a favor ou contra com igual probabilidade, de forma independente. Se $\eta_i$ é o número de coalizões em que $i$ é crítico, definem-se

$$
\beta_i = \frac{\eta_i}{2^{n-1}},
\qquad
\bar\beta_i = \frac{\eta_i}{\sum_j \eta_j}.
$$

O primeiro número é a probabilidade de o voto de $i$ ser decisivo. O segundo é a versão normalizada, em que os índices de todos os jogadores somam 1.

!!! example "Fazendo à mão: $[51;\, 50, 49, 1]$"
    As coalizões vencedoras são $\{1,2\}$, $\{1,3\}$ e $\{1,2,3\}$. O jogador 1 é crítico nas três, o jogador 2 é crítico apenas em $\{1,2\}$ e o jogador 3, apenas em $\{1,3\}$.

    - O índice de Banzhaf normalizado é $(3, 1, 1)/5 = (0{,}6;\; 0{,}2;\; 0{,}2)$.
    - Para o de Shapley–Shubik, observe que o jogador 2 só é pivô na ordem $1,2,3$, e o jogador 3 só na ordem $1,3,2$. O resultado é $(4, 1, 1)/6$.

    Segundo os dois índices, o jogador com 49 votos tem exatamente o mesmo poder que o jogador com 1 voto.

No desenho, os jogadores chegam em cada uma das seis ordens, e o pivô de cada ordem marca 1:

<div
  data-drawing="shapley"
  data-game='{"players": ["1", "2", "3"], "v": {"12": 1, "13": 1, "123": 1}}'
  data-options='{"controls": false}'
></div>

---

## Dois casos reais

**Conselho de Ministros da CEE (1958).** A Comunidade Econômica Europeia, precursora da União Europeia, tomava decisões por votação ponderada. França, Alemanha e Itália tinham 4 votos cada uma, Bélgica e Holanda tinham 2, Luxemburgo tinha 1, e a cota era 12. Como todos os outros países tinham um número par de votos, qualquer soma sem Luxemburgo também era par. Seu único voto nunca podia transformar 11 em 12, e o poder do país era, portanto, **zero**.

**Conselho de Segurança da ONU.** O conselho tem 15 membros, dos quais 5 são permanentes e têm direito a veto, e uma resolução exige 9 votos favoráveis. Se ignorarmos as abstenções, o jogo equivale a $[39;\, 7,7,7,7,7,1,\dots,1]$. Pelo índice de Shapley–Shubik, os cinco membros permanentes concentram cerca de 98% do poder.

```python
from tucoopy.games import weighted_voting_game
from tucoopy.power import (
    banzhaf_index,
    shapley_shubik_index,
    shapley_shubik_index_weighted_voting,
)

eec = weighted_voting_game([4, 4, 4, 2, 2, 1], quota=12)
print([round(p, 3) for p in shapley_shubik_index(eec)])
# [0.233, 0.233, 0.233, 0.15, 0.15, 0.0]
print([round(p, 3) for p in banzhaf_index(eec)])
# [0.238, 0.238, 0.238, 0.143, 0.143, 0.0]

un = shapley_shubik_index_weighted_voting([7] * 5 + [1] * 10, quota=39)
print(round(un[0], 4), round(un[-1], 4))  # 0.1963 0.0019
```

!!! tip "O paradoxo dos novos membros"
    Em 1973, com a entrada de novos países, a votação na CEE passou a ser $[41;\, 10,10,10,10,5,5,3,3,2]$. A parcela dos votos de Luxemburgo caiu de $1/17$ para $2/58$, mas seu índice de Shapley–Shubik subiu de 0 para cerca de 0,0095. Acrescentar membros e diluir os votos pode, portanto, **aumentar** o poder de um participante.

---

## Outras formas de contar

Os demais índices partem de ideias parecidas, mas contam coisas diferentes:

| Índice | O que conta |
|---|---|
| Shapley–Shubik | ordens em que $i$ transforma uma coalizão perdedora em vencedora |
| Banzhaf | coalizões em que $i$ é crítico |
| Coleman | coalizões críticas em relação às vencedoras (impedir) ou perdedoras (iniciar) |
| Johnston | coalizões críticas, divididas entre todos os seus jogadores críticos |
| Deegan–Packel | coalizões vencedoras minimais, divididas igualmente entre os membros |
| Holler (bem público) | coalizões vencedoras minimais que contêm $i$ |
| Rae | coalizões cujo resultado coincide com o voto de $i$ |
| Koenig–Brauninger | fração das coalizões vencedoras que contêm $i$ |

Por isso, eles podem ordenar os jogadores de maneiras diferentes, e em alguns até um jogador nulo recebe um valor positivo. No Conselho de Ministros de 1958, por exemplo, Luxemburgo não tinha poder algum, mas seu índice de Rae é 0,5, porque mesmo quem não tem influência alguma concorda com o resultado em metade das vezes. **Coincidir com o resultado não significa ter poder sobre ele.**

### Qual escolher?

- O índice de **Shapley–Shubik** é adequado quando há um prêmio a ser dividido entre os vencedores.
- O de **Banzhaf** é preferível quando interessa apenas a chance de influenciar a decisão.
- Os de **Coleman** servem para medir separadamente o poder de bloquear e o de aprovar propostas.
- Os de **Deegan–Packel** e **Holler** fazem sentido quando se espera que apenas coalizões vencedoras minimais se formem.

---

## Por que esses índices, e não outros?

A [caracterização do valor de Shapley](shapley_value.md) usa a aditividade, mas a soma de dois jogos simples geralmente não é um jogo simples. Para contornar essa dificuldade, Dubey (1975) substituiu a aditividade pelo axioma de **transferência**:

$$
\sigma(v \vee w) + \sigma(v \wedge w) = \sigma(v) + \sigma(w),
$$

Aqui, uma coalizão vence em $v \vee w$ se vence em pelo menos um dos dois jogos, e vence em $v \wedge w$ se vence em ambos. Nos jogos simples monótonos, os axiomas de transferência, eficiência, simetria e jogador nulo determinam o índice de Shapley–Shubik.

---

## Dois valores para jogos TU gerais

O subpacote `tucoopy.power` contém também dois valores que se aplicam a qualquer jogo TU. O **valor de solidariedade** (Nowak–Radzik) usa a média das contribuições marginais dentro de cada coalizão, e o **valor de Shapley igualitário** é a combinação $\alpha\,\mathrm{Sh} + (1-\alpha)\,v(N)/n$. Os dois podem dar um valor positivo a um jogador nulo, e isso é intencional: eles foram concebidos para expressar alguma solidariedade entre os jogadores.
