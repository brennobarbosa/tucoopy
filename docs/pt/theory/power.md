# Poder em jogos simples

Em uma votação, ter muitos votos não é o mesmo que ter muito poder. Um índice de poder mede com que frequência um jogador **muda o resultado**.

!!! note "Definição"
    O jogador $i$ é **crítico** em uma coalizão vencedora $S \ni i$ se $S \setminus \{i\}$ é perdedora.

---

## Os dois índices clássicos

**Shapley–Shubik** imagina os jogadores chegando em ordem aleatória. Em cada ordem, exatamente um jogador é o **pivô**: aquele cuja chegada transforma uma coalizão perdedora em vencedora. O índice é a fração das $n!$ ordens em que $i$ é o pivô:

$$
\varphi_i = \sum_{\substack{S \ni i \\ i \text{ crítico em } S}} \frac{(\lvert S\rvert-1)!\,(n-\lvert S\rvert)!}{n!}.
$$

É o valor de Shapley aplicado a um jogo simples.

**Banzhaf** imagina cada um dos outros votando a favor ou contra com igual probabilidade, de forma independente. Se $\eta_i$ é o número de coalizões em que $i$ é crítico,

$$
\beta_i = \frac{\eta_i}{2^{n-1}},
\qquad
\bar\beta_i = \frac{\eta_i}{\sum_j \eta_j}.
$$

O primeiro é a probabilidade de $i$ ser decisivo. O segundo é normalizado para somar 1.

!!! example "Fazendo à mão: $[51;\, 50, 49, 1]$"
    As coalizões vencedoras são $\{1,2\}$, $\{1,3\}$ e $\{1,2,3\}$. O jogador 1 é crítico nas três, o 2 apenas em $\{1,2\}$ e o 3 apenas em $\{1,3\}$.

    - Banzhaf normalizado: $(3, 1, 1)/5 = (0{,}6;\; 0{,}2;\; 0{,}2)$.
    - Shapley–Shubik: o jogador 2 só é pivô na ordem $1,2,3$, e o 3 só na ordem $1,3,2$. Resultado: $(4, 1, 1)/6$.

    O jogador com 49 votos tem o mesmo poder que o jogador com 1 voto.

---

## Dois casos reais

**Conselho de Ministros da CEE (1958).** França, Alemanha e Itália tinham 4 votos cada, Bélgica e Holanda 2, Luxemburgo 1, e a cota era 12. Sem Luxemburgo, qualquer soma de votos é par. O voto de Luxemburgo nunca transforma 11 em 12, e seu poder era **zero**.

**Conselho de Segurança da ONU.** São 15 membros, 5 deles permanentes com veto, e uma resolução exige 9 votos favoráveis. Ignorando abstenções, o jogo equivale a $[39;\, 7,7,7,7,7,1,\dots,1]$. Pelo índice de Shapley–Shubik, os cinco permanentes concentram cerca de 98% do poder.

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
    Em 1973, a CEE passou a $[41;\, 10,10,10,10,5,5,3,3,2]$. A parcela de votos de Luxemburgo caiu de $1/17$ para $2/58$, mas seu índice de Shapley–Shubik subiu de 0 para cerca de 0,0095. Acrescentar membros e diluir votos pode **aumentar** o poder de alguém.

---

## Outras formas de contar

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

Os índices podem ordenar os jogadores de maneiras diferentes, e em alguns deles até um jogador nulo recebe valor positivo. Na CEE de 1958, o índice de Rae de Luxemburgo é 0,5: quem não influencia nada ainda concorda com o resultado metade das vezes. **Coincidir com o resultado não é ter poder sobre ele.**

### Qual escolher?

- **Shapley–Shubik** quando há um prêmio a dividir entre os vencedores.
- **Banzhaf** quando interessa a chance de influenciar a decisão, sem prêmio a repartir.
- **Coleman** quando bloquear e aprovar são poderes diferentes a medir.
- **Deegan–Packel** e **Holler** quando só se espera a formação de coalizões minimais.

---

## Por que esses índices, e não outros?

Somar dois jogos simples geralmente não dá um jogo simples, então a aditividade usada na [caracterização de Shapley](shapley_value.md) deixa de fazer sentido. Dubey (1975) a substituiu pelo axioma de **transferência**:

$$
\sigma(v \vee w) + \sigma(v \wedge w) = \sigma(v) + \sigma(w),
$$

em que uma coalizão vence em $v \vee w$ se vence em pelo menos um dos jogos, e em $v \wedge w$ se vence nos dois. Nos jogos simples monótonos, transferência, eficiência, simetria e jogador nulo determinam o índice de Shapley–Shubik.

---

## Dois valores para jogos TU gerais

`tucoopy.power` também traz o **valor de solidariedade** (Nowak–Radzik), que usa a média das contribuições marginais dentro de cada coalizão, e o **valor de Shapley igualitário** $\alpha\,\mathrm{Sh} + (1-\alpha)\,v(N)/n$. Ambos podem dar valor positivo a um jogador nulo, de propósito.
