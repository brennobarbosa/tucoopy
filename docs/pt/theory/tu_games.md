# O que é um jogo cooperativo

Para estudar a cooperação com precisão, precisamos de um modelo. O da teoria dos jogos cooperativos é bastante econômico: em vez de descrever quem propõe o quê, em que ordem e com qual estratégia, ele registra apenas **quanto valor cada grupo de jogadores consegue gerar quando coopera**.

---

## Jogadores e coalizões

Considere um conjunto finito de jogadores

$$
N = \{1,2,\dots,n\}.
$$

Qualquer subconjunto $S \subseteq N$ é chamado de **coalizão**. São coalizões, portanto, os jogadores isolados, como $\{i\}$, os grupos intermediários, como $\{1,3,4\}$, e o próprio conjunto $N$, que reúne todos e recebe o nome de **grande coalizão**.

Para cada coalizão, queremos saber quanto seus membros conseguiriam gerar se cooperassem apenas entre si.

---

## A função característica

Essa informação é dada por uma função que associa um número a cada coalizão.

!!! note "Definição"
    Um **jogo cooperativo com utilidade transferível** é um par $(N,v)$, em que $N$ é o conjunto de jogadores e

    $$
    v:2^N \to \mathbb{R}, \qquad v(\emptyset)=0.
    $$

    A função $v$ é chamada de **função característica** do jogo, e $2^N$ denota o conjunto de todas as coalizões.

O significado de $v(S)$ depende da situação. Pode ser o lucro de um consórcio de empresas, a economia obtida ao compartilhar uma infraestrutura, a capacidade de produção de um grupo ou simplesmente 1 ou 0, conforme a coalizão consiga ou não aprovar uma proposta. Em todos os casos, $v(S)$ é o **valor total disponível** para o grupo. Como esse valor será dividido entre os membros é uma questão que vem depois.

---

## Um exemplo concreto

Considere três empresas interessadas em construir um gasoduto:

$$
N = \{1,2,3\}.
$$

Sozinha, nenhuma consegue viabilizar o projeto:

$$
v(\{1\}) = v(\{2\}) = v(\{3\}) = 0.
$$

Em pares, as empresas já obtêm algum resultado, que varia conforme o par:

$$
v(\{1,2\}) = 80, \quad
v(\{1,3\}) = 60, \quad
v(\{2,3\}) = 70.
$$

As três juntas conseguem um resultado ainda melhor:

$$
v(\{1,2,3\}) = 100.
$$

Esses números descrevem o jogo por completo. Voltaremos a esse cenário várias vezes nas próximas páginas, sempre com as mesmas três empresas e os mesmos valores.

---

## O que fica de fora

O modelo não registra quem propôs a aliança, quem negociou com quem, em que ordem as decisões foram tomadas ou que estratégias foram usadas. Em um jogo não cooperativo, esses detalhes seriam o centro da análise. Aqui eles são deixados de lado para que possamos nos concentrar na força de cada grupo.

Essa simplificação é o que torna a teoria tão geral. Conhecendo apenas $v$, já podemos perguntar como dividir $v(N)$ entre os jogadores, quais divisões são estáveis, quais são justas e quem tem mais poder. Todos os conceitos apresentados nas próximas páginas são construídos somente a partir dessa função.

---

!!! tip "O que significa utilidade transferível"
    O modelo contém uma hipótese importante: o valor $v(S)$ pode ser dividido entre os membros de $S$ de qualquer maneira. Isso é natural quando se trata de dinheiro, lucro ou custos, porque um jogador pode compensar outro transferindo parte do que recebeu.

    Nem toda cooperação funciona assim. Às vezes ela produz resultados que não podem ser repartidos nem compensados, como a escolha do local de uma escola. Essas situações são estudadas pelos jogos com **utilidade não transferível**, que são mais complexos e estão fora do alcance desta biblioteca.
