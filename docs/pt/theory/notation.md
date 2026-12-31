# Notação e convenções

Esta página reúne a notação usada nas páginas de teoria e na biblioteca. Ela segue o uso habitual da literatura sobre **jogos cooperativos com utilidade transferível (TU)**, com algumas poucas convenções adotadas por clareza. Você pode lê-la de uma vez ou consultá-la quando encontrar um símbolo desconhecido.

## Jogadores e coalizões

- Os **jogadores** formam o conjunto finito $N = \{1, \ldots, n\}$.
- Uma **coalizão** é qualquer subconjunto $S \subseteq N$, ou seja, um grupo de jogadores que age em conjunto.
- A **grande coalizão** é o próprio conjunto $N$, que representa a cooperação entre todos.

No código, os jogadores são numerados de `0` a `n-1`, como é habitual em Python. O jogador 1 da teoria é, portanto, o jogador `0` da biblioteca.

Internamente, cada coalizão é representada por uma **máscara de bits**, mas a maioria das funções também aceita listas, tuplas ou conjuntos com os índices dos jogadores.

## Função característica

Um jogo cooperativo TU é descrito por uma **função característica**

$$
v : 2^N \to \mathbb{R},
$$

que atribui um número real a cada coalizão, com a convenção de que a coalizão vazia não gera nada:

$$
v(\emptyset) = 0.
$$

O número $v(S)$ é o valor total que os membros de $S$ conseguem gerar por conta própria, supondo que cooperem plenamente e possam transferir utilidade livremente entre si. Ele diz quanto há para dividir em $S$, mas não como a divisão será feita.

## Alocações e eficiência

!!! note "Definição"
    Uma **alocação** é um vetor

    $$
    x = (x_1, \dots, x_n) \in \mathbb{R}^n,
    $$

    em que $x_i$ é o pagamento do jogador $i$.

    Uma alocação é **eficiente** se

    $$
    \sum_{i \in N} x_i = v(N).
    $$

A eficiência significa que todo o valor criado pela cooperação é distribuído entre os jogadores, sem sobras e sem promessas que não podem ser cumpridas.

??? example "Exemplo"
    No jogo definido por $v(S) = |S|$ com $n=3$, a grande coalizão vale

    $$
    v(N) = 3.
    $$

    A alocação

    $$
    x = (1, 1, 1),
    $$

    é eficiente e dá a cada jogador exatamente o que ele geraria sozinho.

## Soma de uma coalizão e excesso

!!! note "Definição"
    Dadas uma alocação $x$ e uma coalizão $S \subseteq N$, escrevemos $x(S)$ para o total que os membros de $S$ recebem:

    $$
    x(S) = \sum_{i \in S} x_i.
    $$

    O **excesso** da coalizão $S$ na alocação $x$ é

    $$
    e(S, x) = v(S) - x(S).
    $$

O excesso mede a insatisfação de uma coalizão com a alocação proposta:

- se $e(S, x) > 0$, os membros de $S$ conseguiriam mais por conta própria do que recebem em $x$;
- se $e(S, x) = 0$, recebem exatamente o que conseguiriam;
- se $e(S, x) < 0$, recebem mais do que conseguiriam.

Essa medida está na base dos conceitos ligados à **estabilidade**, como o núcleo, o ε-núcleo e o nucleolus.

## Outros símbolos

| Símbolo | Significado | Página |
|---|---|---|
| $C(v)$ | núcleo | [Estabilidade](stability.md) |
| $\varepsilon^*$ | menor tolerância com $\varepsilon$-núcleo não vazio | [ε-núcleo e least-core](set_solutions.md) |
| $\lambda_S$ | peso de $S$ em uma coleção balanceada | [Bondareva–Shapley](balancedness.md) |
| $x^\pi$ | vetor marginal da ordem $\pi$ | [Jogos convexos](convex_games.md) |
| $u_T,\ d(T)$ | jogo de unanimidade e dividendo de Harsanyi | [Transformações](transforms.md) |
| $v^*$ | jogo dual | [Transformações](transforms.md) |
| $\varphi(v)$ | valor de Shapley | [Valor de Shapley](shapley_value.md) |
| $s_{kl}(x)$ | excedente de $k$ contra $l$ | [Conjunto de barganha e kernel](bargaining_set.md) |
| $\mathcal{K},\ \mathcal{M}$ | kernel e conjunto de barganha | [Conjunto de barganha e kernel](bargaining_set.md) |
| $\theta(x)$ | excessos em ordem decrescente | [Nucleolus](nucleolus.md) |
| $v_{S,x}$ | jogo reduzido de Davis–Maschler | [Jogos reduzidos](reduced_games.md) |
