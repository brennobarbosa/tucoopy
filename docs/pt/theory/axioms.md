# Soluções e axiomas

Há muitas maneiras de dividir $v(N)$, e cada fórmula tem seus defensores. O **método axiomático** oferece um caminho mais produtivo do que comparar fórmulas diretamente: primeiro se escolhem as propriedades que uma boa divisão deveria ter e depois se verifica quais regras as satisfazem. A discussão passa a ser sobre princípios, que são mais fáceis de avaliar do que uma expressão matemática.

---

## O que é uma solução

!!! note "Definição"
    Seja $\Gamma$ uma classe de jogos. Uma **solução** em $\Gamma$ é uma regra $\sigma$ que associa a cada jogo $(N,v) \in \Gamma$ um conjunto de alocações viáveis:

    $$
    \sigma(N,v) \subseteq \{x \in \mathbb{R}^n : x(N) \le v(N)\}.
    $$

    Quando esse conjunto tem sempre um único elemento, a solução é chamada de **pontual**, e tratamos $\sigma(N,v)$ como um vetor.

O núcleo é uma solução que associa a cada jogo um conjunto, possivelmente vazio. O valor de Shapley e o prenucleolus, por sua vez, são soluções pontuais. O valor de Banzhaf não se encaixa exatamente nessa definição, porque pode distribuir mais do que $v(N)$, mas ainda faz sentido perguntar quais dos axiomas abaixo ele satisfaz.

---

## Os principais axiomas

Alguns axiomas dependem de duas noções auxiliares. Os jogadores $i$ e $j$ são **simétricos** se $v(S \cup \{i\}) = v(S \cup \{j\})$ para toda coalizão $S$ que não contém nenhum dos dois, ou seja, se um pode substituir o outro sem alterar o resultado. O jogador $i$ é **nulo** se $v(S \cup \{i\}) = v(S)$ para toda $S$, isto é, se sua presença nunca acrescenta nada.

| Axioma | Exigência |
|---|---|
| **Eficiência** (EF) | $x(N) = v(N)$ |
| **Racionalidade individual** (RI) | $x_i \ge v(\{i\})$ |
| **Simetria** (SIM) | jogadores simétricos recebem o mesmo |
| **Jogador nulo** (JN) | jogadores nulos recebem 0 |
| **Covariância** (COV) | $\sigma(\alpha v + b) = \alpha\,\sigma(v) + b$ para $\alpha > 0$ |
| **Aditividade** (AD) | $\sigma(v + w) = \sigma(v) + \sigma(w)$ |
| **Jogo reduzido** (JR) | se parte dos jogadores sai com o que recebeu, os que ficam não querem refazer a conta |

Esses axiomas têm naturezas diferentes. A eficiência e a racionalidade individual garantem que o acordo seja viável e voluntário. A simetria e o axioma do jogador nulo são princípios de justiça: tratar igualmente quem contribui da mesma forma e não pagar a quem nada acrescenta. A covariância estabelece que a solução não deve depender da moeda nem do ponto de partida usados para medir os valores.

A aditividade é o axioma mais técnico e também o mais discutível. Ela exige que dividir dois projetos em conjunto dê o mesmo resultado que dividir cada um separadamente, o que exclui qualquer interação entre os dois na negociação. Por fim, a propriedade do jogo reduzido expressa uma ideia de consistência, explicada em [Jogos reduzidos](reduced_games.md).

---

## Quem satisfaz o quê

| Solução | Existe | EF | RI | SIM | JN | COV | AD | JR |
|---|---|---|---|---|---|---|---|---|
| Valor de Shapley | sempre | ✓ | superaditivos | ✓ | ✓ | ✓ | ✓ | – |
| Valor de Banzhaf | sempre | – | superaditivos | ✓ | ✓ | ✓ | ✓ | – |
| Prenucleolus | sempre | ✓ | superaditivos | ✓ | ✓ | ✓ | – | ✓ |
| Nucleolus | se há imputações | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |
| Modiclus | sempre | ✓ | superaditivos | ✓ | ✓ | ✓ | – | – |
| Valor tau | quase-balanceados | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |

Na tabela, "superaditivos" significa que a propriedade vale para os jogos superaditivos, mas pode falhar em outros. A coluna JR refere-se ao jogo reduzido de Davis e Maschler.

O **núcleo** não aparece na tabela porque é um conjunto, e não uma única alocação. Ele satisfaz EF, RI, JN, COV e JR, e trata os jogadores de forma anônima, sem distinguir seus nomes. No lugar da aditividade, vale para ele uma propriedade mais fraca, a **superaditividade**: $C(v) + C(w) \subseteq C(v+w)$.

---

## Caracterizações

Dizemos que uma lista de axiomas **caracteriza** uma solução quando ela é a única que satisfaz todos eles. Um resultado desse tipo é valioso porque quem aceita os axiomas é obrigado a aceitar também a solução. Três exemplos clássicos:

!!! abstract "Shapley (1953)"
    O valor de Shapley é a única solução pontual com EF, SIM, JN e AD. [Demonstração](shapley_value.md#a-caracterizacao-de-shapley).

!!! abstract "Sobolev (1975)"
    O prenucleolus é a única solução pontual com COV, anonimato e JR, quando se consideram jogos com qualquer número finito de jogadores tirados de um universo infinito.

!!! abstract "Peleg (1986)"
    Nos jogos com núcleo não vazio, e havendo pelo menos três jogadores possíveis, o núcleo é a única solução não vazia com RI, superaditividade e JR.

Esses teoremas ajudam a entender em que as soluções realmente divergem. O valor de Shapley e o prenucleolus, por exemplo, são ambos eficientes, simétricos e covariantes. O que os separa é que o primeiro é **aditivo** e o segundo é **consistente** com o jogo reduzido de Davis e Maschler. Escolher entre os dois significa, no fundo, decidir qual desses princípios é mais importante na situação estudada.
