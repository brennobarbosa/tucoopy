# Soluções e axiomas

Há muitas maneiras de dividir $v(N)$. Em vez de defender uma fórmula, podemos inverter a pergunta:

> Que propriedades uma boa divisão deveria ter, e quais regras as satisfazem?

Esse é o **método axiomático**. Ele transforma a discussão sobre fórmulas em uma discussão sobre princípios.

---

## O que é uma solução

!!! note "Definição"
    Seja $\Gamma$ uma classe de jogos. Uma **solução** em $\Gamma$ é uma regra $\sigma$ que associa a cada jogo $(N,v) \in \Gamma$ um conjunto de alocações viáveis:

    $$
    \sigma(N,v) \subseteq \{x \in \mathbb{R}^n : x(N) \le v(N)\}.
    $$

    Se o conjunto tem sempre um único elemento, a solução é **pontual**, e tratamos $\sigma(N,v)$ como um vetor.

O núcleo é uma solução que pode ser vazia. O valor de Shapley e o prenucleolus são soluções pontuais. O valor de Banzhaf fica fora dessa definição, pois pode distribuir mais do que $v(N)$, mas os axiomas abaixo ainda se aplicam a ele.

---

## Axiomas

Dois jogadores $i$ e $j$ são **simétricos** se $v(S \cup \{i\}) = v(S \cup \{j\})$ para toda $S$ que não contém nenhum dos dois. O jogador $i$ é **nulo** se $v(S \cup \{i\}) = v(S)$ para toda $S$.

| Axioma | Exigência |
|---|---|
| **Eficiência** (EF) | $x(N) = v(N)$ |
| **Racionalidade individual** (RI) | $x_i \ge v(\{i\})$ |
| **Simetria** (SIM) | jogadores simétricos recebem o mesmo |
| **Jogador nulo** (JN) | jogadores nulos recebem 0 |
| **Covariância** (COV) | $\sigma(\alpha v + b) = \alpha\,\sigma(v) + b$ para $\alpha > 0$ |
| **Aditividade** (AD) | $\sigma(v + w) = \sigma(v) + \sigma(w)$ |
| **Jogo reduzido** (JR) | se parte dos jogadores sai com o que recebeu, os que ficam não querem refazer a conta |

Nem todos têm a mesma natureza:

- **EF** e **RI** dizem que o acordo é viável e voluntário.
- **SIM** e **JN** são princípios de justiça: tratar iguais igualmente e não pagar a quem nada acrescenta.
- **COV** diz que a solução não depende da moeda nem do ponto zero usados para medir.
- **AD** é a mais técnica e a mais discutível. Dividir dois projetos juntos ou separados dá o mesmo resultado, o que exclui qualquer interação entre eles na negociação.
- **JR** é um princípio de consistência, explicado em [Jogos reduzidos](reduced_games.md).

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

"Superaditivos" significa que a propriedade vale nessa classe, mas pode falhar fora dela. JR refere-se ao jogo reduzido de Davis e Maschler.

O **núcleo**, que é um conjunto, satisfaz EF, RI, JN, COV e JR, e trata os jogadores de forma anônima. Em vez de aditivo, é **superaditivo**: $C(v) + C(w) \subseteq C(v+w)$.

---

## Caracterizações

Uma lista de axiomas **caracteriza** uma solução quando ela é a única a satisfazer todos. Compare estas três:

!!! abstract "Shapley (1953)"
    O valor de Shapley é a única solução pontual com EF, SIM, JN e AD. [Demonstração](shapley_value.md#a-caracterizacao-de-shapley).

!!! abstract "Sobolev (1975)"
    O prenucleolus é a única solução pontual com COV, anonimato e JR, quando se consideram jogos com qualquer número finito de jogadores tirados de um universo infinito.

!!! abstract "Peleg (1986)"
    Nos jogos com núcleo não vazio, e havendo pelo menos três jogadores possíveis, o núcleo é a única solução não vazia com RI, superaditividade e JR.

Os teoremas revelam a escolha de fundo. Shapley e prenucleolus são ambos eficientes, simétricos e covariantes. O que os separa é **aditividade** de um lado e **consistência** do outro. Escolher uma solução é, no fim, escolher entre princípios.
