# Afrouxando a estabilidade: do ε-core ao least-core

Quando o *core* é vazio, aprendemos algo importante:
não existe nenhuma imputação que seja perfeitamente estável.

Mas isso não significa que todas as divisões sejam igualmente problemáticas.

Algumas geram pequenos incentivos para desvio.
Outras geram tensões enormes.

Em vez de exigir estabilidade absoluta, podemos começar sendo **permissivos**.

---

## Permitindo uma tolerância comum

Voltemos à restrição central do *core*:

$$
x(S) \ge v(S), \quad \text{para todo } S \subseteq N.
$$

Essa condição diz que nenhuma coalizão deve ter incentivo para se desviar.

Quando isso é impossível de satisfazer simultaneamente, uma ideia natural é permitir uma pequena margem de tolerância $\varepsilon \ge 0$.

Passamos então a aceitar alocações que satisfaçam

$$
x(S) \ge v(S) - \varepsilon
\quad \text{para todo } S \subseteq N.
$$

Ou seja: permitimos que cada coalizão fique até (\varepsilon) abaixo do que conseguiria garantir sozinha.

---

## O ε-core

Para um valor fixo de (\varepsilon), o conjunto das imputações que satisfazem essas desigualdades é chamado de **ε-core**.

Esse conjunto depende do nível de tolerância escolhido:

- Se $\varepsilon = 0$, recuperamos exatamente o núcleo.
- Para $\varepsilon$ pequeno, poucas imputações são aceitáveis.
- À medida que $\varepsilon$ aumenta, o conjunto cresce.

Geometricamente, no caso de três jogadores, aumentar $\varepsilon$ significa deslocar cada uma das retas

$$
x(S)=v(S)
$$

para fora, expandindo gradualmente a região viável dentro do triângulo das imputações.

---

## Sendo permissivos demais

Se escolhermos $\varepsilon$ muito grande, quase qualquer imputação passa a ser aceitável.

Nesse ponto, a noção de estabilidade perde sentido: estamos tolerando desvios grandes demais.

Portanto, a pergunta relevante não é *se* existe um ε-core não vazio — para $\varepsilon$ grande sempre existe — mas sim:

> **qual é o menor nível de tolerância necessário para que algum acordo seja possível?**

---

## Apertando até o limite: o least-core

À medida que reduzimos $\varepsilon$, o ε-core vai encolhendo.

Chega um momento crítico em que ele deixa de ser vazio.

Chamamos de $\varepsilon^*$ o **menor valor de $\varepsilon$** para o qual o ε-core ainda é não vazio.

O conjunto correspondente é chamado de **least-core**.

Em palavras:

> o least-core contém as imputações que violam as restrições de estabilidade **o mínimo possível**.

---

## Uma leitura conceitual

* O ε-core nos permite explorar *o quão permissivos* estamos dispostos a ser.
* O least-core identifica o ponto em que deixamos de ser excessivamente permissivos e nos tornamos **tão rigorosos quanto possível**, sem inviabilizar a cooperação.

Se o núcleo existe, então $\varepsilon^*=0$, e o least-core coincide com o núcleo.

Se o núcleo é vazio, o least-core nos diz qual é a **instabilidade mínima inevitável** do jogo.

---

## O que ainda falta decidir

Mesmo depois desse processo, ainda não escolhemos uma única imputação.

O least-core continua sendo um **conjunto** — às vezes um segmento, às vezes um polígono.

Ele nos diz *quais* acordos são aceitáveis sob o menor nível possível de tensão.

Mas ainda não nos diz **qual** escolher.

---

## O próximo passo

A pergunta final agora é:

> Entre todas as imputações do least-core, existe uma que distribua as tensões de forma equilibrada entre as coalizões?

Responder a isso nos leva ao conceito mais refinado da teoria cooperativa:

➡️ **O nucleolus** — a imputação que minimiza, de maneira lexicográfica, os excessos das coalizões.

É nesse ponto que estabilidade e justiça finalmente se encontram.

---

Se quiser, no próximo passo eu continuo diretamente com o **nucleolus**, já conectando com essa ideia de “apertar até o limite”, ou posso inserir **um exemplo geométrico** do ε-core se expandindo e depois contraindo até o least-core (combina lindamente com seu SVG).
