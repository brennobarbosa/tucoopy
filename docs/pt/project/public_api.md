# API pública

Esta página define a parte da biblioteca em que você pode confiar ao escrever seu código.

## O que é público

Um nome é público quando aparece no [mapa da API](../library/api.md). Importe-o do subpacote em que ele está listado, e não do módulo interno em que ele é definido:

```py
from tucoopy import Game
from tucoopy.games import weighted_voting_game
from tucoopy.solutions import shapley_value, nucleolus
from tucoopy.geometry import Core, EpsilonCore, LeastCore
from tucoopy.power import banzhaf_index, shapley_shubik_index
```

O pacote principal, `tucoopy`, é pequeno e serve como porta de entrada. Por conveniência, ele também oferece alguns nomes de uso frequente: `Game`, `mask_from_players`, `glove_game`, `weighted_voting_game`, `Core`, `shapley_value` e `nucleolus`.

Quatro módulos de `tucoopy.base` também são públicos e devem ser importados diretamente: `exceptions`, `config`, `types` e `tolerance`.

Todo o resto é interno e pode mudar sem aviso. Isso inclui os nomes que começam com sublinhado e a localização dos módulos internos.

## O que é estável

São estáveis os subpacotes `tucoopy.base`, `tucoopy.games`, `tucoopy.solutions`, `tucoopy.geometry`, `tucoopy.properties`, `tucoopy.power`, `tucoopy.structured` e `tucoopy.transforms`. Para os nomes públicos desses subpacotes, valem as seguintes regras:

- nomes, parâmetros e atributos dos objetos de resultado não mudam em uma versão de correção (de `0.3.0` para `0.3.1`, por exemplo);
- enquanto o projeto estiver na série `0.x`, mudanças que quebram código existente só acontecem em uma versão menor (de `0.3` para `0.4`), e o changelog explica como atualizar;
- um argumento inválido gera uma das exceções de `tucoopy.base.exceptions`, e todas elas derivam da mesma classe base.

A correção de um erro pode mudar um resultado que estava errado, mesmo em uma versão de correção. O changelog lista esses casos.

## O que não é garantido

Mesmo nos subpacotes estáveis, seu código não deve depender:

- dos últimos algarismos de um resultado, que variam com o solver e a plataforma (veja [Tolerâncias numéricas](../guides/tolerances.md));
- de qual elemento é devolvido quando há vários, como em `least_core_point` e `prekernel`;
- da ordem dos vértices e dos pontos sorteados;
- do texto das mensagens de erro;
- do conteúdo dos dicionários `meta`.

## O que é experimental

As partes abaixo ainda podem mudar em qualquer versão:

- `tucoopy.diagnostics`: os campos e a estrutura interna dos resultados;
- `tucoopy.viz`: a aparência e os parâmetros dos gráficos;
- `tucoopy.backends`: os detalhes do solver em `LinprogResult`;
- `tucoopy.io`: o formato JSON, que tem [sua própria versão e suas regras](../guides/animation_spec.md#versao).

Para que um recurso passe a ser considerado estável, ele deve ter uma docstring completa, no estilo NumPy, ter testes unitários e ser incluído nesta página.
