# Especificação de animação

O `tucoopy` faz os cálculos em Python, e o `tucoopjs` desenha os resultados no navegador. Os dois se comunicam por meio de um arquivo JSON, chamado de **especificação de animação**, que descreve o jogo, os resultados da análise e uma sequência de alocações ao longo do tempo. Os desenhos do `tucoopjs` leem apenas o jogo. Os demais campos servem a outros programas.

O formato é definido por dois esquemas JSON, que ficam no repositório do `tucoopy`:

- `src/tucoopy/io/schemas/tucoop-animation.schema.json`
- `src/tucoopy/io/schemas/tucoop-game.schema.json`

## Exemplo mínimo

```py
from tucoopy import Game, shapley_value
from tucoopy.io import build_animation_spec

g = Game.from_coalitions(
    n_players=3,
    values={
        (): 0.0,
        (0,): 1.0,
        (1,): 1.2,
        (2,): 0.8,
        (0, 1): 2.8,
        (0, 2): 2.2,
        (1, 2): 2.0,
        (0, 1, 2): 4.0,
    },
)

phi = shapley_value(g)
spec = build_animation_spec(
    g,
    series_id="shapley",
    allocations=[phi] * 60,
    dt=1 / 30,
)
print(spec.to_json())
```

O exemplo repete a mesma alocação em 60 quadros, o que produz uma imagem parada de dois segundos. Para obter movimento, passe em `allocations` uma alocação diferente para cada quadro.

O renderizador consegue desenhar jogos com até quatro jogadores.

## Versão

Toda especificação tem um campo `schema_version`. A versão atual é `0.2.0`, disponível em `SCHEMA_VERSION`. Um leitor aceita arquivos com a mesma versão principal e com versão menor igual ou anterior à sua, e recusa os demais com uma mensagem de erro.

- Campos opcionais novos aumentam a versão de correção. Os leitores ignoram os campos que não conhecem.
- Mudanças que leitores antigos não entenderiam aumentam a versão menor, enquanto o formato estiver na série `0.x`, ou a versão principal, depois disso.

O que mudou na `0.2.0`:

- `analysis.core` deixou de existir. Use `analysis.sets.core`.
- `analysis.meta.contract_version` deixou de existir. A única versão é `schema_version`.
- `schema_version`, coalizões repetidas e o valor da coalizão vazia agora são verificados na leitura.

## Regras que o esquema não expressa

- O jogador `i` corresponde ao bit `i` de `coalition_mask`: a coalizão do primeiro com o terceiro jogador tem máscara 5.
- Cada coalizão aparece no máximo uma vez. As que não aparecem valem 0, e a coalizão vazia deve valer 0.
- `player_labels` e todas as alocações têm uma entrada por jogador.
- Os quadros ficam em ordem crescente de `t`, em segundos.
- Em `analysis.sets`, uma lista vazia significa que o conjunto é vazio. Se o campo não aparece, o conjunto não foi calculado.

## Classes e funções

As classes que representam a especificação estão no módulo `tucoopy.io.animation_spec`:

- `AnimationSpec` é a especificação completa;
- `GameSpec` e `CharacteristicEntry` descrevem o jogo;
- `SeriesSpec` e `FrameSpec` descrevem a sequência de alocações.

Em geral, não é necessário construí-las manualmente, pois há três funções auxiliares:

- `game_to_spec(game)` converte um `Game` em `GameSpec`;
- `series_from_allocations(...)` cria uma `SeriesSpec` a partir de uma sequência de alocações;
- `build_animation_spec(...)` cria a especificação completa, com o jogo, a análise e a série, e pode acrescentar destaques a cada quadro.

## Quando `series` é omitido

Em especificações escritas à mão, como as usadas nesta documentação, o campo `series` pode ser omitido ou ficar vazio. Nesse caso, o programa que lê o arquivo pode criar uma série estática, com um único quadro.

Sugerimos fazer isso da seguinte forma. O programa toma $v(N)$ e os valores dos jogadores sozinhos, considerando 0 os que não foram informados, e então:

- se $v(N) \ge \sum_i v(\{i\})$, cada jogador recebe o que vale sozinho mais uma parte igual do ganho da cooperação: `x_i = v({i}) + (v(N) - sum_j v({j})) / n`;
- caso contrário, o total é dividido igualmente: `x_i = v(N) / n`.

## Destaques em cada quadro

Um quadro pode ter um objeto `highlights`, em `series[].frames[].highlights`, com informações adicionais para a interface. Com `include_frame_diagnostics=True`, a função `build_animation_spec` acrescenta `frame.highlights.diagnostics.core`, que informa se a alocação está no núcleo (`in_core`), o maior excesso (`max_excess`) e a coalizão que bloqueia a alocação (`blocking_coalition_mask`).

## A análise

O campo `analysis` guarda resultados já calculados, como soluções, conjuntos e diagnósticos, para que a interface não precise calculá-los de novo. Ele é preenchido por `tucoopy.io.build_analysis(...)`, e seu conteúdo está descrito em [Conteúdo de `analysis`](analysis_contract.md).

O esquema é flexível nessa parte e aceita campos adicionais, mas convém manter os nomes já usados para que o renderizador os reconheça.
