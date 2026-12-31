# Diagnosticando resultados

Saber que uma alocação está fora do núcleo nem sempre basta. Muitas vezes queremos saber também quais coalizões a rejeitam e por quanto. Os diagnósticos do `tucoopy` respondem a essas perguntas e podem ser incluídos no JSON exportado, no campo `analysis.diagnostics`. Dessa forma, a interface consegue explicar o resultado sem consultar um servidor.

## Por que uma alocação não está no núcleo?

A medida principal é o maior excesso entre todas as coalizões:

$$
\max_S \bigl(v(S) - x(S)\bigr).
$$

Se esse número é positivo, alguma coalizão recebe menos do que conseguiria sozinha e, portanto, bloqueia a alocação $x$.

Para cada solução exportada, o JSON contém:

- `analysis.diagnostics.solutions.<id>.core.max_excess`: o maior excesso;
- `analysis.diagnostics.solutions.<id>.core.tight_coalitions`: as coalizões em que ele é atingido;
- `analysis.diagnostics.solutions.<id>.core.violations`: as coalizões que mais violam as condições do núcleo, cada uma com seu valor (`vS`), o total que recebe (`xS`) e o excesso (`excess`).

## Diagnóstico de cada quadro

Em uma animação, a alocação pode mudar de um quadro para outro. Por isso, os exemplos do projeto incluem também um diagnóstico resumido em cada quadro:

- `series[].frames[].highlights.diagnostics.core.blocking_coalition_mask`: a coalizão que bloqueia a alocação, como máscara de bits;
- `series[].frames[].highlights.diagnostics.core.blocking_players`: os jogadores dessa coalizão.

Com esses campos, a interface pode mostrar uma dica quando o usuário passa o mouse sobre um ponto, indicando as coordenadas e a coalizão que o bloqueia.

## Em Python

As mesmas informações estão disponíveis diretamente no subpacote `tucoopy.diagnostics`, em funções como `core_diagnostics` e `explain_core_membership`. Veja o [mapa da API](../library/api.md).
