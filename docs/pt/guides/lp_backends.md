# Programação linear

Alguns métodos do `tucoopy` precisam resolver problemas de programação linear (PL). É o caso do least-core, do nucleolus, do modiclus, dos conjuntos de barganha, do teste de balanceamento de Bondareva–Shapley e de várias perguntas sobre poliedros.

Quem resolve esses problemas é o [HiGHS](https://highs.dev), um projeto de código aberto. Ele vem em um pacote pequeno, que só depende do NumPy:

```bash
pip install "tucoopy[lp]"
```

Se ele não estiver instalado, os métodos que precisam dele lançam `MissingOptionalDependencyError` e dizem o que instalar.

## Sem instalar um solver

Em jogos pequenos, [`exact_nucleolus`](../reference/solutions/exact.md) e `exact_prenucleolus` dispensam o solver e devolvem frações em vez de números arredondados. O valor de Shapley, os índices de poder e o teste que verifica se uma alocação está no core também não precisam dele.

## No navegador

O `tucoopy` também funciona no [Pyodide](https://pyodide.org), que é o Python dentro de uma página web. O HiGHS é um dos pacotes que o Pyodide oferece, então a instalação é a mesma:

```js
const pyodide = await loadPyodide();
await pyodide.loadPackage("micropip");
await pyodide.runPythonAsync(`
  import micropip
  await micropip.install("tucoopy[lp]")
  from tucoopy import Game, nucleolus
`);
```

## Como resolver um problema seu

Todos os métodos chamam a função `linprog_solve`, que você também pode usar. Ela minimiza um custo sujeito a desigualdades, igualdades e limites para as variáveis:

```py
from tucoopy.backends.lp import linprog_solve

res = linprog_solve(
    [2.0, 1.0],         # minimizar 2x + y
    A_ub=[[-1.0, -1.0]],  # x + y >= 3, escrita com <=
    b_ub=[-3.0],
    bounds=(0, None),   # x, y >= 0
)
print(res.x.tolist(), res.fun)       # [0.0, 3.0] 3.0
print(res.ineqlin.marginals.tolist())  # [-1.0]
```

O valor dual de uma restrição (`marginals`) diz quanto o custo muda quando o lado direito dela aumenta uma unidade.

O resultado é um `LinprogResult`. Se o problema não tiver solução, a função lança `LinprogFailure`. Com `require_success=False`, ela devolve um resultado em que `success` é `False`. O dicionário `options` é repassado ao HiGHS, como em `options={"time_limit": 10.0}`.
