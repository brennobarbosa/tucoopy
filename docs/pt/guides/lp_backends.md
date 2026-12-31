# Backends de programação linear

Alguns métodos do `tucoopy` precisam resolver problemas de programação linear (PL). É o caso do least-core, do nucleolus, do modiclus e do teste de balanceamento de Bondareva–Shapley.

A biblioteca não traz um solver próprio. Todos esses métodos chamam a função `tucoopy.backends.lp.linprog_solve`, que repassa o problema a uma biblioteca externa, chamada aqui de *backend*. Há duas opções.

## SciPy (recomendado)

```bash
pip install "tucoopy[lp]"
```

O problema é resolvido por `scipy.optimize.linprog`, com o solver HiGHS. É a opção mais rápida e robusta, porque o `tucoopy` já formula os problemas em forma matricial, que é a que o SciPy espera.

## PuLP

```bash
pip install "tucoopy[lp_alt]"
```

O problema é convertido em um modelo do PuLP e resolvido pelo CBC. Use essa opção quando não for possível instalar o SciPy.

A partir da versão 4, o PuLP não traz mais um solver embutido. O extra `lp_alt` já instala o CBC, mas, se você instalar o PuLP separadamente, use `pip install "pulp[cbc]"`.

## Como o backend é escolhido

O padrão é `backend="auto"`, que usa o SciPy quando ele está instalado e recorre ao PuLP caso contrário. Na maioria dos casos, portanto, basta instalar um dos dois.

Se quiser, você também pode indicar o backend ou resolver diretamente um problema seu:

```py
from tucoopy.backends.lp import linprog_solve

res = linprog_solve(
    [1.0, 0.0],              # minimizar x
    A_eq=[[1.0, 1.0]],        # x + y = 1
    b_eq=[1.0],
    bounds=[(0, None), (0, None)],
    backend="scipy",          # ou "pulp"
)
print([float(xi) for xi in res.x])  # [0.0, 1.0]
```
