# Visualização com Matplotlib

O subpacote `tucoopy.viz` desenha gráficos estáticos para jogos com dois ou três jogadores. Ele depende do Matplotlib, que é instalado com o extra `tucoopy[viz]`.

- Com $n=2$, as alocações aparecem como um segmento no plano $(x_1, x_2)$.
- Com $n=3$, aparecem em um diagrama ternário, isto é, no triângulo das imputações.

As funções disponíveis estão na [página da biblioteca](../library/viz.md), e todos os parâmetros estão descritos na referência da API, em [mpl2](../reference/viz/mpl2.md) e [mpl3](../reference/viz/mpl3.md).

Para figuras interativas no navegador, exporte uma [especificação de animação](animation_spec.md) e use o renderizador `tucoopjs`.
