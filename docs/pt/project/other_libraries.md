# Outras bibliotecas

Existem boas bibliotecas livres de jogos cooperativos em várias linguagens. Esta página mostra em que cada uma se destaca, para ajudar na escolha. As informações vêm da documentação de cada projeto, consultada em dezembro de 2026. A única que também executamos foi a coopgame.

| Biblioteca | Linguagem | Pontos fortes | Limites |
|---|---|---|---|
| **tucoopy** | Python | Conjuntos com seus vértices (núcleo, least-core, kernel, conjunto de barganha, conjunto de Weber), explicação dos resultados, teoria com demonstrações, nucleolus exato e verificável | Mais lenta que código compilado; tabelas de até cerca de 15 a 20 jogadores |
| [coopgame](https://github.com/matsu7874/coopgame) | Rust, com [pacote para Python](https://pypi.org/project/coopgame-py/) | **Velocidade**, jogos com mais de 30 jogadores por amostragem, nucleolus exato, muitas variantes do nucleolus | Documentação em japonês |
| [CoopGame](https://cran.r-project.org/web/packages/CoopGame/) | R | Muitos valores e índices de poder, desenhos para 3 e 4 jogadores | Última versão de 2021 |
| [TUGLab](https://cran.r-project.org/web/packages/TUGLab/) | R | Centro do núcleo, critério de Kohlberg, jogos de pesquisa operacional | Não lista o kernel nem o conjunto de barganha |
| [MatTuGames](https://github.com/himeinhardt/MatTuGames) | MATLAB | A maior coleção de funções, com muitas formas de calcular o kernel e o nucleolus | Exige o MATLAB, que é pago |
| [CooperativeGames.jl](https://github.com/NoFishLikeIan/CooperativeGames.jl) | Julia | Shapley, Banzhaf, Myerson e dividendos de Harsanyi | Não tem o nucleolus |
| [SageMath](https://doc.sagemath.org/html/en/reference/game_theory/sage/game_theory/cooperative_game.html) | Python | Valor de Shapley dentro de um sistema completo de álgebra | Poucas soluções |
| [shapiq](https://pypi.org/project/shapiq/) | Python | Valores de Shapley e interações aproximados, para explicar modelos de aprendizado de máquina | Não se destina às outras soluções |

## Velocidade

Se o mais importante for a velocidade, ou se o jogo for muito grande, use a **coopgame**. A tabela mostra o tempo mediano, em milissegundos, para 5 jogos aleatórios no mesmo computador de mesa, com a versão 0.8.0 da coopgame:

| Cálculo | Jogadores | tucoopy | coopgame |
|---|---:|---:|---:|
| Valor de Shapley | 12 | 14 | **0,3** |
| Valor de Shapley | 16 | 419 | **6** |
| Nucleolus | 12 | 63 | **5** |
| Nucleolus | 14 | 323 | **19** |
| Nucleolus em frações | 8 | **4** | 36 |
| Nucleolus em frações | 10 | **11** | 141 |

No nucleolus em frações, o tucoopy resolve o problema dual, que tem apenas $n + 1$ linhas. Os tempos dependem do jogo. Para repetir as medidas, execute `scripts/compare_coopgame.py`.

## Conferência independente

É raro que duas bibliotecas escritas por pessoas diferentes, em linguagens diferentes, cometam o mesmo erro. Por isso, a cada alteração, nossos testes comparam o tucoopy com a coopgame: Shapley, Banzhaf, Owen, Myerson, solidariedade, tau, Gately, least-core, nucleolus e suas variantes, modiclus e índices de poder. O nucleolus também é comparado em frações, caso em que os resultados precisam ser idênticos.
