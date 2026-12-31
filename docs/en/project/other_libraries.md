# Other libraries

There are good free libraries for cooperative games in several languages. This page says what each one does best, to help you choose. It is based on their documentation in December 2026, except for coopgame, which we also ran.

| Library | Language | Strong points | Limits |
|---|---|---|---|
| **tucoopy** | Python | Sets with their vertices (core, least-core, kernel, bargaining set, Weber set), explanations of the results, theory with proofs, exact and verifiable nucleolus | Slower than compiled code; tables of up to about 15 to 20 players |
| [coopgame](https://github.com/matsu7874/coopgame) | Rust, with a [Python package](https://pypi.org/project/coopgame-py/) | **Speed**, games with more than 30 players by sampling, exact nucleolus, many variants of the nucleolus | Documentation in Japanese |
| [CoopGame](https://cran.r-project.org/web/packages/CoopGame/) | R | Many values and power indices, drawings for 3 and 4 players | Last version from 2021 |
| [TUGLab](https://cran.r-project.org/web/packages/TUGLab/) | R | Core-centre, Kohlberg's criterion, games from operations research | Does not list the kernel or the bargaining set |
| [MatTuGames](https://github.com/himeinhardt/MatTuGames) | MATLAB | The largest collection of functions, with many ways to compute the kernel and the nucleolus | Requires MATLAB, which is paid |
| [CooperativeGames.jl](https://github.com/NoFishLikeIan/CooperativeGames.jl) | Julia | Shapley, Banzhaf, Myerson and Harsanyi dividends | No nucleolus |
| [SageMath](https://doc.sagemath.org/html/en/reference/game_theory/sage/game_theory/cooperative_game.html) | Python | Shapley value inside a complete algebra system | Few solutions |
| [shapiq](https://pypi.org/project/shapiq/) | Python | Approximate Shapley values and interactions, to explain machine learning models | Not meant for the other solutions |

## Speed

If speed or very large games are what matters most, use **coopgame**. These are median times, in milliseconds, for 5 random games on the same desktop computer, with coopgame 0.8.0:

| Computation | Players | tucoopy | coopgame |
|---|---:|---:|---:|
| Shapley value | 12 | 14 | **0.3** |
| Shapley value | 16 | 419 | **6** |
| Nucleolus | 12 | 63 | **5** |
| Nucleolus | 14 | 323 | **19** |
| Nucleolus in fractions | 8 | **4** | 36 |
| Nucleolus in fractions | 10 | **11** | 141 |

For the nucleolus in fractions, tucoopy solves the dual problem, which has only $n + 1$ rows. The times depend on the game. To repeat the measurements, run `scripts/compare_coopgame.py`.

## Independent check

Two libraries written by different people, in different languages, rarely make the same mistake. For this reason our tests compare tucoopy with coopgame in every change: Shapley, Banzhaf, Owen, Myerson, solidarity, tau, Gately, least-core, nucleolus and its variants, modiclus and power indices. The nucleolus is also compared in fractions, where the results must be identical.
