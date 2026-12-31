"""
Time tucoopy and coopgame (Rust, https://github.com/matsu7874/coopgame) on the same games.

    pip install "tucoopy[lp]" coopgame-py
    python scripts/compare_coopgame.py

Each time is the median over random games with decimal values. The results are compared too.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable
from typing import Any

import coopgame

from tucoopy import Game
from tucoopy.solutions import exact_nucleolus, nucleolus, shapley_value
from tucoopy.solutions.exact import to_fraction


def random_game(n: int, seed: int) -> Game:
    r = random.Random(seed)
    v = {S: round((1 + r.random()) * S.bit_count() ** 2, 2) for S in range(1 << n)}
    v[0], v[(1 << n) - 1] = 0.0, 2.0 * n**2
    return Game(n_players=n, v=v)


def timed(f: Callable[[], Any]) -> tuple[float, Any]:
    start = time.perf_counter()
    x = f()
    return 1000 * (time.perf_counter() - start), x


def main() -> None:
    nucleolus(random_game(3, 0))  # loads SciPy
    print(f"{'':18}{'players':>8}{'tucoopy':>12}{'coopgame':>12}   (ms)")
    for name, sizes in (("shapley", (8, 12, 16)), ("nucleolus", (8, 12, 14)), ("exact nucleolus", (6, 8, 10))):
        for n in sizes:
            ours, theirs = [], []
            for seed in range(5):
                g = random_game(n, seed)
                values = [g.value(S) for S in range(1, 1 << n)]
                h = coopgame.Game(values)
                if name == "shapley":
                    a, b = timed(lambda: shapley_value(g)), timed(lambda: coopgame.shapley(h))
                elif name == "nucleolus":
                    a = timed(lambda: nucleolus(g).x)
                    b = timed(lambda: coopgame.nucleolus(h)["allocation"])
                else:
                    fractions = [to_fraction(v) for v in values]
                    a = timed(lambda: exact_nucleolus(g).x)
                    b = timed(lambda: coopgame.nucleolus_exact(fractions)["allocation"])
                assert max(abs(x - y) for x, y in zip(a[1], b[1])) < 1e-4
                ours.append(a[0])
                theirs.append(b[0])
            print(f"{name:18}{n:8}{statistics.median(ours):12.2f}{statistics.median(theirs):12.2f}", flush=True)


if __name__ == "__main__":
    main()
