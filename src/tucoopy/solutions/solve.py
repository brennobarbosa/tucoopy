"""
# Solution dispatcher.

This module provides `solve`, a single entry point that dispatches to the individual
solution concept implementations under `tucoopy.solutions`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from ..base.types import GameProtocol
from ..base.exceptions import InvalidParameterError


Method: TypeAlias = Literal[
    "shapley",
    "shapley_sample",
    "banzhaf",
    "normalized_banzhaf",
    "nucleolus",
    "prenucleolus",
    "modiclus",
    "tau",
    "gately",
    "myerson",
    "owen",
]


@dataclass(frozen=True)
class SolveResult:
    """
    Result container for solution methods.

    Attributes
    ----------
    method : str
        Name of the solution method used.
    x : list[float]
        Payoff vector (allocation/imputation) returned by the method.
    meta : dict[str, object] | None
        Optional metadata returned by the solver, such as:
        - LP iterations,
        - epsilon values,
        - solver diagnostics,
        - structural information.

    Notes
    -----
    This lightweight container standardizes the output of all solution
    methods exposed through `solve`, enabling uniform downstream
    processing, logging, or visualization.
    """
    method: str
    x: list[float]
    meta: dict[str, object] | None = None


def solve(game: GameProtocol, *, method: Method = "shapley", **kwargs: Any) -> SolveResult:
    """
    Unified dispatcher for cooperative game solution concepts.

    This function provides a single entry point to compute a wide range of
    **point solutions** (allocations/imputations) for TU cooperative games.

    The desired method is selected by name, and any additional keyword
    arguments required by the method can be passed through ``**kwargs``.

    Parameters
    ----------
    game : GameProtocol
        TU cooperative game.
    method : Method, default="shapley"
        Name of the solution concept to compute. Supported values include:

        - "shapley", "shapley_sample"
        - "banzhaf", "normalized_banzhaf"
        - "nucleolus", "prenucleolus"
        - "modiclus"
        - "tau"
        - "gately"
        - "myerson"
        - "owen"

    **kwargs
        Additional arguments forwarded to the specific solver. Examples:

        - ``myerson``: ``edges=[(u,v), ...]``, ``max_players``, ``require_complete``
        - ``owen``: ``unions=[[...], ...]``, ``max_players``, ``require_complete``

    Returns
    -------
    SolveResult
        Container with the solution vector and optional metadata.

    Raises
    ------
    InvalidParameterError
        If the method name is unknown or required parameters are missing/invalid.

    Notes
    -----
    - This function does **not** implement the algorithms itself; it dispatches
      to the appropriate module under `tucoopy.solutions`.
    - The goal is to offer a stable, high-level API for experimentation,
      scripting, and integration with analysis/visualization tools.
    - Metadata returned in ``SolveResult.meta`` may include solver diagnostics,
      LP iteration counts, or epsilon values for geometric methods.

    Examples
    --------
    >>> from tucoopy import Game
    >>> g = Game.from_coalitions(n_players=3, values={1: 0, 2: 0, 3: 80, 4: 0, 5: 60, 6: 40, 7: 120})
    >>> from tucoopy.solutions import solve
    >>> [round(v, 4) for v in solve(g, method="shapley").x]
    [50.0, 40.0, 30.0]
    >>> [round(v, 4) for v in solve(g, method="nucleolus").x]
    [60.0, 40.0, 20.0]
    >>> [round(v, 4) for v in solve(g, method="myerson", edges=[(0, 1), (1, 2)]).x]
    [40.0, 60.0, 20.0]
    """
    m = str(method).strip().lower()

    if m == "shapley":
        from .shapley import shapley_value

        x = shapley_value(game)
        return SolveResult(method=m, x=[float(v) for v in x])
    
    if m == "shapley_sample":
        from .shapley import shapley_value_sample

        x, stderr = shapley_value_sample(
            game, n_samples=int(kwargs.get("n_samples", 100)), seed=kwargs.get("seed")
        )
        return SolveResult(method=m, x=[float(v) for v in x], meta={"standard_error": stderr})

    if m == "banzhaf":
        from .banzhaf import banzhaf_value

        x = banzhaf_value(game)
        return SolveResult(method=m, x=[float(v) for v in x])

    if m == "normalized_banzhaf":
        from .banzhaf import normalized_banzhaf_value

        x = normalized_banzhaf_value(game)
        return SolveResult(method=m, x=[float(v) for v in x])

    if m == "nucleolus":
        from .nucleolus import nucleolus

        nu_res = nucleolus(game, tol=float(kwargs.get("tol", 1e-9)))
        return SolveResult(method=m, x=[float(v) for v in nu_res.x], meta={"lp_rounds": len(nu_res.lp_rounds or [])})

    if m == "prenucleolus":
        from .nucleolus import prenucleolus

        pr_res = prenucleolus(game, tol=float(kwargs.get("tol", 1e-9)))
        return SolveResult(method=m, x=[float(v) for v in pr_res.x], meta={"lp_rounds": len(pr_res.lp_rounds or [])})

    if m == "modiclus":
        from .modiclus import modiclus

        mod_res = modiclus(game, tol=float(kwargs.get("tol", 1e-9)))
        mod_meta: dict[str, object] = {"lp_rounds": int(len(mod_res.levels))}
        return SolveResult(method=m, x=[float(v) for v in mod_res.x], meta=mod_meta)

    if m == "tau":
        from .tau import tau_value

        x = tau_value(game, tol=float(kwargs.get("tol", 1e-9)))
        return SolveResult(method=m, x=[float(v) for v in x])

    if m == "gately":
        from .gately import gately_point

        tol = float(kwargs.get("tol", 1e-12))
        g_res = gately_point(game, tol=tol)
        return SolveResult(method=m, x=[float(v) for v in g_res.x], meta={"d": float(g_res.d), "tol": float(tol)})

    if m == "myerson":
        from .myerson import myerson_value

        edges = kwargs.get("edges", None)
        if edges is None:
            raise InvalidParameterError("myerson requires edges=[(u,v), ...]")
        max_players = int(kwargs.get("max_players", 16))
        require_complete = bool(kwargs.get("require_complete", True))
        my_res = myerson_value(game, edges=edges, max_players=max_players, require_complete=require_complete)
        return SolveResult(method=m, x=[float(v) for v in my_res.x], meta=my_res.meta)

    if m == "owen":
        from .owen import owen_value

        unions = kwargs.get("unions", None)
        if unions is None:
            raise InvalidParameterError("owen requires unions=[[...], ...] or unions=[mask, ...]")
        max_players = int(kwargs.get("max_players", 16))
        require_complete = bool(kwargs.get("require_complete", True))
        ow_res = owen_value(game, unions=unions, max_players=max_players, require_complete=require_complete)
        return SolveResult(method=m, x=[float(v) for v in ow_res.x], meta=ow_res.meta)

    raise InvalidParameterError(f"unknown method={method!r}")


__all__ = ["SolveResult", "solve"]
