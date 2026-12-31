"""
Vertex enumeration by the double description method.

The polyhedron $\\{y : A y \\leq b\\}$ is lifted to the cone
$\\{(y, h) : b h - A y \\geq 0, h \\geq 0\\}$, whose extreme rays with $h > 0$ are the
vertices (after dividing by $h$) and those with $h = 0$ are the directions of
recession. The rays are built by adding one inequality at a time.
"""

from __future__ import annotations

from typing import Sequence


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _unit(row: Sequence[float]) -> list[float] | None:
    m = max((abs(v) for v in row), default=0.0)
    return [v / m for v in row] if m > 0.0 else None


def _initial_cone(
    rows: list[list[float]], tol: float
) -> tuple[list[int], list[list[float]]] | None:
    """
    Pick linearly independent rows $R$ and return them with the rays of $\\{z : R z \\geq 0\\}$.

    The rays are the columns of $R^{-1}$. Returns None if the rows do not span the space.
    """
    dim = len(rows[0])
    picked: list[int] = []
    # Reduced rows, each followed by its combination of the picked rows.
    basis: list[tuple[int, list[float], list[float]]] = []
    for k, row in enumerate(rows):
        r = row[:]
        comb = [0.0] * dim
        if len(picked) < dim:
            comb[len(picked)] = 1.0
        for col, br, bc in basis:
            f = r[col]
            if f != 0.0:
                r = [a - f * b for a, b in zip(r, br)]
                comb = [a - f * b for a, b in zip(comb, bc)]
        col = max(range(dim), key=lambda c: abs(r[c]))
        if abs(r[col]) <= tol:
            continue
        p = r[col]
        r = [a / p for a in r]
        comb = [a / p for a in comb]
        reduced = []
        for c2, br, bc in basis:
            f = br[col]
            reduced.append(
                (c2, [a - f * b for a, b in zip(br, r)], [a - f * b for a, b in zip(bc, comb)])
            )
        basis = reduced + [(col, r, comb)]
        picked.append(k)
        if len(picked) == dim:
            inverse = [comb for _, _, comb in sorted(basis, key=lambda t: t[0])]
            return picked, [[inverse[i][j] for i in range(dim)] for j in range(dim)]
    return None


def enumerate_vertices(
    A: Sequence[Sequence[float]], b: Sequence[float], *, dim: int, tol: float
) -> list[tuple[list[float], int]]:
    """
    Vertices of $\\{y \\in \\mathbb{R}^{dim} : A y \\leq b\\}$.

    Parameters
    ----------
    A, b
        Inequalities. The data should be scaled so that its entries are of order 1:
        `tol` is absolute.
    dim
        Number of variables (at least 1).
    tol
        A ray with $|b_k h - a_k y| \\leq tol$ is taken as lying on inequality $k$.

    Returns
    -------
    list[tuple[list[float], int]]
        Each vertex with the bitmask of the inequalities that are tight at it. Empty if
        the polyhedron is empty or contains a line.
    """
    # Row 0 is h >= 0; row k+1 is inequality k.
    rows: list[list[float]] = [[0.0] * dim + [1.0]]
    ids = [0]
    for k, (row, rhs) in enumerate(zip(A, b)):
        r = _unit([-float(v) for v in row] + [float(rhs)])
        if r is not None:
            rows.append(r)
            ids.append(k + 1)

    start = _initial_cone(rows, tol)
    if start is None:
        return []
    picked, columns = start

    # A ray is a pair (vector, bitmask of the processed rows that vanish on it).
    rays: list[tuple[list[float], int]] = []
    for j, column in enumerate(columns):
        u = _unit(column)
        if u is None:
            return []
        rays.append((u, sum(1 << ids[k] for i, k in enumerate(picked) if i != j)))

    chosen = set(picked)
    for k, row in enumerate(rows):
        if k in chosen:
            continue
        bit = 1 << ids[k]
        pos: list[tuple[list[float], int, float]] = []
        neg: list[tuple[list[float], int, float]] = []
        kept: list[tuple[list[float], int]] = []
        for vec, zeros in rays:
            val = _dot(row, vec)
            if val > tol:
                pos.append((vec, zeros, val))
                kept.append((vec, zeros))
            elif val < -tol:
                neg.append((vec, zeros, val))
            else:
                kept.append((vec, zeros | bit))
        if not neg:
            rays = kept
            continue

        masks = [zeros for _, zeros in rays]
        for nvec, nzeros, nval in neg:
            for pvec, pzeros, pval in pos:
                common = nzeros & pzeros
                # Two rays span a 2-face only if at least dim-1 inequalities vanish on both,
                # and no third ray lies on all of them.
                if common.bit_count() < dim - 1:
                    continue
                n_on_face = 0
                for m in masks:
                    if m & common == common:
                        n_on_face += 1
                        if n_on_face > 2:
                            break
                if n_on_face > 2:
                    continue
                u = _unit([pval * a - nval * c for a, c in zip(nvec, pvec)])
                if u is not None:
                    kept.append((u, common | bit))
        rays = kept
        if not rays:
            return []

    return [
        ([v / vec[dim] for v in vec[:dim]], zeros >> 1)
        for vec, zeros in rays
        if vec[dim] > tol
    ]


__all__: list[str] = []
