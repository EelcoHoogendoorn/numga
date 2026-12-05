"""Contained shift-invert eigensolver and heuristic bound-shell classifiers for simplicial `MultiChain` electrons.

Keeping the sparse `scipy.sparse.linalg.eigsh` boundary and threshold-based `1s / 2p / 2s` shell
labelling isolated here lets `core.py` and the notebooks keep the geometric-algebra operators and
Hamiltonians directly visible with typed `Extensor` and `MultiChain` interfaces.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import eigsh

from numga import Extensor, stack, where
from numga.chains import ChainMap, MultiChain
from numga.sparse import SparseExtensor


class HydrogenicShells(NamedTuple):
    """Classified `1s`, three-fold `(2p_x, 2p_y, 2p_z)`, and `2s` bound electron shells with energies, modes, and mean radii."""

    e_1s: Extensor
    e_2p_triplet: Extensor
    e_2p: Extensor
    e_2s: Extensor
    psi_1s: MultiChain
    psi_2p: tuple[MultiChain, MultiChain, MultiChain]
    psi_2s: MultiChain
    r_1s: Extensor
    r_2p: Extensor
    r_2s: Extensor


# --- numeric escape -------------------------------------------------------------------
def solve_chain_eigh(
    operator: ChainMap,
    metric: ChainMap,
    template: MultiChain,
    shift: float,
    n_modes: int,
) -> tuple[Extensor, MultiChain]:
    """Shift-invert generalized diagonalization extracts `n_modes` eigenvalues (`[n_modes] Scalar+`) and eigenmodes (`MultiChain([n_modes])`) of symmetric scalar `ChainMap` `operator` under positive-definite `metric` near `shift`."""
    ctx = template[0].context
    mv = ctx.multivector
    counts = tuple(len(template[grade].batch()) for grade in range(len(template)))
    unit = mv.scalar()                                                        # [] Scalar+

    def to_csc(chain_map: ChainMap):
        n_grades = len(counts)
        grid = [[None] * n_grades for _ in range(n_grades)]
        for grade, count in enumerate(counts):
            grid[grade][grade] = coo_matrix((count, count))
        for (dst, src), block in chain_map.blocks.items():
            raw = (block.cells(unit) & unit).to_array() if isinstance(block, SparseExtensor) else block.cells
            grid[dst][src] = coo_matrix((np.asarray(raw, dtype=float).ravel(), (block.rows, block.columns)), shape=block.shape)
        return bmat(grid, format="csc")

    values, vectors = eigsh(to_csc(operator), k=n_modes, M=to_csc(metric), sigma=shift)
    order = np.argsort(values)
    return mv.scalar(values[order, None]), template.unpack(vectors[:, order].T)


# --- plumbing: heuristic shell classification -----------------------------------------
def classify_core_shell(
    domain,
    energies: Extensor,
    modes: MultiChain,
    mass: float,
) -> tuple[Extensor, MultiChain]:
    """The deeply bound nodeless `1s` core shell energy (`[] Scalar+`) and Hodge-normalized `MultiChain` eigenmode selected by central amplitude and vertex-grade weight."""
    ctx = modes[0].context
    scalar_type = ctx.algebra.gatype.scalar()
    hodge = domain.hodge.map(ctx.include_from_algebra)
    hodge_map = ChainMap.diagonal(hodge * scalar_type.dual())
    vertex_modes = modes[0].batch()                                           # [n_modes, V] Scalar+
    grade0_share = (hodge_map(modes.grade(0)) & modes.grade(0)) / (hodge_map(modes) & modes)   # [n_modes] Scalar+
    center_ratio = vertex_modes[:, domain.north_index].abs() / vertex_modes.abs().max(axis=-1)   # [n_modes] Scalar+
    index = int(np.flatnonzero((energies < mass) & (grade0_share > 0.70) & (center_ratio > 0.50))[0])
    raw_mode = modes.map(lambda chain: chain[index])
    unit_mode = raw_mode / (hodge_map(raw_mode) & raw_mode).square_root()
    if unit_mode[0].batch()[domain.north_index] < 0:
        unit_mode = -unit_mode
    return energies[index], unit_mode


def classify_hydrogenic_shells(
    domain,
    solve_modes: Callable[[float, int], tuple[Extensor, MultiChain]],
    mass: float,
    low_shift_fraction: float,
    high_shift_fraction: float,
    n_low_modes: int,
    n_high_modes: int,
) -> HydrogenicShells:
    """Bound-shell classification identifies the nodeless `1s` ground state, the three-fold `(2p_x, 2p_y, 2p_z)` dipole triplet, and the radially noded `2s` shell from two shift-invert eigenmode solves provided by `solve_modes`."""
    north = domain.north_index
    ev_lo, modes_lo = solve_modes(low_shift_fraction, n_low_modes)
    ctx = modes_lo[0].context
    mv = ctx.multivector
    scalar_type = ctx.algebra.gatype.scalar()
    hodge = domain.hodge.map(ctx.include_from_algebra)
    hodge_map = ChainMap.diagonal(hodge * scalar_type.dual())
    vertex_weights = hodge[0].batch()                                         # [V] Scalar+
    vertices = ctx.include_from_algebra(domain.vertices).batch()              # [V] Point-
    tangent_planes = stack((mv.x, mv.y, mv.z))                                # [3] Plane+

    def shell_metrics(modes: MultiChain) -> tuple[Extensor, Extensor, Extensor]:
        vertex_modes = modes[0].batch()                                       # [...] Scalar+
        grade0_share = (hodge_map(modes.grade(0)) & modes.grade(0)) / (hodge_map(modes) & modes)   # [...] Scalar+
        center_ratio = vertex_modes[:, north].abs() / vertex_modes.abs().max(axis=-1)   # [...] Scalar+
        center_sign = where(vertex_modes[:, north] >= 0, vertex_modes[:, north] * 0 + 1, vertex_modes[:, north] * 0 - 1)   # [...] Scalar+
        same_sign = (vertex_weights * vertex_modes * center_sign[:, None]).sum(axis=-1) / (vertex_weights * vertex_modes.abs()).sum(axis=-1)   # [...] Scalar+
        return grade0_share, center_ratio, same_sign

    def normalize_mode(mode: MultiChain, fix_center_sign: bool) -> MultiChain:
        unit_mode = mode / (hodge_map(mode) & mode).square_root()
        if fix_center_sign and unit_mode[0].batch()[north] < 0:
            unit_mode = -unit_mode
        return unit_mode

    g0_lo, c_lo, s_lo = shell_metrics(modes_lo)
    idx_1s = int(np.flatnonzero((ev_lo < mass) & (g0_lo > 0.70) & (c_lo > 0.50) & (s_lo > 0.70))[0])
    e_1s = ev_lo[idx_1s]                                                      # [] Scalar+
    psi_1s = normalize_mode(modes_lo.map(lambda chain: chain[idx_1s]), True)

    ev_hi, modes_hi = solve_modes(high_shift_fraction, n_high_modes)
    g0_hi, c_hi, s_hi = shell_metrics(modes_hi)
    idx_2s = int(np.flatnonzero((ev_hi < mass) & (ev_hi > e_1s + 1e-4) & (g0_hi > 0.70) & (c_hi > 0.25) & (s_hi < 0.65))[0])
    e_2s = ev_hi[idx_2s]                                                      # [] Scalar+
    psi_2s = normalize_mode(modes_hi.map(lambda chain: chain[idx_2s]), True)

    idx_2p = np.flatnonzero((ev_hi < mass) & (ev_hi > e_1s + 1e-4) & (g0_hi > 0.30) & (c_hi < 0.05))[:3]
    e_2p_triplet = ev_hi[idx_2p]                                              # [3] Scalar+
    p_raw = modes_hi.map(lambda chain: chain[idx_2p])
    p_raw = p_raw / (hodge_map(p_raw) & p_raw).square_root()

    # Align the three degenerate 2p eigenmodes directly onto the `(x, y, z)` dipole directions via plane pairings.
    dipole_coords = tangent_planes[:, None] & vertices[None, :]               # [3, V] Scalar+
    overlaps = (vertex_weights[None, None, :] * p_raw[0].batch()[:, None, :] * dipole_coords[None, :, :]).sum(axis=-1)   # [3, 3] Scalar+
    aligned_2p = tuple(
        normalize_mode(p_raw.map(lambda chain, axis_idx=axis_idx: (overlaps[:, axis_idx, None] * chain.batch()).sum(axis=0).field()), False)
        for axis_idx in range(3)
    )

    radii = (mv.w & vertices).clip(-1.0, 1.0).arccos() * domain.radius        # [V] Scalar+

    def mean_radius(mode: MultiChain) -> Extensor:
        density = vertex_weights * mode[0].batch().squared()                  # [V] Scalar+
        return (density * radii).sum() / density.sum()

    return HydrogenicShells(
        e_1s=e_1s,
        e_2p_triplet=e_2p_triplet,
        e_2p=e_2p_triplet.mean(),
        e_2s=e_2s,
        psi_1s=psi_1s,
        psi_2p=aligned_2p,
        psi_2s=psi_2s,
        r_1s=mean_radius(psi_1s),
        r_2p=mean_radius(aligned_2p[0]),
        r_2s=mean_radius(psi_2s),
    )
