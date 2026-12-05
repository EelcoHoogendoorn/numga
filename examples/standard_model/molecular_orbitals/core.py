"""This module models relativistic atomic and diatomic molecular orbitals of an electron held on the cells of a three-dimensional periodic cubical torus.

The electron is modelled as one graded `MultiChain` of even elements of the internal algebra `t- s+ a+` across the vertices, edges, faces and volumes of a `Cubical` torus. Eight kinds of cell with four internal components each make up the even field of `x+ y+ z+ t- s+ a+`, every component on the cell its spatial blade spans: the three kinds of edge hold the components through `xt`, `yt` and `zt`. The coboundary of that cochain less the same coboundary run back through the positive duality `(t >> Electron).dual_inverse()` is the skew-adjoint spatial operator, the electron's mass enters from the right through `tsa * Electron * (mass * s)` with the sign of the cell's grade, and the nuclei's potential, read where each cell sits, turns each cell in place in the charge plane `sa`. Multiplying by `sa` gives a real symmetric Hamiltonian whose bound levels lie between zero and the mass.

Every term either takes a difference between neighbouring cells or acts on a cell in place, so the electron steps by a leapfrog of two halves, split by `parity * (t * Electron * t.inverse())`, the moving half held half a step on. The nuclei's potential sits on the time links of the space-time lattice: each half is turned in `sa` by half a step's energy on either side of its update (`time_link_step`). An eigenmode of that step turns as `(-sa * (theta * n)).exp()` after `n` steps, with its energy `2 * sin(theta / 2) / step`. The Hamiltonian's eigenvectors are modes of the step only to the square of the step, and the exact modes of a level are found from them by filtering with rollouts of the step and Rayleigh–Ritz (`examples.util.exact_modes.step_modes`).

The mirror of the torus in each of its axes, as a pullback of the cochain, and the electron's own parity `rest_parity` commute with the Hamiltonian and with each other. Their signs sort the bound states into sixteen blocks, each solved on its own. Inversion through the middle of the torus is the three mirrors and `rest_parity` together, so the product of a block's four signs is its parity, `+1` for gerade and `-1` for ungerade. A level is named by readouts of its states brought to the vertices by half-cell shifts (`examples.util.staggered.colocated`), where the electron is one even element of `x+ y+ z+ t- s+ a+` and its angular momentum about the bond is `J_x = -sa * (y * slope_z - z * slope_y) - 0.5 * sa * yz`, an orbital part and a spin. Those readouts multiply by blades of space, which the electron's equation on the cells never does, and take no part in the solve or the step.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from examples.standard_model.molecular_orbitals import numerical
from examples.util import exact_modes, solvers, staggered
from numga import Algebra, stack
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Space, in which the cells and the nuclei have their places.
space = Algebra("x+y+z+")
smv = JaxContext(space, np.float32).multivector
Position = space.gatype.antivector()                                          # Antivector-

# Internal time-and-mass algebra `t-s+a+`: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga, np.float32)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+

# Positive-definite complementary duality map: `(electron_duality(e) & e).select[0]` is the density of `e`.
electron_duality = (mv.t >> Electron).dual_inverse()                          # [] Electron- <- Electron+
# The electron's own parity, the sign of the rest energy of a vertex's element, which commutes with the Hamiltonian.
rest_parity = -(mv.tsa * Electron * mv.s)                                     # [] Electron+ <- Electron+

# Space joined with the internal algebra: an electron brought to the vertices is one even element of it at each vertex.
joined = space * ga
jctx = JaxContext(joined, np.float32)
jmv = jctx.multivector
Colocated = joined.gatype.even()                                              # Even+
space_axes = stack((jmv.x, jmv.y, jmv.z))                                     # [3] Vector+
# The spin about the bond `x` of an electron at a vertex.
axial_spin = -0.5 * (jmv.sa * (jmv.yz * Colocated))                           # [] Colocated+ <- Colocated+

# The even field holds four copies of the electron, and each of a level's states comes in two senses of turning about
# the bond and beside its quarter turn `sa * electron`: sixteen real states for each level of two nuclei. On the cells
# only a state and its quarter turn stay exactly degenerate; a level's eight such pairs, one in each symmetry block of
# its parity, agree only as far as the well is smooth across a cell.
n_copies = 16
# The signs a block of states has under the mirror in each axis and under `rest_parity`; their product is its parity.
block_signs = np.array(list(product((1.0, -1.0), repeat=4)))                  # [n_copies, 4]
# The share of the squared mass that the eigen-solve's preconditioner adds to the lattice Laplacian.
gap_share = 0.35


# --- math -----------------------------------------------------------------------------
def dirac_operator(cubical: Cubical, spacing: float) -> ChainMap:
    """The skew-adjoint spatial operator `(d - d*) / spacing` couples the cells of neighbouring grades on `cubical`."""
    coboundary = cubical.coboundary * Electron
    codifferential = electron_duality.inverse()(electron_duality(coboundary).adjugate())
    return (coboundary - codifferential) / spacing


def orbital_hamiltonian(cubical: Cubical, spacing: float, mass: float, well: MultiChain) -> ChainMap:
    """The real symmetric Hamiltonian of an electron of `mass` in the potential `well` (`Scalar+` on the cells of every grade) combines the spatial operator, the grade-alternating rest mass and the well."""
    grade_parity = ChainMap.parity(cubical.n_elements)
    return mv.sa * dirac_operator(cubical, spacing) - grade_parity * (mv.tsa * Electron * (mass * mv.s)) + well


def block_part(electron: MultiChain, cubical: Cubical, signs: jax.Array) -> MultiChain:
    """The part of `electron` that has `signs` (`[4]`) under the mirror of `cubical` in each of its three axes and under `rest_parity`."""
    for axis in range(cubical.n_dim):
        electron = 0.5 * (electron + signs[axis] * numerical.reflection_pullback(cubical, (axis,))(electron))
    return 0.5 * (electron + signs[-1] * rest_parity(electron))


def bound_states(
    hamiltonian: ChainMap,
    cubical: Cubical,
    spacing: float,
    mass: float,
    blocks: np.ndarray,
    seeds: MultiChain,
    n_states: int,
    max_iter: int,
    tol: float,
) -> tuple[Scalar, MultiChain, Scalar]:
    """The `n_states` lowest bound energies in each of `blocks` (`[n_blocks, 4]`, the signs of each block; energies `[n_states, n_blocks] Scalar+`), their orthonormal states (`[n_states, n_blocks] MultiChain`) and relative residuals (`[n_states, n_blocks] Scalar+`) are the lowest eigenpairs of the squared `hamiltonian` in each block, found from the block `seeds` (`[n_seeds] MultiChain`) by preconditioned LOBPCG whose every search direction is kept in its block. Within a block the states come in pairs, a state and its quarter turn `sa * state`."""
    weights = 1.0 / (numerical.lattice_wavenumbers_squared(cubical, spacing) + gap_share * mass ** 2)

    @jax.jit
    def squared(cells: Electron) -> Electron:
        return numerical.stacked(hamiltonian(hamiltonian(numerical.unstacked(cells, cubical))))

    @jax.jit
    def preconditioned(cells: Electron, signs: jax.Array) -> Electron:
        filtered = numerical.unstacked(numerical.lattice_filter(cells, cubical, weights), cubical)
        return numerical.stacked(block_part(filtered, cubical, signs))

    solved = [
        solvers.lobpcg(squared, lambda cells: preconditioned(cells, signs), numerical.stacked(seeds), n_states, max_iter, tol)
        for signs in jnp.asarray(blocks, dtype=ctx.dtype)
    ]
    squared_energies, cells, residuals = (stack(parts, axis=1) for parts in zip(*solved))
    return squared_energies.clip(0.0, None).square_root(), numerical.unstacked(cells, cubical), residuals


def time_link_step(hamiltonian: ChainMap, cubical: Cubical, well: MultiChain, step: float) -> Callable[[MultiChain], MultiChain]:
    """One leapfrog step of size `step` of an electron on the cells of `cubical` (`[...] MultiChain`, its moving half half a step on), compiled. Without the potential `well` the rate `-sa * (hamiltonian - well)` maps each half of the split `parity * (t * Electron * t.inverse())` into the other, and the well turns each cell in `sa` by half a step's energy on either side of each half's update, the two half links of the time link the half crosses."""
    split = ChainMap.parity(cubical.n_elements) * (mv.t * Electron * mv.t.inverse())
    half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * step)) * energy).exp())
    return jax.jit(exact_modes.time_link_stepped(-mv.sa * (hamiltonian - well), half_turns, split, step))


# --- readouts on the electron brought to the vertices ---------------------------------
def orbital_turning(electron: Colocated, cubical: Cubical, spacing: float, vertices: Position) -> Colocated:
    """The orbital angular momentum about the bond `L_x = -sa * (y * slope_z - z * slope_y)` applied to an electron at the `vertices` (`[...] Colocated+[V]`, `Position-[V]`); with the spin `axial_spin` it makes up `J_x = L_x + S_x`."""
    y, z = (jctx.include_from_algebra(plane & vertices) for plane in (smv.y, smv.z))   # Scalar+[V], Scalar+[V]
    slope_y = numerical.fourier_slope(electron, cubical, spacing, 1)          # [...] Colocated+[V]
    slope_z = numerical.fourier_slope(electron, cubical, spacing, 2)          # [...] Colocated+[V]
    return -(jmv.sa * (y * slope_z - z * slope_y))


def axial_momenta(copies: MultiChain, cubical: Cubical, spacing: float, vertices: Position) -> tuple[Scalar, Scalar]:
    """Within one level `J_x` takes the eigenvalues it has on the span of the level's orthonormal `copies` (`[n_copies] MultiChain`) brought to the `vertices` (`[n_copies] Scalar+`, ascending). The second readout is the mean over the copies of the square of its orbital part `L_x` (`[] Scalar+`), which is near 0 on a `sigma` level, near 1 on a `pi` level and near 4 on a `delta` level."""
    at_vertices = staggered.colocated(copies, cubical, space_axes, jmv.t)     # [n_copies] Colocated+[V]
    orbital = orbital_turning(at_vertices, cubical, spacing, vertices)        # [n_copies] Colocated+[V]
    values, _ = solvers.symmetric_eigh(solvers.inner_gram(at_vertices, orbital + axial_spin(at_vertices)))
    return ctx.include_from_algebra(values), ctx.include_from_algebra(solvers.batch_norms(orbital).squared().mean())


def bond_elongation(copies: MultiChain, centres: tuple[Position, ...]) -> Scalar:
    """The elongation of a level along the bond (`[] Scalar+`) is the mean of `x ** 2` over the mean of `y ** 2 + z ** 2` in the summed density of its `copies` (`[n_copies] MultiChain`), each cell read at its middle among `centres`."""
    densities = copies.map(lambda cells: (electron_duality(cells) & cells).select[0])   # [n_copies] Scalar+ on each grade
    along = MultiChain(*(ctx.include_from_algebra((smv.x & centre).squared()) for centre in centres))
    across = MultiChain(*(
        ctx.include_from_algebra((smv.y & centre).squared() + (smv.z & centre).squared()) for centre in centres
    ))
    return (densities * along).sites.sum().sum(axis=0) / (densities * across).sites.sum().sum(axis=0)


def cloverleaf_partner(circulating: MultiChain, level: MultiChain, centres: tuple[Position, ...]) -> MultiChain:
    """A quadrupole about the bond couples the state `circulating` (`MultiChain`) of a `|J_x| = 3/2` level to one state (`MultiChain`) of the `|J_x| = 1/2` level spanned by `level` (`[n_copies] MultiChain`); the two superposed stand as a four-lobe `2p pi` orbital."""
    # The weight `(z ** 2 - y ** 2) / (y ** 2 + z ** 2)` turns a wave going round the bond one way into the one going round the other way.
    y_squared = tuple((smv.y & centre).squared() for centre in centres)
    z_squared = tuple((smv.z & centre).squared() for centre in centres)
    quadrupole = MultiChain(*(
        ctx.include_from_algebra((z2 - y2) / (y2 + z2 + 1e-6)) for y2, z2 in zip(y_squared, z_squared)
    ))
    # The weighted state's share in the level is the partner that interferes with `circulating`.
    overlaps = (electron_duality(level) & (quadrupole * circulating)).select[0]   # [n_copies] Scalar+
    partner = level.map(lambda cells: (overlaps * cells).sum(axis=0))
    return partner / (electron_duality(partner) & partner).select[0].square_root()
