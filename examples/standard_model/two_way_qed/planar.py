"""This module models two charged relativistic electrons and their electromagnetic field on a
periodic planar cubical torus.

Each electron is modelled as a graded `MultiChain` of even elements of the internal algebra
`t- s+ a+` over the vertices, edges, and faces of a two-dimensional `Cubical` torus. Charge
turns electron states in the internal plane `sa`, so the edge vector potential enters the gauged
coboundary as per-edge phase rotors. Subtracting the metric adjugate builds the skew-adjoint
operator, and multiplying by `sa` minus the grade-parity mass term gives the symmetric electron
Hamiltonian whose variational derivative with respect to edge potential equals the exact discrete
Noether edge current.

The edge electric field and face magnetic field evolve under discrete Faraday and Ampère–Maxwell
equations driven by that exact Noether current. Because `d[1] * d[0] == 0`, the discrete Gauss
law tracks the anchor-lumped vertex charge density at every site, while total electron and photon
energy stays conserved across opposite-charge attraction, like-charge repulsion, and neutral drift.
"""

from __future__ import annotations

from collections.abc import Iterator

import jax
import numpy as np

from numga import Algebra, NumpyContext
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Spatial geometry on the two-dimensional torus, used for vertex places and framing.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal time-and-mass algebra `t-s+a+`: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Electron = ga.gatype.even()                                                   # Even+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# Positive-energy vertex electron at rest: `(-mv.tsa * at_rest * mv.s) == at_rest`.
at_rest = ((mv.scalar() + mv.ta) / np.sqrt(2)).cast(Electron)                 # [] Electron+

State = tuple[MultiChain, MultiChain, Scalar, Scalar]


# --- math -----------------------------------------------------------------------------
def electron_hamiltonian_and_current(
    cubical: Cubical,
    mass_op: ChainMap,
    spacing: float,
    charge: float,
    electron: MultiChain,
    potential: Scalar,
) -> tuple[MultiChain, Scalar]:
    """The Hamiltonian image and exact variational Noether edge current describe one electron
    coupled to the edge vector potential."""
    links = (charge * spacing * potential.batch() * mv.sa).exp()              # [E] Rotor+
    transport = links * Electron                                              # [E] Electron+ <- Electron+
    covariant = ChainMap.coboundary(cubical, transport)
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    hamiltonian_electron = (mv.sa * dirac - mass_op)(electron)
    edge_flux = ChainMap.coboundary_edge_pairing(cubical, electron_metric(electron), electron, transport).select[0]  # Scalar+[E]
    return hamiltonian_electron, (2.0 * charge / spacing) * edge_flux


def vertex_densities(cubical: Cubical, electron: MultiChain) -> Scalar:
    """The vertex densities lift vertex, edge, and face electron probability densities evenly onto vertices."""
    cell_densities = electron.map(lambda chain: (electron_metric(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]


def charge_density(
    cubical: Cubical,
    spacing: float,
    first: MultiChain,
    second: MultiChain,
    charges: np.ndarray,
) -> Scalar:
    """The anchor-lumped vertex charge density is conserved by the discrete Noether edge current."""
    anchor_gather = cubical.anchor.adjugate()
    first_anchor = anchor_gather(first.map(lambda chain: (electron_metric(chain) & chain).select[0]))[0]    # [n_cases] Scalar+[V]
    second_anchor = anchor_gather(second.map(lambda chain: (electron_metric(chain) & chain).select[0]))[0]  # [n_cases] Scalar+[V]
    return (charges[:, 0] * first_anchor + charges[:, 1] * second_anchor) / (spacing ** 2)


def initial_electric(cubical: Cubical, spacing: float, density: Scalar) -> Scalar:
    """The initial electrostatic edge field satisfies discrete Gauss's law for the zero-mean vertex
    charge density with vertex `0` held at zero."""
    V = cubical.n_vertices
    d0 = cubical.d[0]                                                         # Scalar+[E <- V]
    held = Sparse.selection(np.arange(1, V), V).adjugate() * Scalar           # (Scalar+ <- Scalar+)[V <- V_free]
    laplacian = Scalar.dual()((d0.adjugate() * Scalar)(d0 * Scalar))          # (Antiscalar- <- Scalar+)[V <- V]
    net_charge = (spacing ** 2) * (density - density.sites.sum() / V)         # [n_cases] Scalar+[V]
    level = held(held.adjugate()(laplacian(held)).solve(held.adjugate()(net_charge.dual())))   # [n_cases] Scalar+[V]
    return (-(d0 * level) / spacing).materialize(ctx)


def enclosed_charge(cubical: Cubical, spacing: float, electric: Scalar) -> Scalar:
    """The enclosed charge is the discrete vertex charge density read from the divergence of the edge electric field."""
    return -(cubical.d[0].adjugate() * electric) / spacing


def total_energy(
    cubical: Cubical,
    spacing: float,
    mass: float,
    charges: np.ndarray,
    state: State,
) -> Scalar:
    """The total energy sums the energies of both electrons and the electromagnetic field across all cases."""
    mass_op = ChainMap.parity(cubical.n_elements) * (mv.tsa * Electron * (mass * mv.s))
    d1 = cubical.d[1]                                                         # Scalar+[F <- E]

    def case_energy(case_state: State, case_charges: np.ndarray) -> Scalar:
        first, second, potential, electric = case_state
        first_h, _ = electron_hamiltonian_and_current(cubical, mass_op, spacing, case_charges[0], first, potential)
        second_h, _ = electron_hamiltonian_and_current(cubical, mass_op, spacing, case_charges[1], second, potential)
        electron_part = (electron_metric(first) & first_h).select[0] + (electron_metric(second) & second_h).select[0]
        magnetic = (d1 * potential) / spacing                                 # Scalar+[F]
        photon_part = 0.5 * (spacing ** 2) * (electric.squared().sites.sum() + magnetic.squared().sites.sum())
        return electron_part + photon_part

    return jax.vmap(case_energy, in_axes=(0, 0))(state, jax.numpy.asarray(charges))


def coupled_states(
    cubical: Cubical,
    spacing: float,
    mass: float,
    charges: np.ndarray,
    initial_state: State,
    step: float,
    n_substeps: int,
    n_frames: int,
) -> Iterator[State]:
    """Yields `n_frames` coupled electron and field states batched across all cases, advancing
    `n_substeps` symplectic Strang-split Yee leapfrog and unitary implicit midpoint steps between frames."""
    mass_op = ChainMap.parity(cubical.n_elements) * (mv.tsa * Electron * (mass * mv.s))
    d1 = cubical.d[1]                                                         # Scalar+[F <- E]
    d1_t = d1.adjugate()                                                      # Scalar+[E <- F]
    n_passes = 6

    def advance_electron(
        electron: MultiChain,
        charge: float,
        potential_half: Scalar,
    ) -> tuple[MultiChain, Scalar]:
        links = (charge * spacing * potential_half.batch() * mv.sa).exp()     # [E] Rotor+
        transport = links * Electron                                          # [E] Electron+ <- Electron+
        covariant = ChainMap.coboundary(cubical, transport)
        codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
        hamiltonian = mv.sa * ((covariant - codifferential) / spacing) - mass_op
        mid = electron + (0.5 * step) * (mv.sa * hamiltonian(electron))
        mid = jax.lax.fori_loop(
            0, n_passes - 1,
            lambda _, cur: electron + (0.5 * step) * (mv.sa * hamiltonian(cur)),
            mid,
        )
        next_electron = electron + step * (mv.sa * hamiltonian(mid))
        edge_flux = ChainMap.coboundary_edge_pairing(cubical, electron_metric(mid), mid, transport).select[0]  # Scalar+[E]
        return next_electron, (2.0 * charge / spacing) * edge_flux

    def advance_case(case_state: State, case_charges: np.ndarray) -> State:
        def body(cur: State, _) -> tuple[State, None]:
            first, second, potential, electric = cur
            potential_half = potential - (0.5 * step) * electric              # Scalar+[E]
            next_first, first_current = advance_electron(first, case_charges[0], potential_half)
            next_second, second_current = advance_electron(second, case_charges[1], potential_half)
            magnetic_half = (d1 * potential_half) / spacing                   # Scalar+[F]
            next_electric = electric + step * (d1_t * magnetic_half - (first_current + second_current)) / spacing  # Scalar+[E]
            next_potential = potential_half - (0.5 * step) * next_electric    # Scalar+[E]
            return (next_first, next_second, next_potential, next_electric), None

        return jax.lax.scan(body, case_state, None, length=n_substeps)[0]

    step_cases = jax.jit(jax.vmap(advance_case, in_axes=(0, 0)))
    charge_array = jax.numpy.asarray(charges)
    state = initial_state
    for frame in range(n_frames):
        yield state
        if frame < n_frames - 1:
            state = step_cases(state, charge_array)
