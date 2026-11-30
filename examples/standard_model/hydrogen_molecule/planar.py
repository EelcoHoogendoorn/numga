"""This module models a covalent bond in the plane where two protons share one relativistic electron on a periodic cubical torus.

The electron is modelled as an even element of the internal algebra `t- s+ a+` carried on the vertices, edges, and faces of a two-dimensional periodic cubical torus. Subtracting the metric adjugate of the coboundary gives the skew-adjoint spatial operator `dirac`, multiplying by `sa` gives the symmetric kinetic Hamiltonian, and combining it with the grade-alternating internal rest mass `-grade_parity * (tsa * Electron * (mass * s))` and the electrostatic potential lifted onto vertices, edge midpoints, and face centres produces a real symmetric Hamiltonian.

Proton charges are intrinsic vertex antiscalars (`Charge-[V]`), and their electrostatic potential is the extrinsic vertex scalar whose edge differences gathered back onto vertices enclose those charges, held at zero at one far corner. Pairing one proton's potential with the other proton's charge (`potential & charge`) gives their electrostatic repulsion, and adding that repulsion to the electron's bonding or antibonding energy gives the molecule's energy at each separation.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.standard_model.hydrogen_molecule import numerical
from examples.util.integrators import evolve_strang_leapfrog
from numga import Algebra, NumpyContext
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

# Planar geometry on the two-dimensional torus, used for vertex places and framing.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal time-and-mass algebra `t-s+a+`: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Charge = Scalar.derive.dual                                                   # Antiscalar-
Electron = ga.gatype.even()                                                   # Even+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-
# Positive-energy vertex electron at rest: `(-mv.tsa * at_rest * mv.s) == at_rest`.
at_rest = ((mv.scalar() + mv.ta) / np.sqrt(2)).cast(Electron)                 # [] Electron+
# Two spin senses times four real internal components give eight real states per spatial level.
n_copies = 8


# --- math -----------------------------------------------------------------------------
def proton_potentials(cubical: Cubical, free: Sparse, charges: Charge) -> Scalar:
    """Electrostatic potentials (`[...] Scalar+[V]`) solve the vertex Poisson equation enclosing `charges` (`[...] Charge-[V]`) on `cubical`, held at zero at vertices excluded by `free`."""
    d0 = cubical.d[0]                                                         # Scalar+[E <- V]
    # A potential encloses, at each vertex, the sum of its differences along the incident edges.
    enclosed = Scalar.dual()((d0.adjugate() * d0) * Scalar)                   # (Charge- <- Scalar+)[V <- V]
    held = free * Scalar                                                      # (Scalar+ <- Scalar+)[V <- V_free]
    return held(held.adjugate()(enclosed(held)).solve(held.adjugate()(charges)))


def bond_hamiltonian(
    cubical: Cubical,
    spacing: float,
    mass: float,
    charge: float,
    potential: Scalar,
) -> ChainMap:
    """The real symmetric planar Hamiltonian (`ChainMap`) couples an electron of `mass` and `charge` to the vertex electrostatic `potential` lifted onto vertices, edge midpoints, and face centres of `cubical`."""
    covariant = cubical.coboundary * Electron
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    grade_parity = ChainMap.parity(cubical.n_elements)
    # Lift the vertex potential uniformly onto vertices, edge midpoints, and face centres.
    cell_potential = cubical.vertex_average(MultiChain(potential))
    well = ChainMap.diagonal(tuple((-charge * cell_potential[grade]) * Electron for grade in range(3)))
    return mv.sa * dirac - grade_parity * (mv.tsa * Electron * (mass * mv.s)) + well


def bound_levels(
    hamiltonian: ChainMap,
    template: MultiChain,
    floor: Scalar,
    n_levels: int,
) -> tuple[Scalar, MultiChain]:
    """Shift-invert diagonalization extracts the lowest `n_levels` bound energies (`[n_levels] Scalar+`) above `floor` and all `n_levels * n_copies` orthonormal electron eigenstates (`[n_levels * n_copies] MultiChain`)."""
    energies, states = numerical.chain_eigsh(hamiltonian, template, n_copies * n_levels, floor)
    return energies[::n_copies], states


def project_standing_orbital(level_states: MultiChain, vertex_seed: Electron) -> MultiChain:
    """Projecting the vertex trial `vertex_seed` (`Electron+[V]`) onto the degenerate multiplet `level_states` isolates one normalized standing eigenstate (`MultiChain`)."""
    shares = (electron_metric(level_states[0]) & vertex_seed).select[0].sites.sum()   # [n_copies] Scalar+
    projected = level_states.map(lambda chain: (shares * chain).sum(axis=0))
    norm = (electron_metric(projected) & projected).select[0].square_root()  # [] Scalar+
    return projected / norm


def orbital_states(
    hamiltonian: ChainMap,
    cell_potential: MultiChain,
    charge: float,
    orbitals: tuple[MultiChain, MultiChain],
    levels: Scalar,
    n_frames: int,
    n_substeps: int,
) -> Iterator[tuple[MultiChain, MultiChain]]:
    """Each yielded `(bonding, antibonding)` cochain pair advances one frame of real-time phase
    evolution under `hamiltonian` via explicit Strang-split staggered leapfrog, spanning one full
    phase turn of each orbital."""
    steps = 2.0 * np.pi * levels.inverse() / (n_frames * n_substeps)          # [2] Scalar+
    n_elements = tuple(len(chain.batch()) for chain in orbitals[0])
    split = ChainMap.parity(n_elements) * (mv.t * Electron * mv.t.inverse())
    well = ChainMap.diagonal(tuple((-charge * cell_potential[grade]) * Electron for grade in range(3)))
    free_rate = -mv.sa * (hamiltonian - well)
    rotors = tuple(
        cell_potential.map(lambda pot, h=steps[i]: (0.5 * h * charge * pot * mv.sa).exp())
        for i in range(2)
    )
    start_even = tuple(0.5 * (orbital + split(orbital)) for orbital in orbitals)
    start_odd = tuple(0.5 * (orbital - split(orbital)) for orbital in orbitals)

    def rates(pair: tuple[MultiChain, MultiChain]) -> tuple[MultiChain, MultiChain]:
        return steps[0] * free_rate(pair[0]), steps[1] * free_rate(pair[1])

    def turn(pair: tuple[MultiChain, MultiChain]) -> tuple[MultiChain, MultiChain]:
        return rotors[0] * pair[0], rotors[1] * pair[1]

    for cur_even, cur_odd in evolve_strang_leapfrog(
        start_even, start_odd, rates, rates, turn, 1.0, n_substeps, n_frames,
    ):
        yield cur_even[0] + cur_odd[0], cur_even[1] + cur_odd[1]


def vertex_densities(cubical: Cubical, electron: MultiChain) -> Scalar:
    """Averaging cell densities onto incident vertices collects the probability density of `electron` onto vertices (`[...] Scalar+[V]`)."""
    cell_densities = electron.map(lambda chain: (electron_metric(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]
