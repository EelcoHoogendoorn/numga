"""This module models a covalent bond in the plane where two protons share one relativistic electron on a periodic cubical torus.

The electron is modelled as an even-grade `Phase+` field (`1 + sa`) living across the vertices, edges, and faces of a periodic cubical torus in the internal charge-phase algebra `s+ a+`. Subtracting the metric adjugate of the coboundary gives a skew-adjoint spatial operator, and combining it with the grade-alternating rest mass and the electrostatic potential evaluated at vertices, edge midpoints, and face centres produces a real symmetric Hamiltonian.

Proton charges are intrinsic vertex antiscalars (`Charge-[V]`), and their electrostatic potential is the extrinsic vertex scalar whose edge differences gathered back onto vertices enclose those charges, held at zero at one far corner. Pairing one proton's potential with the other proton's charge (`potential & charge`) gives their electrostatic repulsion, and adding that repulsion to the electron's bonding or antibonding energy gives the molecule's energy at each separation.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from examples.particles.hydrogen_molecule import numerical
from examples.util.integrators import evolve_rk4
from numga import Algebra, NumpyContext
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

# Planar geometry on the two-dimensional torus, used for vertex places and framing.
space = Algebra("x+y+")
smv = NumpyContext(space).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal charge-phase algebra: electric charge turns electron states in `sa`.
ga = Algebra("s+a+")
ctx = NumpyContext(ga)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Charge = Scalar.derive.dual                                                   # Antiscalar-
Phase = (mv.scalar() + mv.sa).gatype                                          # Even+

# Positive-definite metric pairing on `Phase+` states: `(electron_duality(e) & e).select[0] == ||e||^2`.
electron_duality = Phase.dual()                                               # [] Even- <- Even+
electron_duality_inv = electron_duality.inverse()                             # [] Even+ <- Even-
# Two spin senses times two real phase partners `(u, sa * u)` give four real states per spatial level.
n_copies = 4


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
    covariant = cubical.coboundary * Phase
    codifferential = electron_duality_inv(electron_duality(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    grade_parity = ChainMap.parity(cubical.n_elements)
    # Lift the vertex potential uniformly onto vertices, edge midpoints, and face centres.
    cell_potential = cubical.vertex_average(MultiChain(potential))
    well = ChainMap.diagonal(tuple((-charge * cell_potential[grade]) * Phase for grade in range(3)))
    return mv.sa * dirac + mass * grade_parity + well


def bound_levels(
    hamiltonian: ChainMap,
    template: MultiChain,
    floor: Scalar,
    n_levels: int,
) -> tuple[Scalar, MultiChain]:
    """Shift-invert diagonalization extracts the lowest `n_levels` bound energies (`[n_levels] Scalar+`) above `floor` and all `n_levels * n_copies` orthonormal electron eigenstates (`[n_levels * n_copies] MultiChain`)."""
    energies, states = numerical.chain_eigsh(hamiltonian, template, n_copies * n_levels, floor)
    return energies[::n_copies], states


def project_standing_orbital(level_states: MultiChain, vertex_seed: Phase) -> MultiChain:
    """Projecting the vertex trial `vertex_seed` (`Phase+[V]`) onto the degenerate multiplet `level_states` isolates one normalized standing eigenstate (`MultiChain`)."""
    shares = (electron_duality(level_states[0]) & vertex_seed).select[0].sites.sum()   # [n_copies] Scalar+
    projected = level_states.map(lambda chain: (shares * chain).sum(axis=0))
    norm = (electron_duality(projected) & projected).select[0].square_root()  # [] Scalar+
    return projected / norm


def orbital_states(
    hamiltonian: ChainMap,
    orbitals: tuple[MultiChain, MultiChain],
    levels: Scalar,
    n_frames: int,
    n_substeps: int,
) -> Iterator[tuple[MultiChain, MultiChain]]:
    """Each yielded `(bonding, antibonding)` cochain pair advances one frame of real-time phase evolution under `hamiltonian`, spanning one full phase turn of each orbital."""
    steps = 2.0 * np.pi * levels.inverse() / (n_frames * n_substeps)          # [2] Scalar+

    def rates(pair: tuple[MultiChain, MultiChain]) -> tuple[MultiChain, MultiChain]:
        return (
            steps[0] * (mv.sa * hamiltonian(pair[0])),
            steps[1] * (mv.sa * hamiltonian(pair[1])),
        )

    return evolve_rk4(orbitals, rates, 1.0, n_substeps, n_frames)


def vertex_densities(cubical: Cubical, electron: MultiChain) -> Scalar:
    """Averaging cell densities onto incident vertices collects the probability density of `electron` onto vertices (`[...] Scalar+[V]`)."""
    cell_densities = electron.map(lambda chain: (electron_duality(chain) & chain).select[0])
    return cubical.vertex_average.adjugate()(cell_densities)[0]
