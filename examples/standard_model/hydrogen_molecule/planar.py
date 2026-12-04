"""This module models a covalent bond in the plane where two protons share one relativistic electron on a periodic cubical torus.

The electron is modelled as an even element of the internal algebra `t- s+ a+` carried on the vertices, edges, and faces of a two-dimensional periodic cubical torus. Subtracting the metric adjugate of the coboundary gives the skew-adjoint spatial operator `dirac`, multiplying by `sa` gives the symmetric kinetic Hamiltonian, and combining it with the grade-alternating internal rest mass `-grade_parity * (tsa * Electron * (mass * s))` and the electrostatic potential read at the middle of every cell produces a real symmetric Hamiltonian.

Proton charges are intrinsic vertex antiscalars (`Charge-[V]`), and their electrostatic potential is the extrinsic vertex scalar whose edge differences gathered back onto vertices enclose those charges, held at zero at one far corner. Pairing one proton's potential with the other proton's charge (`potential & charge`) gives their electrostatic repulsion, and adding that repulsion to the electron's bonding or antibonding energy gives the molecule's energy at each separation.

The solved states are grouped into levels by their energies alone, by single linkage at a stated gap. The states of one level differ slightly in energy, because each kind of cell reads the potential at its own middle.

The electron is stepped by the leapfrog of the lattice. It holds the field in the two halves that the temporal parity `t * Electron * t.inverse()` splits it into, the moving half half a step on, and updates each half from the other. The protons' potential turns each cell in place, so it enters as a rotor on each time link, split into two half links on either side of each update. The eigenvectors of the symmetric Hamiltonian are modes of that step only to the square of the time step, and the exact modes of the step are found from them, at a step scaled so that the level a run shows closes its turn in a whole number of steps.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import numpy as np

from examples.standard_model.hydrogen_molecule import numerical
from examples.util import exact_modes
from numga import Algebra
from numga.backend.jax import JaxContext
from numga.chains import ChainMap, MultiChain
from numga.sparse import Sparse
from numga.topology import Cubical

jax.config.update("jax_enable_x64", True)

# Planar geometry on the two-dimensional torus, used for vertex places and framing.
space = Algebra("x+y+")
smv = JaxContext(space, np.float32).multivector
SpacePoint = space.gatype.antivector()                                        # Antivector-

# Internal time-and-mass algebra `t-s+a+`: mass multiplies by `s`, charge turns in `sa`.
ga = Algebra("t-s+a+")
ctx = JaxContext(ga, np.float32)
mv = ctx.multivector
Scalar = ga.gatype.scalar()                                                   # Scalar+
Charge = Scalar.derive.dual                                                   # Antiscalar-
Electron = ga.gatype.even()                                                   # Even+

# Positive-definite metric pairing on even internal states: `(electron_metric(e) & e).select[0] == ||e||^2`.
electron_metric = (mv.t >> Electron).dual_inverse()                           # [] Electron- <- Electron+
electron_metric_inv = electron_metric.inverse()                               # [] Electron+ <- Electron-


# --- plumbing -------------------------------------------------------------------------
def levels(energies: Scalar, gap: float) -> list[np.ndarray]:
    """The states of each level as indices into `energies` (`[n_states] Scalar+`), the levels in ascending order of energy. Single linkage at `gap` starts a new level wherever two neighbouring energies lie more than `gap` apart, as `clusters` in `geometric_calculus/discrete/halide/block_solver.py` groups a solve. The highest level is left out, since a solve may have found only some of its states."""
    order = energies.argsort()                                                # [n_states]
    ascending = energies[order]                                               # [n_states] Scalar+
    breaks = np.flatnonzero((ascending[1:] - ascending[:-1]) > gap) + 1
    return np.split(order, breaks)[:-1]


def looping_step(step: float, turn: Scalar, n_steps: int) -> float:
    """The time step at which a turn of `turn` per step at the step `step` (`[] Scalar+`) closes in `n_steps` steps, the turn growing nearly in proportion to the step."""
    return float(step * (2 * np.pi / n_steps) / turn.to_array())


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
    cell_potential: MultiChain,
) -> ChainMap:
    """The real symmetric planar Hamiltonian (`ChainMap`) couples an electron of `mass` and `charge` to the electrostatic potential `cell_potential`, read at the middle of every cell of `cubical` (`Scalar+` on the cells of each grade)."""
    covariant = cubical.coboundary * Electron
    codifferential = electron_metric_inv(electron_metric(covariant).adjugate())
    dirac = (covariant - codifferential) / spacing
    grade_parity = ChainMap.parity(cubical.n_elements)
    return mv.sa * dirac - grade_parity * (mv.tsa * Electron * (mass * mv.s)) - charge * cell_potential


def bound_levels(
    hamiltonian: ChainMap,
    template: MultiChain,
    floor: Scalar,
    n_states: int,
) -> tuple[Scalar, MultiChain]:
    """Shift-invert diagonalization extracts the `n_states` bound energies nearest above `floor` (`[n_states] Scalar+`, ascending) and their orthonormal electron eigenstates (`[n_states] MultiChain`)."""
    return numerical.chain_eigsh(hamiltonian, template, n_states, floor)


def leapfrog_step(hamiltonian: ChainMap, well: MultiChain, split: ChainMap, electron: MultiChain, step: float) -> MultiChain:
    """One leapfrog step of size `step` of the electron on the cells (`MultiChain`, its moving half half a step on) under `hamiltonian`: the potential energy `well` (`Scalar+` on the cells of each grade) turns each cell by half a step of its energy on either side of each half's update, and the rest of `-sa * hamiltonian` carries each half of `split` into the other. Built inside a compiled function from arguments, one compilation serves every Hamiltonian of the same structure."""
    half_turns = well.map(lambda energy: ((mv.sa * (-0.5 * step)) * energy).exp())
    return exact_modes.time_link_stepped(-mv.sa * (hamiltonian - well), half_turns, split, step)(electron)


def leapfrog(hamiltonian: ChainMap, well: MultiChain, split: ChainMap) -> Callable[[MultiChain, float], MultiChain]:
    """One leapfrog step under `hamiltonian` as a map of the electron on the cells (`MultiChain`, its moving half half a step on) and the step's size, compiled once for every size: the potential energy `well` (`Scalar+` on the cells of each grade) turns each cell by half a step of its energy on either side of each half's update, and the rest of `-sa * hamiltonian` carries each half of `split` into the other."""
    return jax.jit(partial(leapfrog_step, hamiltonian, well, split))


def looping_modes(
    hamiltonian: ChainMap,
    well: MultiChain,
    split: ChainMap,
    block: MultiChain,
    energies: Scalar,
    middle: Scalar,
    n_steps: int,
    n_filter: int,
    n_rounds: int,
) -> list[tuple[Scalar, MultiChain, Scalar, float]]:
    """The exact modes of the leapfrog under `hamiltonian` nearest its eigenvectors `block` (`[k] MultiChain`, two whole levels either side of the energy `middle`, closed under `sa * state`) of `energies` (`[k] Scalar+`), for the level below `middle` at the step at which it closes its turn in `n_steps` steps, and for the level above it at the step at which that level does: for each level, the modes' energies (`[...] Scalar+`), the modes (`[...] MultiChain`), what one step leaves outside each mode's turning over the mode's size (`[...] Scalar+`), and the step. Both steps are scaled once from the step at which a state of energy `middle` would close its turn, by the turns of the exact modes found there. The whole block is solved at each of the three steps, warm from the modes found at the first, by `n_rounds` rounds of filtering with a rollout of `n_filter` steps and Rayleigh–Ritz (`exact_modes.step_modes`): the rollout cannot tell apart two levels that lie closer than about `2 * pi / (n_filter * step)`."""
    stepped = leapfrog(hamiltonian, well, split)
    # Over a short step a state turns by its energy times the step.
    step = looping_step(1.0, middle, n_steps)
    found, modes, _ = exact_modes.step_modes(block, energies, partial(stepped, step=step), split, mv.sa, step, n_filter, n_rounds)
    # A mode of energy `E` turns by `2 * arcsin(step * E / 2)` in each step.
    turns = 2 * (0.5 * step * found).arcsin()                                 # [k] Scalar+
    looping = []
    # The level below `middle`, then the level above it.
    for sense in (-1.0, 1.0):
        level_step = looping_step(step, turns[sense * (found - middle) > 0].mean(), n_steps)
        level_found, level_modes, residuals = exact_modes.step_modes(
            modes, found, partial(stepped, step=level_step), split, mv.sa, level_step, n_filter, n_rounds,
        )
        level = sense * (level_found - middle) > 0
        looping.append((level_found[level], level_modes.map(lambda chain: chain[level]), residuals[level], level_step))
    return looping
