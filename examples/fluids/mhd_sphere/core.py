"""Incompressible magnetohydrodynamics on a sphere couples a scalar stream function and a scalar magnetic flux function in spacetime.

At a single instant, points on the unit sphere are spatial directions and fluid worldlines join time with tangent velocity. An incompressible surface flow and a source-free tangential magnetic field are represented by vertex stream and flux functions whose contours form streamlines and magnetic field lines. Meeting a scalar gradient with each triangle's area patch turns slope planes into tangent area-weighted flows, and pairing another gradient with that flow integrates their surface Jacobian over each triangle. In a perfect conductor, magnetic flux advects along fluid worldlines while resistivity diffuses flux by the electric current density, and an antisymmetric bracket couples vorticity advection with Lorentz tension.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from numga import Algebra, NumpyContext, dim
from numga.algebras import STA as ga
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Topology

mv = NumpyContext(ga, units=True).multivector
Scalar = ga.gatype.scalar()                                   # Scalar+
Antiscalar = ga.gatype.antiscalar()                           # Antiscalar-
# Spatial planes read coordinates on the sphere and represent triangle gradients.
Plane = ga.gatype.vector().derive.within(Algebra("x+y+z+"))   # Vector+
# Spatial directions represent sphere vertices, triangle edges, and tangent velocities.
Point = Plane.derive.dual                                     # Antivector-
# Joining two triangle edges forms an oriented surface patch.
Patch = ga.gatype.antibivector()                              # Antibivector-
diffusivity_dim = dim.length ** 2 / dim.time


class State(NamedTuple):
    """Vertex vorticity (`Scalar+[V], 1/time`) and Alfvén magnetic flux function (`Scalar+[V], length^2/time`)."""
    vorticity: Scalar                                         # Scalar+[V], 1/time
    flux: Scalar                                              # Scalar+[V], length^2/time


class Surface(NamedTuple):
    """Precomputed geometric and elliptic operators (`Patch-[F]` and sparse maps between `V` and `F`) act on vertex functions over a triangulated surface."""
    topology: Topology
    patches: Patch                                            # Patch-[F], length^2
    gradient: SparseExtensor                                  # (Plane+ <- Scalar+)[F <- V], 1/length
    velocity: SparseExtensor                                  # (Point- <- Scalar+)[F <- V], 1/length
    vertex_projection: SparseExtensor                         # Scalar+[V <- F], 1/length^2
    stiffness: SparseExtensor                                 # (Antiscalar- <- Scalar+)[V <- V]
    mass: SparseExtensor                                      # (Antiscalar- <- Scalar+)[V <- V], length^2
    pinned_stiffness: SparseExtensor                          # (Antiscalar- <- Scalar+)[V <- V]


# --- math -----------------------------------------------------------------------------
def surface(topology: Topology, vertices: Point) -> Surface:
    """Triangle patches, simplex gradients, tangent velocity maps, dual-cell projections, and Dirichlet stiffness operators assemble a `Surface` from `vertices` (`Point-[V], length`)."""
    V, E, F = topology.n_elements
    sides = topology.boundary[2, 1] * (topology.d[0] * vertices)                     # [3] Point-[F], length
    patches = (sides[0] & sides[1]) / 2                                              # Patch-[F], length^2
    areas = patches.antinorm()                                                       # Scalar+[F], length^2
    # Each corner's simplex gradient divides the opposite edge by twice the oriented triangle patch.
    gradients = (sides | patches.inverse()) / 2                                      # [3] Plane+[F], 1/length
    gradient = (spdiag(gradients * Scalar) * topology.incidence[2, 0]).sum(axis=0)   # (Plane+ <- Scalar+)[F <- V], 1/length
    velocity = (Plane ^ (patches / areas))(gradient)                                 # (Point- <- Scalar+)[F <- V], 1/length
    # Each vertex dual cell receives one third of each incident triangle's area and integral.
    corner_mean = topology.incidence[2, 0].mean(axis=0)                              # Scalar+[F <- V]
    dual_areas = corner_mean.adjugate() * areas                                      # Scalar+[V], length^2
    vertex_projection = spdiag(1 / dual_areas) * corner_mean.adjugate()              # Scalar+[V <- F], 1/length^2
    momentum = areas * Point.dual()                                                  # (Plane+ <- Point-)[F], length^2
    stiffness = velocity.adjugate()(momentum(velocity))                              # (Antiscalar- <- Scalar+)[V <- V]
    mass = spdiag(dual_areas * Scalar.dual())                                        # (Antiscalar- <- Scalar+)[V <- V], length^2
    # Pinning vertex zero removes the stream function's free additive constant without altering velocities.
    reference = mv.scalar((np.arange(V) == 0)[:, None]).field()                      # Scalar+[V]
    pinned_stiffness = stiffness + stiffness.diagonal() * reference                  # (Antiscalar- <- Scalar+)[V <- V]
    return Surface(topology, patches, gradient, velocity, vertex_projection, stiffness, mass, pinned_stiffness)


def bracket(surface: Surface, stream: Scalar, function: Scalar) -> Scalar:
    """Triangle-integrated pairing of `function`'s gradient with `stream`'s tangent flow projects onto dual cells as the vertex advection rate (`Scalar+[V]`)."""
    flows = surface.gradient(stream) ^ surface.patches                               # Point-[F]
    return -(surface.vertex_projection * (surface.gradient(function) & flows))       # Scalar+[V]


def laplacian(surface: Surface, function: Scalar) -> Scalar:
    """Solving the lumped dual-cell mass against Dirichlet stiffness evaluates the positive-definite negated surface Laplacian (`Scalar+[V]`)."""
    return surface.mass.solve(surface.stiffness(function))                           # Scalar+[V]


def stream_function(surface: Surface, vorticity: Scalar) -> Scalar:
    """Solving the pinned Dirichlet system recovers the zero-pinned vertex stream function (`Scalar+[V], length^2/time`) from `vorticity` (`Scalar+[V], 1/time`)."""
    return surface.pinned_stiffness.solve(surface.mass(vorticity))                   # Scalar+[V], length^2/time


def rate(surface: Surface, state: State, viscosity: Scalar, resistivity: Scalar) -> State:
    """Vorticity advection, Lorentz tension, frozen-in flux advection, and diffusive damping determine the time derivative (`State`) of `state` (`State`)."""
    vorticity, flux = state                                                          # Scalar+[V] (1/time), Scalar+[V] (length^2/time)
    stream = stream_function(surface, vorticity)                                     # Scalar+[V], length^2/time
    current = laplacian(surface, flux)                                               # Scalar+[V], 1/time
    # Fluid shear advects vorticity while bent magnetic field lines pull back through the flux-current bracket.
    vorticity_rate = (bracket(surface, stream, vorticity) - bracket(surface, flux, current)
                      - viscosity * laplacian(surface, vorticity))                   # Scalar+[V], 1/time^2
    # Vanishing pairing of the spacetime flux gradient along fluid worldlines sets ideal advection, slipped by current.
    flows = surface.gradient(stream) ^ surface.patches                               # Point-[F], length^3/time
    advection = -(surface.gradient(flux) & flows)                                    # Scalar+[F], length^4/time^2
    flux_rate = surface.vertex_projection * advection - resistivity * current        # Scalar+[V], length^2/time^2
    return State(vorticity_rate, flux_rate)


def evolution(surface: Surface, initial: State, viscosity: Scalar, resistivity: Scalar, dt: Scalar,
              n_steps: int) -> Iterator[State]:
    """Classical fourth-order Runge–Kutta integration yields `n_steps + 1` successive vorticity-flux states (`State`) starting from `initial`."""
    def advance(base: State, slope: State, step: Scalar) -> State:
        return State(base.vorticity + step * slope.vorticity, base.flux + step * slope.flux)

    state = initial
    yield state
    for _ in range(n_steps):
        first_rate = rate(surface, state, viscosity, resistivity)
        second_rate = rate(surface, advance(state, first_rate, dt / 2), viscosity, resistivity)
        third_rate = rate(surface, advance(state, second_rate, dt / 2), viscosity, resistivity)
        fourth_rate = rate(surface, advance(state, third_rate, dt), viscosity, resistivity)
        state = State(
            state.vorticity + (dt / 6) * (first_rate.vorticity + 2 * second_rate.vorticity + 2 * third_rate.vorticity + fourth_rate.vorticity),
            state.flux + (dt / 6) * (first_rate.flux + 2 * second_rate.flux + 2 * third_rate.flux + fourth_rate.flux),
        )
        yield state
