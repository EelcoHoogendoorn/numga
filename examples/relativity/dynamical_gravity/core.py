"""Dimension-agnostic local symplectic dynamical gravity in Lorentzian spacetime geometric algebra.

Spacetime is modelled in a Lorentzian real geometric algebra (`x+ y+ t-` in 2+1D, `x+ y+ z+ t-` in 3+1D,
`x+ y+ z+ w+ t-` in 4+1D, or higher) instantiated via `examples.instantiate`. Spacetime displacements are
represented as intrinsic antivectors (`Antivector-`), spacetime gradients and coordinate planes as extrinsic
vectors (`Vector+`), and the curved spacetime metric as a symmetric duality map (`Vector+ <- Antivector-`)
formed by pulling the algebra's Lorentzian dual `coframe.dual_inverse()` (`t * t == -1`) back through the
slice `coframe` (`Antivector- <- Antivector-`) combining the symmetric spatial frame and clock-rate `lapse`
along `time_direction`.

Treating `coframe` as a vector-valued gravitational potential (`coframe.adjugate()`) places gravity on the
same first-order footing as electromagnetism. Spatial fields live on the vertices of a periodic `Cubical`
topology (`shapes.cubical_torus`), where the coboundary `d0 = topology.d[0]` and edge incidences build sparse
forward, backward, and centered gradient maps (`Vector+[V <- V]`) identically in every spatial dimension.
Wedging those sparse gradient maps with `coframe.adjugate()` forms `field`, which determines the torsion-free
Levi-Civita `connection` (`Bivector+ <- Antivector-`) algebraically in one line and reduces gravitational
curvature energy to a two-term quadratic contraction over `connection` with automatic clock-rate gradient
coupling. Pairing one spacetime `harmonic_momentum = (lapse * lapse_momentum) * t + shift_momentum` against
`inverse_metric` yields opposite kinetic signs for clock rate and coordinate shift directly from `t * t == -1`,
and the non-separable canonical state advances via the local fixed-point implicit symplectic midpoint rule.

This module is the clean, topology-native didactic prototype. For high-resolution 3+1D gravitating chiral
Skyrmion binaries (deuteron fusion and baryon–antibaryon annihilation with curved ray tracing), the companion
optimized WebGPU implementation lives side by side in `skyrme_gpu.py` (`scenarios.py --skyrme-gpu`).
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from typing import NamedTuple

import jax
import numpy as np
from scipy.integrate import solve_ivp

from examples.util import shapes
from numga import Algebra, stack
from numga.backend.context import Context
from numga.backend.jax import derivative
from numga.sparse import SparseExtensor, spdiag
from numga.topology import Cubical

# Supplied by `examples.instantiate` (or set explicitly before import for custom dtypes).
ga: Algebra
ctx: Context
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                     # Scalar+
Vector = ga.gatype.vector()                                                     # Vector+
Antivector = ga.gatype.antivector()                                             # Antivector-
Coframe = ga.gatype((Antivector, Antivector))
Metric = ga.gatype((Vector, Antivector))
InverseMetric = ga.gatype((Antivector, Vector))

space_names = tuple(name for name in ga.basis_names if name != "t")
dimension = len(space_names)
dewitt_trace_coeff = 1.0 / (dimension - 1)
unit_scalar = mv.scalar(np.array([1.0], dtype=ctx.dtype))                       # [] Scalar+
zero_scalar = mv.scalar(np.array([0.0], dtype=ctx.dtype))                       # [] Scalar+
basis_planes = stack([getattr(mv, name) for name in space_names])               # [dimension] Vector+
basis_directions = basis_planes.dual()                                          # [dimension] Antivector-
t = mv.t                                                                        # [] Vector+
time_direction = -mv.t.dual()                                                   # [] Antivector-
space_identity = (basis_planes * (Vector & basis_directions)).sum(axis=0)       # [] Vector+ <- Vector+
space_direction_identity = (basis_directions * (basis_planes & Antivector)).sum(axis=0)   # [] Antivector- <- Antivector-


class TorusLattice(NamedTuple):
    """Periodic `Cubical` topology with vertex positions, unwrapped edge steps, reciprocal edge planes,
    cell volume, and sparse forward, backward, centered, directional, and Laplacian operators."""

    topology: Cubical
    positions: Antivector                                                       # Antivector-[V]
    edge_steps: Antivector                                                      # Antivector-[E]
    edge_planes: Vector                                                         # Vector+[E]
    cell_volume: float
    grad_forward: SparseExtensor                                                # Vector+[V <- V]
    grad_backward: SparseExtensor                                               # Vector+[V <- V]
    grad_centered: SparseExtensor                                               # Vector+[V <- V]
    directional: SparseExtensor                                                 # (Scalar+ <- Antivector-)[V <- V]
    laplacian: SparseExtensor                                                   # Scalar+[V <- V]


class GravityState(NamedTuple):
    """Canonical Generalized Harmonic spacetime vertex fields paired with optional real scalar matter fields."""

    coframe_steps: Antivector                                                   # [dimension] Antivector-[V]
    coframe_momentum: Vector                                                    # [dimension] Vector+[V]
    lapse: Scalar                                                               # Scalar+[V]
    lapse_momentum: Scalar                                                      # Scalar+[V]
    shift: Antivector                                                           # Antivector-[V]
    shift_momentum: Vector                                                      # Vector+[V]
    matter_field: Scalar | None                                                 # [n_components] Scalar+[V]
    matter_momentum: Scalar | None                                              # [n_components] Scalar+[V]


class GravityDiagnostics(NamedTuple):
    """Pure-GA observables read from a `GravityState` outside the stepping loop."""

    hamiltonian: Scalar                                                         # [] Scalar+
    volume: Scalar                                                              # Scalar+[V]
    lapse: Scalar                                                               # Scalar+[V]
    optical_metric: InverseMetric                                               # [V] Antivector- <- Vector+
    hamiltonian_constraint: Scalar                                              # Scalar+[V]
    harmonic_residual: Scalar                                                   # Scalar+[V]
    energy_density: Scalar | None                                               # Scalar+[V]
    species_density: Scalar | None                                              # [n_species] Scalar+[V]


class BosonStarProfile(NamedTuple):
    """Spherical 3+1D Colpi–Shapiro–Wasserman boson star radial equilibrium."""

    r: np.ndarray                                                               # [n_radii]
    u: np.ndarray                                                               # [n_radii]
    a: np.ndarray                                                               # [n_radii]
    nu: np.ndarray                                                              # [n_radii]
    mass: float
    quartic: float
    omega: float
    mass_adm: float
    r_half: float
    u0: float


# --- math -----------------------------------------------------------------------------
def torus_lattice(
    shape: tuple[int, ...],
    lengths: tuple[float, ...],
    active_planes: Vector,
) -> TorusLattice:
    """Origin-centred periodic `Cubical` torus over `shape` and `lengths` embedded along `active_planes`
    (`[len(shape)] Vector+`), with its sparse `Vector+[V <- V]` difference and gradient operators."""
    topology, coordinates, steps, _ = shapes.cubical_torus(shape, lengths)
    positions = (active_planes * coordinates).sum(axis=-1).dual().field()       # Antivector-[V]
    edge_steps = (active_planes * steps).sum(axis=-1).dual().field()            # Antivector-[E]
    # Reciprocal edge planes satisfy `edge_planes & edge_steps == 1` in every spacetime dimension.
    edge_duals = edge_steps.dual_inverse()                                      # Vector+[E]
    edge_planes = edge_duals / (edge_duals & edge_steps)                        # Vector+[E]
    d0 = topology.d[0]                                                          # Scalar+[E <- V]
    tail_op, head_op = topology.incidence[1, 0]                                 # Scalar+[E <- V], Scalar+[E <- V]
    grad_forward = tail_op.adjugate() * spdiag(edge_planes) * d0                # Vector+[V <- V]
    grad_backward = head_op.adjugate() * spdiag(edge_planes) * d0               # Vector+[V <- V]
    grad_centered = 0.5 * (grad_forward + grad_backward)                        # Vector+[V <- V]
    directional = grad_centered & Antivector                                    # (Scalar+ <- Antivector-)[V <- V]
    laplacian = d0.adjugate() * d0                                              # Scalar+[V <- V]
    spacings = np.asarray(lengths, dtype=float) / np.asarray(shape, dtype=float)
    cell_volume = float(np.prod(spacings))
    return TorusLattice(
        topology, positions, edge_steps, edge_planes, cell_volume,
        grad_forward, grad_backward, grad_centered, directional, laplacian,
    )


def coframe_map(coframe_steps: Antivector, lapse: Scalar) -> Coframe:
    """Symmetric Lorentzian spacetime slice coframe `[V] Antivector- <- Antivector-` combining spatial
    `coframe_steps` (`[dimension] Antivector-[V]`) with clock rate `lapse` (`Scalar+[V]`)."""
    raw_space = (coframe_steps.batch() * (basis_planes[:, None] & Antivector)).sum(axis=0)
    # Symmetrizing the spatial block relative to the local Lorentzian dual removes redundant spatial rotations.
    sym_space = 0.5 * (raw_space + raw_space.adjugate()(Antivector.dual_inverse()).dual())
    return sym_space + (lapse.batch() * time_direction) * (t & Antivector)


def spacetime_metric(coframe: Coframe, lapse: Scalar) -> tuple[Scalar, Scalar, Metric, InverseMetric]:
    """Spatial volume (`[V] Scalar+`), spacetime volume `lapse * volume`, Lorentzian metric
    (`[V] Vector+ <- Antivector-`), and inverse (`[V] Antivector- <- Vector+`) pulled back from
    `coframe.dual_inverse()`."""
    lapse_b = lapse.batch()                                                     # [V] Scalar+
    spacetime_volume = coframe.det().clip(1e-6, 1e6)                            # [V] Scalar+
    volume = (spacetime_volume / lapse_b).clip(1e-6, 1e6)                       # [V] Scalar+
    metric = coframe.adjugate()(coframe.dual_inverse())                         # [V] Vector+ <- Antivector-
    return volume, spacetime_volume, metric, metric.inverse()


def curvature_density(
    coframe: Coframe,
    metric: Metric,
    inverse_metric: InverseMetric,
    spacetime_volume: Scalar,
    grad_op: SparseExtensor,
) -> Scalar:
    """Two-term quadratic Levi-Civita connection curvature energy density (`[V] Scalar+`) in any
    Lorentzian dimension; the lapse-gradient coupling enters `field` automatically through `coframe`."""
    # Spatial exterior difference of the coframe one-forms determines `field` and Levi-Civita `connection`.
    field = (grad_op ^ coframe.adjugate().field()).batch()(coframe.inverse().adjugate())        # [V] Bivector+ <- Vector+
    lowered_field = field(metric(Antivector))                                                   # [V] Bivector+ <- Antivector-
    connection = 0.5 * (lowered_field + (Vector ^ (lowered_field & Antivector)).trace(..., ..., Antivector))  # [V] Bivector+ <- Antivector-
    connection_step = inverse_metric(connection & Antivector)                                   # [V] Antivector- <- (Antivector-, Antivector-)
    connection_trace = connection_step.trace(..., Antivector)                                   # [V] Scalar+ <- Antivector-
    raised_connection = connection_step(Antivector, inverse_metric(Vector))                     # [V] Antivector- <- (Antivector-, Vector+)
    return -0.5 * spacetime_volume * (
        (connection_trace(inverse_metric) * connection_trace).trace()
        + connection_step(Antivector, raised_connection).trace(Antivector, ..., Vector).trace()
    )


def scalar_matter_density(
    lattice: TorusLattice,
    matter_field: Scalar,
    matter_momentum: Scalar,
    inverse_metric: InverseMetric,
    volume: Scalar,
    lapse: Scalar,
    shift: Antivector,
    mass: float,
    quartic: float,
) -> Scalar:
    """Minimally coupled real multi-component scalar Hamiltonian density (`[V] Scalar+`) with shared
    quartic self-interaction."""
    inv_volume = volume.inverse()                                               # [V] Scalar+
    kinetic = 0.5 * (lapse * inv_volume) * matter_momentum.batch().squared().sum(axis=0)  # [V] Scalar+

    # Compact parity-symmetric forward and backward gradient energy paired through `inverse_metric`.
    df_fwd = (lattice.grad_forward * matter_field).batch()                      # [n_components, V] Vector+
    df_bwd = (lattice.grad_backward * matter_field).batch()                     # [n_components, V] Vector+
    df_cent = 0.5 * (df_fwd + df_bwd)                                           # [n_components, V] Vector+
    gradient_energy = 0.25 * (lapse * volume) * (
        (df_fwd & inverse_metric[None](df_fwd)).sum(axis=0)
        + (df_bwd & inverse_metric[None](df_bwd)).sum(axis=0)
    )                                                                           # [V] Scalar+

    norm_sq = matter_field.batch().squared().sum(axis=0)                        # [V] Scalar+
    potential = (lapse * volume) * (
        0.5 * (mass ** 2) * norm_sq + 0.25 * quartic * (mass ** 2) * norm_sq.squared()
    )                                                                           # [V] Scalar+
    advection = (matter_momentum.batch() * (df_cent & shift.batch()[None])).sum(axis=0)   # [V] Scalar+
    return kinetic + gradient_energy + potential + advection


def hamiltonian_density(
    lattice: TorusLattice,
    state: GravityState,
    mass: float,
    quartic: float,
    torus_balance: Scalar,
    include_harmonic: bool,
) -> Scalar:
    """Pointwise canonical Generalized Harmonic gravity plus optional scalar matter density (`Scalar+[V]`)."""
    lapse_field = state.lapse.clip(1e-6, 1e6)                                   # Scalar+[V]
    lapse = lapse_field.batch()                                                 # [V] Scalar+
    coframe = coframe_map(state.coframe_steps, lapse_field)                     # [V] Antivector- <- Antivector-
    coframe_adj = coframe.adjugate()                                            # [V] Vector+ <- Vector+
    coframe_inv_adj = coframe.inverse().adjugate()                              # [V] Vector+ <- Vector+
    volume, spacetime_volume, metric, inverse_metric = spacetime_metric(coframe, lapse_field)
    inv_volume = volume.inverse()                                               # [V] Scalar+

    # Assemble spatial canonical momentum map (`Vector+ <- Vector+`) using extrinsic-first pairing in every dimension.
    momentum_map = (state.coframe_momentum.batch() * (Vector & basis_directions[:, None])).sum(axis=0)
    frame_momentum = momentum_map(coframe_adj)                                  # [V] Vector+ <- Vector+
    sym_momentum = 0.5 * (frame_momentum + frame_momentum.adjugate()(Vector.dual()).dual_inverse())
    shifted_momentum = (
        sym_momentum + (lapse * state.lapse_momentum.batch()) * space_identity
        if include_harmonic else sym_momentum
    )                                                                           # [V] Vector+ <- Vector+
    kinetic_metric = 0.5 * (lapse * inv_volume) * (
        shifted_momentum(shifted_momentum).trace()
        - dewitt_trace_coeff * shifted_momentum.trace().squared()
    )                                                                           # [V] Scalar+

    # Parity-symmetric compact forward and backward quadratic Levi-Civita connection curvature density.
    curvature = 0.5 * (
        curvature_density(coframe, metric, inverse_metric, spacetime_volume, lattice.grad_forward)
        + curvature_density(coframe, metric, inverse_metric, spacetime_volume, lattice.grad_backward)
    )                                                                           # [V] Scalar+

    # Lie advection of the spatial coframe along `shift` (`shifted_momentum` annihilates the time column).
    shift = state.shift.batch()                                                 # [V] Antivector-
    shift_gradient = (lattice.directional * state.shift).batch()                # [V] Antivector- <- Antivector-
    lie_coframe = (lattice.directional * coframe.field()).batch()(shift, Antivector) + coframe(shift_gradient)
    adv_coframe = shifted_momentum(lie_coframe.adjugate()(coframe_inv_adj)).trace()  # [V] Scalar+

    total = kinetic_metric + curvature + adv_coframe - torus_balance * lapse    # [V] Scalar+

    if state.matter_field is not None and state.matter_momentum is not None:
        total = total + scalar_matter_density(
            lattice, state.matter_field, state.matter_momentum, inverse_metric, volume,
            lapse, state.shift, mass, quartic,
        )

    if include_harmonic:
        # One spacetime harmonic momentum paired through Lorentzian `inverse_metric` gives opposite signs from `t^2 == -1`.
        harmonic_momentum = (lapse * state.lapse_momentum.batch()) * t + state.shift_momentum.batch()  # [V] Vector+
        kinetic_harmonic = -(lapse ** 3 * inv_volume) * (
            harmonic_momentum & inverse_metric(harmonic_momentum)
        )                                                                       # [V] Scalar+

        lapse_flux = ((volume / lapse) * shift).field()                         # Antivector-[V]
        adv_lapse = -(lapse ** 2 * state.lapse_momentum.batch() * inv_volume) * (
            lattice.grad_centered & lapse_flux
        ).batch()                                                               # [V] Scalar+

        flux_metric = (spacetime_volume * inverse_metric).field()               # (Antivector- <- Vector+)[V]
        d0 = lattice.topology.d[0]                                              # Scalar+[E <- V]
        tail_op, head_op = lattice.topology.incidence[1, 0]                     # Scalar+[E <- V], Scalar+[E <- V]
        edge_flux = (d0 * flux_metric)(lattice.edge_planes)                     # Antivector-[E]
        div_fwd = (tail_op.adjugate() * edge_flux).batch()                      # [V] Antivector-
        div_bwd = (head_op.adjugate() * edge_flux).batch()                      # [V] Antivector-
        div_flux = 0.5 * (div_fwd + div_bwd)                                    # [V] Antivector-
        adv_shift = state.shift_momentum.batch() & (shift_gradient(shift) - (lapse * inv_volume) * div_flux)

        # Conservative De Donder Nyquist pairing completing `0.5 * (H_GH(D_+) + H_GH(D_-))`.
        div_diff = div_fwd - div_bwd                                            # [V] Antivector-
        nyquist = (0.0625 / spacetime_volume) * (metric(div_diff) & div_diff)   # [V] Scalar+
        total = total + kinetic_harmonic + adv_lapse + adv_shift + nyquist

    return total.field()


def total_hamiltonian(
    lattice: TorusLattice,
    state: GravityState,
    mass: float,
    quartic: float,
    torus_balance: Scalar,
    include_harmonic: bool,
) -> Scalar:
    """Integrated scalar Hamiltonian `[] Scalar+` over the periodic `Cubical` lattice."""
    density = hamiltonian_density(lattice, state, mass, quartic, torus_balance, include_harmonic)
    return density.sites.sum() * lattice.cell_volume


def torus_zero_mode(
    lattice: TorusLattice,
    state: GravityState,
    mass: float,
    quartic: float,
) -> Scalar:
    """Constant spatial average of the unmodified Hamiltonian constraint balancing `k = 0` lapse drift."""
    dh_dlapse = derivative(
        lambda lap: total_hamiltonian(
            lattice, state._replace(lapse=lap), mass, quartic, zero_scalar, False,
        )
    )(state.lapse)
    return (dh_dlapse.batch()(unit_scalar) / lattice.cell_volume).mean()


def carry_typed(state: GravityState) -> GravityState:
    """Canonical state with every vertex field widened to its full layout for a JAX `lax.scan` carry."""
    return GravityState(
        state.coframe_steps.batch().retyped(Antivector).field(),
        state.coframe_momentum.batch().retyped(Vector).field(),
        state.lapse.batch().retyped(Scalar).field(),
        state.lapse_momentum.batch().retyped(Scalar).field(),
        state.shift.batch().retyped(Antivector).field(),
        state.shift_momentum.batch().retyped(Vector).field(),
        state.matter_field.batch().retyped(Scalar).field() if state.matter_field is not None else None,
        state.matter_momentum.batch().retyped(Scalar).field() if state.matter_momentum is not None else None,
    )


def sixth_order_filter(lattice: TorusLattice, field):
    """Sixth-order grid-scale hyper-diffusion from three applications of the combinatorial Laplacian `d0^T d0`."""
    lap = lattice.laplacian                                                     # Scalar+[V <- V]
    step_scale = lattice.cell_volume ** (1.0 / lattice.topology.n_dim)
    scale = 64.0 * step_scale * (lattice.topology.n_dim ** 2)
    return (lap * (lap * (lap * field))) / scale


def compiled_stepper(
    lattice: TorusLattice,
    time_step: float,
    stride: int,
    n_fixed_point: int,
    mass: float,
    quartic: float,
    has_matter: bool,
    use_sponge: bool,
    eps_ko: float,
    eps_ko_matter: float,
    kappa_gh: float,
):
    """Compiles the local fixed-point implicit symplectic midpoint stepper under `jax.jit`."""
    cell_vol = lattice.cell_volume

    def rates(
        state: GravityState,
        torus_balance: Scalar,
        sponge_sigma: Scalar | None,
        coframe_ref: Antivector | None,
        lapse_ref: Scalar | None,
    ) -> GravityState:
        if has_matter:
            active = (
                state.coframe_steps, state.coframe_momentum,
                state.lapse, state.lapse_momentum,
                state.shift, state.shift_momentum,
                state.matter_field, state.matter_momentum,
            )

            def energy(leaves):
                return total_hamiltonian(
                    lattice, GravityState(*leaves), mass, quartic, torus_balance, True,
                )

            grads = derivative(energy)(active)
            d_matter_field = (grads[7].batch()(unit_scalar) / cell_vol).field()
            d_matter_mom = (-grads[6].batch()(unit_scalar) / cell_vol).field()
        else:
            active = (
                state.coframe_steps, state.coframe_momentum,
                state.lapse, state.lapse_momentum,
                state.shift, state.shift_momentum,
            )

            def energy(leaves):
                return total_hamiltonian(
                    lattice, GravityState(*leaves, None, None), mass, quartic, torus_balance, True,
                )

            grads = derivative(energy)(active)
            d_matter_field, d_matter_mom = None, None

        # Complementary derivatives map directly into each canonical partner's space.
        d_coframe = ((grads[1].batch()[..., None](basis_planes) * basis_directions).sum(axis=-1) / cell_vol).field()
        d_coframe_mom = (-(grads[0].batch()[..., None](basis_directions) * basis_planes).sum(axis=-1) / cell_vol).field()
        d_lapse = (grads[3].batch()(unit_scalar) / cell_vol).field()
        d_lapse_mom = (-grads[2].batch()(unit_scalar) / cell_vol).field()
        d_shift = ((grads[5].batch()[..., None](basis_planes) * basis_directions).sum(axis=-1) / cell_vol).field()
        d_shift_mom = (-(grads[4].batch()[..., None](basis_directions) * basis_planes).sum(axis=-1) / cell_vol).field()

        if kappa_gh != 0.0:
            d_lapse_mom = d_lapse_mom - kappa_gh * state.lapse_momentum
            d_shift_mom = d_shift_mom - kappa_gh * state.shift_momentum

        if use_sponge and sponge_sigma is not None and coframe_ref is not None and lapse_ref is not None:
            d_coframe = d_coframe - sponge_sigma * (state.coframe_steps - coframe_ref)
            d_coframe_mom = d_coframe_mom - sponge_sigma * state.coframe_momentum
            d_lapse = d_lapse - sponge_sigma * (state.lapse - lapse_ref)
            d_lapse_mom = d_lapse_mom - sponge_sigma * state.lapse_momentum
            d_shift = d_shift - sponge_sigma * state.shift
            d_shift_mom = d_shift_mom - sponge_sigma * state.shift_momentum
            if has_matter and d_matter_field is not None and d_matter_mom is not None:
                d_matter_field = d_matter_field - sponge_sigma * state.matter_field
                d_matter_mom = d_matter_mom - sponge_sigma * state.matter_momentum

        return carry_typed(GravityState(
            d_coframe, d_coframe_mom, d_lapse, d_lapse_mom, d_shift, d_shift_mom,
            d_matter_field, d_matter_mom,
        ))

    def one_step(
        state: GravityState,
        torus_balance: Scalar,
        sponge_sigma: Scalar | None,
        coframe_ref: Antivector | None,
        lapse_ref: Scalar | None,
    ) -> GravityState:
        half_dt = 0.5 * time_step

        def fp_pass(midpoint: GravityState, _):
            rate = rates(midpoint, torus_balance, sponge_sigma, coframe_ref, lapse_ref)
            updated = GravityState(
                state.coframe_steps + half_dt * rate.coframe_steps,
                state.coframe_momentum + half_dt * rate.coframe_momentum,
                state.lapse + half_dt * rate.lapse,
                state.lapse_momentum + half_dt * rate.lapse_momentum,
                state.shift + half_dt * rate.shift,
                state.shift_momentum + half_dt * rate.shift_momentum,
                state.matter_field + half_dt * rate.matter_field if has_matter else None,
                state.matter_momentum + half_dt * rate.matter_momentum if has_matter else None,
            )
            return carry_typed(updated), None

        mid, _ = jax.lax.scan(fp_pass, carry_typed(state), None, length=n_fixed_point)
        nxt_state = carry_typed(GravityState(
            2.0 * mid.coframe_steps - state.coframe_steps,
            2.0 * mid.coframe_momentum - state.coframe_momentum,
            2.0 * mid.lapse - state.lapse,
            2.0 * mid.lapse_momentum - state.lapse_momentum,
            2.0 * mid.shift - state.shift,
            2.0 * mid.shift_momentum - state.shift_momentum,
            2.0 * mid.matter_field - state.matter_field if has_matter else None,
            2.0 * mid.matter_momentum - state.matter_momentum if has_matter else None,
        ))
        if eps_ko > 0.0 or (has_matter and eps_ko_matter > 0.0):
            coeff = time_step * eps_ko
            c_mat = time_step * eps_ko_matter
            nxt_state = carry_typed(GravityState(
                nxt_state.coframe_steps - coeff * sixth_order_filter(lattice, nxt_state.coframe_steps) if eps_ko > 0.0 else nxt_state.coframe_steps,
                nxt_state.coframe_momentum - coeff * sixth_order_filter(lattice, nxt_state.coframe_momentum) if eps_ko > 0.0 else nxt_state.coframe_momentum,
                nxt_state.lapse - coeff * sixth_order_filter(lattice, nxt_state.lapse) if eps_ko > 0.0 else nxt_state.lapse,
                nxt_state.lapse_momentum - coeff * sixth_order_filter(lattice, nxt_state.lapse_momentum) if eps_ko > 0.0 else nxt_state.lapse_momentum,
                nxt_state.shift - coeff * sixth_order_filter(lattice, nxt_state.shift) if eps_ko > 0.0 else nxt_state.shift,
                nxt_state.shift_momentum - coeff * sixth_order_filter(lattice, nxt_state.shift_momentum) if eps_ko > 0.0 else nxt_state.shift_momentum,
                (
                    nxt_state.matter_field - c_mat * sixth_order_filter(lattice, nxt_state.matter_field)
                    if (has_matter and eps_ko_matter > 0.0) else nxt_state.matter_field
                ),
                (
                    nxt_state.matter_momentum - c_mat * sixth_order_filter(lattice, nxt_state.matter_momentum)
                    if (has_matter and eps_ko_matter > 0.0) else nxt_state.matter_momentum
                ),
            ))
        return nxt_state

    if use_sponge:
        @jax.jit
        def advance(
            state: GravityState,
            torus_balance: Scalar,
            sponge_sigma: Scalar,
            coframe_ref: Antivector,
            lapse_ref: Scalar,
        ) -> GravityState:
            return jax.lax.scan(
                lambda cur, _: (one_step(cur, torus_balance, sponge_sigma, coframe_ref, lapse_ref), None),
                carry_typed(state), None, length=stride,
            )[0]
    else:
        @jax.jit
        def advance(state: GravityState, torus_balance: Scalar) -> GravityState:
            return jax.lax.scan(
                lambda cur, _: (one_step(cur, torus_balance, None, None, None), None),
                carry_typed(state), None, length=stride,
            )[0]

    return advance


def evolve(
    lattice: TorusLattice,
    initial_state: GravityState,
    time_step: float,
    stride: int,
    n_frames: int,
    n_fixed_point: int,
    mass: float,
    quartic: float,
    torus_balance: Scalar,
    sponge_data: tuple[Scalar, Antivector, Scalar] | None,
    eps_ko: float,
    eps_ko_matter: float,
    kappa_gh: float,
) -> Iterator[GravityState]:
    """Yields `n_frames` states stepped by the local fixed-point implicit symplectic midpoint integrator."""
    has_matter = initial_state.matter_field is not None
    use_sponge = sponge_data is not None
    advance = compiled_stepper(
        lattice, time_step, stride, n_fixed_point, mass, quartic,
        has_matter, use_sponge, eps_ko, eps_ko_matter, kappa_gh,
    )
    state = carry_typed(initial_state)
    yield state
    for _ in range(n_frames - 1):
        if use_sponge and sponge_data is not None:
            sponge_sigma, coframe_ref, lapse_ref = sponge_data
            state = advance(state, torus_balance, sponge_sigma, coframe_ref, lapse_ref)
        else:
            state = advance(state, torus_balance)
        yield state


def diagnostics(
    lattice: TorusLattice,
    state: GravityState,
    mass: float,
    quartic: float,
    torus_balance: Scalar,
) -> GravityDiagnostics:
    """Reads conserved Hamiltonian, optical metric, Einstein constraint, and matter energy from one state."""
    lapse_field = state.lapse.clip(1e-6, 1e6)                                   # Scalar+[V]
    lapse = lapse_field.batch()                                                 # [V] Scalar+
    coframe = coframe_map(state.coframe_steps, lapse_field)                     # [V] Antivector- <- Antivector-
    volume, _, _, inverse_metric = spacetime_metric(coframe, lapse_field)
    optical_metric = (lapse * lapse) * inverse_metric                           # [V] Antivector- <- Vector+

    ham_val = total_hamiltonian(lattice, state, mass, quartic, torus_balance, True)
    dh_dlapse = derivative(
        lambda lap: total_hamiltonian(
            lattice, state._replace(lapse=lap), mass, quartic, torus_balance, False,
        )
    )(state.lapse)
    ham_cons = (dh_dlapse.batch()(unit_scalar) / lattice.cell_volume).field()   # Scalar+[V]
    harm_res = 2.0 * lapse_field * state.lapse_momentum.abs()                   # Scalar+[V]

    if state.matter_field is not None and state.matter_momentum is not None:
        inv_vol = volume.inverse()                                              # [V] Scalar+
        kin_comp = 0.5 * inv_vol.squared() * state.matter_momentum.batch().squared()  # [n_components, V] Scalar+
        df_c = (lattice.grad_centered * state.matter_field).batch()             # [n_components, V] Vector+
        grad_comp = 0.5 * (df_c & inverse_metric[None](df_c))                   # [n_components, V] Scalar+
        norm_sq = state.matter_field.batch().squared().sum(axis=0)              # [V] Scalar+
        pot_scale = 0.5 * (mass ** 2) * (1.0 + 0.5 * quartic * norm_sq)         # [V] Scalar+
        comp_energy = kin_comp + grad_comp + pot_scale[None] * state.matter_field.batch().squared()
        n_comp = state.matter_field.shape[0]
        n_species = max(1, n_comp // 2)
        species = stack(
            [comp_energy[2 * idx:2 * idx + 2].sum(axis=0) for idx in range(n_species)],
            axis=0,
        ).field()                                                               # [n_species] Scalar+[V]
        energy_density = species.batch().sum(axis=0).field()                    # Scalar+[V]
    else:
        energy_density, species = None, None

    return GravityDiagnostics(
        hamiltonian=ham_val,
        volume=volume.field(),
        lapse=lapse_field,
        optical_metric=optical_metric,
        hamiltonian_constraint=ham_cons,
        harmonic_residual=harm_res,
        energy_density=energy_density,
        species_density=species,
    )


# --- plumbing -------------------------------------------------------------------------
def scalar_field(values: np.ndarray) -> Scalar:
    """Plain scalar vertex array `[..., V]` wrapped as an extrinsic `[...] Scalar+[V]` field."""
    return mv.scalar(np.asarray(values, dtype=ctx.dtype)[..., None]).field()


def flat_state(lattice: TorusLattice) -> GravityState:
    """Flat Minkowski spatial slice at rest on `lattice`."""
    V = lattice.topology.n_vertices
    ones = scalar_field(np.ones(V, dtype=ctx.dtype))                            # Scalar+[V]
    zeros = scalar_field(np.zeros(V, dtype=ctx.dtype))                          # Scalar+[V]
    coframe_steps = basis_directions * ones                                     # [dimension] Antivector-[V]
    coframe_momentum = basis_planes * zeros                                     # [dimension] Vector+[V]
    shift = zeros * basis_directions[0]                                         # Antivector-[V]
    shift_momentum = zeros * basis_planes[0]                                    # Vector+[V]
    return carry_typed(GravityState(coframe_steps, coframe_momentum, ones, zeros, shift, shift_momentum, None, None))


def colliding_waves(
    shape: tuple[int, ...],
    lengths: tuple[float, ...],
    amplitude: float,
) -> tuple[TorusLattice, GravityState]:
    """Nonlinear colliding vacuum gravitational waves on a full `dimension`-D `Cubical` torus (`dimension >= 2`)."""
    lattice = torus_lattice(shape, lengths, basis_planes)
    V = lattice.topology.n_vertices
    ones = scalar_field(np.ones(V, dtype=ctx.dtype))                            # Scalar+[V]
    zeros = scalar_field(np.zeros(V, dtype=ctx.dtype))                          # Scalar+[V]
    k0 = 2.0 * np.pi / lengths[0]
    k1 = 2.0 * np.pi / lengths[1]
    x = basis_planes[0] & lattice.positions                                     # Scalar+[V]
    y = basis_planes[1] & lattice.positions                                     # Scalar+[V]

    if dimension == 2:
        # Travelling conformal-shear wavepackets along x and y in 2+1D.
        w_x = amplitude * (k0 * x).cos()                                        # Scalar+[V]
        w_y = amplitude * (k1 * y).cos()                                        # Scalar+[V]
        s_xy = 0.5 * amplitude * (k0 * x + k1 * y).sin()                        # Scalar+[V]
        dx, dy = basis_directions[0], basis_directions[1]
        cf0 = (w_y - w_x).exp() * dx + s_xy * dy                                # Antivector-[V]
        cf1 = s_xy * dx + (-w_y + w_x).exp() * dy                               # Antivector-[V]
        coframe_steps = stack((cf0.batch(), cf1.batch()), axis=0).retyped(Antivector).field()   # [2] Antivector-[V]
        coframe_momentum = (basis_planes * zeros).batch().retyped(Vector).field()               # [2] Vector+[V]
    else:
        # Orthogonal `+` and `x` tidal wavepackets travelling along z and x in 3+1D / 4+1D.
        k2 = 2.0 * np.pi / lengths[2]
        z = basis_planes[2] & lattice.positions                                 # Scalar+[V]
        h_plus = amplitude * (k2 * z).cos()                                     # Scalar+[V]
        h_cross = amplitude * (k0 * x).cos()                                    # Scalar+[V]
        p_plus = -k2 * amplitude * (k2 * z).sin()                               # Scalar+[V]
        p_cross = -k0 * amplitude * (k0 * x).sin()                              # Scalar+[V]
        dx, dy, dz = basis_directions[0], basis_directions[1], basis_directions[2]
        px, py, pz = basis_planes[0], basis_planes[1], basis_planes[2]
        steps_list = [
            (h_plus.exp() * dx).batch(),
            ((-h_plus).exp() * dy + h_cross * dz).batch(),
            (h_cross * dy + ones * dz).batch(),
            *[(ones * basis_directions[a]).batch() for a in range(3, dimension)],
        ]
        moms_list = [
            (p_plus * px).batch(),
            (-p_plus * py + p_cross * pz).batch(),
            (p_cross * py + zeros * pz).batch(),
            *[(zeros * basis_planes[a]).batch() for a in range(3, dimension)],
        ]
        coframe_steps = stack(steps_list, axis=0).retyped(Antivector).field()   # [dimension] Antivector-[V]
        coframe_momentum = stack(moms_list, axis=0).retyped(Vector).field()     # [dimension] Vector+[V]

    det_s = coframe_map(coframe_steps, ones).det().clip(0.25, 1e6).field()      # Scalar+[V]
    shift = zeros * basis_directions[0]                                         # Antivector-[V]
    shift_momentum = zeros * basis_planes[0]                                    # Vector+[V]
    state = carry_typed(GravityState(
        coframe_steps, coframe_momentum, det_s, zeros, shift, shift_momentum, None, None,
    ))
    return lattice, state


def plane_wave(
    shape: tuple[int, ...],
    lengths: tuple[float, ...],
    mode: tuple[int, ...],
    amplitude: float,
    active_axes: tuple[int, ...],
) -> tuple[TorusLattice, GravityState]:
    """Small-amplitude transverse-traceless plane wave along `active_axes` on a `Cubical` torus (`dimension >= 3`)."""
    active_planes = stack([basis_planes[a] for a in active_axes])               # [...] Vector+
    lattice = torus_lattice(shape, lengths, active_planes)
    V = lattice.topology.n_vertices
    ones = scalar_field(np.ones(V, dtype=ctx.dtype))                            # Scalar+[V]
    zeros = scalar_field(np.zeros(V, dtype=ctx.dtype))                          # Scalar+[V]
    wavenumbers = np.array([2.0 * np.pi * m / length for m, length in zip(mode, lengths)], dtype=ctx.dtype)
    wave_plane = (wavenumbers * active_planes).sum(axis=0)                      # [] Vector+
    strain = amplitude * (wave_plane & lattice.positions).cos()                 # Scalar+[V]

    # Transverse polarizations orthogonal to axis 0 (axis 1 stretched, axis 2 squeezed).
    steps_list = [
        (strain.exp() * basis_directions[a] if a == 1
         else (-strain).exp() * basis_directions[a] if a == 2
         else ones * basis_directions[a]).batch()
        for a in range(dimension)
    ]
    coframe_steps = stack(steps_list, axis=0).field()                           # [dimension] Antivector-[V]
    coframe_momentum = basis_planes * zeros                                     # [dimension] Vector+[V]
    shift = zeros * basis_directions[0]                                         # Antivector-[V]
    shift_momentum = zeros * basis_planes[0]                                    # Vector+[V]
    state = carry_typed(GravityState(
        coframe_steps, coframe_momentum, ones, zeros, shift, shift_momentum, None, None,
    ))
    return lattice, state


def _integrate_boson_star_ode(u0: float, omega_raw: float, quartic: float, r_max: float):
    def rhs(r: float, y):
        u, up, a, ap, nu, nup = y
        sp = ap + nup
        e2a = np.exp(2.0 * a)
        k_kin = e2a * (omega_raw ** 2) * np.exp(-2.0 * nu) * (u ** 2)
        v_pot = e2a * (u ** 2 + 0.5 * quartic * (u ** 4))
        dv_du = e2a * (1.0 + quartic * (u ** 2)) * u
        src_u = dv_du - e2a * (omega_raw ** 2) * np.exp(-2.0 * nu) * u
        src_a = -0.25 * (up ** 2 + k_kin + v_pot) - 0.5 * (ap ** 2)
        src_nu = k_kin - 0.5 * v_pot
        if r < 1e-8:
            return [0.0, src_u / 3.0, 0.0, src_a / 3.0, 0.0, src_nu / 3.0]
        return [up, src_u - (2.0 / r + sp) * up, ap, src_a - (2.0 / r) * ap, nup, src_nu - (2.0 / r + sp) * nup]

    def stop_zero(_r: float, y) -> float:
        return y[0]
    stop_zero.terminal = True

    def stop_div(_r: float, y) -> float:
        return 5.0 * abs(u0) - abs(y[0])
    stop_div.terminal = True

    sol = solve_ivp(
        rhs, (0.0, r_max), [u0, 0.0, 0.0, 0.0, 0.0, 0.0],
        events=[stop_zero, stop_div], rtol=1e-9, atol=1e-11, max_step=0.1,
    )
    return len(sol.t_events[0]) > 0, sol


@cache
def boson_star_profile(u0: float, mass: float, quartic: float, r_max: float) -> BosonStarProfile:
    """Exact spherical 3+1D boson star radial equilibrium solved by shooting."""
    lo, hi = 1.0001, 6.0
    while not _integrate_boson_star_ode(u0, hi, quartic, r_max)[0] and hi < 100.0:
        hi *= 1.5
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _integrate_boson_star_ode(u0, mid, quartic, r_max)[0]:
            hi = mid
        else:
            lo = mid
    om_raw = 0.5 * (lo + hi)
    _, sol = _integrate_boson_star_ode(u0, om_raw, quartic, r_max)
    r, u, a, nu = sol.t, sol.y[0], sol.y[2], sol.y[4]

    past_core = r > 1.0
    idx_tail = int(np.argmin(np.abs(u[past_core]))) + int(np.sum(~past_core)) if np.any(past_core) else len(r) - 1
    idx_tail = max(10, min(idx_tail, len(r) - 1))
    r_cut = r[:idx_tail + 1]
    u_cut = np.maximum(u[:idx_tail + 1], 0.0)
    a_cut, nu_cut = a[:idx_tail + 1], nu[:idx_tail + 1]

    r_end = float(r_cut[-1])
    a_inf = float(a_cut[-1] + r_end * sol.y[3, idx_tail])
    nu_inf = float(nu_cut[-1] + r_end * sol.y[5, idx_tail])

    om_phys = float(om_raw * np.exp(-nu_inf) * mass)
    scale_r = float(np.exp(a_inf) / mass)
    r_phys = r_cut * scale_r

    m_a = -r_end * r_end * float(sol.y[3, idx_tail]) * scale_r
    m_nu = r_end * r_end * float(sol.y[5, idx_tail]) * scale_r
    r_last = float(r_phys[-1])
    r_ext = np.linspace(r_last + 0.1, max(r_last + 60.0, 90.0), 180)
    kappa = float(np.sqrt(max(mass ** 2 - om_phys ** 2, 1e-6)))
    u_ext = u_cut[-1] * (r_last / r_ext) * np.exp(-kappa * (r_ext - r_last))
    a_ext = m_a / r_ext
    nu_ext = -m_nu / r_ext

    r_all = np.concatenate((r_phys, r_ext))
    u_all = np.concatenate((u_cut, u_ext))
    a_all = np.concatenate((a_cut - a_inf, a_ext))
    nu_all = np.concatenate((nu_cut - nu_inf, nu_ext))
    r_half = float(r_phys[int(np.argmin(np.abs(u_cut - 0.5 * u0)))])
    return BosonStarProfile(r_all, u_all, a_all, nu_all, mass, quartic, om_phys, m_nu, r_half, u0)


def spherical_sponge(
    lattice: TorusLattice,
    length: float,
    profiles: tuple[BosonStarProfile, ...],
    r_in_frac: float,
    r_out_frac: float,
    sigma_max: float,
) -> tuple[Scalar, Antivector, Scalar]:
    """Spherical outgoing radiative outer layer relaxing exterior fields to the total monopole."""
    mid = 0.5 * length
    _, coords, _, _ = shapes.cubical_torus(lattice.topology.shape, (length,) * dimension)
    r_box = np.sqrt(np.sum(coords ** 2, axis=-1))                               # [V]

    r_in, r_out = r_in_frac * mid, r_out_frac * mid
    t_w = np.clip((r_box - r_in) / max(r_out - r_in, 1e-6), 0.0, 1.0)
    ramp = t_w * t_w * (3.0 - 2.0 * t_w)
    sigma_arr = sigma_max * (ramp ** 2)

    r_safe = np.maximum(r_box, 0.25 * mid)
    a_mono = sum(np.interp(r_safe, p.r, p.a) for p in profiles)
    nu_mono = sum(np.interp(r_safe, p.r, p.nu) for p in profiles)
    psi_ref = scalar_field(np.exp(a_mono))                                      # Scalar+[V]
    coframe_ref = (basis_directions * psi_ref).batch().retyped(Antivector).field()
    lapse_ref = scalar_field(np.exp(nu_mono))                                   # Scalar+[V]
    return scalar_field(sigma_arr), coframe_ref, lapse_ref


def binary_boson_stars(
    n_grid: int,
    length: float,
    separation: float,
    u0_pair: tuple[float, float],
    mass: float,
    quartic: float,
    orbit_factor: float,
    infall_fraction: float,
    two_species: bool,
    outer_sponge: bool,
    r_in_frac: float,
    r_out_frac: float,
) -> tuple[TorusLattice, GravityState, tuple[BosonStarProfile, BosonStarProfile]]:
    """Stamps two boosted 3+1D boson stars with harmonic shift and extrinsic curvature on a `Cubical` torus."""
    shape = (n_grid, n_grid, n_grid)
    lengths = (length, length, length)
    lattice = torus_lattice(shape, lengths, basis_planes)
    _, coords, _, _ = shapes.cubical_torus(shape, lengths)                      # [V, 3]
    V = lattice.topology.n_vertices
    prof_1 = boson_star_profile(u0_pair[0], mass, quartic, 48.0)
    prof_2 = boson_star_profile(u0_pair[1], mass, quartic, 48.0)
    m1, m2 = prof_1.mass_adm, prof_2.mass_adm
    m_tot = max(m1 + m2, 1e-6)

    mid = 0.5 * length
    w1, w2 = m2 / m_tot, m1 / m_tot
    centers = [(-w1 * separation, 0.0, 0.0), (w2 * separation, 0.0, 0.0)]

    v_kepler = float(np.sqrt(m_tot / max(separation, 1e-6)))
    v_rel = min(orbit_factor * v_kepler, 0.45)
    vy_2 = w2 * v_rel
    vx_2 = -infall_fraction * vy_2
    vy_1 = -(m2 / max(m1, 1e-6)) * vy_2
    vx_1 = -(m2 / max(m1, 1e-6)) * vx_2
    velocities = [(vx_1, vy_1, 0.0), (vx_2, vy_2, 0.0)]

    xg, yg, zg = coords[:, 0], coords[:, 1], coords[:, 2]                       # [V], [V], [V]

    def disp(coord: np.ndarray, center: float) -> np.ndarray:
        delta = coord - center
        return delta if outer_sponge else ((delta + mid) % length) - mid

    a_tot = np.zeros(V, dtype=np.float64)
    nu_tot = np.zeros(V, dtype=np.float64)
    da_dt = np.zeros(V, dtype=np.float64)
    beta_tot = np.zeros((3, V), dtype=np.float64)

    for (cx, cy, cz), (vx, vy, vz), prof in zip(centers, velocities, (prof_1, prof_2)):
        dx, dy, dz = disp(xg, cx), disp(yg, cy), disp(zg, cz)
        v2 = vx * vx + vy * vy + vz * vz
        v_mag = float(np.sqrt(v2))
        gv = 1.0 / float(np.sqrt(max(1.0 - v2, 1e-6)))
        if v_mag > 1e-12:
            v_dot_dx = (vx * dx + vy * dy + vz * dz) / v_mag
            dx_p = dx - v_dot_dx * (vx / v_mag)
            dy_p = dy - v_dot_dx * (vy / v_mag)
            dz_p = dz - v_dot_dx * (vz / v_mag)
            r_loc = np.sqrt(dx_p ** 2 + dy_p ** 2 + dz_p ** 2 + (gv * v_dot_dx) ** 2)
            dr_dt = -(gv * gv * (vx * dx + vy * dy + vz * dz)) / np.maximum(r_loc, 1e-6)
        else:
            r_loc = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            dr_dt = np.zeros_like(r_loc)

        da_dr = np.gradient(prof.a, prof.r)
        a_l = np.interp(r_loc, prof.r, prof.a)
        nu_l = np.interp(r_loc, prof.r, prof.nu)
        a_tot += a_l
        nu_tot += nu_l
        da_dt += np.interp(r_loc, prof.r, da_dr) * dr_dt
        if v_mag > 0.0:
            fac_b = 1.0 - np.exp(nu_l - 3.0 * a_l)
            beta_tot[0] += -vx * fac_b
            beta_tot[1] += -vy * fac_b
            beta_tot[2] += -vz * fac_b

    w_int = None
    if outer_sponge:
        r_box = np.sqrt(xg ** 2 + yg ** 2 + zg ** 2)
        r_in, r_out = r_in_frac * mid, r_out_frac * mid
        t_w = np.clip((r_box - r_in) / max(r_out - r_in, 1e-6), 0.0, 1.0)
        w_int = 1.0 - t_w * t_w * (3.0 - 2.0 * t_w)
        r_safe = np.maximum(r_box, 0.25 * mid)
        a_mono = np.interp(r_safe, prof_1.r, prof_1.a) + np.interp(r_safe, prof_2.r, prof_2.a)
        nu_mono = np.interp(r_safe, prof_1.r, prof_1.nu) + np.interp(r_safe, prof_2.r, prof_2.nu)
        a_tot = w_int * a_tot + (1.0 - w_int) * a_mono
        nu_tot = w_int * nu_tot + (1.0 - w_int) * nu_mono
        da_dt = w_int * da_dt
        beta_tot = w_int[None] * beta_tot

    n_comp = 4 if two_species else 2
    phi_arr = np.zeros((n_comp, V), dtype=np.float64)
    dphi_arr = np.zeros((n_comp, V), dtype=np.float64)
    phases = (0.0, 0.0) if two_species else (0.0, 0.5 * np.pi)

    for idx, ((cx, cy, cz), (vx, vy, vz), prof, ph0) in enumerate(zip(centers, velocities, (prof_1, prof_2), phases)):
        dx, dy, dz = disp(xg, cx), disp(yg, cy), disp(zg, cz)
        v2 = vx * vx + vy * vy + vz * vz
        v_mag = float(np.sqrt(v2))
        gv = 1.0 / float(np.sqrt(max(1.0 - v2, 1e-6)))
        if v_mag > 1e-12:
            v_dot_dx = (vx * dx + vy * dy + vz * dz) / v_mag
            dx_p = dx - v_dot_dx * (vx / v_mag)
            dy_p = dy - v_dot_dx * (vy / v_mag)
            dz_p = dz - v_dot_dx * (vz / v_mag)
            r_loc = np.sqrt(dx_p ** 2 + dy_p ** 2 + dz_p ** 2 + (gv * v_dot_dx) ** 2)
            dr_dt = -(gv * gv * (vx * dx + vy * dy + vz * dz)) / np.maximum(r_loc, 1e-6)
        else:
            r_loc = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            dr_dt = np.zeros_like(r_loc)

        du_dr = np.gradient(prof.u, prof.r)
        u_loc = np.interp(r_loc, prof.r, prof.u)
        du_dt = np.interp(r_loc, prof.r, du_dr) * dr_dt
        om_b = gv * prof.omega
        arg = gv * prof.omega * (vx * dx + vy * dy + vz * dz) + ph0
        c_arg, s_arg = np.cos(arg), np.sin(arg)
        c0 = 2 * idx if two_species else 0
        phi_arr[c0] += u_loc * c_arg
        phi_arr[c0 + 1] += u_loc * s_arg
        dphi_arr[c0] += om_b * u_loc * s_arg + du_dt * c_arg
        dphi_arr[c0 + 1] += -om_b * u_loc * c_arg + du_dt * s_arg

    if w_int is not None:
        phi_arr = w_int[None] * phi_arr
        dphi_arr = w_int[None] * dphi_arr

    # Build canonical momenta directly from the `Cubical` centered gradient and directional derivative operators.
    psi_field = scalar_field(np.exp(a_tot))                                     # Scalar+[V]
    lapse_field = scalar_field(np.exp(nu_tot))                                  # Scalar+[V]
    da_dt_field = scalar_field(da_dt)                                           # Scalar+[V]
    shift_field = (basis_planes[:, None] * beta_tot).sum(axis=0).dual().retyped(Antivector).field()  # Antivector-[V]
    matter_field = scalar_field(phi_arr)                                        # [n_comp] Scalar+[V]
    dphi_field = scalar_field(dphi_arr)                                         # [n_comp] Scalar+[V]

    psi_b = psi_field.batch()                                                   # [V] Scalar+
    lapse_b = lapse_field.batch()                                               # [V] Scalar+
    shift_b = shift_field.batch()                                               # [V] Antivector-
    det_s = psi_b ** 3                                                          # [V] Scalar+

    adv_psi = ((lattice.grad_centered * psi_field).batch() & shift_b) / psi_b.clip(1e-6, 1e6)
    shift_grad = (lattice.directional * shift_field).batch()                    # [V] Antivector- <- Antivector-
    sym_shift_grad = 0.5 * (shift_grad + shift_grad.adjugate()(Antivector.dual_inverse()).dual())
    a_rem = (da_dt_field.batch() - adv_psi) * space_direction_identity - sym_shift_grad
    p_scale = det_s / (lapse_b * psi_b).clip(1e-6, 1e6)                         # [V] Scalar+
    p_map = p_scale * (a_rem - a_rem.trace() * space_direction_identity)        # [V] Antivector- <- Antivector-
    coframe_steps = basis_directions * psi_field                                # [3] Antivector-[V]
    coframe_momentum = p_map[None](basis_directions[:, None]).dual_inverse().field()   # [3] Vector+[V]

    adv_matter = (lattice.grad_centered * matter_field).batch() & shift_b[None]
    matter_momentum = ((det_s / lapse_b.clip(1e-6, 1e6))[None] * (dphi_field.batch() - adv_matter)).field()

    zeros = scalar_field(np.zeros(V, dtype=ctx.dtype))                          # Scalar+[V]
    shift_mom = zeros * basis_planes[0]                                         # Vector+[V]
    state = carry_typed(GravityState(
        coframe_steps, coframe_momentum, lapse_field, zeros,
        shift_field, shift_mom, matter_field, matter_momentum,
    ))
    return lattice, state, (prof_1, prof_2)
