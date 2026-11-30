"""Dimension-agnostic local symplectic dynamical gravity in Lorentzian spacetime geometric algebra.

Spacetime is modelled in a Lorentzian real geometric algebra (`x+ y+ t-` in 2+1D, `x+ y+ z+ t-` in 3+1D,
`x+ y+ z+ w+ t-` in 4+1D, or higher) instantiated via `examples.instantiate`. Spacetime displacements are
intrinsic antivectors (`Antivector-`), spacetime gradients and coordinate planes are extrinsic vectors
(`Vector+`), and the spacetime metric is a symmetric duality map (`Vector+ <- Antivector-`) formed by pulling
the algebra's Lorentzian dual `coframe.dual_inverse()` (`t^2 = -1`) back through the slice coframe
(`Antivector- <- Antivector-`) combining the symmetric spatial frame and clock-rate `lapse` along `t`.

Treating `coframe` as a vector-valued gravitational potential (`coframe.adjugate()`) places gravity on the
same first-order footing as electromagnetism: its spatial exterior difference `field` determines the
torsion-free Levi-Civita `connection` (`Bivector+ <- Antivector-`) algebraically in one line and turns the
curvature energy into a purely quadratic two-term connection action (algebraically equivalent to Einstein's
first-order action) with automatic lapse-gradient coupling and no separate boundary term. Pairing one
spacetime harmonic momentum `harmonic_momentum = (lapse * lapse_momentum) * t + shift_momentum` against
`inverse_metric` yields the opposite kinetic signs of harmonic clock-rate and frame-dragging momenta directly
from `t * t == -1`, and advancing the non-separable canonical state by the implicit symplectic midpoint rule
converges in a fixed handful of purely local fixed-point passes independent of lattice size.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from typing import NamedTuple

import jax
import numpy as np
from scipy.integrate import solve_ivp

from numga import Algebra, stack
from numga.backend.context import Context
from numga.backend.jax import derivative

# Supplied by `examples.instantiate` (or set explicitly before import for custom dtypes).
ga: Algebra
ctx: Context
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                     # Scalar+
Vector = ga.gatype.vector()                                                      # Vector+
Antivector = ga.gatype.antivector()                                              # Antivector-
Bivector = ga.gatype.bivector()                                                 # Bivector+
Coframe = ga.gatype((Antivector, Antivector))                                   # Antivector- <- Antivector-
Metric = ga.gatype((Vector, Antivector))                                        # Vector+ <- Antivector-
InverseMetric = ga.gatype((Antivector, Vector))                                 # Antivector- <- Vector+

space_names = tuple(name for name in ga.basis_names if name != "t")
dimension = len(space_names)
dewitt_trace_coeff = 1.0 / (dimension - 1)
unit_scalar = mv.scalar(np.array([1.0], dtype=ctx.dtype))                       # [] Scalar+
zero_scalar = mv.scalar(np.array([0.0], dtype=ctx.dtype))                       # [] Scalar+
basis_planes = stack([getattr(mv, name) for name in space_names])               # [n_dim] Vector+
basis_directions = basis_planes.dual()                                          # [n_dim] Antivector-
t = mv.t                                                                        # [] Vector+
time_direction = -mv.t.dual()                                                   # [] Antivector-
space_identity = (basis_planes * (Vector & basis_directions)).sum(axis=0)       # [] Vector+ <- Vector+


class GravityState(NamedTuple):
    """Canonical Generalized Harmonic spacetime state paired with optional real scalar matter fields."""

    coframe_steps: Antivector                                                   # [n_dim, ...] Antivector-
    coframe_momentum: Vector                                                    # [n_dim, ...] Vector+
    lapse: Scalar                                                               # [...] Scalar+
    lapse_momentum: Scalar                                                      # [...] Scalar+
    shift: Antivector                                                           # [...] Antivector-
    shift_momentum: Vector                                                      # [...] Vector+
    matter_field: Scalar | None                                                 # [n_components, ...] Scalar+
    matter_momentum: Scalar | None                                              # [n_components, ...] Scalar+


class GravityDiagnostics(NamedTuple):
    """Pure-GA observables read from a `GravityState` outside the stepping loop."""

    hamiltonian: Scalar                                                         # [] Scalar+
    volume: Scalar                                                              # [...] Scalar+
    lapse: Scalar                                                               # [...] Scalar+
    optical_metric: InverseMetric                                               # [...] Antivector- <- Vector+
    hamiltonian_constraint: Scalar                                              # [...] Scalar+
    harmonic_residual: Scalar                                                   # [...] Scalar+
    energy_density: Scalar | None                                               # [...] Scalar+
    species_density: Scalar | None                                              # [n_species, ...] Scalar+


class BosonStarProfile(NamedTuple):
    """Spherical 3+1D Colpi–Shapiro–Wasserman boson star radial equilibrium."""

    r: np.ndarray                                                               # [n_radii] radial coordinate
    u: np.ndarray                                                               # [n_radii] scalar amplitude
    a: np.ndarray                                                               # [n_radii] log conformal factor
    nu: np.ndarray                                                              # [n_radii] log lapse
    mass: float                                                                 # scalar field rest mass
    quartic: float                                                              # quartic self-interaction
    omega: float                                                                # bound oscillation frequency
    mass_adm: float                                                             # asymptotic ADM mass
    r_half: float                                                               # half-amplitude radius
    u0: float                                                                   # central scalar amplitude


# --- plumbing -------------------------------------------------------------------------
def _grid_planes() -> Vector:
    return basis_planes[(slice(None),) + (None,) * dimension]


def _grid_directions() -> Antivector:
    return basis_directions[(slice(None),) + (None,) * dimension]


def _roll_axis(field, shift: int, axis: int):
    """Periodic lattice shift along `axis` (`shift = -1` reads `x + h`, `shift = +1` reads `x - h`)."""
    size = field.shape[axis]
    if size == 1:
        return field
    indices = (np.arange(size) - shift) % size
    slices = [slice(None)] * field.ndim
    slices[axis] = indices
    return field[tuple(slices)]


def _diff_forward(field, spacing: tuple[float, ...], spatial_start: int):
    return stack(
        [(_roll_axis(field, -1, spatial_start + axis) - field) / spacing[axis] for axis in range(dimension)],
        axis=0,
    )


def _diff_backward(field, spacing: tuple[float, ...], spatial_start: int):
    return stack(
        [(field - _roll_axis(field, +1, spatial_start + axis)) / spacing[axis] for axis in range(dimension)],
        axis=0,
    )


def _diff_centered(field, spacing: tuple[float, ...], spatial_start: int):
    return stack(
        [
            (_roll_axis(field, -1, spatial_start + axis) - _roll_axis(field, +1, spatial_start + axis))
            / (2.0 * spacing[axis])
            for axis in range(dimension)
        ],
        axis=0,
    )


def _kreiss_oliger_6(field, spacing: tuple[float, ...], spatial_start: int):
    """Sixth-order grid-scale filter targeting Nyquist checkerboards while sparing resolved waves."""
    total = None
    for axis in range(dimension):
        idx = spatial_start + axis
        if field.shape[idx] < 7:
            continue
        p1 = _roll_axis(field, -1, idx) + _roll_axis(field, +1, idx)
        p2 = _roll_axis(field, -2, idx) + _roll_axis(field, +2, idx)
        p3 = _roll_axis(field, -3, idx) + _roll_axis(field, +3, idx)
        term = (20.0 * field - 15.0 * p1 + 6.0 * p2 - p3) / (64.0 * spacing[axis])
        total = term if total is None else (total + term)
    return (0.0 * field) if total is None else total


def _form_to_vector(form) -> Vector:
    """Identifies a scalar linear form `Scalar+ <- Antivector-` with its extrinsic `Vector+` element."""
    return (form[..., None](basis_directions) * basis_planes).sum(axis=-1).retyped(Vector)


def _form_to_antivector(form) -> Antivector:
    """Identifies a scalar linear form `Scalar+ <- Vector+` with its intrinsic `Antivector-` element."""
    return (form[..., None](basis_planes) * basis_directions).sum(axis=-1).retyped(Antivector)


def _cell_volume(spacing: tuple[float, ...]) -> float:
    volume = 1.0
    for step in spacing:
        volume *= step
    return volume


# --- math -----------------------------------------------------------------------------
def coframe_map(coframe_steps: Antivector, lapse: Scalar) -> Coframe:
    """Symmetric Lorentzian spacetime slice coframe `Antivector- <- Antivector-` combining spatial
    `coframe_steps` with clock rate `lapse` along `time_direction`."""
    raw_space = (coframe_steps * (_grid_planes() & Antivector)).sum(axis=0)     # [...] Antivector- <- Antivector-
    # Symmetrizing the spatial block relative to the local Lorentzian dual removes redundant spatial rotations.
    sym_space = 0.5 * (raw_space + raw_space.adjugate()(Antivector.dual_inverse()).dual())
    return sym_space + (lapse * time_direction) * (t & Antivector)              # [...] Antivector- <- Antivector-


def spacetime_metric(coframe: Coframe, lapse: Scalar) -> tuple[Scalar, Scalar, Metric, InverseMetric]:
    """Spatial volume `Scalar+`, spacetime volume `lapse * volume`, Lorentzian metric `Vector+ <- Antivector-`,
    and inverse `Antivector- <- Vector+` pulled back from `coframe.dual_inverse()`."""
    spacetime_volume = coframe.det().clip(1e-6, 1e6).retyped(Scalar)            # [...] Scalar+
    volume = (spacetime_volume / lapse).clip(1e-6, 1e6).retyped(Scalar)         # [...] Scalar+
    metric = coframe.adjugate()(coframe.dual_inverse())                         # [...] Vector+ <- Antivector-
    return volume, spacetime_volume, metric, metric.inverse()


def curvature_density(
    coframe: Coframe,
    metric: Metric,
    inverse_metric: InverseMetric,
    spacetime_volume: Scalar,
    d_coframe_adj,
) -> Scalar:
    """Two-term quadratic Levi-Civita connection curvature energy density (`-0.5 * spacetime_volume * R`)
    in any Lorentzian dimension; the lapse-gradient coupling enters `field` automatically through `coframe`."""
    planes = _grid_planes()                                                                     # [n_dim, ...] Vector+
    # Spatial exterior difference of the coframe one-forms determines `field` and Levi-Civita `connection`.
    field = (planes ^ d_coframe_adj).sum(axis=0)(coframe.inverse().adjugate())                  # [...] Bivector+ <- Vector+
    lowered_field = field(metric(Antivector))                                                   # [...] Bivector+ <- Antivector-
    connection = 0.5 * (lowered_field + (Vector ^ (lowered_field & Antivector)).trace(1, 2))    # [...] Bivector+ <- Antivector-
    connection_step = inverse_metric(connection & Antivector)                                   # [...] Antivector- <- Antivector-, Antivector-
    connection_trace = connection_step.trace(0, 1)                                              # [...] Scalar+ <- Antivector-
    raised_connection = connection_step(Antivector, inverse_metric(Vector))                     # [...] Antivector- <- Antivector-, Vector+
    density = -0.5 * spacetime_volume * (
        (connection_trace(inverse_metric) * connection_trace).trace()
        + connection_step(Antivector, raised_connection).trace(0, 2).trace(1, 2)
    )                                                                                           # [...] Scalar+
    return density.retyped(Scalar)


def scalar_matter_density(
    matter_field: Scalar,
    matter_momentum: Scalar,
    inverse_metric: InverseMetric,
    volume: Scalar,
    lapse: Scalar,
    shift: Antivector,
    spacing: tuple[float, ...],
    mass: float,
    quartic: float,
) -> Scalar:
    """Minimally coupled real multi-component scalar Hamiltonian density with shared quartic self-interaction."""
    planes = _grid_planes()[:, None]                                            # [n_dim, 1, ...] Vector+
    inv_volume = volume.inverse()                                               # [...] Scalar+
    kinetic = 0.5 * (lapse * inv_volume) * matter_momentum.squared().sum(axis=0)  # [...] Scalar+

    # Compact parity-symmetric forward/backward gradient energy paired through `inverse_metric`.
    df_fwd = (_diff_forward(matter_field, spacing, 1) * planes).sum(axis=0)     # [n_components, ...] Vector+
    df_bwd = (_diff_backward(matter_field, spacing, 1) * planes).sum(axis=0)    # [n_components, ...] Vector+
    df_cent = 0.5 * (df_fwd + df_bwd)                                           # [n_components, ...] Vector+
    gradient_energy = 0.25 * (lapse * volume) * (
        (df_fwd & inverse_metric[None](df_fwd)).sum(axis=0)
        + (df_bwd & inverse_metric[None](df_bwd)).sum(axis=0)
    )                                                                           # [...] Scalar+

    norm_sq = matter_field.squared().sum(axis=0)                                # [...] Scalar+
    potential = (lapse * volume) * (
        0.5 * (mass ** 2) * norm_sq + 0.25 * quartic * (mass ** 2) * norm_sq.squared()
    )                                                                           # [...] Scalar+
    advection = (matter_momentum * (df_cent & shift[None])).sum(axis=0)         # [...] Scalar+
    return (kinetic + gradient_energy + potential + advection).retyped(Scalar)


def hamiltonian_density(
    state: GravityState,
    spacing: tuple[float, ...],
    mass: float,
    quartic: float,
    torus_balance: Scalar,
    include_harmonic: bool,
) -> Scalar:
    """Pointwise canonical Generalized Harmonic gravity plus optional scalar matter density (`[...] Scalar+`)."""
    planes = _grid_planes()                                                     # [n_dim, ...] Vector+
    directions = _grid_directions()                                             # [n_dim, ...] Antivector-
    lapse = state.lapse.clip(1e-6, 1e6).retyped(Scalar)                         # [...] Scalar+
    coframe = coframe_map(state.coframe_steps, lapse)                           # [...] Antivector- <- Antivector-
    coframe_adj = coframe.adjugate()                                            # [...] Vector+ <- Vector+
    coframe_inv_adj = coframe.inverse().adjugate()                              # [...] Vector+ <- Vector+
    volume, spacetime_volume, metric, inverse_metric = spacetime_metric(coframe, lapse)
    inv_volume = volume.inverse()                                               # [...] Scalar+

    # Assemble spatial canonical momentum map (`Vector+ <- Vector+`) using extrinsic-first pairing in every dimension.
    momentum_map = (state.coframe_momentum * (Vector & directions)).sum(axis=0)  # [...] Vector+ <- Vector+
    frame_momentum = momentum_map(coframe_adj)                                  # [...] Vector+ <- Vector+
    sym_momentum = 0.5 * (frame_momentum + frame_momentum.adjugate()(Vector.dual()).dual_inverse())
    shifted_momentum = (
        sym_momentum + (lapse * state.lapse_momentum) * space_identity if include_harmonic else sym_momentum
    )                                                                           # [...] Vector+ <- Vector+
    kinetic_metric = 0.5 * (lapse * inv_volume) * (
        shifted_momentum(shifted_momentum).trace()
        - dewitt_trace_coeff * shifted_momentum.trace().squared()
    )                                                                           # [...] Scalar+

    # Parity-symmetric compact forward/backward quadratic Levi-Civita connection curvature density.
    d_cf_fwd = _diff_forward(coframe_adj, spacing, 0)                           # [n_dim, ...] Vector+ <- Vector+
    d_cf_bwd = _diff_backward(coframe_adj, spacing, 0)                          # [n_dim, ...] Vector+ <- Vector+
    curvature = 0.5 * (
        curvature_density(coframe, metric, inverse_metric, spacetime_volume, d_cf_fwd)
        + curvature_density(coframe, metric, inverse_metric, spacetime_volume, d_cf_bwd)
    )                                                                           # [...] Scalar+

    # Lie advection of the spatial coframe along `shift` (`shifted_momentum` annihilates the time column).
    shift_gradient = (_diff_centered(state.shift, spacing, 0) * (planes & Antivector)).sum(axis=0)
    d_coframe_c = _diff_centered(coframe, spacing, 0)                           # [n_dim, ...] Antivector- <- Antivector-
    lie_coframe = (d_coframe_c * (planes & state.shift)).sum(axis=0) + coframe(shift_gradient)
    adv_coframe = shifted_momentum(lie_coframe.adjugate()(coframe_inv_adj)).trace()  # [...] Scalar+

    total = kinetic_metric + curvature + adv_coframe - torus_balance * lapse    # [...] Scalar+

    if state.matter_field is not None and state.matter_momentum is not None:
        total = total + scalar_matter_density(
            state.matter_field, state.matter_momentum, inverse_metric, volume,
            lapse, state.shift, spacing, mass, quartic,
        )

    if include_harmonic:
        # One spacetime harmonic momentum paired through Lorentzian `inverse_metric` yields `+pi_lapse^2 - |pi_shift|^2`.
        harmonic_momentum = (lapse * state.lapse_momentum) * t + state.shift_momentum  # [...] Vector+
        kinetic_harmonic = -(lapse * lapse * lapse * inv_volume) * (
            harmonic_momentum & inverse_metric(harmonic_momentum)
        )                                                                       # [...] Scalar+

        lapse_flux = (volume / lapse) * state.shift                             # [...] Antivector-
        adv_lapse = -(lapse * lapse * state.lapse_momentum * inv_volume) * (
            planes & _diff_centered(lapse_flux, spacing, 0)
        ).sum(axis=0)                                                           # [...] Scalar+

        flux_metric = spacetime_volume * inverse_metric                         # [...] Antivector- <- Vector+
        dq_fwd = _diff_forward(flux_metric, spacing, 0)                         # [n_dim, ...] Antivector- <- Vector+
        dq_bwd = _diff_backward(flux_metric, spacing, 0)                        # [n_dim, ...] Antivector- <- Vector+
        div_flux = (0.5 * (dq_fwd + dq_bwd))(planes).sum(axis=0)                # [...] Antivector-
        adv_shift = state.shift_momentum & (shift_gradient(state.shift) - (lapse * inv_volume) * div_flux)

        # Compact conservative `O(h^4)` De Donder Nyquist restoration.
        div_diff = (dq_fwd - dq_bwd)(planes).sum(axis=0)                        # [...] Antivector-
        nyquist = (0.0625 / spacetime_volume) * (metric(div_diff) & div_diff)   # [...] Scalar+
        total = total + kinetic_harmonic + adv_lapse + adv_shift + nyquist

    return total.retyped(Scalar)


def total_hamiltonian(
    state: GravityState,
    spacing: tuple[float, ...],
    mass: float,
    quartic: float,
    torus_balance: Scalar,
    include_harmonic: bool,
) -> Scalar:
    """Integrated scalar Hamiltonian `[] Scalar+` over the periodic spatial lattice."""
    density = hamiltonian_density(state, spacing, mass, quartic, torus_balance, include_harmonic)
    return (density.sum() * _cell_volume(spacing)).retyped(Scalar)


def torus_zero_mode(
    state: GravityState,
    spacing: tuple[float, ...],
    mass: float,
    quartic: float,
) -> Scalar:
    """Constant spatial average of the unmodified Hamiltonian constraint balancing `k = 0` lapse drift."""
    cell_vol = _cell_volume(spacing)
    dh_dlapse = derivative(
        lambda lap: total_hamiltonian(
            state._replace(lapse=lap), spacing, mass, quartic, zero_scalar, False,
        )
    )(state.lapse)
    return (dh_dlapse(unit_scalar) / cell_vol).mean().retyped(Scalar)


@cache
def compiled_stepper(
    spacing: tuple[float, ...],
    time_step: float,
    stride: int,
    n_fixed_point: int,
    mass: float,
    quartic: float,
    has_matter: bool,
    use_sponge: bool,
    eps_ko: float,
    eps_ko_matter: float,
):
    """Compiles the local fixed-point implicit symplectic midpoint stepper under `jax.jit`."""
    cell_vol = _cell_volume(spacing)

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
                    GravityState(*leaves), spacing, mass, quartic, torus_balance, True,
                )

            grads = derivative(energy)(active)
            d_matter_field = (grads[7](unit_scalar) / cell_vol).retyped(Scalar)
            d_matter_mom = (-grads[6](unit_scalar) / cell_vol).retyped(Scalar)
        else:
            active = (
                state.coframe_steps, state.coframe_momentum,
                state.lapse, state.lapse_momentum,
                state.shift, state.shift_momentum,
            )

            def energy(leaves):
                return total_hamiltonian(
                    GravityState(*leaves, None, None), spacing, mass, quartic, torus_balance, True,
                )

            grads = derivative(energy)(active)
            d_matter_field, d_matter_mom = None, None

        # Complementary derivatives map directly into each canonical partner's space.
        d_coframe = (_form_to_antivector(grads[1]) / cell_vol).retyped(Antivector)
        d_coframe_mom = (-_form_to_vector(grads[0]) / cell_vol).retyped(Vector)
        d_lapse = (grads[3](unit_scalar) / cell_vol).retyped(Scalar)
        d_lapse_mom = (-grads[2](unit_scalar) / cell_vol).retyped(Scalar)
        d_shift = (_form_to_antivector(grads[5]) / cell_vol).retyped(Antivector)
        d_shift_mom = (-_form_to_vector(grads[4]) / cell_vol).retyped(Vector)

        if use_sponge and sponge_sigma is not None and coframe_ref is not None and lapse_ref is not None:
            d_coframe = (d_coframe - sponge_sigma[None] * (state.coframe_steps - coframe_ref)).retyped(Antivector)
            d_coframe_mom = (d_coframe_mom - sponge_sigma[None] * state.coframe_momentum).retyped(Vector)
            d_lapse = (d_lapse - sponge_sigma * (state.lapse - lapse_ref)).retyped(Scalar)
            d_lapse_mom = (d_lapse_mom - sponge_sigma * state.lapse_momentum).retyped(Scalar)
            d_shift = (d_shift - sponge_sigma * state.shift).retyped(Antivector)
            d_shift_mom = (d_shift_mom - sponge_sigma * state.shift_momentum).retyped(Vector)
            if has_matter and d_matter_field is not None and d_matter_mom is not None:
                d_matter_field = (d_matter_field - sponge_sigma[None] * state.matter_field).retyped(Scalar)
                d_matter_mom = (d_matter_mom - sponge_sigma[None] * state.matter_momentum).retyped(Scalar)

        return GravityState(
            d_coframe, d_coframe_mom, d_lapse, d_lapse_mom, d_shift, d_shift_mom,
            d_matter_field, d_matter_mom,
        )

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
            nxt = GravityState(
                (state.coframe_steps + half_dt * rate.coframe_steps).retyped(Antivector),
                (state.coframe_momentum + half_dt * rate.coframe_momentum).retyped(Vector),
                (state.lapse + half_dt * rate.lapse).retyped(Scalar),
                (state.lapse_momentum + half_dt * rate.lapse_momentum).retyped(Scalar),
                (state.shift + half_dt * rate.shift).retyped(Antivector),
                (state.shift_momentum + half_dt * rate.shift_momentum).retyped(Vector),
                (state.matter_field + half_dt * rate.matter_field).retyped(Scalar) if has_matter else None,
                (state.matter_momentum + half_dt * rate.matter_momentum).retyped(Scalar) if has_matter else None,
            )
            return nxt, None

        mid, _ = jax.lax.scan(fp_pass, state, None, length=n_fixed_point)
        nxt_state = GravityState(
            (2.0 * mid.coframe_steps - state.coframe_steps).retyped(Antivector),
            (2.0 * mid.coframe_momentum - state.coframe_momentum).retyped(Vector),
            (2.0 * mid.lapse - state.lapse).retyped(Scalar),
            (2.0 * mid.lapse_momentum - state.lapse_momentum).retyped(Scalar),
            (2.0 * mid.shift - state.shift).retyped(Antivector),
            (2.0 * mid.shift_momentum - state.shift_momentum).retyped(Vector),
            (2.0 * mid.matter_field - state.matter_field).retyped(Scalar) if has_matter else None,
            (2.0 * mid.matter_momentum - state.matter_momentum).retyped(Scalar) if has_matter else None,
        )
        if eps_ko > 0.0:
            coeff = time_step * eps_ko
            c_mat = time_step * eps_ko_matter
            nxt_state = GravityState(
                (nxt_state.coframe_steps - coeff * _kreiss_oliger_6(nxt_state.coframe_steps, spacing, 1)).retyped(Antivector),
                (nxt_state.coframe_momentum - coeff * _kreiss_oliger_6(nxt_state.coframe_momentum, spacing, 1)).retyped(Vector),
                (nxt_state.lapse - coeff * _kreiss_oliger_6(nxt_state.lapse, spacing, 0)).retyped(Scalar),
                (nxt_state.lapse_momentum - coeff * _kreiss_oliger_6(nxt_state.lapse_momentum, spacing, 0)).retyped(Scalar),
                (nxt_state.shift - coeff * _kreiss_oliger_6(nxt_state.shift, spacing, 0)).retyped(Antivector),
                (nxt_state.shift_momentum - coeff * _kreiss_oliger_6(nxt_state.shift_momentum, spacing, 0)).retyped(Vector),
                (
                    (nxt_state.matter_field - c_mat * _kreiss_oliger_6(nxt_state.matter_field, spacing, 1)).retyped(Scalar)
                    if (has_matter and eps_ko_matter > 0.0) else nxt_state.matter_field
                ),
                (
                    (nxt_state.matter_momentum - c_mat * _kreiss_oliger_6(nxt_state.matter_momentum, spacing, 1)).retyped(Scalar)
                    if (has_matter and eps_ko_matter > 0.0) else nxt_state.matter_momentum
                ),
            )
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
                state, None, length=stride,
            )[0]
    else:
        @jax.jit
        def advance(state: GravityState, torus_balance: Scalar) -> GravityState:
            return jax.lax.scan(
                lambda cur, _: (one_step(cur, torus_balance, None, None, None), None),
                state, None, length=stride,
            )[0]

    return advance


def evolve(
    initial_state: GravityState,
    spacing: tuple[float, ...],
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
) -> Iterator[GravityState]:
    """Yields `n_frames` states stepped by the local fixed-point implicit symplectic midpoint integrator."""
    has_matter = initial_state.matter_field is not None
    use_sponge = sponge_data is not None
    advance = compiled_stepper(
        spacing, time_step, stride, n_fixed_point, mass, quartic,
        has_matter, use_sponge, eps_ko, eps_ko_matter,
    )
    state = initial_state
    yield state
    for _ in range(n_frames - 1):
        if use_sponge and sponge_data is not None:
            sponge_sigma, coframe_ref, lapse_ref = sponge_data
            state = advance(state, torus_balance, sponge_sigma, coframe_ref, lapse_ref)
        else:
            state = advance(state, torus_balance)
        yield state


def diagnostics(
    state: GravityState,
    spacing: tuple[float, ...],
    mass: float,
    quartic: float,
    torus_balance: Scalar,
) -> GravityDiagnostics:
    """Reads conserved Hamiltonian, optical metric, Einstein constraint, and matter energy from one state."""
    cell_vol = _cell_volume(spacing)
    lapse = state.lapse.clip(1e-6, 1e6).retyped(Scalar)
    coframe = coframe_map(state.coframe_steps, lapse)
    volume, _, _, inverse_metric = spacetime_metric(coframe, lapse)
    optical_metric = (lapse * lapse) * inverse_metric                           # [...] Antivector- <- Vector+

    ham_val = total_hamiltonian(state, spacing, mass, quartic, torus_balance, True)
    dh_dlapse = derivative(
        lambda lap: total_hamiltonian(
            state._replace(lapse=lap), spacing, mass, quartic, torus_balance, False,
        )
    )(state.lapse)
    ham_cons = (dh_dlapse(unit_scalar) / cell_vol).retyped(Scalar)
    harm_res = (2.0 * lapse * state.lapse_momentum.abs()).retyped(Scalar)

    if state.matter_field is not None and state.matter_momentum is not None:
        planes = _grid_planes()[:, None]
        inv_vol = volume.inverse()
        kin_comp = 0.5 * inv_vol.squared() * state.matter_momentum.squared()    # [n_components, ...] Scalar+
        df_c = (_diff_centered(state.matter_field, spacing, 1) * planes).sum(axis=0)
        grad_comp = 0.5 * (df_c & inverse_metric[None](df_c))                   # [n_components, ...] Scalar+
        norm_sq = state.matter_field.squared().sum(axis=0)
        pot_scale = 0.5 * (mass ** 2) * (1.0 + 0.5 * quartic * norm_sq)
        comp_energy = kin_comp + grad_comp + pot_scale[None] * state.matter_field.squared()
        n_comp = state.matter_field.shape[0]
        n_species = max(1, n_comp // 2)
        species = stack(
            [comp_energy[2 * idx:2 * idx + 2].sum(axis=0) for idx in range(n_species)],
            axis=0,
        ).retyped(Scalar)                                                       # [n_species, ...] Scalar+
        energy_density = species.sum(axis=0).retyped(Scalar)
    else:
        energy_density, species = None, None

    return GravityDiagnostics(
        hamiltonian=ham_val,
        volume=volume,
        lapse=lapse,
        optical_metric=optical_metric,
        hamiltonian_constraint=ham_cons,
        harmonic_residual=harm_res,
        energy_density=energy_density,
        species_density=species,
    )


# --- plumbing: initial data & radial equilibria ---------------------------------------
def _scalar_array(values: np.ndarray) -> Scalar:
    return mv.scalar(np.asarray(values, dtype=ctx.dtype)[..., None])


def flat_state(shape: tuple[int, ...]) -> GravityState:
    """Flat Minkowski spatial slice at rest on a periodic lattice of `shape`."""
    ones = _scalar_array(np.ones(shape, dtype=ctx.dtype))
    zeros = _scalar_array(np.zeros(shape, dtype=ctx.dtype))
    coframe_steps = (ones[None] * _grid_directions()).retyped(Antivector)
    coframe_momentum = (zeros[None] * _grid_planes()).retyped(Vector)
    shift = (zeros * basis_directions[0]).retyped(Antivector)
    shift_momentum = (zeros * basis_planes[0]).retyped(Vector)
    return GravityState(coframe_steps, coframe_momentum, ones, zeros, shift, shift_momentum, None, None)


def colliding_waves(
    shape: tuple[int, ...],
    lengths: tuple[float, ...],
    amplitude: float,
) -> tuple[tuple[float, ...], GravityState]:
    """Nonlinear colliding vacuum gravitational waves in any spatial dimension (`n_dim >= 2`)."""
    spacing = tuple(length / size for length, size in zip(lengths, shape))
    axes = [np.arange(size, dtype=np.float64) * step for size, step in zip(shape, spacing)]
    grids = np.meshgrid(*axes, indexing="ij")
    k0 = 2.0 * np.pi / lengths[0]
    k1 = 2.0 * np.pi / lengths[1]

    s_mat = np.broadcast_to(np.eye(dimension, dtype=np.float64), shape + (dimension, dimension)).copy()
    p_mat = np.zeros(shape + (dimension, dimension), dtype=np.float64)

    if dimension == 2:
        # Travelling conformal-shear wavepackets along x and y in 2+1D.
        w_x = amplitude * np.cos(k0 * grids[0])
        w_y = amplitude * np.cos(k1 * grids[1])
        s_mat[..., 0, 0] = np.exp(w_y)
        s_mat[..., 1, 1] = np.exp(-w_y + w_x)
        s_mat[..., 0, 1] = s_mat[..., 1, 0] = 0.5 * amplitude * np.sin(k0 * grids[0] + k1 * grids[1])
    else:
        # Two orthogonal `+` and `x` tidal wavepackets travelling along z and x in 3+1D / 4+1D.
        k2 = 2.0 * np.pi / lengths[2]
        h_plus = amplitude * np.cos(k2 * grids[2])
        h_cross = amplitude * np.cos(k0 * grids[0])
        s_mat[..., 0, 0] = np.exp(h_plus)
        s_mat[..., 1, 1] = np.exp(-h_plus)
        s_mat[..., 1, 2] = s_mat[..., 2, 1] = h_cross
        # Counter-propagating velocities along z and x.
        p_mat[..., 0, 0] = -k2 * amplitude * np.sin(k2 * grids[2])
        p_mat[..., 1, 1] = +k2 * amplitude * np.sin(k2 * grids[2])
        p_mat[..., 1, 2] = p_mat[..., 2, 1] = -k0 * amplitude * np.sin(k0 * grids[0])

    det_s = np.linalg.det(s_mat)
    s_t = np.moveaxis(s_mat, (-2, -1), (0, 1))                                  # [frame, coord, *shape]
    p_t = np.moveaxis(p_mat, (-2, -1), (0, 1))
    b_dir = basis_directions[:, None][(slice(None), slice(None)) + (None,) * dimension]
    b_pln = basis_planes[:, None][(slice(None), slice(None)) + (None,) * dimension]
    coframe_steps = (_scalar_array(s_t) * b_dir).sum(axis=0).retyped(Antivector)
    coframe_momentum = (_scalar_array(p_t) * b_pln).sum(axis=0).retyped(Vector)
    lapse = _scalar_array(np.maximum(det_s, 0.25))
    zeros = _scalar_array(np.zeros(shape, dtype=ctx.dtype))
    shift = (zeros * basis_directions[0]).retyped(Antivector)
    shift_momentum = (zeros * basis_planes[0]).retyped(Vector)
    return spacing, GravityState(coframe_steps, coframe_momentum, lapse, zeros, shift, shift_momentum, None, None)


def plane_wave(
    shape: tuple[int, ...],
    lengths: tuple[float, ...],
    mode: tuple[int, ...],
    amplitude: float,
) -> tuple[tuple[float, ...], GravityState]:
    """Small-amplitude transverse-traceless plane wave along `mode` in any dimension (`n_dim >= 3`)."""
    spacing = tuple(length / size for length, size in zip(lengths, shape))
    axes = [np.arange(size, dtype=np.float64) * step for size, step in zip(shape, spacing)]
    grids = np.meshgrid(*axes, indexing="ij")
    phase = sum(2.0 * np.pi * m * g / length for m, g, length in zip(mode, grids, lengths))
    strain = amplitude * np.cos(phase)

    s_mat = np.broadcast_to(np.eye(dimension, dtype=np.float64), shape + (dimension, dimension)).copy()
    # Transverse polarizations orthogonal to axis 0 (axis 1 vs axis 2).
    s_mat[..., 1, 1] = np.exp(strain)
    s_mat[..., 2, 2] = np.exp(-strain)
    s_t = np.moveaxis(s_mat, (-2, -1), (0, 1))
    b_dir = basis_directions[:, None][(slice(None), slice(None)) + (None,) * dimension]
    coframe_steps = (_scalar_array(s_t) * b_dir).sum(axis=0).retyped(Antivector)
    zeros = _scalar_array(np.zeros(shape, dtype=ctx.dtype))
    ones = _scalar_array(np.ones(shape, dtype=ctx.dtype))
    coframe_momentum = (zeros[None] * _grid_planes()).retyped(Vector)
    shift = (zeros * basis_directions[0]).retyped(Antivector)
    shift_momentum = (zeros * basis_planes[0]).retyped(Vector)
    return spacing, GravityState(coframe_steps, coframe_momentum, ones, zeros, shift, shift_momentum, None, None)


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
    n_grid: int,
    length: float,
    profiles: tuple[BosonStarProfile, ...],
    r_in_frac: float,
    r_out_frac: float,
    sigma_max: float,
) -> tuple[Scalar, Antivector, Scalar]:
    """Spherical outgoing radiative outer layer relaxing exterior fields to the total monopole."""
    h = length / n_grid
    mid = 0.5 * length
    xs = np.arange(n_grid, dtype=np.float64) * h
    xg, yg, zg = np.meshgrid(xs, xs, xs, indexing="ij")
    dx = ((xg - mid + mid) % length) - mid
    dy = ((yg - mid + mid) % length) - mid
    dz = ((zg - mid + mid) % length) - mid
    r_box = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    r_in, r_out = r_in_frac * mid, r_out_frac * mid
    t_w = np.clip((r_box - r_in) / max(r_out - r_in, 1e-6), 0.0, 1.0)
    ramp = t_w * t_w * (3.0 - 2.0 * t_w)
    sigma_arr = sigma_max * (ramp ** 2)

    r_safe = np.maximum(r_box, 0.25 * mid)
    a_mono = sum(np.interp(r_safe, p.r, p.a) for p in profiles)
    nu_mono = sum(np.interp(r_safe, p.r, p.nu) for p in profiles)
    psi_ref = _scalar_array(np.exp(a_mono))
    coframe_ref = (psi_ref[None] * _grid_directions()).retyped(Antivector)
    lapse_ref = _scalar_array(np.exp(nu_mono))
    return _scalar_array(sigma_arr), coframe_ref, lapse_ref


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
) -> tuple[tuple[float, float, float], GravityState, tuple[BosonStarProfile, BosonStarProfile]]:
    """Stamps two boosted 3+1D boson stars with harmonic shift and Bowen–York extrinsic curvature."""
    h = length / n_grid
    spacing = (h, h, h)
    prof_1 = boson_star_profile(u0_pair[0], mass, quartic, 48.0)
    prof_2 = boson_star_profile(u0_pair[1], mass, quartic, 48.0)
    m1, m2 = prof_1.mass_adm, prof_2.mass_adm
    m_tot = max(m1 + m2, 1e-6)

    mid = 0.5 * length
    w1, w2 = m2 / m_tot, m1 / m_tot
    centers = [(mid - w1 * separation, mid, mid), (mid + w2 * separation, mid, mid)]

    v_kepler = float(np.sqrt(m_tot / max(separation, 1e-6)))
    v_rel = min(orbit_factor * v_kepler, 0.45)
    vy_2 = w2 * v_rel
    vx_2 = -infall_fraction * vy_2
    vy_1 = -(m2 / max(m1, 1e-6)) * vy_2
    vx_1 = -(m2 / max(m1, 1e-6)) * vx_2
    velocities = [(vx_1, vy_1, 0.0), (vx_2, vy_2, 0.0)]

    xs = np.arange(n_grid, dtype=np.float64) * h
    xg, yg, zg = np.meshgrid(xs, xs, xs, indexing="ij")

    def wrap(delta: np.ndarray) -> np.ndarray:
        return ((delta + mid) % length) - mid

    def disp(coord: np.ndarray, center: float) -> np.ndarray:
        return (coord - center) if outer_sponge else wrap(coord - center)

    shape = (n_grid, n_grid, n_grid)
    a_tot = np.zeros(shape, dtype=np.float64)
    nu_tot = np.zeros(shape, dtype=np.float64)
    da_dt = np.zeros(shape, dtype=np.float64)
    beta_tot = np.zeros((3,) + shape, dtype=np.float64)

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
        r_box = np.sqrt(wrap(xg - mid) ** 2 + wrap(yg - mid) ** 2 + wrap(zg - mid) ** 2)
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

    psi = np.exp(a_tot)
    lapse_arr = np.exp(nu_tot)
    det_s = psi ** 3

    n_comp = 4 if two_species else 2
    phi_arr = np.zeros((n_comp,) + shape, dtype=np.float64)
    dphi_arr = np.zeros((n_comp,) + shape, dtype=np.float64)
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

    def d_cent(arr: np.ndarray, axis: int) -> np.ndarray:
        return (np.roll(arr, -1, axis=axis) - np.roll(arr, +1, axis=axis)) / (2.0 * h)

    dpsi = [d_cent(psi, a) for a in range(3)]
    dbeta = [[d_cent(beta_tot[b], a) for a in range(3)] for b in range(3)]
    adv_psi = sum(beta_tot[a] * dpsi[a] for a in range(3)) / np.maximum(psi, 1e-6)
    diag_adv = da_dt - adv_psi

    a_rem = np.zeros(shape + (3, 3), dtype=np.float64)
    for i in range(3):
        a_rem[..., i, i] = diag_adv
        for j in range(3):
            a_rem[..., i, j] -= 0.5 * (dbeta[j][i] + dbeta[i][j])
    tr_a = a_rem[..., 0, 0] + a_rem[..., 1, 1] + a_rem[..., 2, 2]
    scale = (det_s / np.maximum(lapse_arr * psi, 1e-6))[..., None, None]
    p_mat = scale * (a_rem - tr_a[..., None, None] * np.eye(3))

    pi_phi_arr = np.zeros_like(phi_arr)
    inv_lapse_det = det_s / np.maximum(lapse_arr, 1e-6)
    for c in range(n_comp):
        adv_c = sum(beta_tot[a] * d_cent(phi_arr[c], a) for a in range(3))
        pi_phi_arr[c] = inv_lapse_det * (dphi_arr[c] - adv_c)

    p_t = np.moveaxis(p_mat, (-2, -1), (0, 1))
    b_pln = basis_planes[:, None][(slice(None), slice(None)) + (None,) * 3]
    coframe_steps = (_scalar_array(psi)[None] * _grid_directions()).retyped(Antivector)
    coframe_momentum = (_scalar_array(p_t) * b_pln).sum(axis=0).retyped(Vector)
    lapse_ext = _scalar_array(lapse_arr)
    zeros = _scalar_array(np.zeros(shape, dtype=ctx.dtype))
    shift_ext = (_scalar_array(beta_tot) * _grid_directions()).sum(axis=0).retyped(Antivector)
    shift_mom = (zeros * basis_planes[0]).retyped(Vector)
    matter_field = _scalar_array(phi_arr)
    matter_momentum = _scalar_array(pi_phi_arr)
    state = GravityState(
        coframe_steps, coframe_momentum, lapse_ext, zeros,
        shift_ext, shift_mom, matter_field, matter_momentum,
    )
    return spacing, state, (prof_1, prof_2)
