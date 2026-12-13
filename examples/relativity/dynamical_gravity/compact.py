"""Transverse shear on a spatial torus with a compact circle.

The coframe carries a ruler for each of the four spatial directions even when the fields
vary along only two of them. A standing wave around the circle carries no net
compact momentum. Its spatial differences around the circle contribute to its frequency
and to the shear density used to measure the width of a packet.
"""

from __future__ import annotations

import jax
import numpy as np

from numga.backend.jax import derivative

from .scenarios import core_for

# The constraints resolve changes in the spatial scale of order the squared impulse.
core = core_for("x+y+z+w+t-")
mv = core.mv


# --- math ---------------------------------------------------------------------------


def constraints(lattice: core.TorusLattice, state: core.GravityState) -> tuple[core.Scalar, core.Scalar]:
    """The lapse and shift variations measure the vacuum constraints before harmonic gauge terms enter."""
    def energy(clocks):
        lapse, shift = clocks
        trial = state._replace(lapse=lapse, shift=shift)
        return core.total_hamiltonian(lattice, trial, 0, 0, core.zero_scalar, False)

    normal, spatial = derivative(energy)((state.lapse, state.shift))
    hamiltonian = normal.batch()(core.unit_scalar) / lattice.cell_volume
    momentum = spatial.batch()[..., None](core.basis_directions) / lattice.cell_volume
    return hamiltonian, momentum.squared().sum(axis=-1).square_root()


def initial_slice(lattice: core.TorusLattice, lengths: tuple[float, float],
                  impulse: core.Scalar, n_iterations: int) -> core.GravityState:
    """A conformally flat slice has uniform mean curvature and transverse shear momentum.
    The homogeneous expansion balances the mean shear energy in a periodic box.
    """
    n_x, n_w = lattice.topology.shape
    length, circle = lengths
    flat = core.flat_state(lattice)
    polarization = mv.y * (mv.y & core.basis_directions) - mv.z * (mv.z & core.basis_directions)  # [4] Vector+

    # Central inversion leaves the source invariant. The cosines at both signs of each
    # frequency therefore give the full inverse Laplacian apart from its constant mode.
    freq_x = np.fft.fftfreq(n_x)
    freq_w = np.fft.fftfreq(n_w)
    slopes_x = 2 * np.sin(np.pi * freq_x) * n_x / length
    slopes_w = 2 * np.sin(np.pi * freq_w) * n_w / circle
    eigenvalues = (slopes_x[:, None] ** 2 + slopes_w ** 2).ravel()[1:]
    phase_x = mv.x * (2 * np.pi * freq_x * n_x / length)                        # [n_x] Vector+
    phase_w = mv.w * (2 * np.pi * freq_w * n_w / circle)                        # [n_w] Vector+
    frequencies = (phase_x[:, None] + phase_w).reshape(-1)[1:]                  # [...] Vector+
    modes = (frequencies[:, None] & lattice.positions.batch()).cos()            # [..., V] Scalar+

    def slice_at(scale: core.Scalar, expansion_sq: core.Scalar) -> core.GravityState:
        # In four spatial dimensions a common expansion gives a trace momentum
        # of minus three times the expansion per direction, weighted by the spatial volume.
        trace_momentum = -3 * expansion_sq.square_root() * scale ** 3
        momentum = core.basis_planes * trace_momentum.field() + polarization * (impulse / scale).field()  # [4] Vector+[V]
        return core.carry_typed(flat._replace(
            coframe_steps=core.basis_directions * scale.field(), coframe_momentum=momentum,
        ))

    def correction(_: int, parameters: tuple[core.Scalar, core.Scalar]) -> tuple[core.Scalar, core.Scalar]:
        scale, expansion_sq = parameters
        residual, _ = constraints(lattice, slice_at(scale, expansion_sq))
        # Near flat space a change of scale contributes three times its Laplacian.
        # The constant part of the residual instead fixes the expansion.
        coefficients = (residual * modes).mean(axis=-1) / (3 * eigenvalues)
        scale_change = (coefficients[:, None] * modes).sum(axis=0)              # [V] Scalar+
        expansion_change = residual.mean() / (6 * (scale ** 4).mean())          # [] Scalar+
        return scale + scale_change, expansion_sq + expansion_change

    start = flat.lapse.batch(), impulse.squared().mean() / 6
    return slice_at(*jax.lax.fori_loop(0, n_iterations, correction, start))


def shear_profile(lattice: core.TorusLattice, state: core.GravityState,
                  lengths: tuple[float, float]) -> tuple[core.Scalar, ...]:
    """A quadratic measure of transverse shear counts both normal motion and spatial variation.
    The longitudinal distance follows lines of fixed compact coordinate on each time slice.
    """
    n_x, n_w = lattice.topology.shape
    length, circle = lengths
    coframe = core.coframe_map(state.coframe_steps, state.lapse)                # [V] Antivector- <- Antivector-
    volume, _, metric, inverse = core.spacetime_metric(coframe, state.lapse)
    ruler_y = mv.y & coframe(mv.y.dual())                                       # [V] Scalar+
    ruler_z = mv.z & coframe(mv.z.dual())                                       # [V] Scalar+
    strain = (ruler_y / ruler_z).log() / 2                                      # [V] Scalar+
    stress_y = state.coframe_momentum[1].batch() & mv.y.dual()                  # [V] Scalar+
    stress_z = state.coframe_momentum[2].batch() & mv.z.dual()                  # [V] Scalar+
    rate = (stress_y * ruler_y - stress_z * ruler_z) / (2 * volume)             # [V] Scalar+

    forward = (lattice.grad_forward * strain.field()).batch()                   # [V] Vector+
    backward = (lattice.grad_backward * strain.field()).batch()                 # [V] Vector+
    slope_sq = ((forward & inverse(forward)) + (backward & inverse(backward))) / 2  # [V] Scalar+
    density = (volume * (rate.squared() + slope_sq)).reshape(n_x, n_w)          # [n_x, n_w] Scalar+
    profile = density.mean(axis=1)                                              # [n_x] Scalar+

    step = (metric(mv.x.dual()) & mv.x.dual()).square_root().reshape(n_x, n_w) * (length / n_x)
    distance = step.cumsum(axis=0) - step / 2
    distance = distance - distance[n_x // 2]
    width = ((distance.squared() * density).sum() / density.sum()).square_root()  # [] Scalar+
    circumference = (metric(mv.w.dual()) & mv.w.dual()).square_root().reshape(n_x, n_w).mean(axis=1) * circle
    lapse = state.lapse.batch().reshape(n_x, n_w).mean(axis=1)
    return profile, width, lapse, circumference


def linear_width(lattice: core.TorusLattice, lengths: tuple[float, float],
                 envelope: core.Scalar, times: np.ndarray) -> core.Scalar:
    """Each Fourier component of a weak packet oscillates at the root sum of squared edge slopes."""
    n_x, n_w = lattice.topology.shape
    length, circle = lengths
    spacing = length / n_x
    x = (mv.x & lattice.positions).batch().reshape(n_x, n_w)[:, 0]              # [n_x] Scalar+
    frequency = np.fft.fftfreq(n_x)
    slopes_x = 2 * np.sin(np.pi * frequency) / spacing
    slopes_w = 2 * np.sin(np.pi * np.array([0, 1], dtype=np.float64) / n_w) * n_w / circle
    omega = np.sqrt(slopes_x ** 2 + slopes_w[:, None] ** 2)
    wavenumber = 2 * np.pi * frequency[:, None] / spacing
    modes = (x * wavenumber).cos()                                              # [n_x, n_x] Scalar+
    forward = (((x + spacing) * wavenumber).cos() - modes) / spacing
    backward = (modes - ((x - spacing) * wavenumber).cos()) / spacing
    weights = (modes * envelope.reshape(n_x, n_w)[:, 0]).mean(axis=1)
    phase = times[:, None, None] * omega
    rate = (weights * np.cos(phase))[..., None]
    strain = (weights * (times[:, None, None] * np.sinc(phase / np.pi)))[..., None]

    # The impulse has zero initial displacement. Its static longitudinal mode is
    # included by the finite zero-frequency limit of sin(phase) divided by frequency.
    speed = (rate * modes).sum(axis=2)
    signal = (strain * modes).sum(axis=2)
    gradient_sq = ((strain * forward).sum(axis=2).squared() + (strain * backward).sum(axis=2).squared()) / 2
    profile = speed.squared() + gradient_sq + (signal * slopes_w[:, None]).squared()
    return ((x.squared() * profile).sum(axis=-1) / profile.sum(axis=-1)).square_root()
