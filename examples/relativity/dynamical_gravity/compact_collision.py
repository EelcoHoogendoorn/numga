"""Two gravitational wave packets collide in the extended plane.

The compact standing wave gives the packets a rest frequency. The clock rate and the
length of the circle respond to both packets and shift this frequency during the encounter.
"""

from __future__ import annotations

import numpy as np

from numga import stack, where

from .scenarios import core_for

core = core_for("x+y+z+w+t-", single_precision=True)
mv = core.mv


# --- math ---------------------------------------------------------------------------


def collision_slice(lattice: core.TorusLattice, lengths: tuple[float, float, float],
                    separation: float, impact: float, width: float, amplitude: float,
                    speed: float) -> core.GravityState:
    """Two offset pulses travel towards each other with zero net momentum around the circle.

    A standing wave modulates each polarization. The mean energy and current around the
    circle set the initial clock rate, compact stretch and shift by a weak-field estimate.
    """
    n_x, n_y, n_w = lattice.topology.shape
    length_x, length_y, circle = lengths
    x = (mv.x & lattice.positions).batch()                                      # [V] Scalar+
    y = (mv.y & lattice.positions).batch()                                      # [V] Scalar+
    w = (mv.w & lattice.positions).batch()                                      # [V] Scalar+
    sides = np.array([-1, 1], dtype=np.float32)[:, None]
    velocities = -speed * sides
    dx = x - sides * (separation / 2)                                           # [2, V] Scalar+
    dy = y - sides * (impact / 2)                                               # [2, V] Scalar+
    dx = where(dx > length_x / 2, dx - length_x, where(dx < -length_x / 2, dx + length_x, dx))
    dy = where(dy > length_y / 2, dy - length_y, where(dy < -length_y / 2, dy + length_y, dy))

    # Each pulse has one compact wavelength. Its motion along x contracts the envelope.
    gamma = 1 / np.sqrt(1 - speed ** 2)
    wave_number = 2 * np.pi / circle
    frequency = gamma * 2 * np.sin(np.pi / n_w) * n_w / circle
    envelope = amplitude * (-0.5 * ((gamma * dx).squared() + dy.squared()) / width ** 2).exp()
    envelope_rate = envelope * dx * (velocities * gamma ** 2 / width ** 2)
    standing = (w * wave_number).cos()                                          # [V] Scalar+
    phase = dx * (velocities * frequency)                                       # [2, V] Scalar+
    cosine, sine = phase.cos(), phase.sin()
    plus = standing * (envelope * cosine).sum(axis=0)                            # [V] Scalar+
    cross = standing * (envelope * sine).sum(axis=0)                             # [V] Scalar+
    plus_rate = standing * (envelope_rate * cosine + frequency * envelope * sine).sum(axis=0)
    cross_rate = standing * (envelope_rate * sine - frequency * envelope * cosine).sum(axis=0)

    # The envelope is constant around the circle. Solve for the two potentials
    # once in the extended plane, then repeat those values around each circle.
    strength = envelope.reshape(2, n_x, n_y, n_w)[:, :, :, 0].squared()
    density = 0.5 * (frequency ** 2 * (1 + speed ** 2) + wave_number ** 2) * strength
    current = (density * velocities[:, :, None]).sum(axis=0)                    # [n_x, n_y] Scalar+
    # The Laplacian of the shift is twice the current. The inverse Laplacian
    # already supplies the minus sign of the Fourier modes.
    sources = stack((density.sum(axis=0), 2 * current))                         # [2, n_x, n_y] Scalar+
    potential = plane_potentials(sources, (length_x, length_y))
    clock = potential[0].clip(-0.45, 0.35).exp()                                # [n_x, n_y] Scalar+
    drift = potential[1].clip(-0.25, 0.25)                                      # [n_x, n_y] Scalar+
    around = core.unit_scalar * np.ones(n_w, dtype=np.float32)
    lapse = (clock[..., None] * around).reshape(-1)                             # [V] Scalar+
    shift = (drift[..., None] * around).reshape(-1)                             # [V] Scalar+
    stretch = core.unit_scalar / lapse                                         # [V] Scalar+

    # The symmetric shear generator in the xy plane squares to a scalar.
    # Its exponential preserves area. At zero shear sinh(r) / r tends to one.
    square = plus.squared() + cross.squared()                                   # [V] Scalar+
    small = square < 1e-4
    radius = where(small, core.unit_scalar, square).square_root()
    mean = where(small, 1 + square / 2, radius.cosh())
    scale = where(small, 1 + square / 6, radius.sinh() / radius)
    slope = where(small, 1 / 3 + square / 30, (mean - scale) / radius.squared())
    along_x, along_y = mean + scale * plus, mean - scale * plus
    oblique = scale * cross

    # Converting the local shear rates to canonical momentum cancels the factors
    # of lapse and compact stretch. The trace correction keeps the frame symmetric.
    scale_rate = slope * (plus * plus_rate + cross * cross_rate)
    normal = (scale * plus_rate + scale_rate * plus) / mean
    tangent = (scale * cross_rate + scale_rate * cross) / mean
    trace = scale * (plus * normal + cross * tangent)
    stress_x = (normal - trace * along_y) / mean
    stress_y = (-normal - trace * along_x) / mean
    stress_xy = (tangent + trace * oblique) / mean

    x_step, y_step, _, w_step = core.basis_directions
    plane_x, plane_y = core.basis_planes[:2]                                    # [] Vector+, Vector+
    rest = core.flat_state(lattice)
    zero = rest.lapse_momentum.batch()                                          # [V] Scalar+
    steps = stack((along_x * x_step + oblique * y_step, oblique * x_step + along_y * y_step,
                   rest.coframe_steps[2].batch(), stretch * w_step)).field()      # [4] Antivector-[V]
    momentum = stack((stress_x * plane_x + stress_xy * plane_y, stress_xy * plane_x + stress_y * plane_y,
                      zero * plane_x, zero * plane_y)).field()                   # [4] Vector+[V]
    return core.carry_typed(rest._replace(coframe_steps=steps, coframe_momentum=momentum,
                                          lapse=lapse.field(), shift=(shift * x_step).field()))


def collision_fields(state: core.GravityState, shape: tuple[int, int, int]) -> tuple[core.Scalar, ...]:
    """The variance around a circle isolates the compact wave from the mean shear."""
    x_step, y_step, _, w_step = state.coframe_steps
    plus = ((mv.x & x_step) - (mv.y & y_step)).batch().reshape(*shape) / 2
    cross = ((mv.x & y_step) + (mv.y & x_step)).batch().reshape(*shape) / 2
    mean = plus.mean(axis=-1)
    variation = (plus - mean[..., None]).squared() + (cross - cross.mean(axis=-1)[..., None]).squared()
    stretch = (mv.w & w_step).batch().reshape(*shape).mean(axis=-1)
    lapse = state.lapse.batch().reshape(*shape).mean(axis=-1)
    return variation.mean(axis=-1), lapse, stretch, mean


# --- plumbing -----------------------------------------------------------------------


def plane_potentials(sources: core.Scalar, lengths: tuple[float, float]) -> core.Scalar:
    """Each periodic potential in the extended plane has zero mean."""
    n_x, n_y = sources.shape[-2:]
    slope_x = 2 * np.sin(np.pi * np.fft.fftfreq(n_x).astype(np.float32)) * n_x / lengths[0]
    slope_y = 2 * np.sin(np.pi * np.fft.fftfreq(n_y).astype(np.float32)) * n_y / lengths[1]
    square = slope_x[:, None] ** 2 + slope_y ** 2
    weights = np.divide(-1, square, out=np.zeros_like(square), where=square > 0)

    def solve(data):
        xp = sources.context.xp
        modes = xp.fft.fft2(data, axes=(-3, -2))
        return xp.fft.ifft2(modes * xp.asarray(weights, dtype=data.dtype)[..., None], axes=(-3, -2)).real

    return sources.map_kernel(solve, preserve_traits=True)
