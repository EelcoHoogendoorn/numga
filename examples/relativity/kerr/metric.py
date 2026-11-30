"""Light rays and polarization in the Kerr geometry are traced directly from the physical metric and its Levi-Civita connection.

Events and coordinate directions are intrinsic antivectors, while covector momenta and spatial gradients are extrinsic vectors that pair with directions via `momentum & direction`. The physical metric maps coordinate directions to covectors, and its exact single-dyad inverse maps covector momenta to coordinate ray tangents, giving the ray Hamiltonian as half the momentum's pairing with its tangent. Directional derivatives of the metric assemble the torsion-free Christoffel connection, which parallel-transports coordinate screen directions along each ray, while an orthonormal Kerr–Schild source frame fixes the static camera's rest-frame angles and local polarization readout.

Ingoing Cartesian Kerr–Schild coordinates cover the future horizon on the positive radial branch away from the singular ring, in units with gravitational constant and speed of light set to one. The hole's spin per unit mass is an intrinsic spatial patch whose dual inverse is the turning plane, following Pelle et al., Skylight (2022), equations 24–26, https://arxiv.org/abs/2206.06429.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra, NumpyContext
from numga.algebras import STA as ga

mv = NumpyContext(ga).multivector
Scalar = ga.gatype.scalar()                                  # Scalar+
Vector = ga.gatype.vector()                                  # Vector+
Bivector = ga.gatype.bivector()                              # Bivector+
Antivector = ga.gatype.antivector()                          # Antivector-
# The hole's spin per unit mass: intrinsic, the patch of the spatial plane it turns in.
Spin = Bivector.derive.within(Algebra("x+y+z+")).derive.dual  # Antibivector-
Rotor = ga.gatype.rotor()                                    # Rotor+
# The camera's slices x and y, which read screen directions: extrinsic vectors.
ScreenSlice = Vector.derive.within(Algebra("x+y+"))          # Vector+
# Directions on the camera's screen, along its own x and y: intrinsic antivectors.
Screen = ScreenSlice.derive.dual                             # Antivector-
ScreenFrame = ga.gatype((Antivector, Screen))                # Antivector- <- Screen-
DirectionGradient = ga.gatype((Antivector, Antivector))      # Antivector- <- Antivector-
# The physical metric and its inverse connect complementary spacetime types.
Metric = ga.gatype((Vector, Antivector))                     # Vector+ <- Antivector-
InverseMetric = ga.gatype((Antivector, Vector))              # Antivector- <- Vector+

# One unit along the lab's time, and the spatial projection across the lab's slice of space.
time = -mv.t.dual()                                          # [] Antivector-
space = Antivector - time * (mv.t & Antivector)              # [] Antivector- <- Antivector-
# The camera's rest-frame axes before orientation: looking along -z, right +y, up -x.
camera_forward = -mv.z.dual()                                # [] Antivector-
camera_right = mv.y.dual()                                   # [] Antivector-
camera_up = -mv.x.dual()                                     # [] Antivector-


# --- math -----------------------------------------------------------------------------
def field_components(position: Antivector, spin: Spin, mass: float) -> tuple[Scalar, Scalar, Antivector, Vector, DirectionGradient]:
    """Kerr–Schild geometry at `position` comprises the oblate radius, scalar profile, ingoing null direction, and their gradients (`[...]`)."""
    spatial = space(position)                                                               # [...] Antivector-
    # The plane the hole turns in, whose dual is its spin.
    turning = spin.dual_inverse()                                                           # [...] Bivector+
    # Volume spanned with the turning plane and the position's height off it along the spin.
    volume = spatial.anticommutator(turning)                                                # [...] Vector+
    height = volume ^ turning                                                               # [...] Antivector-
    spin_squared = spin.squared()                                                           # [...] Scalar+
    offset = spatial.squared() - spin_squared                                               # [...] Scalar+
    discriminant = (offset.squared() - 4 * volume.squared()).square_root()                  # [...] Scalar+
    radius_squared = (offset + discriminant) / 2                                            # [...] Scalar+
    radius = radius_squared.square_root()                                                   # [...] Scalar+
    radius_gradient = (radius_squared * spatial - height).dual() / (radius * discriminant)  # [...] Vector+
    # Frame dragging twists the outgoing spatial direction against the turning plane.
    direction = (radius * spatial - spatial.commutator(turning) - height / radius) / (radius_squared + spin_squared)  # [...] Antivector-
    lever = spatial - 2 * radius * direction + height / radius_squared                      # [...] Antivector-
    direction_gradient = (
        lever * (radius_gradient & Antivector)
        + radius * space - space.commutator(turning)
        - (space.anticommutator(turning) ^ turning) / radius
    ) / (radius_squared + spin_squared)                                                     # [...] Antivector- <- Antivector-
    denominator = radius_squared.squared() - volume.squared()                               # [...] Scalar+
    profile = mass * radius**3 / denominator                                                # [...] Scalar+
    profile_gradient = profile * (3 * radius_gradient / radius
        - (4 * radius**3 * radius_gradient - 2 * height.dual()) / denominator)              # [...] Vector+
    return radius, profile, time - direction, profile_gradient, -direction_gradient


def metric(profile: Scalar, null: Antivector) -> Metric:
    """The physical Kerr–Schild metric (`[...] Vector+ <- Antivector-`) with positive timelike square."""
    null_plane = -null.dual()                                                               # [...] Vector+
    return -Antivector.dual() - 2 * profile * null_plane * (null_plane & Antivector)        # [...] Vector+ <- Antivector-


def inverse_metric(profile: Scalar, null: Antivector) -> InverseMetric:
    """The inverse Kerr–Schild metric (`[...] Antivector- <- Vector+`) mapping a covector momentum to its coordinate tangent."""
    return -Vector.dual() + 2 * profile * null * (Vector & null)                            # [...] Antivector- <- Vector+


def hamiltonian(position: Antivector, momentum: Vector, spin: Spin, mass: float) -> Scalar:
    """The ray Hamiltonian (`[...] Scalar+`) equals half the momentum's pairing with its inverse-metric tangent."""
    _, profile, null, _, _ = field_components(position, spin, mass)
    tangent = inverse_metric(profile, null)(momentum)                                       # [...] Antivector-
    return (momentum & tangent) / 2                                                         # [...] Scalar+


def metric_change(profile: Scalar, null: Antivector, profile_gradient: Vector,
                  null_gradient: DirectionGradient, step_direction: Antivector, direction: Antivector) -> Vector:
    """Directional derivative along `step_direction` of the metric (`[...] Vector+`) evaluated on a fixed coordinate `direction`."""
    null_plane = -null.dual()                                                               # [...] Vector+
    plane_change = -null_gradient(step_direction).dual()                                    # [...] Vector+
    return -2 * (
        (profile_gradient & step_direction) * null_plane * (null_plane & direction)
        + profile * (plane_change * (null_plane & direction)
                     + null_plane * (plane_change & direction)))                            # [...] Vector+


def christoffel(profile: Scalar, null: Antivector, profile_gradient: Vector,
                null_gradient: DirectionGradient, step_direction: Antivector, direction: Antivector) -> Antivector:
    """Torsion-free Levi-Civita connection (`[...] Antivector-`) assembled from metric derivatives in Cartesian Kerr–Schild coordinates."""
    null_plane = -null.dual()                                                               # [...] Vector+
    step_reading, direction_reading = null_plane & step_direction, null_plane & direction   # [...] Scalar+, [...] Scalar+
    step_gradient = null_gradient.adjugate()(-step_direction.dual())                        # [...] Vector+
    direction_gradient = null_gradient.adjugate()(-direction.dual())                        # [...] Vector+
    # Gradient of the scalar metric reading with both coordinate directions held fixed.
    reading_gradient = -2 * (
        profile_gradient * step_reading * direction_reading
        + profile * (step_gradient * direction_reading
                     + step_reading * direction_gradient))                                  # [...] Vector+
    # Two directional derivatives less the scalar reading's gradient, raised by the inverse metric.
    return inverse_metric(profile, null)(
        metric_change(profile, null, profile_gradient, null_gradient, step_direction, direction)
        + metric_change(profile, null, profile_gradient, null_gradient, direction, step_direction)
        - reading_gradient) / 2                                                             # [...] Antivector-


def rates(position: Antivector, momentum: Vector, spin: Spin, mass: float) -> tuple[Antivector, Vector]:
    """Hamiltonian ray dynamics at `position` pairs the inverse-metric tangent (`[...] Antivector-`) with the momentum rate (`[...] Vector+`)."""
    _, profile, null, profile_gradient, null_gradient = field_components(position, spin, mass)
    tangent = inverse_metric(profile, null)(momentum)                                       # [...] Antivector-
    overlap = momentum & null                                                               # [...] Scalar+
    # Gradient of `profile * overlap**2`, by the product rule with `null_gradient.adjugate()` pulling `momentum` back.
    gradient = (profile_gradient * overlap.squared()
                + 2 * profile * overlap * null_gradient.adjugate()(momentum))               # [...] Vector+
    return tangent, -gradient                                                               # [...] Antivector-, [...] Vector+


def polarized_rates(position: Antivector, momentum: Vector, screen: ScreenFrame,
                    spin: Spin, mass: float) -> tuple[Antivector, Vector, ScreenFrame]:
    """Past-directed metric ray motion carries the coordinate screen (`[...] Antivector- <- Screen-`) by Levi-Civita transport per unit coordinate time."""
    _, profile, null, profile_gradient, null_gradient = field_components(position, spin, mass)
    tangent = inverse_metric(profile, null)(momentum)                                       # [...] Antivector-
    overlap = momentum & null                                                               # [...] Scalar+
    gradient = (profile_gradient * overlap.squared()
                + 2 * profile * overlap * null_gradient.adjugate()(momentum))               # [...] Vector+
    screen_rate = -christoffel(profile, null, profile_gradient, null_gradient, tangent, screen)  # [...] Antivector- <- Screen-
    clock = -(mv.t & tangent)                                                               # [...] Scalar+
    return tangent / clock, -gradient / clock, screen_rate / clock                          # [...] Antivector-, [...] Vector+, [...] Antivector- <- Screen-


def initial_momentum(position: Antivector, direction: Antivector, spin: Spin, mass: float) -> Vector:
    """Future-directed null covector (`[...] Vector+`) from unit spatial `direction` in the local source frame at unit coordinate energy."""
    _, profile, null, _, _ = field_components(position, spin, mass)
    local_null = time + direction                                                           # [...] Antivector-
    # Push into coordinates through the Kerr–Schild source frame and lower with the physical metric.
    coordinate_null = local_null + profile * null * (-null.dual() & local_null)             # [...] Antivector-
    momentum = metric(profile, null)(coordinate_null)                                       # [...] Vector+
    return momentum / (momentum & time)                                                     # [...] Vector+


def camera_state(eye: Antivector, orientation: Rotor, n_width: int, n_height: int,
                 half_view: float, spin: Spin, mass: float) -> tuple[Antivector, Vector, ScreenFrame]:
    """Initial ray origins (`[n_height * n_width] Antivector-`), past-directed momenta (`[n_height * n_width] Vector+`), and coordinate screens (`[n_height * n_width] Antivector- <- Screen-`)."""
    _, profile, null, _, _ = field_components(eye, spin, mass)
    null_dyad = profile * null * (-null.dual() & Antivector)                                # [] Antivector- <- Antivector-
    source_frame = Antivector + null_dyad                                                   # [] Antivector- <- Antivector-
    source_components = Antivector - null_dyad                                              # [] Antivector- <- Antivector-
    eye_metric = metric(profile, null)                                                      # [] Vector+ <- Antivector-
    observer = source_components(time) / (eye_metric(time) & time).square_root()            # [] Antivector-
    boost = (1 - observer * time).normalized()                                              # [] Rotor+
    # One grid of rest-frame pixel sightlines feeds both the past-directed momenta and the coordinate screens.
    horizontal = ((np.arange(n_width) + 0.5) / n_width * 2 - 1) * half_view * n_width / n_height
    vertical = (1 - (np.arange(n_height) + 0.5) / n_height * 2) * half_view
    grid = orientation >> (camera_forward + camera_right * horizontal[None, :] + camera_up * vertical[:, None])  # [n_height, n_width] Antivector-
    sightlines = (grid / grid.antinorm()).reshape(-1)                                       # [n_height * n_width] Antivector-
    # Future photons arrive opposite `sightlines`; boosting into the source frame and lowering gives past-directed momenta.
    arriving = boost >> (time - sightlines)                                                 # [n_height * n_width] Antivector-
    future_momentum = eye_metric(source_frame(arriving))                                    # [n_height * n_width] Vector+
    momentum = -future_momentum / (future_momentum & time)                                  # [n_height * n_width] Vector+
    # Turn the camera's forward axis onto each sightline, boost its axes, and push the screen into coordinates.
    forward = orientation >> camera_forward                                                 # [] Antivector-
    halfway = sightlines + forward                                                          # [n_height * n_width] Antivector-
    turn = halfway * forward / halfway.antinorm()                                           # [n_height * n_width] Rotor+
    frame_rotor = boost * turn * orientation                                                # [n_height * n_width] Rotor+
    local_screen = frame_rotor >> (camera_right * (mv.x & Screen) + camera_up * (mv.y & Screen))  # [n_height * n_width] Antivector- <- Screen-
    return eye.broadcast_to(momentum.shape), momentum, source_frame(local_screen)


def local_crossing(position: Antivector, momentum: Vector, screen: ScreenFrame,
                   spin: Spin, mass: float) -> tuple[Antivector, ScreenFrame]:
    """Local orthonormal ray heading (`[...] Antivector-`) and screen (`[...] Antivector- <- Screen-`) resolved from coordinate metric states at `position`."""
    _, profile, null, _, _ = field_components(position, spin, mass)
    source_components = Antivector - profile * null * (-null.dual() & Antivector)           # [...] Antivector- <- Antivector-
    heading = source_components(inverse_metric(profile, null)(momentum))                    # [...] Antivector-
    return heading, source_components(screen)                                               # [...] Antivector-, [...] Antivector- <- Screen-
