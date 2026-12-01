"""Light rays and polarization in the Kerr geometry are traced in gauge theory gravity from a position gauge field and a rotation gauge bivector.

Events and directions are intrinsic antivectors, while momenta, planes, and spatial gradients are extrinsic vectors that pair with directions via `momentum & direction`. Gauge theory gravity writes the curved geometry on a flat background through a position gauge field `Antivector + null_dyad` that maps local-frame directions to Kerr directions; because the null dyad squares to zero, `Antivector - null_dyad` is its exact inverse. Dualizing a momentum via `-momentum.dual()` and carrying it through the position gauge field gives its local direction, whose negative half-square is the ray Hamiltonian. Differentiating with respect to momentum applies the gauge field once more to give the ray tangent, while pulling the momentum back through `null_gradient.adjugate()(momentum)` combines with the profile gradient to drive the momentum rate. Along each ray, a rotation gauge bivector turns and boosts the local frame per step, parallel-transporting the camera screen via `-connection.commutator(screen)`.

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

# One unit along the lab's time, and the spatial projection across the lab's slice of space.
time = -mv.t.dual()                                          # [] Antivector-
space = Antivector - time * (mv.t & Antivector)              # [] Antivector- <- Antivector-
# The camera's rest-frame axes before orientation: looking along -z, right +y, up -x.
camera_forward = -mv.z.dual()                                # [] Antivector-
camera_right = mv.y.dual()                                   # [] Antivector-
camera_up = -mv.x.dual()                                     # [] Antivector-


# --- math -----------------------------------------------------------------------------
def field_components(position: Antivector, spin: Spin, mass: float) -> tuple[Scalar, Scalar, Antivector, Vector, DirectionGradient, Bivector]:
    """Kerr–Schild geometry at `position` comprises the oblate radius, scalar profile, ingoing null direction, their gradients, and the null curl (`[...]`)."""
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
    # Exterior curl of the null plane, `-(Vector ^ null_gradient(Antivector).dual()).trace(1, 2)`.
    null_curl = ((radius_gradient ^ lever.dual()) - 2 * turning) / (radius_squared + spin_squared)  # [...] Bivector+
    return radius, profile, time - direction, profile_gradient, -direction_gradient, null_curl


def hamiltonian(position: Antivector, momentum: Vector, spin: Spin, mass: float) -> Scalar:
    """The ray Hamiltonian (`[...] Scalar+`) equals minus half the flat square of the momentum's local-frame direction."""
    return -local_heading(position, momentum, spin, mass).squared() / 2                     # [...] Scalar+


def rotation(profile: Scalar, null: Antivector, profile_gradient: Vector,
             null_gradient: DirectionGradient, null_curl: Bivector, direction: Antivector) -> Bivector:
    """The rotation gauge bivector (`[...] Bivector+`) is the plane in which the local frame turns or boosts along `direction`."""
    null_plane = -null.dual()                                                               # [...] Vector+
    projection = null_plane & direction                                                     # [...] Scalar+
    slope = profile_gradient * projection + profile * null_gradient.adjugate()(-direction.dual())  # [...] Vector+
    return -(slope ^ null_plane) - profile * null_curl * projection                         # [...] Bivector+


def rates(position: Antivector, momentum: Vector, spin: Spin, mass: float) -> tuple[Antivector, Vector]:
    """Hamiltonian ray dynamics at `position` pairs the coordinate tangent (`[...] Antivector-`) with the momentum rate (`[...] Vector+`)."""
    _, profile, null, profile_gradient, null_gradient, _ = field_components(position, spin, mass)
    gauge = Antivector + profile * null * (-null.dual() & Antivector)                       # [...] Antivector- <- Antivector-
    # Differentiating minus half the squared local direction with respect to momentum applies `gauge` a second time.
    heading = gauge(-momentum.dual())                                                       # [...] Antivector-
    tangent = gauge(heading)                                                                # [...] Antivector-
    overlap = momentum & null                                                               # [...] Scalar+
    # Gradient of `profile * overlap**2`, by the product rule with `null_gradient.adjugate()` pulling `momentum` back.
    gradient = (profile_gradient * overlap.squared()
                + 2 * profile * overlap * null_gradient.adjugate()(momentum))               # [...] Vector+
    return tangent, -gradient                                                               # [...] Antivector-, [...] Vector+


def polarized_rates(position: Antivector, momentum: Vector, screen: ScreenFrame,
                    spin: Spin, mass: float) -> tuple[Antivector, Vector, ScreenFrame]:
    """Past-directed ray motion carries the local camera screen (`[...] Antivector- <- Screen-`) by parallel transport per unit coordinate time."""
    _, profile, null, profile_gradient, null_gradient, null_curl = field_components(position, spin, mass)
    gauge = Antivector + profile * null * (-null.dual() & Antivector)                       # [...] Antivector- <- Antivector-
    heading = gauge(-momentum.dual())                                                       # [...] Antivector-
    tangent = gauge(heading)                                                                # [...] Antivector-
    overlap = momentum & null                                                               # [...] Scalar+
    gradient = (profile_gradient * overlap.squared()
                + 2 * profile * overlap * null_gradient.adjugate()(momentum))               # [...] Vector+
    connection = rotation(profile, null, profile_gradient, null_gradient, null_curl, heading)  # [...] Bivector+
    screen_rate = -connection.commutator(screen)                                            # [...] Antivector- <- Screen-
    clock = -(mv.t & tangent)                                                               # [...] Scalar+
    return tangent / clock, -gradient / clock, screen_rate / clock                          # [...] Antivector-, [...] Vector+, [...] Antivector- <- Screen-


def initial_momentum(position: Antivector, direction: Antivector, spin: Spin, mass: float) -> Vector:
    """Future-directed null momentum (`[...] Vector+`) with unit spatial `direction` in the local frame and unit coordinate energy."""
    _, profile, null, _, _, _ = field_components(position, spin, mass)
    local_null = time + direction                                                           # [...] Antivector-
    # Carried back out of the local frame by the inverse position gauge field and dualized to a momentum.
    carried = local_null - profile * null * (-null.dual() & local_null)                     # [...] Antivector-
    momentum = -carried.dual()                                                              # [...] Vector+
    return momentum / (momentum & time)                                                     # [...] Vector+


def camera_state(eye: Antivector, orientation: Rotor, n_width: int, n_height: int,
                 half_view: float, spin: Spin, mass: float) -> tuple[Antivector, Vector, ScreenFrame]:
    """Initial ray origins (`[n_height * n_width] Antivector-`), past-directed momenta (`[n_height * n_width] Vector+`), and local transverse screens (`[n_height * n_width] Antivector- <- Screen-`)."""
    _, profile, null, _, _, _ = field_components(eye, spin, mass)
    gauge_inverse = Antivector - profile * null * (-null.dual() & Antivector)               # [] Antivector- <- Antivector-
    carried_time = gauge_inverse(time)                                                      # [] Antivector-
    observer = carried_time / (-carried_time.squared()).square_root()                       # [] Antivector-
    boost = (1 - observer * time).normalized()                                              # [] Rotor+
    # One grid of rest-frame pixel sightlines feeds both the past-directed momenta and the transverse screens.
    horizontal = ((np.arange(n_width) + 0.5) / n_width * 2 - 1) * half_view * n_width / n_height
    vertical = (1 - (np.arange(n_height) + 0.5) / n_height * 2) * half_view
    grid = orientation >> (camera_forward + camera_right * horizontal[None, :] + camera_up * vertical[:, None])  # [n_height, n_width] Antivector-
    sightlines = (grid / grid.antinorm()).reshape(-1)                                       # [n_height * n_width] Antivector-
    # Future photons arrive opposite `sightlines`; boosting into the local frame and dualizing gives past-directed momenta.
    arriving = boost >> (time - sightlines)                                                 # [n_height * n_width] Antivector-
    future_momentum = -gauge_inverse(arriving).dual()                                       # [n_height * n_width] Vector+
    momentum = -future_momentum / (future_momentum & time)                                  # [n_height * n_width] Vector+
    # Turn the camera's forward axis onto each sightline and boost its right and up axes into the local frame.
    forward = orientation >> camera_forward                                                 # [] Antivector-
    halfway = sightlines + forward                                                          # [n_height * n_width] Antivector-
    turn = halfway * forward / halfway.antinorm()                                           # [n_height * n_width] Rotor+
    frame_rotor = boost * turn * orientation                                                # [n_height * n_width] Rotor+
    screen = frame_rotor >> (camera_right * (mv.x & Screen) + camera_up * (mv.y & Screen))  # [n_height * n_width] Antivector- <- Screen-
    return eye.broadcast_to(momentum.shape), momentum, screen


def local_heading(position: Antivector, momentum: Vector, spin: Spin, mass: float) -> Antivector:
    """Local orthonormal ray direction (`[...] Antivector-`) formed by dualizing `momentum` and carrying it through the position gauge field."""
    _, profile, null, _, _, _ = field_components(position, spin, mass)
    flat_direction = -momentum.dual()                                                       # [...] Antivector-
    return flat_direction + profile * null * (-null.dual() & flat_direction)                # [...] Antivector-
