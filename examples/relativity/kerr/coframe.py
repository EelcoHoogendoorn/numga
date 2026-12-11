"""Light rays and polarization in the Kerr geometry are traced from a coframe potential, its exterior derivative, and the resulting bivector connection.

Events and directions are intrinsic antivectors, while momenta, planes, and spatial gradients are extrinsic vectors that pair with directions via `momentum & direction`. Subtracting the square-zero Kerr–Schild null dyad from the identity forms the gravitational `coframe`, and adding the same dyad forms its exact inverse `frame`. Pulling `coframe.dual_inverse()` back through `coframe.adjugate()` gives the curved spacetime `metric` with mostly-plus Lorentzian signature matching `STA`, while the analytical exterior derivative of `coframe.adjugate()` pulled back through `frame.adjugate()` defines the first-order gravitational `field` that determines the torsion-free Levi-Civita `connection` algebraically. Carrying `connection` into the local orthonormal frame produces `local_connection`, which bends the ray's local null `heading` and rotates the camera's transverse `screen` under the same bivector commutator `turn.commutator(...)` while `frame(heading)` advances position; stepping `(heading, screen)` by Lorentz rotors preserves exact nullity and screen orthonormality along every ray.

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
# The Levi-Civita and local spin connections map a direction to the Lorentz bivector turning frames along it.
Connection = ga.gatype((Bivector, Antivector))               # Bivector+ <- Antivector-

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
    # Exterior curl of the null plane, `-(Vector ^ null_gradient(Antivector).dual()).trace()`.
    null_curl = ((radius_gradient ^ lever.dual()) - 2 * turning) / (radius_squared + spin_squared)  # [...] Bivector+
    return radius, profile, time - direction, profile_gradient, -direction_gradient, null_curl


def frame_connection(profile: Scalar, null: Antivector, profile_gradient: Vector,
                     null_gradient: DirectionGradient, null_curl: Bivector) -> Connection:
    """Torsion-free Levi-Civita connection (`[...] Bivector+ <- Antivector-`) determined algebraically from the exterior derivative of the Kerr–Schild coframe."""
    null_plane = -null.dual()                                                               # [...] Vector+
    null_dyad = profile * null * (null_plane & Antivector)                                  # [...] Antivector- <- Antivector-
    coframe = Antivector - null_dyad                                                        # [...] Antivector- <- Antivector-
    frame = Antivector + null_dyad                                                          # [...] Antivector- <- Antivector-
    metric = coframe.adjugate()(coframe.dual_inverse())                                     # [...] Vector+ <- Antivector-
    # Exterior derivative of `coframe.adjugate()`, pulled back through `frame.adjugate()`.
    weight_gradient = (profile_gradient * (Vector & null)
                       + profile * null_gradient.adjugate()(Vector))                        # [...] Vector+ <- Vector+
    coframe_derivative = -(weight_gradient ^ null_plane) - profile * null_curl * (Vector & null)  # [...] Bivector+ <- Vector+
    field = coframe_derivative(frame.adjugate())                                            # [...] Bivector+ <- Vector+
    metric_field = field(metric(Antivector))                                                # [...] Bivector+ <- Antivector-
    return 0.5 * (metric_field + (Vector ^ (metric_field & Antivector)).trace(..., ..., Antivector))  # [...] Bivector+ <- Antivector-


def local_connection(profile: Scalar, null: Antivector, profile_gradient: Vector,
                     null_gradient: DirectionGradient, null_curl: Bivector) -> Connection:
    """Local orthonormal spin connection (`[...] Bivector+ <- Antivector-`) carrying coordinate `connection` through the inverse coframe."""
    frame = Antivector + profile * null * (-null.dual() & Antivector)                       # [...] Antivector- <- Antivector-
    connection = frame_connection(profile, null, profile_gradient, null_gradient, null_curl)  # [...] Bivector+ <- Antivector-
    return frame.adjugate().outermorphism(Bivector)(connection)(frame)                      # [...] Bivector+ <- Antivector-


def flow(position: Antivector, heading: Antivector, spin: Spin, mass: float) -> tuple[Antivector, Bivector]:
    """Coordinate tangent (`[...] Antivector-`) and local Lorentz rate bivector (`[...] Bivector+`) along a local `heading`."""
    _, profile, null, profile_gradient, null_gradient, null_curl = field_components(position, spin, mass)
    frame = Antivector + profile * null * (-null.dual() & Antivector)                       # [...] Antivector- <- Antivector-
    tangent = frame(heading)                                                                # [...] Antivector-
    connection = frame_connection(profile, null, profile_gradient, null_gradient, null_curl)  # [...] Bivector+ <- Antivector-
    turn = frame.adjugate().outermorphism(Bivector)(connection(tangent))                    # [...] Bivector+
    return tangent, turn                                                                    # [...] Antivector-, [...] Bivector+


def camera_flow(position: Antivector, heading: Antivector, spin: Spin, mass: float) -> tuple[Antivector, Bivector]:
    """Past-directed coordinate tangent (`[...] Antivector-`) and local Lorentz rate bivector (`[...] Bivector+`) per unit coordinate time."""
    tangent, turn = flow(position, heading, spin, mass)                                     # [...] Antivector-, [...] Bivector+
    clock = -(mv.t & tangent)                                                               # [...] Scalar+
    return tangent / clock, turn / clock                                                    # [...] Antivector-, [...] Bivector+


def initial_heading(position: Antivector, direction: Antivector, spin: Spin, mass: float) -> Antivector:
    """Future-directed null local heading (`[...] Antivector-`) from unit spatial `direction` at unit coordinate energy."""
    local_null = time + direction                                                           # [...] Antivector-
    energy = -(momentum(position, local_null, spin, mass) & time)                           # [...] Scalar+
    return local_null / energy                                                              # [...] Antivector-


def camera_state(eye: Antivector, orientation: Rotor, n_width: int, n_height: int,
                 half_view: float, spin: Spin, mass: float) -> tuple[Antivector, Antivector, ScreenFrame]:
    """Initial ray origins (`[n_height * n_width] Antivector-`), past-directed local null headings (`[n_height * n_width] Antivector-`), and transverse screens (`[n_height * n_width] Antivector- <- Screen-`)."""
    _, profile, null, _, _, _ = field_components(eye, spin, mass)
    coframe = Antivector - profile * null * (-null.dual() & Antivector)                     # [] Antivector- <- Antivector-
    carried_time = coframe(time)                                                            # [] Antivector-
    observer = carried_time / (-carried_time.squared()).square_root()                       # [] Antivector-
    boost = (1 - observer * time).normalized()                                              # [] Rotor+
    # One grid of rest-frame pixel sightlines feeds both the past-directed headings and the transverse screens.
    horizontal = ((np.arange(n_width) + 0.5) / n_width * 2 - 1) * half_view * n_width / n_height
    vertical = (1 - (np.arange(n_height) + 0.5) / n_height * 2) * half_view
    grid = orientation >> (camera_forward + camera_right * horizontal[None, :] + camera_up * vertical[:, None])  # [n_height, n_width] Antivector-
    sightlines = (grid / grid.antinorm()).reshape(-1)                                       # [n_height * n_width] Antivector-
    # Future photons arrive opposite `sightlines`; reversing gives past-directed local null headings at unit coordinate energy.
    arriving = boost >> (time - sightlines)                                                 # [n_height * n_width] Antivector-
    energy = -(coframe.adjugate()(arriving.dual_inverse()) & time)                          # [n_height * n_width] Scalar+
    heading = -arriving / energy                                                            # [n_height * n_width] Antivector-
    # Turn the camera's forward axis onto each sightline and boost its right and up axes into the local coframe.
    forward = orientation >> camera_forward                                                 # [] Antivector-
    halfway = sightlines + forward                                                          # [n_height * n_width] Antivector-
    turn = halfway * forward / halfway.antinorm()                                           # [n_height * n_width] Rotor+
    frame_rotor = boost * turn * orientation                                                # [n_height * n_width] Rotor+
    screen = frame_rotor >> (camera_right * (mv.x & Screen) + camera_up * (mv.y & Screen))  # [n_height * n_width] Antivector- <- Screen-
    return eye.broadcast_to(heading.shape), heading, screen


def momentum(position: Antivector, heading: Antivector, spin: Spin, mass: float) -> Vector:
    """Canonical coordinate momentum (`[...] Vector+`) pulled back from a local orthonormal `heading`."""
    _, profile, null, _, _, _ = field_components(position, spin, mass)
    coframe = Antivector - profile * null * (-null.dual() & Antivector)                     # [...] Antivector- <- Antivector-
    return coframe.adjugate()(heading.dual_inverse())                                       # [...] Vector+
