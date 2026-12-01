"""Polarized light transmitted through a loaded transparent plate reveals its stress as fringes of colour.

In-plane stress in a thin isotropic plate is modelled as a linear map `Traction- <- Cut+` from extrinsic cut planes to
intrinsic traction directions. A point load pressing on the plate spreads into it as one dyad per direction, Flamant's
`(force & radial) / distance * radial * (Cut & radial)`: each direction away from the load carries a traction along
itself, in proportion to the work `force & radial` the force does along it. A disk pressed at its rim by loads in
balance is the sum of their spreads and an isotropic tension `Cut.dual()` that frees its rim; a plate with a hole is
Kirsch's sum of radial, tangential and shear dyads. The spatial metric enters where the principal stresses are found,
as the pencil `(Cut & stress(Cut)).eigh(Cut | Cut)`.

Light crossing the plate is modelled in spacetime, with complex coefficients holding the field now and a quarter period
later. The electric field is an extrinsic bivector, read through the worldsheet `axis & time` that a polarizer's axis
sweeps, `field & (axis & time)`. The plate splits the light over its two principal directions and delays each in
proportion to its principal stress; the analyser adds the two paths again, so only their difference of delay, set by
the difference of the principal stresses, reaches the transmitted intensity.
"""

from __future__ import annotations

import numpy as np

from numga import Algebra, NumpyContext
from numga.algebras import STA as ga

# Complex coefficients hold the in-phase and quarter-period electric field amplitudes.
mv = NumpyContext(ga, dtype=np.complex128).multivector
Scalar = ga.gatype.scalar()                                # Scalar+
Cut = ga.gatype.vector().derive.within(Algebra("x+y+"))    # Vector+
Planar = Cut.derive.dual                                   # Antivector-
Traction = Planar                                          # Antivector-
Stress = ga.gatype((Traction, Cut))                        # Traction- <- Cut+
Field = ga.gatype.bivector()                               # Bivector+
OpticalMap = ga.gatype((Field, Field))                     # Field+ <- Field+

# Rest-frame time direction pairing to one with mv.t, and eighth/quarter turns in the plate.
time = -mv.t.dual()                                        # [] Antivector-
eighth_turn = (mv.xy * (-np.pi / 8)).exp()                 # [] Rotor+
quarter_turn = (mv.xy * (-np.pi / 4)).exp()                # [] Rotor+
# Electric field polarized along a planar direction, dual to the worldsheet plane swept in time.
axis_field = (Planar & time).dual()                        # [] Field+ <- Planar-
polarizer = axis_field * ((Planar & time) & Field)         # [] Field+ <- (Planar-, Planar-, Field+)


# --- math -----------------------------------------------------------------------------
def disk_stress(positions: Planar, radius: np.ndarray, contacts: Planar, forces: Cut) -> Stress:
    """Point loads `forces` (`[..., n_loads] Cut+`) in balance, pressing at the rim points `contacts` (`[...,
    n_loads] Planar-`) of a disk of `radius` (`[...]`) centred at the origin, stress the disk at `positions` (`[...]
    Planar-`) by the sum of Flamant's radial spreads and an isotropic tension (`[...] Traction- <- Cut+`)."""
    offsets = positions[..., None] - contacts                                     # [..., n_loads] Planar-
    distances = offsets.antinorm()                                                # [..., n_loads] Scalar+
    radial = offsets / distances                                                  # [..., n_loads] Planar-
    # Each direction away from a load carries a traction along itself, in proportion to the work the force does
    # along it and falling off as the distance.
    spreads = -(2 / np.pi) * (forces & radial) / distances * radial * (Cut & radial)  # [..., n_loads] Traction- <- Cut+
    # On the rim each spread presses in proportion to the chord from its load, so balanced loads leave a uniform
    # pressure there, which an isotropic tension takes away.
    tension = -(forces & contacts).sum(axis=-1) / (2 * np.pi * radius**2)         # [...] Scalar+
    return spreads.sum(axis=-1) + tension * Cut.dual()                            # [...] Traction- <- Cut+


def kirsch_stress(positions: Planar, radius: float, remote: Stress) -> Stress:
    """Kirsch's exterior solution maps `positions` (`[...] Planar-`) outside a traction-free hole of `radius` under
    `remote` load to the local stress (`[...] Traction- <- Cut+`)."""
    distance = positions.antinorm()                                               # [...] Scalar+
    radial = positions / distance                                                 # [...] Planar-
    tangent = quarter_turn >> radial                                              # [...] Planar-
    radius_ratio = (radius / distance).squared()                                  # [...] Scalar+

    # Cut planes orthogonal to the radial and tangential directions introduce the spatial metric.
    radial_cut, tangent_cut = radial.dual_inverse(), tangent.dual_inverse()       # [...] Cut+, Cut+
    # Resolve the remote stress on those cuts; half the stress form's trace gives the mean stress.
    mean = (Cut & remote(Cut)).contract() / 2                                     # [...] Scalar+
    anisotropy = (radial_cut & remote(radial_cut)) - mean                         # [...] Scalar+
    shear = radial_cut & remote(tangent_cut)                                      # [...] Scalar+
    radial_stress = (mean * (1 - radius_ratio)
                     + anisotropy * (1 - 4 * radius_ratio + 3 * radius_ratio.squared()))  # [...] Scalar+
    tangential_stress = (mean * (1 + radius_ratio)
                         - anisotropy * (1 + 3 * radius_ratio.squared()))         # [...] Scalar+
    shear_stress = shear * (1 + 2 * radius_ratio - 3 * radius_ratio.squared())    # [...] Scalar+

    # Metric-free dyads reconstruct the stress map with vanishing traction on the circular rim.
    return (radial_stress * radial * (Cut & radial)
            + tangential_stress * tangent * (Cut & tangent)
            + shear_stress * (radial * (Cut & tangent) + tangent * (Cut & radial)))  # [...] Traction- <- Cut+


def principal_stresses(stress: Stress) -> tuple[Scalar, Planar]:
    """Solving `(Cut & stress(Cut)).eigh(Cut | Cut)` yields the ascending `[..., 2] Scalar+` principal stresses and
    `[..., 2] Planar-` principal directions."""
    principal, cuts = (Cut & stress(Cut)).eigh(Cut | Cut)                         # [..., 2] Scalar+, Cut+
    return principal, cuts.dual()                                                 # [..., 2] Scalar+, Planar-


def quarter_wave_plates(axis: Planar) -> tuple[OpticalMap, OpticalMap]:
    """Crossed quarter-wave plates at an eighth turn to a polarizer along `axis` (`[...] Planar-`): the entrance plate
    turns its light circular and the exit plate, with fast and slow axes swapped, undoes that (`[...] Field+ <-
    Field+` each)."""
    fast_axis = eighth_turn >> axis                                               # [...] Planar-
    slow_axis = quarter_turn >> fast_axis                                         # [...] Planar-
    entrance = polarizer(fast_axis, fast_axis) + 1j * polarizer(slow_axis, slow_axis)   # [...] Field+ <- Field+
    exit = polarizer(slow_axis, slow_axis) + 1j * polarizer(fast_axis, fast_axis)       # [...] Field+ <- Field+
    return entrance, exit


def principal_paths(directions: Planar, incident: Field, exit_optics: OpticalMap, analyser: Planar) -> Scalar:
    """The `incident` field (`[...] Field+`) splits over the plate's two principal `directions` (`[..., 2] Planar-`);
    `exit_optics` carries each part to the `analyser` (`[...] Planar-`), which reads the amplitude of each path
    (`[..., 2] Scalar+`)."""
    principal_fields = axis_field(directions) * ((directions & time) & incident[..., None])   # [..., 2] Field+
    return exit_optics(principal_fields) & (analyser[..., None] & time)           # [..., 2] Scalar+


def transmitted(principal: Scalar, paths: Scalar, delay_per_stress: np.ndarray) -> Scalar:
    """Delaying each path's amplitude (`[..., 2] Scalar+`) by `delay_per_stress` (`[n_wavelengths]`, a phase per
    unit stress at each wavelength) times its principal stress (`[..., 2] Scalar+`), and adding the two, transmits
    the intensity at each wavelength (`[..., n_wavelengths] Scalar+`)."""
    delays = (principal[..., None, :] * (1j * delay_per_stress[:, None])).exp()   # [..., n_wavelengths, 2] Scalar+
    amplitude = (delays * paths[..., None, :]).sum(axis=-1)                       # [..., n_wavelengths] Scalar+
    # The intensity adds the squares of the field now and a quarter period later.
    return amplitude.real().squared() + (-1j * amplitude).real().squared()        # [..., n_wavelengths] Scalar+
