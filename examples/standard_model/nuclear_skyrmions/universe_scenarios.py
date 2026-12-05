"""Four dynamical three-sphere Skyrmion universe scenes and hero figures for `skyrmion_universe`.

Constructs the Polyhedral Zoo, the isolated `^7Li` dodecahedron, the `^12C` fullerene cage, live `^2H + ^2H -> ^4He`
nuclear fusion, and a localized translational poke experiment on one uniform closed three-sphere simplicial topology.
Running `main()` saves the dual-mode zoo hero figure and the live locked-camera translational-poke animation to the
shared `plots/` directory and verifies exact topological winding conservation, symplectic energy conservation, and
positive recoil.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import add, mul
from time import perf_counter

import jax
import numpy as np

from numga.topology import Simplicial
from examples.standard_model.nuclear_skyrmions import universe as core

mv = core.mv

# Generic target rotor in `Spin(3)` used for exact integer topological winding counts.
target = (mv.ad * 0.71 + mv.de * 0.31 + mv.ea * 0.19).exp()          # [] Chiral+

# Lightweight local three-sphere (`n_axis = 8`: `V = 2,800, T = 16,464`) and high-resolution WebGPU sphere (`n_axis = 12`: `V = 10,736, T = 63,888`).
default_n_axis = 8
web_n_axis = 12


@dataclass(frozen=True)
class Scene:
    """Relaxed Skyrmion field, initial turning rate, tetrahedral geometry, and viewing setup for one scene."""

    scene_id: str
    label: str
    description: str
    baryon_expected: int
    radius: float
    pion_mass: float
    dt: float
    n_substeps: int
    eye_distance: float
    azimuth: float
    elevation: float
    field_of_view_degrees: float
    baryon_floor_share: float
    potential_floor_share: float
    field: core.Chiral
    rate: core.Rate
    coframe: core.Plane
    volumes: core.Scalar
    cells: core.Scalar
    radial_scales: core.Scalar


def geodesic_motor(coordinates: tuple[float, float, float, float]) -> core.Motor:
    """Geodesic `Spin(4)` motor carrying `origin` along the shortest great circle to unit `coordinates`."""
    place = mv(core.Plane, coordinates).dual()                       # [] Point-
    return ((place / place.antinorm()) / core.origin).square_root()


def rational_cutoff(baryon_number: int, radius: float) -> float:
    """Compact rational-map cutoff matching equilibrium shell diameter across `B = 1..12`."""
    return float(min(0.88 * np.pi * radius, 2.35 * (float(baryon_number) ** 0.35)))


def scaled_radius(topology: Simplicial, full_radius: float, coarse_radius: float) -> float:
    """Three-sphere radius adapted to simplicial resolution (`n = 12` WebGPU against lightweight `n = 7..8`)."""
    if topology.n_vertices >= 6000:
        return full_radius
    if topology.n_vertices <= 2000:
        return coarse_radius * 0.86
    return coarse_radius


def lithium_seed(vertices: core.Point, radius: float) -> tuple[core.Chiral, core.Point]:
    """Shifted, tilted `^7Li` rational-map seed (`B = 7`) and its core centre on the three-sphere equator."""
    start_shift = (mv.yw * (-0.18 / 2.0)).exp()                      # [] Motor+
    tilt = (mv.xy * 0.25).exp() * (mv.xz * 0.34).exp()               # [] Motor+
    seed = core.place_skyrmion(
        vertices, radius, 7, rational_cutoff(7, radius), start_shift * tilt, mv.scalar(),
    )                                                                # Chiral+[V]
    return seed, start_shift >> core.origin


def zoo_scene(
    topology: Simplicial,
    vertices: core.Point,
    n_relax: int,
    include_proton: bool,
) -> Scene:
    """Relaxed, gently wobbling polyhedral nuclei populate one closed three-sphere with open windows in view."""
    if topology.n_vertices >= 6000:
        if include_proton:
            radius, pion_mass, dt = 3.35, 0.26, 0.012
            specs = (
                ("7Li", 7, (0.98,  0.00,  0.00, +0.20), mv.scalar(), (mv.xy * 0.24).exp() * (mv.xz * 0.34).exp(), 0.16, 0.14, mv.xy * 0.06 + mv.yz * 0.04, mv.ad * 0.14),
                ("4He", 4, (0.24, -0.78, +0.16, -0.56), (mv.de * (np.pi / 2)).exp(), (mv.xy * 0.42).exp() * (mv.xz * 0.32).exp(), 0.16, 0.15, mv.yz * 0.06, mv.de * 0.16),
                ("2H",  2, (0.26, +0.78, -0.14, -0.55), (mv.ea * (np.pi / 2)).exp(), (mv.xz * 0.60).exp() * (mv.yz * 0.26).exp(), 0.16, 0.16, mv.zx * 0.07, mv.ea * 0.18),
                ("1H",  1, (-0.36, -0.44, -0.74, -0.36), (mv.ad * (np.pi / 2)).exp(), mv.scalar(), 0.14, 0.10, mv.xy * 0.05, mv.de * 0.18),
                ("3He", 3, (-0.64, +0.16, +0.68, -0.32), (mv.de * (np.pi / 2)).exp(), (mv.xy * 0.34).exp() * (mv.yz * 0.38).exp(), 0.16, 0.15, mv.xy * 0.06, mv.ad * 0.16),
            )
            baryon_expected = 17
            description = "Five wobbling polyhedral nuclei (⁷Li, ⁴He, ³He, ²H, ¹H, B = 17)"
            field_of_view_degrees, baryon_floor_share, potential_floor_share = 118.0, 0.39, 0.39
        else:
            radius, pion_mass, dt = 3.95, 0.34, 0.014
            specs = (
                ("7Li", 7, (0.98,  0.00,  0.00, +0.20), mv.scalar(), (mv.xy * 0.24).exp() * (mv.xz * 0.34).exp(), 0.18, 0.15, mv.xy * 0.06 + mv.yz * 0.04, mv.ad * 0.14),
                ("4He", 4, (0.26, -0.76, +0.16, -0.57), (mv.de * (np.pi / 2)).exp(), (mv.xy * 0.42).exp() * (mv.xz * 0.32).exp(), 0.18, 0.16, mv.yz * 0.06, mv.de * 0.16),
                ("2H",  2, (0.26, +0.76, -0.14, -0.57), (mv.ea * (np.pi / 2)).exp(), (mv.xz * 0.60).exp() * (mv.yz * 0.26).exp(), 0.18, 0.16, mv.zx * 0.07, mv.ea * 0.18),
                ("3He", 3, (-0.62, +0.10, +0.72, -0.30), (mv.ad * (np.pi / 2)).exp(), (mv.xy * 0.34).exp() * (mv.yz * 0.38).exp(), 0.18, 0.15, mv.xy * 0.06, mv.ad * 0.16),
            )
            baryon_expected = 16
            description = "Four hollow polyhedral nuclei (⁷Li, ⁴He, ³He, ²H, B = 16)"
            field_of_view_degrees, baryon_floor_share, potential_floor_share = 114.0, 0.44, 0.44
    else:
        # Lightweight `n = 7..8` two-nucleus zoo (`^4He` hollow cube near center + `^2H` hollow torus right, exact `B = +6`).
        radius = scaled_radius(topology, 3.95, 2.75)
        pion_mass, dt = 0.28, 0.012
        specs = (
            ("4He", 4, (0.94, -0.22, 0.0, +0.26), mv.scalar(), (mv.xy * 0.42).exp() * (mv.xz * 0.34).exp(), 0.18, 0.15, mv.xy * 0.06, mv.de * 0.16),
            ("2H",  2, (0.28, +0.78, 0.0, -0.56), (mv.de * (np.pi / 2)).exp(), (mv.xz * 0.58).exp() * (mv.yz * 0.26).exp(), 0.18, 0.16, mv.zx * 0.07, mv.ea * 0.18),
        )
        baryon_expected = 6
        description = "Wobbling ⁴He hollow cube and ²H hollow torus (B = 6)"
        field_of_view_degrees, baryon_floor_share, potential_floor_share = 114.0, 0.44, 0.44

    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    motors = [geodesic_motor(coordinates) for _, _, coordinates, *_ in specs]
    parts = [
        core.place_skyrmion(
            vertices, radius, baryon_number, rational_cutoff(baryon_number, radius),
            motor * tilt, orientation,
        )
        for motor, (_, baryon_number, _, orientation, tilt, *_) in zip(motors, specs)
    ]
    field = reduce(mul, parts).normalized()                          # Chiral+[V]

    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells,
        radius, pion_mass, field, 0.052, n_relax,
    )                                                                # Chiral+[V]

    kicks = [
        core.modal_kick(
            topology, coframe, volumes, cells, vertices, relaxed,
            motor, 0.48 if baryon_number >= 4 else 0.38, breath, quadrupole, spin_plane, isospin_rate,
        )
        for motor, (_, baryon_number, _, _, _, breath, quadrupole, spin_plane, isospin_rate) in zip(motors, specs)
    ]
    rate = reduce(add, kicks)                                        # Rate+[V]

    return Scene(
        scene_id="zoo",
        label="Polyhedral Zoo",
        description=description,
        baryon_expected=baryon_expected,
        radius=radius,
        pion_mass=pion_mass,
        dt=dt,
        n_substeps=4,
        eye_distance=0.0,
        azimuth=0.0,
        elevation=0.0,
        field_of_view_degrees=field_of_view_degrees,
        baryon_floor_share=baryon_floor_share,
        potential_floor_share=potential_floor_share,
        field=relaxed,
        rate=rate,
        coframe=coframe,
        volumes=volumes,
        cells=cells,
        radial_scales=radial_scales,
    )


def dodecahedron_scene(
    topology: Simplicial,
    vertices: core.Point,
    n_relax: int,
) -> Scene:
    """Large hollow `^7Li` dodecahedron (`B = 7`) gently breathing and wobbling at the three-sphere equator."""
    radius = scaled_radius(topology, 4.55, 3.20)
    pion_mass, dt = 0.32, 0.014
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    tilt = (mv.xy * 0.25).exp() * (mv.xz * 0.33).exp()               # [] Motor+
    seed = core.place_skyrmion(vertices, radius, 7, rational_cutoff(7, radius), tilt, mv.scalar())   # Chiral+[V]
    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells,
        radius, pion_mass, seed, 0.055, n_relax,
    )                                                                # Chiral+[V]
    rate = core.modal_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        mv.scalar(), 0.72, 0.24, 0.20, mv.xy * 0.08 + mv.yz * 0.05, mv.ad * 0.16,
    )                                                                # Rate+[V]
    return Scene(
        scene_id="li7",
        label="⁷Li Dodecahedron",
        description="Hollow ⁷Li dodecahedron (B = 7) with open pentagonal windows",
        baryon_expected=7,
        radius=radius,
        pion_mass=pion_mass,
        dt=dt,
        n_substeps=4,
        eye_distance=float(np.pi / 2.0),
        azimuth=0.0,
        elevation=0.0,
        field_of_view_degrees=96.0 if radius >= 4.0 else 112.0,
        baryon_floor_share=0.51,
        potential_floor_share=0.49,
        field=relaxed,
        rate=rate,
        coframe=coframe,
        volumes=volumes,
        cells=cells,
        radial_scales=radial_scales,
    )


def fullerene_scene(
    topology: Simplicial,
    vertices: core.Point,
    n_relax: int,
) -> Scene:
    """Large hollow `^12C` fullerene cage (`B = 12`) gently breathing and wobbling at the three-sphere equator."""
    radius = scaled_radius(topology, 4.65, 3.20)
    pion_mass, dt = 0.32, 0.013
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    tilt = (mv.xy * 0.32).exp() * (mv.xz * 0.28).exp()               # [] Motor+
    seed = core.place_skyrmion(vertices, radius, 12, rational_cutoff(12, radius), tilt, mv.scalar())   # Chiral+[V]
    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells,
        radius, pion_mass, seed, 0.055, n_relax,
    )                                                                # Chiral+[V]
    rate = core.modal_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        mv.scalar(), 0.78, 0.22, 0.18, mv.yz * 0.07 + mv.zx * 0.05, mv.de * 0.16,
    )                                                                # Rate+[V]
    return Scene(
        scene_id="c12",
        label="¹²C Fullerene",
        description="Hollow ¹²C fullerene cage (B = 12) gently wobbling on S³",
        baryon_expected=12,
        radius=radius,
        pion_mass=pion_mass,
        dt=dt,
        n_substeps=4,
        eye_distance=float(np.pi / 2.0),
        azimuth=0.0,
        elevation=0.0,
        field_of_view_degrees=100.0 if radius >= 4.0 else 116.0,
        baryon_floor_share=0.51,
        potential_floor_share=0.49,
        field=relaxed,
        rate=rate,
        coframe=coframe,
        volumes=volumes,
        cells=cells,
        radial_scales=radial_scales,
    )


def fusion_scene(
    topology: Simplicial,
    vertices: core.Point,
    n_relax: int,
) -> Scene:
    """Two attractive-channel `^2H` deuteron tori drift together and fuse live into a wobbling `^4He` cube."""
    radius = scaled_radius(topology, 3.80, 2.60)
    pion_mass, dt = 0.28, 0.014
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    separation = 0.70 if topology.n_vertices >= 6000 else 1.10
    left_shift = (mv.yw * (-separation / 2.0)).exp()                 # [] Motor+
    right_shift = (mv.yw * (+separation / 2.0)).exp()                # [] Motor+
    tilt = (mv.xz * 0.48).exp()                                      # [] Motor+
    deuteron_cutoff = rational_cutoff(2, radius)
    # 180-degree internal isorotation around `mv.de` aligns the touching pion faces in the attractive fusion channel.
    left_field = core.place_skyrmion(vertices, radius, 2, deuteron_cutoff, left_shift * tilt, mv.scalar())   # Chiral+[V]
    right_field = core.place_skyrmion(
        vertices, radius, 2, deuteron_cutoff, right_shift * tilt, (mv.de * (np.pi / 2.0)).exp(),
    )                                                                # Chiral+[V]
    seed = (left_field * right_field).normalized()                   # Chiral+[V]

    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells,
        radius, pion_mass, seed, 0.050, max(n_relax // 3, 45),
    )                                                                # Chiral+[V]

    left_center = left_shift >> core.origin                          # [] Point-
    right_center = right_shift >> core.origin                        # [] Point-
    rate = (
        core.translational_kick(
            topology, coframe, volumes, cells, vertices, relaxed,
            left_center, +mv.y.dual(), 0.50, 0.40, 0.06,
        )
        + core.translational_kick(
            topology, coframe, volumes, cells, vertices, relaxed,
            right_center, -mv.y.dual(), 0.50, 0.40, 0.06,
        )
    )                                                                # Rate+[V]
    return Scene(
        scene_id="fusion",
        label="²H + ²H → ⁴He",
        description="Live nuclear fusion: two ²H deuterons merging into a wobbling ⁴He cube (B = 4)",
        baryon_expected=4,
        radius=radius,
        pion_mass=pion_mass,
        dt=dt,
        n_substeps=4,
        eye_distance=float(np.pi / 2.0),
        azimuth=0.0,
        elevation=0.0,
        field_of_view_degrees=96.0 if radius >= 3.4 else 112.0,
        baryon_floor_share=0.48,
        potential_floor_share=0.46,
        field=relaxed,
        rate=rate,
        coframe=coframe,
        volumes=volumes,
        cells=cells,
        radial_scales=radial_scales,
    )


def poke_scene(
    topology: Simplicial,
    vertices: core.Point,
    n_relax: int,
) -> Scene:
    """A hollow `^7Li` dodecahedron recoils across the three-sphere and emits golden pion ripples from a poke."""
    radius = scaled_radius(topology, 4.55, 3.20)
    pion_mass, dt = 0.30, 0.013
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    seed, hit_point = lithium_seed(vertices, radius)
    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells,
        radius, pion_mass, seed, 0.055, n_relax,
    )                                                                # Chiral+[V]

    # Strike `^7Li` along `+y` to impart genuine translational recoil and emit golden pion pressure ripples.
    poke_rate = core.translational_kick(
        topology, coframe, volumes, cells, vertices, relaxed,
        hit_point, +mv.y.dual(), 0.72, 0.48, 0.16,
    )                                                                # Rate+[V]
    return Scene(
        scene_id="poke",
        label="⁷Li Recoil",
        description="Hollow ⁷Li dodecahedron recoiling across S³ and emitting pion ripples",
        baryon_expected=7,
        radius=radius,
        pion_mass=pion_mass,
        dt=dt,
        n_substeps=4,
        eye_distance=float(np.pi / 2.0),
        azimuth=0.0,
        elevation=0.0,
        field_of_view_degrees=110.0 if radius < 4.0 else 96.0,
        baryon_floor_share=0.50,
        potential_floor_share=0.48,
        field=relaxed,
        rate=poke_rate,
        coframe=coframe,
        volumes=volumes,
        cells=cells,
        radial_scales=radial_scales,
    )


def main() -> None:
    """Generates the dual-mode Polyhedral Zoo hero figure and live translational-poke animation in shared `plots/`."""
    from examples.standard_model.nuclear_skyrmions import universe_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation, save_figure

    started = perf_counter()
    topology, vertices = core.uniform_universe(default_n_axis)
    V, E, F, T = topology.n_elements
    print(f"Uniform S^3 (n={default_n_axis}): V={V}, T={T}", flush=True)

    # 1. Polyhedral Zoo dual-mode hero figure (Pion RGB Glass left, Blue-Gold Energy & Pressure right).
    zoo = zoo_scene(topology, vertices, 120, False)
    jax.block_until_ready((zoo.field, zoo.rate))
    zoo_winding = core.winding(topology, zoo.field, target)          # [] Scalar+
    zoo_baryon = core.baryon_density(topology, zoo.coframe, vertices, zoo.radius, zoo.field)   # [4] FourVolume+[T]
    zoo_potential = core.potential_density(
        topology, zoo.coframe, zoo.radial_scales, zoo.radius, zoo.pion_mass, zoo.field,
    )                                                                # Scalar+[T]
    zoo_kinetic = zoo.rate & zoo.rate.dual()                         # Scalar+[V]
    zoo_scales = render.read_scales(topology, zoo.volumes, zoo.cells, zoo_baryon, zoo_potential, zoo_kinetic)
    eye_zoo, _ = render.camera_frame(zoo.eye_distance, zoo.azimuth, zoo.elevation)
    zoo_figure = render.draw_dual_modes(
        topology, zoo.coframe, zoo.volumes, zoo.cells,
        eye_zoo, zoo.field, zoo_baryon, zoo_potential, zoo_kinetic,
        np.radians(zoo.field_of_view_degrees), zoo_scales, panel_shape=(260, 360), alpha_scale=7.4,
        baryon_floor_share=zoo.baryon_floor_share, potential_floor_share=zoo.potential_floor_share,
    )
    zoo_path = save_figure(zoo_figure, "skyrmion_universe_zoo")

    # 2. Live translational poke animation (`^7Li` dodecahedron recoiling across `S^3`, dead-still locked camera).
    poke = poke_scene(topology, vertices, 120)
    jax.block_until_ready((poke.field, poke.rate))
    poke_winding_start = core.winding(topology, poke.field, target)  # [] Scalar+
    poke_baryon_start = core.baryon_density(topology, poke.coframe, vertices, poke.radius, poke.field)   # [4] FourVolume+[T]
    poke_potential_start = core.potential_density(
        topology, poke.coframe, poke.radial_scales, poke.radius, poke.pion_mass, poke.field,
    )                                                                # Scalar+[T]
    poke_kinetic_start = poke.rate & poke.rate.dual()                # Scalar+[V]
    kinetic_energy_start = (poke.cells * poke_kinetic_start).sites.sum()   # [] Scalar+
    energy_start = (poke.volumes * poke_potential_start).sites.sum() + kinetic_energy_start   # [] Scalar+
    centroid_start = core.baryon_centroid_coordinate(
        topology, poke.coframe, vertices, poke.volumes, poke.radius, mv.y, poke.field,
    )                                                                # [] Scalar+

    n_frames = 48
    poke_scales = render.read_scales(
        topology, poke.volumes, poke.cells, poke_baryon_start, poke_potential_start, poke_kinetic_start,
    )
    eye_poke, _ = render.camera_frame(poke.eye_distance, poke.azimuth, poke.elevation)

    save_figure(render.colourings_figure(
        topology, poke.coframe, poke.volumes, poke.cells, eye_poke, poke.field, poke_baryon_start, poke_potential_start,
        poke_kinetic_start, np.radians(poke.field_of_view_degrees), poke_scales, panel_shape=(220, 280), alpha_scale=7.4,
        baryon_floor_share=poke.baryon_floor_share, potential_floor_share=poke.potential_floor_share,
    ), "skyrmion_universe_colourings")

    states = []

    def frame_stream():
        for field, rate in core.dynamics(
            topology, poke.coframe, poke.volumes, poke.radial_scales, poke.cells,
            poke.radius, poke.pion_mass, poke.field, poke.rate,
            poke.dt, poke.n_substeps, n_frames,
        ):
            states.append((field, rate))
            yield (
                field,
                core.baryon_density(topology, poke.coframe, vertices, poke.radius, field),
                core.potential_density(
                    topology, poke.coframe, poke.radial_scales, poke.radius, poke.pion_mass, field,
                ),
                rate & rate.dual(),
            )

    poke_path = save_animation(
        render.animate_dual_modes(
            topology, poke.coframe, poke.volumes, poke.cells,
            eye_poke, frame_stream(),
            np.radians(poke.field_of_view_degrees), poke_scales, panel_shape=(220, 280), alpha_scale=7.4,
            baryon_floor_share=poke.baryon_floor_share, potential_floor_share=poke.potential_floor_share,
        ),
        "skyrmion_universe_poke",
        SMOOTH_DURATION_MS,
        colors=256,
    )

    last_field, last_rate = states[-1]
    poke_winding_end = core.winding(topology, last_field, target)    # [] Scalar+
    potential_end = (
        poke.volumes * core.potential_density(
            topology, poke.coframe, poke.radial_scales, poke.radius, poke.pion_mass, last_field,
        )
    ).sites.sum()                                                    # [] Scalar+
    energy_end = potential_end + (poke.cells * (last_rate & last_rate.dual())).sites.sum()   # [] Scalar+
    relative_drift = (energy_end - energy_start).abs() / energy_start   # [] Scalar+
    centroid_end = core.baryon_centroid_coordinate(
        topology, poke.coframe, vertices, poke.volumes, poke.radius, mv.y, last_field,
    )                                                                # [] Scalar+

    print(
        f"Done in {perf_counter() - started:.1f}s | zoo={zoo_path}, poke={poke_path} | "
        f"B_zoo={float(zoo_winding.to_array()):+.0f}, "
        f"B_poke={float(poke_winding_start.to_array()):+.0f}->{float(poke_winding_end.to_array()):+.0f}, "
        f"dH/H={float(relative_drift.to_array()):.2e}, "
        f"centroid_y={float(centroid_start.to_array()):+.4f}->{float(centroid_end.to_array()):+.4f}",
        flush=True,
    )

    # checks
    assert (zoo_winding - zoo.baryon_expected).abs() < 1e-6
    assert (poke_winding_start - poke.baryon_expected).abs() < 1e-6
    assert (poke_winding_end - poke.baryon_expected).abs() < 1e-6
    assert kinetic_energy_start > 1.0
    assert centroid_end > centroid_start + 0.02
    assert relative_drift < 1e-2


def render_dodecahedron(n_axis: int = 16, n_frames: int = 64) -> None:
    """Relaxes a hollow `^7Li` dodecahedron (`B = 7`) on a high-resolution focused three-sphere (`162,000`
    tetrahedra at `n_axis = 16, focus = 0.45`), extracts the exact lowest bound vibrational eigenmode, evolves one
    full nonlinear Verlet period on the fine topology, time-domain Fourier filters the trajectory into a drift-free
    exact periodic loop via `core.periodic_filter`, writes `skyrmion_universe_li7.gif` (`644 x 320`, hard
    pion-coloured isosurface left beside crisp burnished-gold and sapphire Derrick virial pressure right) to shared
    `plots/`, and verifies exact winding and energy conservation."""
    from examples.standard_model.nuclear_skyrmions import universe_render as render
    from examples.util.animation import SMOOTH_DURATION_MS, save_animation

    started = perf_counter()
    focus = 0.45 if n_axis >= 14 else 0.60
    radius, pion_mass = 5.5, 0.35
    base_dt = 0.008 if n_axis >= 14 else 0.012
    topology, vertices = core.focused_universe(n_axis, focus=focus)
    coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    seed = core.place_skyrmion(vertices, radius, 7, rational_cutoff(7, radius), mv.scalar(), mv.scalar())   # Chiral+[V]
    n_relax = 1500 if n_axis >= 14 else 2500
    relaxed = core.relax_skyrmion(
        topology, coframe, volumes, radial_scales, cells,
        radius, pion_mass, seed, 0.045, n_relax,
    )                                                                # Chiral+[V]
    jax.block_until_ready(relaxed)
    fmax = float(core.static_force(topology, coframe, volumes, radial_scales, radius, pion_mass, relaxed).norm().batch().max().to_array())
    print(f"Relaxed {n_relax} steps (n={n_axis}, focus={focus}, T={topology.n_elements[3]}): max|F|={fmax:.2e}", flush=True)

    # Extract the exact lowest bound eigenmode directly when compact, or on a matched `n_axis = 10` sphere and
    # prolongate cleanly onto the `162k`-tet mesh so fine-mesh normal-mode dynamics start strictly in-mode.
    if n_axis <= 12:
        frequencies, modes = core.vibrational_modes(
            topology, coframe, volumes, radial_scales, cells,
            radius, pion_mass, relaxed, n_modes=16, tol=1e-4,
        )
        freq_arr = np.asarray(frequencies.to_array())
        print(f"Lowest 16 frequencies: {[round(float(w), 4) for w in freq_arr]}", flush=True)
        bound_modes = [i for i in range(len(freq_arr)) if 0.22 < freq_arr[i] < pion_mass]
        mode_idx = bound_modes[0]
        omega = float(freq_arr[mode_idx])
        unit_mode = modes[mode_idx]                                  # Rate+[V]
    else:
        c_topo, c_verts = core.focused_universe(10, focus=0.55)
        c_cof, c_vol, c_cells, c_rsc = core.tetrahedra(c_topo, c_verts, radius)
        c_seed = core.place_skyrmion(c_verts, radius, 7, rational_cutoff(7, radius), mv.scalar(), mv.scalar())
        c_rel = core.relax_skyrmion(c_topo, c_cof, c_vol, c_rsc, c_cells, radius, pion_mass, c_seed, 0.045, 2000)
        frequencies, modes = core.vibrational_modes(
            c_topo, c_cof, c_vol, c_rsc, c_cells, radius, pion_mass, c_rel, n_modes=16, tol=1e-4,
        )
        freq_arr = np.asarray(frequencies.to_array())
        print(f"Coarse (n=10) lowest 16 frequencies: {[round(float(w), 4) for w in freq_arr]}", flush=True)
        bound_modes = [i for i in range(len(freq_arr)) if 0.22 < freq_arr[i] < pion_mass]
        mode_idx = bound_modes[0]
        omega = float(freq_arr[mode_idx])
        unit_mode = core.interpolate_rate(c_topo, c_verts, c_cof, modes[mode_idx], vertices)   # Rate+[V]

    # Scale peak angular excursion to ~0.38 rad so the bound M1 flexing reads vividly while keeping ribs unbroken.
    peak_turn = float(unit_mode.norm().batch().max().to_array())
    mode_rate = unit_mode * (0.38 * omega / max(peak_turn, 1e-8))    # Rate+[V]
    jax.block_until_ready(mode_rate)

    # Probe 1.25 linear periods to locate the exact nonlinear return peak `period`, then sample `n_frames` evenly.
    linear_period = 2.0 * np.pi / omega
    n_probe = 80
    probe_dt_frame = (1.25 * linear_period) / n_probe
    probe_sub = max(int(np.ceil(probe_dt_frame / base_dt)), 1)
    probe_step_dt = probe_dt_frame / probe_sub

    winding_start = core.winding(topology, relaxed, target)          # [] Scalar+
    baryon_start = core.baryon_density(topology, coframe, vertices, radius, relaxed)   # [4] FourVolume+[T]
    potential_start = core.potential_density(
        topology, coframe, radial_scales, radius, pion_mass, relaxed,
    )                                                                # Scalar+[T]
    pressure_start = core.virial_pressure(
        topology, coframe, volumes, cells, radial_scales, radius, pion_mass, relaxed,
    )                                                                # Scalar+[V]
    p_arr = np.asarray(pressure_start.batch().to_array(), dtype=np.float64).ravel()
    pressure_refs = (
        max(float(np.percentile(np.maximum(p_arr, 0.0), 99.92)), 1e-4),
        max(float(np.percentile(np.maximum(-p_arr, 0.0), 99.92)), 1e-4),
    )
    kinetic_start = mode_rate & mode_rate.dual()                     # Scalar+[V]
    mode_norm = (cells * kinetic_start).sites.sum()                  # [] Scalar+
    energy_start = (volumes * potential_start).sites.sum() + mode_norm   # [] Scalar+
    baryon_ref, _, _ = render.read_scales(
        topology, volumes, cells, baryon_start, potential_start, kinetic_start,
    )

    probe_states = list(
        core.dynamics(
            topology, coframe, volumes, radial_scales, cells,
            radius, pion_mass, relaxed, mode_rate,
            probe_step_dt, probe_sub, n_probe + 1,
        )
    )
    probe_ov = np.array([
        float(((cells * (r & mode_rate.dual())).sites.sum() / mode_norm).to_array())
        for _, r in probe_states
    ])
    half_probe = int(np.argmin(probe_ov[: int(0.75 * n_probe)]))
    ret_probe = half_probe + int(np.argmax(probe_ov[half_probe:]))
    if 0 < ret_probe < n_probe:
        y0, y1, y2 = probe_ov[ret_probe - 1], probe_ov[ret_probe], probe_ov[ret_probe + 1]
        denom = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        period = (ret_probe + np.clip(shift, -0.5, 0.5)) * probe_dt_frame
    else:
        period = ret_probe * probe_dt_frame

    dt_frame = period / n_frames
    n_substeps = max(int(np.ceil(dt_frame / base_dt)), 1)
    step_dt = dt_frame / n_substeps

    states = list(
        core.dynamics(
            topology, coframe, volumes, radial_scales, cells,
            radius, pion_mass, relaxed, mode_rate,
            step_dt, n_substeps, n_frames + 1,
        )
    )
    return_overlap = float(((cells * (states[-1][1] & mode_rate.dual())).sites.sum() / mode_norm).to_array())
    half_overlap = float(((cells * (states[n_frames // 2][1] & mode_rate.dual())).sites.sum() / mode_norm).to_array())

    # Fourier filter the genuine Verlet period in tangent space so the rendered loop closes seamlessly with zero drift.
    raw_fields = [field for field, _ in states]
    periodic_fields = core.periodic_filter(relaxed, raw_fields, max_harmonic=3)
    windings_periodic = [float(core.winding(topology, field, target).to_array()) for field in periodic_fields]

    last_field, last_rate = states[-1]
    winding_end = core.winding(topology, last_field, target)         # [] Scalar+
    potential_end = core.potential_density(
        topology, coframe, radial_scales, radius, pion_mass, last_field,
    )                                                                # Scalar+[T]
    energy_end = (volumes * potential_end).sites.sum() + (cells * (last_rate & last_rate.dual())).sites.sum()   # [] Scalar+
    relative_drift = (energy_end - energy_start).abs() / energy_start   # [] Scalar+
    print(
        f"Simulated in {perf_counter() - started:.1f}s | "
        f"mode={mode_idx} omega={omega:.4f} T={period:.2f} ({n_frames}f x {n_substeps}sub dt={step_dt:.4f}) | "
        f"half={half_overlap:+.3f} return={return_overlap:+.3f} | "
        f"B_raw={float(winding_start.to_array()):+.0f}->{float(winding_end.to_array()):+.0f} "
        f"B_periodic=[{min(windings_periodic):+.0f},{max(windings_periodic):+.0f}] | "
        f"dH/H={float(relative_drift.to_array()):.2e}",
        flush=True,
    )
    assert (winding_start - 7).abs() < 1e-6
    assert (winding_end - 7).abs() < 1e-6
    assert all(abs(w - 7.0) < 1e-6 for w in windings_periodic)
    assert relative_drift < 1e-2
    assert return_overlap > 0.75

    eye_view, _ = render.camera_frame(1.16, 0.18, 0.68)

    def frame_stream():
        for field in periodic_fields:
            yield (
                field,
                core.baryon_density(topology, coframe, vertices, radius, field),
                core.virial_pressure(topology, coframe, volumes, cells, radial_scales, radius, pion_mass, field),
            )

    gif_path = save_animation(
        render.animate_surface_and_pressure(
            topology, coframe, volumes, cells,
            eye_view, frame_stream(),
            np.radians(78.0), baryon_ref, pressure_refs,
            panel_shape=(320, 320),
            baryon_floor_share=0.62,
            p_neg_gain=0.66,
            p_scale=0.50,
        ),
        "skyrmion_universe_li7",
        SMOOTH_DURATION_MS,
        colors=256,
    )
    print(f"Saved {gif_path} in {perf_counter() - started:.1f}s total", flush=True)


if __name__ == "__main__":
    import sys

    {"dodecahedron": render_dodecahedron}.get(" ".join(sys.argv[1:]), main)()
