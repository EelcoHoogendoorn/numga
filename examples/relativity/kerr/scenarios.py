"""Equatorial spin sweep and camera scenes above a rotating Kerr black hole's accretion disk."""

import numpy as np

from examples.relativity.kerr import core, disk, plumbing
from examples.relativity.kerr.core import Antivector, Scalar, mv
from examples.relativity.kerr.plumbing import Image

mass = 1.0
n_frames = 160
n_sweep_frames = n_frames // 2 + 1
max_spin = 0.8 * mass
# One sweep of the spin from one sense to the other; the animation plays it forward and back.
spins = -max_spin * np.cos(np.linspace(0, np.pi, n_sweep_frames))
frame_duration_ms = 40
extent = 12.0 * mass
n_rays = 31
offsets = np.linspace(-8, 8, n_rays) * mass
step_size = 0.1 * mass
n_steps = 400
stop_fraction = 0.8
n_ring_samples = 128
camera_spin = 0.8 * mass
camera_distance = 28.0 * mass
camera_inclination = np.deg2rad(75.0)
half_view = np.tan(np.deg2rad(19.0))
n_image_width = 320
n_image_height = n_image_width * 2 // 3
camera_step_fraction = 0.2
n_camera_steps = 720
disk_outer_radius = 12.0 * mass
# The disk's optical depth straight through its thickness, at its inner edge.
inner_depth = 4.0
# In kelvin: (accretion rate c^6 / (sigma G^2 M^2))^(1/4).
disk_temperature_scale = 58500.0
# In kelvin, shown at mid-grey.
exposure_temperature = 6500.0
escape_radius = 100.0 * mass
# Captured inside every photon orbit, where no ray turns back out.
capture_radius = 1.05 * (mass + np.sqrt(mass**2 - camera_spin**2))
n_sky_width = 2048
n_sky_height = n_sky_width // 2
sky_seed = 8
n_polarizer_frames = n_frames
polarizer_angles = np.linspace(0, np.pi, n_polarizer_frames, endpoint=False)
polarization_degree = 0.8
n_flow_frames = n_frames
# Coordinate time the disk turns through in one orbital loop.
flow_time = 50.0 * mass
# The gallery's camera: its pixels across and down, the tangent of half its view, its frames and its colours.
n_gallery_width = 400
n_gallery_height = n_gallery_width * 2 // 3
gallery_half_view = np.tan(np.deg2rad(21.3))
n_gallery_frames = n_flow_frames
n_gallery_colours = 64


# --- math -----------------------------------------------------------------------------
def spin_sweep_scene(n_trace_steps: int) -> tuple[Antivector, Antivector]:
    """Equatorial light rays (`[n_trace_steps + 1, n_sweep_frames, n_rays] Antivector-`) and horizon outlines (`[n_sweep_frames, n_ring_samples] Antivector-`)."""
    x, y = mv.x.dual(), mv.y.dual()
    spin = mv.xy.dual() * spins[:, None]                                                    # [n_sweep_frames, 1] Spin-
    position = -x * extent + y * offsets                                                    # [n_rays] Antivector-
    momentum = core.initial_momentum(position, x, spin, mass)                               # [n_sweep_frames, n_rays] Vector+
    position = position.broadcast_to(momentum.shape)                                        # [n_sweep_frames, n_rays] Antivector-
    paths, _ = plumbing.trace(position, momentum, spin, mass, step_size, n_trace_steps, stop_fraction, core.rates)
    horizon = mass + np.sqrt(mass**2 - spins**2)
    horizon_radius = np.sqrt(horizon**2 + spins**2)
    angles = np.linspace(0, 2 * np.pi, n_ring_samples, endpoint=False)
    turns = (mv.xy * (-angles / 2)).exp()                                                   # [n_ring_samples] Rotor+
    horizons = (turns >> x) * horizon_radius[:, None]                                       # [n_sweep_frames, n_ring_samples] Antivector-
    return paths, horizons


def camera_scene(n_width: int, n_height: int, view: float, n_trace_steps: int) -> tuple[Image, Scalar, Scalar]:
    """Resolved `n_width` by `n_height` camera view, shifted disk temperatures (`[...] Scalar+`), and analyzer transmissions (`[n_polarizer_frames, ...] Scalar+`)."""
    orientation = (mv.zx * (-camera_inclination / 2)).exp()                                 # [] Rotor+
    eye = (orientation >> mv.z.dual()) * camera_distance                                    # [] Antivector-
    spin = mv.xy.dual() * camera_spin                                                       # [] Spin-
    # The thin disk ends at the innermost stable orbit of gas turning with the hole.
    inner_radius = disk.innermost_stable_orbit(mv.xy, spin, mass)                           # [] Scalar+
    position, momentum, screen = core.camera_state(eye, orientation, n_width, n_height, view, spin, mass)
    image, _ = plumbing.resolve(
        (position, momentum, screen), spin, mass, camera_step_fraction, n_trace_steps,
        core.polarized_rates, mv.z, inner_radius, disk_outer_radius,
        lambda event, ray_momentum, radius: disk.slant_opacity(
            event, ray_momentum, radius, inner_radius, disk_outer_radius, inner_depth,
            mv.z, mv.xy, spin, mass,
        ),
        escape_radius, capture_radius,
    )
    points, momenta, screens = image.disk
    temperature = disk.emission_temperature(
        points, image.disk_radii, momenta, eye, mv.xy, spin, mass, disk_temperature_scale,
    )                                                                                       # [...] Scalar+
    heading = core.local_heading(points, momenta, spin, mass)                               # [...] Antivector-
    coherency = disk.coherency(points, heading, screens, mv.z, polarization_degree)         # [...] Screen- <- ScreenSlice+
    analyzer_rotors = (mv.xy * (-polarizer_angles / 2)).exp()                               # [n_polarizer_frames] Rotor+
    analyzers = analyzer_rotors >> mv.x                                                     # [n_polarizer_frames] ScreenSlice+
    transmission = analyzers[:, None] & coherency(analyzers[:, None])                       # [n_polarizer_frames, ...] Scalar+
    return image, temperature, transmission


# --- plumbing -------------------------------------------------------------------------
def main() -> None:
    """Runs the equatorial spin sweep and static, polarized, and orbiting disk camera scenes and saves their outputs."""
    from examples.util.animation import save_animation, save_figure
    from examples.relativity.kerr import render

    paths, horizons = spin_sweep_scene(n_steps)
    save_animation(render.ray_animation(paths, horizons, extent), "kerr_spin", frame_duration_ms, forward_then_back=True)
    image, temperature, transmission = camera_scene(n_image_width, n_image_height, half_view, n_camera_steps)
    sky = render.star_texture(n_sky_width, n_sky_height, sky_seed)
    shape = (n_image_height, n_image_width)
    save_figure(render.camera_figure(image, temperature, exposure_temperature, shape, sky), "kerr_camera")
    save_animation(render.polarizer_animation(image, temperature, exposure_temperature, transmission, shape, sky),
                   "kerr_polarizer", frame_duration_ms)
    spin = mv.xy.dual() * camera_spin                                                       # [] Spin-
    flow_states = list(disk.flow_states(image.disk[0], image.disk_radii, mv.xy, spin, mass,
                                        camera_distance, flow_time, n_flow_frames))
    save_animation(render.disk_animation(image, temperature, exposure_temperature, flow_states, n_flow_frames, shape, sky),
                   "kerr_disk", frame_duration_ms)

    # checks
    # Each pixel's light is shared at most once between the disk and the sky, all of it when its ray
    # escapes; where the rays cross the disk they stay null, to the integrator's accuracy.
    n_pixels = n_image_width * n_image_height
    disk_share = np.bincount(image.disk_pixels, image.disk_weights.kernel[..., 0], n_pixels)
    sky_share = np.bincount(image.sky_pixels, image.sky_weights.kernel[..., 0], n_pixels)
    assert np.all(disk_share + sky_share <= 1 + 1e-12)
    assert np.all(np.abs((disk_share + sky_share)[image.sky_pixels] - 1) < 1e-12)
    points, momenta, _ = image.disk
    tangent, _ = core.rates(points, momenta, spin, mass)
    assert ((momenta & tangent).abs() < 7e-2).all()
    assert ((flow_states[0][0] - flow_states[0][1]).antinorm() > 0).all()


def pinned() -> None:
    """Renders the repository-tracked gallery animation of the orbiting Kerr accretion disk."""
    from examples.util.animation import pin_animation
    from examples.relativity.kerr import render

    sky = render.star_texture(n_sky_width, n_sky_height, sky_seed)
    gallery_image, gallery_temperature, _ = camera_scene(n_gallery_width, n_gallery_height, gallery_half_view, n_camera_steps)
    spin = mv.xy.dual() * camera_spin                                                       # [] Spin-
    flows = disk.flow_states(gallery_image.disk[0], gallery_image.disk_radii, mv.xy, spin, mass,
                             camera_distance, flow_time, n_gallery_frames)
    pin_animation(render.disk_animation(gallery_image, gallery_temperature, exposure_temperature,
                                        flows, n_gallery_frames, (n_gallery_height, n_gallery_width), sky),
                  "kerr", frame_duration_ms, colors=n_gallery_colours)


if __name__ == "__main__":
    main()
