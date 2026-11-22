"""Scene parameters and pulse exchanges trace radar echoes off a receding target across boosted and translated frames."""

from __future__ import annotations

import numpy as np

from numga import dim, stack
from examples.relativity.radar.core import (
    Event, across, boosted_frames, echo_maps, incoming, light_speed, mv, origin, outgoing, radar_assignment,
    reflector_motion, time,
)

# The reflector's distance at the clock's zero and its velocity; the pulses, the time between them, and how long the
# worldlines run on past the last echo.
distance = mv.scalar(2.0, unit=dim.length)
velocity = 0.25 * light_speed
n_pulses = 3
pulse_spacing = mv.scalar(0.75, unit=dim.time)
end_margin = mv.scalar(0.5, unit=dim.time)
# The moving frames: the peak rapidity of the boost and its shifts in space and time.
final_rapidity = -0.65
spatial_shift = mv.scalar(0.3, unit=dim.length)
time_shift = mv.scalar(0.2, unit=dim.time)
# The frames of the animations, and the duration of a frame.
n_echo_frames = 99
n_boost_frames = 196
frame_duration_ms = 40


# --- math -----------------------------------------------------------------------------
def pulse_exchange() -> tuple[Event, Event, Event, Event]:
    """Transmitter and reflector worldline segments (`[2, 2] Event-`) pair with the emitted, reflected, and received events (`[n_pulses] Event-`)."""
    # xt squares to +1 and generates boosts; atanh(v/c) is the reflector's rapidity.
    # xw squares to zero and generates the spatial translation, applied after the boost.
    beta = velocity / light_speed                                                            # [] Scalar+
    rapidity = ((1 + beta) / (1 - beta)).log() / 2                                           # [] Scalar+
    boost = (mv.xt * (rapidity / 2)).exp()                                                   # [] Motor+
    shift = (mv.xw * (distance / 2)).exp()                                                   # [] Motor+
    placement = shift * boost                                                                # [] Motor+
    target = placement >> mv.x                                                               # [] Plane+
    emitted = origin + time * (light_speed * (np.arange(n_pulses) * pulse_spacing))          # [n_pulses] Event-
    reflection, echo = echo_maps(mv.x, target, outgoing, incoming, origin)
    reflected, received = reflection(emitted), echo(emitted)                                 # [n_pulses] Event-, Event-

    finish = (mv.t & received[-1]) + light_speed * end_margin                                # [] Scalar+
    target_end = target ^ (mv.t - mv.w * finish)                                             # [] Event-
    target_end = target_end / (mv.w & target_end)                                            # [] Event-
    target_start = placement >> origin                                                       # [] Event-
    worldlines = stack((stack((origin, origin + time * finish)),
                        stack((target_start, target_end))))                                  # [worldlines, endpoints] Event-
    return worldlines, emitted, reflected, received


# --- plumbing -------------------------------------------------------------------------
def main() -> None:
    from examples.relativity.radar import render
    from examples.util.animation import save_animation, save_figure
    from examples.util.panels import image_figure

    worldlines, emitted, reflected, received = pulse_exchange()
    geometry = worldlines, emitted, reflected, received
    save_animation(render.exchange_animation(*geometry, n_echo_frames), "radar_echoes", frame_duration_ms)

    located, simultaneous, radar_time, radar_range = radar_assignment(
        emitted, received, mv.t, origin, time, across)
    stretch, inferred_velocity, initial_range = reflector_motion(emitted, received, mv.t)
    save_figure(image_figure(render.reconstruction_image(
        *geometry, located, simultaneous, radar_time, radar_range, mv.t, render.exchange_window)), "radar_reconstruction")

    streamed = []

    def recorded_states():
        for state in boosted_frames(*geometry, final_rapidity, spatial_shift, time_shift, n_boost_frames):
            streamed.append(state)
            yield state

    save_animation(render.frames_animation(recorded_states()), "radar_frames", frame_duration_ms)

    # checks
    # Outbound and return light lines are null, located events match actual reflections, and radar invariants hold across frames.
    length_tol = mv.scalar(1e-10, unit=dim.length)
    area_tol = mv.scalar(1e-10, unit=dim.length ** 2)
    time_tol = mv.scalar(1e-10, unit=dim.time)
    assert (((emitted & reflected).squared()).abs() < area_tol).all()
    assert (((reflected & received).squared()).abs() < area_tol).all()
    assert ((mv.x & (located - reflected)).abs() < length_tol).all()
    assert ((mv.t & (located - reflected)).abs() < length_tol).all()
    assert (inferred_velocity - velocity).abs() < 1e-10 * light_speed
    assert (initial_range - distance).abs() < length_tol
    peak_state = streamed[n_boost_frames // 2]
    assert ((peak_state[6] - radar_time).abs() < time_tol).all()
    assert ((peak_state[7] - radar_range).abs() < length_tol).all()


if __name__ == "__main__":
    main()
