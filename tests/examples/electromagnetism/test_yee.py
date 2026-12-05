"""Electromagnetic cochain stepping on a periodic cubical topology: the Yee scheme."""

from examples.electromagnetism.yee import core, render, scenarios
from numga.chains import MultiChain


def test_two_packets_step_and_draw():
    topology, vertices, edge_steps, face_patches = scenarios.torus_geometry(8, scenarios.spacing)
    hodge = core.hodge_map(topology, face_patches, edge_steps)
    photon = scenarios.packets(topology, vertices, edge_steps, face_patches)
    states = list(core.photon_states(topology, hodge, photon, scenarios.step, 1, 1))
    frames = list(render.field_frames(topology, edge_steps, face_patches, states))
    assert len(frames) == 2
    assert frames[0].shape == (8, 8, 3)
    assert (topology.coboundary.adjugate() * states[-1])[0].abs().max() < 1e-12
    profiles = render.pulse_profiles(topology, edge_steps, states)
    assert render.pulse_positions(profiles).shape == (2,)
    rate_whole, rate_half = core.cell_rates(topology, hodge, topology.incidence[2, 0].mean(axis=0).adjugate() * face_patches.antinorm())
    cells = MultiChain(None, -photon[1], photon[2])
    cells = cells + scenarios.step * rate_whole(cells)
    cells = cells + scenarios.step * rate_half(cells)
    assert (cells[2] - states[-1][2]).abs().max() < 1e-9 * photon[2].abs().max()
    assert (cells[1] + states[-1][1]).abs().max() < 1e-9 * photon[2].abs().max()
