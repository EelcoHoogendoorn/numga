"""Electromagnetic cochain stepping on a periodic cubical topology: the Yee scheme."""

from examples.electromagnetism.yee import core, render, scenarios


def test_two_packets_step_and_draw():
    topology, vertices, edge_steps, face_patches = scenarios.torus_geometry(8, scenarios.spacing)
    hodge = core.hodge_map(topology, face_patches, edge_steps)
    photon = scenarios.packets(topology, vertices, edge_steps, face_patches)
    states = list(core.photon_states(topology, hodge, photon, scenarios.step, 1, 1))
    frames = list(render.field_frames(topology, edge_steps, face_patches, states))
    assert len(frames) == 2
    assert frames[0].shape == (8, 8, 3)
    assert (topology.coboundary.adjugate() * states[-1])[0].abs().max() < 1e-12
