"""The separations of the live page's two-well scenes, read on the page's own step: the splitting of two wells' lowest
levels, σg and σu, against one well's spacing of its two lowest levels, over a sweep of the wells' separation in the
ground state's size `ell`, and the separations at which it is three quarters, half and a quarter of that spacing, where
the scenes place their wells; and the residual a level polished round after round comes to rest at, the floor that the
page's sixteen-bit storage sets.

Each level is found with the programs `spatial_web.contents` compiles for `electron_webgpu.html`, run through `wgpu`:
a block of random states on the vertices and the faces across the wells' axis, made its sector's by the symmetries'
passes, is filtered round after round by a rollout weighed by the turning of the level the wells' shells predict, and
the level is read off it. The passes carry the lattice's copies of the electron as well as the orbital, so a sector
also holds other orbitals' copies: the level is the block's lowest state of the energy less a share of its part on the
two kinds of cell on which the sector names the orbital itself, filtered on at its own energy. Its
energy is read off its turn under one step.

Running `python -m examples.standard_model.fine_structure.spatial_web_frames` on a machine with a GPU sweeps the
separations, places the scenes' separations and reads them again until they stay, and writes the levels as the
iso-surface shows them, as the sweep and the placing find them, to `plots/staggered_electron/flythrough/
page_V_splitting_sweep` and `page_V_splitting_placed`, with a chart of the splitting, `page_splitting_two_wells`.
"""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
from PIL import Image

from examples import PLOT_DIR
from examples.standard_model.fine_structure import spatial_scenarios as scenarios
from examples.standard_model.fine_structure import spatial_web as web
from examples.util.animation import check_frame_duration, kept
from numga.wgsl.runner import device

folder = "staggered_electron/flythrough"
frame_ms = 40
# The splitting of the double well's two lowest levels: read at separations of `sweep_separations` in `ell`, the first
# none, one well alone, each level shown for `n_sweep_frames` frames; the scenes are placed where it is
# `splitting_shares` of one well's level spacing, a quarter, half and three quarters of the way from the merged wells'
# to none, on steps of `separation_step` in `ell`, read off every splitting read so far and read again there, at most
# `n_placings` times, until they stay.
sweep_separations, n_sweep_frames = np.arange(0.0, 5.01, 0.5), 20
splitting_shares, separation_step, n_placings = (0.75, 0.5, 0.25), 0.25, 3
# A level found in a block of `n_states` random states of its sector, filtered over `n_mode_steps` steps in
# `n_block_rounds` rounds at the level the wells' shells predict for it: the block's lowest state of its energy less
# `named_weight` times its part on the kinds of cell on which the sector names its orbital, filtered `n_polish_rounds`
# more rounds at the energy it shows, its residual after each round coming to rest at the floor of the page's storage.
# The prediction solves the levels along the wells' axis on `n_axial` places, each with the oscillator's ground across
# the axis.
n_states, n_block_rounds, n_polish_rounds, n_mode_steps, n_axial, named_weight = 8, 3, 5, 512, 256, 0.1
# Each sector's weights on the state's images under the symmetries, the turns by none to three quarters and those
# mirrored, and the order in which the images are taken one from another: the pass, from which image into which,
# and the symmetry reached.
sector_weights = dict(σg=[0.125] * 8, σu=[0.125] * 4 + [-0.125] * 4)
images = [(None, "A", 0), ("quartered", "AB", 1), ("mirrored", "BC", 5), ("quartered", "BC", 2), ("mirrored", "CB", 6),
          ("quartered", "CB", 3), ("mirrored", "BC", 7), ("mirrored", "AB", 4)]


# --- plumbing -------------------------------------------------------------------------
class Instance:
    """One use of a program, with its own block of uniforms, as the page's `instance` makes it."""

    def __init__(self, wells: "Wells", name: str) -> None:
        import wgpu
        self.gpu, self.program = wells.gpu, wells.programs[name]
        self.block = bytearray(base64.b64decode(self.program.spec["uniforms"]))
        self.buffer = self.gpu.create_buffer(size=len(self.block), usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
        self.gpu.queue.write_buffer(self.buffer, 0, bytes(self.block))

    def set(self, entry: str, numbers: Any) -> None:
        dtype = {"u32": np.uint32, "i32": np.int32, "f32": np.float32}[self.program.spec["formats"][entry]]
        data = np.asarray(numbers).ravel().astype(dtype).tobytes()
        offset = self.program.spec["offsets"][entry]
        self.block[offset:offset + len(data)] = data
        self.gpu.queue.write_buffer(self.buffer, 0, bytes(self.block))

    def group(self, **resources: Any) -> Any:
        entries = []
        for binding in self.program.spec["bindings"]:
            if binding["name"] == "uniforms":
                resource = dict(buffer=self.buffer, offset=0, size=self.buffer.size)
            elif binding["kind"] == "storage":
                buffer = resources[binding["name"]]
                resource = buffer if isinstance(buffer, dict) else dict(buffer=buffer, offset=0, size=buffer.size)
            else:
                resource = resources[binding["name"]]
            entries.append(dict(binding=binding["index"], resource=resource))
        return self.gpu.create_bind_group(layout=self.program.layout, entries=entries)


def dispatch(compute: Any, use: Instance, entry: str, group: Any, threads: int) -> None:
    """A dispatch over `threads` invocations, as many rows of workgroups as one row cannot hold."""
    pipeline, size = use.program.pipelines[entry]
    groups = -(-threads // size[0])
    across = min(groups, 32768)
    compute.set_pipeline(pipeline)
    compute.set_bind_group(0, group)
    compute.dispatch_workgroups(across, -(-groups // across), 1)


class Wells:
    """The page's programs for the wells, the leapfrog, its filter, the symmetries' passes, the pairings and the
    picture, on a `wgpu` device, for a block of `n_states` states, the first of which is the one measured and shown."""

    def __init__(self, contents: dict) -> None:
        import wgpu
        self.C = C = contents
        self.gpu = gpu = device()
        print("adapter:", gpu.adapter.info, flush=True)
        self.programs = {name: self.compiled(spec) for name, spec in C["programs"].items()}
        self.K, self.N, self.S = 8 * C["n_sites"], C["n_sites"], 8
        K, N, S, b = self.K, self.N, self.S, n_states
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        made = lambda size: gpu.create_buffer(size=max(size, 16), usage=usage)
        # The block and the buffer its steps pass through; its images under a pass; a copy of its first state stepped once.
        self.state, self.passing, self.imageB, self.imageC = made(S * b * K), made(S * b * K), made(S * b * K), made(S * b * K)
        self.probe, self.probe_passing = made(S * K), made(S * K)
        self.filtered, self.aims, self.lengths, self.shares, self.weights = made(16 * b * K), made(4 * b), made(4 * b), made(256 * 8), made(8 * b)
        potential, halves, envelope, ground, turns, time_turns = made(4 * K), made(16 * K), made(4 * K), made(4 * K), made(8 * 3 * K), made(8 * K)
        self.n_chunks = -(-K // C["chunk"])
        self.clock, self.partials, self.sums = made(16), made(8 * b * b * self.n_chunks), made(8 * b * b)
        painted = gpu.create_texture(size=tuple(C["texels"]), dimension="3d", format="rgba16float",
                                     usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.TEXTURE_BINDING)
        smooth = gpu.create_sampler(mag_filter="linear", min_filter="linear", address_mode_u="clamp-to-edge",
                                    address_mode_v="clamp-to-edge", address_mode_w="clamp-to-edge")
        readers = made(16 * 24)
        gpu.queue.write_buffer(readers, 0, base64.b64decode(C["readers"]))
        self.picks = made(16 * 2 * C["n_block"] * N)
        self.columns, self.rows = web.view_size
        self.image = gpu.create_buffer(size=16 * self.columns * self.rows, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

        self.setting = Instance(self, "setting")
        self.set_group = self.setting.group(potential=potential, halves=halves, envelope=envelope, ground=ground)
        self.linking = Instance(self, "linking")
        self.link_group = self.linking.group(halves=halves, potential=potential, turns=turns, time_turns=time_turns)
        self.seeding = Instance(self, "seeding")
        self.seeding.set("n_threads", b * K)
        self.seed_group = self.seeding.group(envelope=envelope, ground=ground, seeds=self.state)
        links = dict(turns=turns, time_turns=time_turns, potential=potential)
        self.stepping = dict(block=Instance(self, "stepping"), state=Instance(self, "stepping"), probe=Instance(self, "stepping"))
        self.stepping["block"].set("n_threads", b * K)
        self.step_groups = {use: [self.stepping[use].group(source=first, onward=second, **links), self.stepping[use].group(source=second, onward=first, **links)]
                            for use, (first, second) in dict(block=(self.state, self.passing), state=(self.state, self.passing),
                                                             probe=(self.probe, self.probe_passing)).items()}
        self.energy_group = self.stepping["block"].group(source=self.state, onward=self.imageB, **links)
        self.filtering = Instance(self, "filtering")
        self.filtering.set("n_threads", b * K)
        self.filter_group = self.filtering.group(state=self.state, filtered=self.filtered, clock=self.clock, aims=self.aims, lengths=self.lengths)
        images = dict(A=self.state, B=self.imageB, C=self.imageC)
        self.project_groups = {(image, row): self.filtering.group(state=images[image], filtered=self.filtered, clock=self.clock, lengths=self.lengths,
                                                                  aims=dict(buffer=self.shares, offset=256 * row, size=4 * b))
                               for image in images for row in range(8)}
        self.keeping = Instance(self, "keeping")
        self.keeping.set("n_threads", b * K)
        self.keep_group = self.keeping.group(filtered=self.filtered, kept=self.state)
        self.acting = Instance(self, "acting")
        self.acting.set("n_threads", b * K)
        self.act_groups = dict(AB=self.acting.group(source=self.state, onward=self.imageB), BC=self.acting.group(source=self.imageB, onward=self.imageC),
                               CB=self.acting.group(source=self.imageC, onward=self.imageB))
        pairs = dict(turned=(self.state, self.probe), after=(self.probe, self.probe), before=(self.state, self.state),
                     gram=(self.state, self.state), cross=(self.state, self.imageB))
        self.pairing = {name: Instance(self, "pairing") for name in pairs}
        self.pair_groups = {name: self.pairing[name].group(left=left, right=right, partials=self.partials, clock=self.clock)
                            for name, (left, right) in pairs.items()}
        self.summing = Instance(self, "summing")
        self.sum_group = self.summing.group(parts=self.partials, sums=self.sums)
        self.combining = Instance(self, "combining")
        self.combine_group = self.combining.group(block=self.state, weights=self.weights, combined=self.imageB)
        self.rotation = made(8 * b * b)
        self.rotating = Instance(self, "combining")
        self.rotating.set("n_states", b)
        self.rotate_group = self.rotating.group(block=self.state, weights=self.rotation, combined=self.imageC)
        self.reading = Instance(self, "reading")
        self.read_group = self.reading.group(state=self.state, readers=readers, picks=self.picks, painted=painted.create_view(dimension="3d"))
        self.tracer = Instance(self, "skinning")
        self.trace_group = self.tracer.group(image=self.image, colours=painted.create_view(dimension="3d"), interpolating=smooth)

    def compiled(self, spec: dict) -> SimpleNamespace:
        import wgpu
        module = self.gpu.create_shader_module(code=spec["code"])
        entries = []
        for binding in spec["bindings"]:
            entry = dict(binding=binding["index"], visibility=wgpu.ShaderStage.COMPUTE)
            if binding["kind"] == "sampler":
                entry["sampler"] = dict(type="filtering")
            elif binding["type"].startswith("texture_storage"):
                entry["storage_texture"] = dict(access="write-only", format="rgba16float", view_dimension="3d")
            elif binding["kind"] == "texture":
                entry["texture"] = dict(sample_type="float", view_dimension="3d")
            else:
                entry["buffer"] = dict(type="storage" if binding["writable"] else "read-only-storage")
            entries.append(entry)
        layout = self.gpu.create_bind_group_layout(entries=entries)
        pipeline_layout = self.gpu.create_pipeline_layout(bind_group_layouts=[layout])
        pipelines = {entry: (self.gpu.create_compute_pipeline(layout=pipeline_layout, compute=dict(module=module, entry_point=entry)), size)
                     for entry, size in spec["entry_points"].items()}
        return SimpleNamespace(spec=spec, layout=layout, pipelines=pipelines)

    def passed(self, encode: Any) -> None:
        encoder = self.gpu.create_command_encoder()
        compute = encoder.begin_compute_pass()
        encode(compute)
        compute.end()
        self.gpu.queue.submit([encoder.finish()])

    def copied(self, source: Any, onward: Any, count: int = 1) -> None:
        encoder = self.gpu.create_command_encoder()
        encoder.copy_buffer_to_buffer(source, 0, onward, 0, count * self.S * self.K)
        self.gpu.queue.submit([encoder.finish()])

    def read_back(self, buffer: Any, size: int, offset: int = 0) -> np.ndarray:
        import wgpu
        staging = self.gpu.create_buffer(size=size, usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST)
        encoder = self.gpu.create_command_encoder()
        encoder.copy_buffer_to_buffer(buffer, offset, staging, 0, size)
        self.gpu.queue.submit([encoder.finish()])
        staging.map_sync(wgpu.MapMode.READ, 0, size)
        data = np.frombuffer(staging.read_mapped(0, size), dtype=np.float32).copy()
        staging.unmap()
        staging.destroy()
        return data

    def stepped(self, compute: Any, use: str, count: int, before: Any) -> None:
        threads = n_states * self.K if use == "block" else self.K
        for _ in range(count):
            before(compute)
            dispatch(compute, self.stepping[use], "resting_step", self.step_groups[use][0], threads)
            dispatch(compute, self.stepping[use], "moving_step", self.step_groups[use][1], threads)

    # --- the wells and their levels ---
    def placed(self, separation: float) -> None:
        """The wells `separation` apart along `x`, in `ell`, at the scenes' speed with no field, and their balls in the
        picture."""
        C, half = self.C, 0.5 * separation * scenarios.ell
        point = lambda place: np.asarray(place) @ np.asarray(C["axes"])
        self.setting.set("first", point([-half, 0, 0]))
        self.setting.set("second", point([half, 0, 0]))
        self.setting.set("quarter_flux", 0.0)
        self.acting.set("quarter_flux", 0.0)
        self.tracer.set("first_well", point(np.asarray(C["middle"]) - [half, 0, 0]))
        self.tracer.set("second_well", point(np.asarray(C["middle"]) + [half, 0, 0]))
        self.tracer.set("n_wells", 2)
        self.passed(lambda compute: (dispatch(compute, self.setting, "set_cells", self.set_group, self.K),
                                     dispatch(compute, self.linking, "link", self.link_group, self.K)))
        # The lowest two levels the wells' shells predict, where the searches for σg and σu start: the levels along the
        # axis, of the periodic potential there and its kinetic energy, each with the oscillator's ground across the axis.
        length = C["box_shape"][0] * C["spacing"]
        places = np.linspace(-0.5, 0.5, n_axial) * length                     # [n_axial]
        mass, omega = scenarios.mass, scenarios.omega
        wrapped = lambda offset: offset - np.round(offset / length) * length
        potential = np.minimum(0.5 * mass * omega ** 2 * np.minimum(wrapped(places + half) ** 2, wrapped(places - half) ** 2), scenarios.voltage_cap * mass)
        h = places[1] - places[0]
        kinetic = (2 * np.eye(n_axial) - np.eye(n_axial, k=1) - np.eye(n_axial, k=-1)) / (2 * mass * h * h)
        self.predicted = mass + np.linalg.eigvalsh(kinetic + np.diag(potential))[:2] + omega

    def paired(self, name: str) -> complex:
        """A pairing of two whole states, and of the first's quarter turn with the second."""
        self.summing.set("n_sums", 1)
        self.summing.set("n_parts", self.n_chunks)
        encoder = self.gpu.create_command_encoder()
        encoder.clear_buffer(self.clock, 0, 16)
        self.gpu.queue.submit([encoder.finish()])
        self.passed(lambda compute: (dispatch(compute, self.pairing[name], "correlate", self.pair_groups[name], self.n_chunks),
                                     dispatch(compute, self.summing, "sum_parts", self.sum_group, 1)))
        data = self.read_back(self.sums, 8).astype(np.float64)
        return complex(data[0], data[1])

    def measured(self) -> tuple[float, float]:
        """The state's energy, from its turn under one step of a copy, and its residual, the share of the stepped copy
        outside the plane of the state and its quarter turn."""
        self.copied(self.state, self.probe)
        self.passed(lambda compute: self.stepped(compute, "probe", 1, lambda inner: None))
        turned, after, before = self.paired("turned"), self.paired("after"), self.paired("before")
        turn = float(np.arctan2(-turned.imag, turned.real))
        return 2 * np.sin(0.5 * turn) / self.C["step"], float(np.sqrt(max(1 - abs(turned) ** 2 / (before.real * after.real), 0)))

    def projected(self, sector: str) -> None:
        """The block's states made their sector's: the sum of each one's images under the symmetries, each weighed by
        the sector's share, the images taken one from another; the first then brought to unit size."""
        rows = np.zeros(64 * 8, dtype=np.float32)
        for row, (_, _, symmetry) in enumerate(images):
            rows[64 * row:64 * row + n_states] = sector_weights[sector][symmetry]
        self.gpu.queue.write_buffer(self.shares, 0, rows.tobytes())
        encoder = self.gpu.create_command_encoder()
        encoder.clear_buffer(self.filtered, 0, self.filtered.size)
        self.gpu.queue.submit([encoder.finish()])

        def encoded(compute: Any) -> None:
            for row, (symmetry, between, _) in enumerate(images):
                if symmetry:
                    dispatch(compute, self.acting, symmetry, self.act_groups[between], n_states * self.K)
                dispatch(compute, self.filtering, "project", self.project_groups[(between[-1], row)], n_states * self.K)
            dispatch(compute, self.keeping, "keep", self.keep_group, n_states * self.K)
        self.passed(encoded)
        self.gpu.queue.write_buffer(self.weights, 0, np.array([1 / np.sqrt(self.paired("before").real), 0.0], dtype=np.float32).tobytes())
        self.combining.set("n_states", 1)
        self.passed(lambda compute: dispatch(compute, self.combining, "combine", self.combine_group, self.K))
        self.copied(self.imageB, self.state)

    def filtered_at(self, energy: float, n_steps: int) -> None:
        """The block's rollout over `n_steps` steps, each step weighed by a Hann window and turned back by the turn of
        `energy`: the modes near that energy kept, the rest cancelled."""
        self.gpu.queue.write_buffer(self.aims, 0, np.full(n_states, 2 * np.arcsin(0.5 * self.C["step"] * energy), dtype=np.float32).tobytes())
        self.gpu.queue.write_buffer(self.lengths, 0, np.full(n_states, n_steps, dtype=np.float32).tobytes())
        encoder = self.gpu.create_command_encoder()
        encoder.clear_buffer(self.filtered, 0, self.filtered.size)
        encoder.clear_buffer(self.clock, 0, 16)
        self.gpu.queue.submit([encoder.finish()])
        for done in range(0, n_steps, 64):
            self.passed(lambda compute: self.stepped(compute, "block", min(64, n_steps - done), lambda inner: (
                dispatch(inner, self.filtering, "gather", self.filter_group, n_states * self.K),
                dispatch(inner, self.filtering, "tick", self.filter_group, 1))))
        self.passed(lambda compute: dispatch(compute, self.keeping, "keep", self.keep_group, n_states * self.K))

    def pairings(self, name: str, entry: str) -> np.ndarray:
        """The pairings of the block's states, the first of each pair turned by a quarter as the imaginary part: with
        one another (`gram`) or with a pass's images of them (`cross`), as a Hermitian matrix's halves."""
        self.pairing[name].set("n_states", n_states)
        self.summing.set("n_sums", n_states * n_states)
        self.summing.set("n_parts", self.n_chunks)
        self.passed(lambda compute: (dispatch(compute, self.pairing[name], entry, self.pair_groups[name], n_states * n_states * self.n_chunks),
                                     dispatch(compute, self.summing, "sum_parts", self.sum_group, n_states * n_states)))
        sums = self.read_back(self.sums, 8 * n_states * n_states).astype(np.float64).reshape(n_states, n_states, 2)
        matrix = sums[..., 0] + 1j * sums[..., 1]
        return 0.5 * (matrix + matrix.conj().T)

    def imaged(self, name: str) -> np.ndarray:
        """A pass's matrix on the block: the energy, or the part on the kinds of cell where the sector names its orbital."""
        if name == "energy":
            self.passed(lambda compute: dispatch(compute, self.stepping["block"], "energy", self.energy_group, n_states * self.K))
        else:
            self.passed(lambda compute: dispatch(compute, self.acting, name, self.act_groups["AB"], n_states * self.K))
        return self.pairings("cross", "cross")

    def orthonormal(self) -> None:
        """The block made orthonormal in the pairing in which the quarter turn is the imaginary unit, the directions
        it hardly holds left out, by the page's turn of a block into a new basis."""
        sizes, directions = np.linalg.eigh(self.pairings("gram", "gram"))
        kept = sizes > 1e-6 * sizes.max()
        turn = np.zeros((n_states, n_states), dtype=complex)                  # [new, old]
        turn[:kept.sum()] = (directions[:, kept] / np.sqrt(sizes[kept])).T
        self.gpu.queue.write_buffer(self.rotation, 0, np.stack([turn.real, turn.imag], axis=-1).astype(np.float32).tobytes())
        self.passed(lambda compute: dispatch(compute, self.rotating, "rotate", self.rotate_group, n_states * self.K))
        self.copied(self.imageC, self.state, n_states)

    def level(self, sector: str, seed: int, energy: float) -> tuple[float, float]:
        """The lowest level of `sector` named by its orbital, as a mode of the step, its search aimed at `energy`: its
        energy and residual, the block's first state left holding it."""
        self.seeding.set("seed", seed)
        self.passed(lambda compute: dispatch(compute, self.seeding, "seed_states", self.seed_group, n_states * self.K))
        self.projected(sector)
        for _ in range(n_block_rounds):
            self.filtered_at(energy, n_mode_steps)
            self.projected(sector)
            self.orthonormal()
        # The block's matrices of the energy and of the part on the kinds of cell where its sector names its orbital;
        # complex coefficients stand for a state and its quarter turn.
        gram, on_energy, on_named = self.pairings("gram", "gram"), self.imaged("energy"), self.imaged("named_part")
        sizes, directions = np.linalg.eigh(gram)
        kept = sizes > 1e-6 * sizes.max()
        whitening = directions[:, kept] / np.sqrt(sizes[kept])
        # The lowest state of the energy less `named_weight` times the part on those kinds of cell: the orbital's own
        # copy of its lowest level rather than another orbital's copy lying lower in the sector.
        values, vectors = np.linalg.eigh(whitening.conj().T @ (on_energy - named_weight * on_named) @ whitening)
        chosen = whitening @ vectors[:, 0]
        self.gpu.queue.write_buffer(self.weights, 0, np.stack([chosen.real, chosen.imag], axis=-1).astype(np.float32).tobytes())
        self.combining.set("n_states", n_states)
        self.passed(lambda compute: dispatch(compute, self.combining, "combine", self.combine_group, self.K))
        self.copied(self.imageB, self.state)
        shown, residual = self.measured()
        residuals = [residual]
        for _ in range(n_polish_rounds):
            self.filtered_at(shown, n_mode_steps)
            self.projected(sector)
            shown, residual = self.measured()
            residuals.append(residual)
        print(f"   {sector}: residual after each polishing round {np.round(residuals, 5).tolist()}", flush=True)
        return shown, residual

    # --- the picture, as the page's iso-surface shows it ---
    def exposed(self) -> None:
        """The page's exposure of the state's colours and density, from the GPU's ladder of counts."""
        C, N = self.C, self.N
        self.passed(lambda compute: [dispatch(compute, self.reading, entry, self.read_group, threads) for entry, threads in
                                     (("sized", N), ("largest", C["n_parts"]), ("largest_of_all", 1),
                                      ("counted", C["n_parts"] * C["n_counts"]), ("counted_of_all", C["n_counts"]))])
        most = self.read_back(self.picks, 16, 16 * (4 * N + C["n_parts"])).astype(np.float64)
        counts = self.read_back(self.picks, 16 * C["n_counts"], 16 * (4 * N + C["n_parts"] + 1 + C["n_parts"] * C["n_counts"])).astype(np.float64).reshape(-1, 4)

        def level_at(largest: float, slot: int, values: int, share: float) -> float:
            below = np.flatnonzero(counts[:, slot] <= (1 - share) * values)
            count = below[0] if len(below) else C["n_counts"] - 1
            return largest * 0.01 ** (1 - count / (C["n_counts"] - 1))
        self.reading.set("exposure", max(level_at(most[0], 0, 12 * N, C["exposure_percentile"] / 100), 1e-12))
        self.reading.set("fullness", max(level_at(most[1], 1, N, 0.999), 1e-12))

    def frames(self, energy: float) -> Iterator[np.ndarray]:
        """The state as the page's iso-surface shows it, stepped on at the page's pace for `n_sweep_frames` frames,
        its colours read in the frame that turns with `energy`, less the page's visible turn a step."""
        import wgpu
        C = self.C
        self.exposed()
        self.tracer.set("grain", 2 * C["half_height"] / self.rows)
        self.tracer.set("floor_share", C["glow_floor"])
        due, phase = C["most_steps"] * frame_ms / 1e3, 0.0
        turn = 2 * np.arcsin(0.5 * C["step"] * energy)
        allowance = 0.0
        for _ in range(n_sweep_frames):
            allowance += due
            count = int(allowance)
            allowance -= count
            phase = (phase - count * (turn - C["visible_turn"])) % (2 * np.pi)
            self.reading.set("phase", phase)
            encoder = self.gpu.create_command_encoder()
            compute = encoder.begin_compute_pass()
            self.stepped(compute, "state", count, lambda inner: None)
            dispatch(compute, self.reading, "paint_field", self.read_group, int(np.prod(C["texels"])))
            compute.end()
            compute = encoder.begin_compute_pass()
            pipeline, size = self.tracer.program.pipelines["main"]
            compute.set_pipeline(pipeline)
            compute.set_bind_group(0, self.trace_group)
            compute.dispatch_workgroups(-(-self.columns // size[0]), -(-self.rows // size[1]), 1)
            compute.end()
            size = 16 * self.columns * self.rows
            staging = self.gpu.create_buffer(size=size, usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST)
            encoder.copy_buffer_to_buffer(self.image, 0, staging, 0, size)
            self.gpu.queue.submit([encoder.finish()])
            staging.map_sync(wgpu.MapMode.READ, 0, size)
            pixels = np.frombuffer(staging.read_mapped(0, size), dtype=np.float32).reshape(self.rows, self.columns, 4)[..., :3]
            picture = np.round(255 * np.clip(pixels, 0.0, 1.0)).astype(np.uint8)
            staging.unmap()
            staging.destroy()
            yield picture


def saved_clip(frames: list[np.ndarray], name: str) -> None:
    """The frames as a looping WebP clip under `name` in the shared plots, with its numbered copy."""
    check_frame_duration(frame_ms, False)
    path = PLOT_DIR / f"{name}.webp"
    path.parent.mkdir(parents=True, exist_ok=True)
    pictures = [Image.fromarray(picture) for picture in frames]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=frame_ms, loop=0, quality=92, method=4)
    kept(path)


def recorded(name: str, frames: Iterator[np.ndarray], n_total: int) -> None:
    """An animation of the frames, `n_total` of them, written under `name`; frames drawn before a crash are written
    with the crash in the name."""
    drawn = []
    try:
        for picture in frames:
            drawn.append(picture)
    except Exception:
        if drawn:
            saved_clip(drawn, f"{folder}/{name}_crashed_f{len(drawn)}of{n_total}")
        raise
    saved_clip(drawn, f"{folder}/{name}")


# --- the sweep -------------------------------------------------------------------------
def splitting_sweep(wells: Wells, separations: list, found: list) -> Iterator[np.ndarray]:
    """For each separation of the wells in `separations`, in `ell`, the lowest level named σg and the lowest named σu,
    found as modes of the page's step, their energies appended to `found` beside the separation; each level shown for
    `n_sweep_frames` frames as the iso-surface shows it."""
    for separation in separations:
        wells.placed(separation)
        energies = []
        for number, sector in enumerate(("σg", "σu")):
            energy, residual = wells.level(sector, scenarios.noise_seed + number, wells.predicted[number])
            energies.append(energy)
            print(f"separation {separation:.2f} ℓ: {sector} at {energy:.5f}, residual {residual:.1e}", flush=True)
            yield from wells.frames(energy)
        found.append((float(separation), energies[0], energies[1]))


def splitting_chart(spacing: float, swept: list, chosen: list) -> None:
    """The splitting of the two wells' lowest levels against their separation, over one well's level spacing: the sweep,
    the shares the scenes are placed at, and the scenes' separations."""
    import matplotlib.pyplot as plt
    from examples.util.animation import save_figure
    figure, axes = plt.subplots(figsize=(4.0, 2.4), dpi=100)
    separations = [entry[0] for entry in swept]
    axes.plot(separations, [(entry[2] - entry[1]) / spacing for entry in swept], "o-", color="#5b8cff", markersize=3, linewidth=1)
    axes.plot([entry[0] for entry in chosen], [(entry[2] - entry[1]) / spacing for entry in chosen], "s", color="#ea580c", markersize=4)
    for share in splitting_shares:
        axes.axhline(share, color="#999999", linewidth=0.6, linestyle="--")
    axes.axhline(0, color="black", linewidth=0.8)
    axes.set_xlim(0, max(separations))
    axes.set_xlabel("separation of the wells / ℓ", fontsize=7)
    axes.set_ylabel("splitting / one well's spacing", fontsize=7)
    axes.tick_params(labelsize=6)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    figure.tight_layout()
    save_figure(figure, f"{folder}/page_splitting_two_wells")
    plt.close(figure)


def placings(wells: Wells, measured: list, spacing: float, chosen: list) -> Iterator[np.ndarray]:
    """The scenes' separations, each share's of `splitting_shares` read off the logarithm of every splitting
    `measured` so far, which falls with the separation, on the slider's steps; read again there, at most `n_placings`
    times until they stay; the last reading's levels in `chosen`."""
    targets = []
    for _ in range(n_placings):
        ordered = sorted((entry for entry in measured if entry[2] - entry[1] > 0.25 * min(splitting_shares) * spacing), key=lambda entry: -entry[0])
        separations, logs = np.array([entry[0] for entry in ordered]), np.log([entry[2] - entry[1] for entry in ordered])
        placed = [float(separation_step * np.round(np.interp(np.log(share * spacing), logs, separations) / separation_step)) for share in splitting_shares]
        print("separations at", splitting_shares, "of the spacing:", placed, flush=True)
        if placed == targets:
            return
        targets, found = placed, []
        yield from splitting_sweep(wells, targets, found)
        measured.extend(found)
        chosen[:] = found


def main() -> None:
    wells = Wells(web.contents(web.first_components, scenarios.page_spacing))
    separations = [float(separation) for separation in sweep_separations]
    swept = []
    recorded("page_V_splitting_sweep", splitting_sweep(wells, separations, swept), 2 * n_sweep_frames * len(separations))
    spacing = swept[0][2] - swept[0][1]
    pairs = swept[1:]
    print(f"one well's spacing {spacing:.5f}, the harmonic estimate {scenarios.omega:.5f}; splittings over it:",
          [(round(entry[0], 2), round((entry[2] - entry[1]) / spacing, 3)) for entry in pairs], flush=True)
    chosen = []
    recorded("page_V_splitting_placed", placings(wells, list(pairs), spacing, chosen), 2 * n_sweep_frames * len(splitting_shares) * n_placings)
    for separation, lowest, next_one in chosen:
        print(f"at {separation:.2f}: splitting {(next_one - lowest) / spacing:.3f} of the spacing", flush=True)
    splitting_chart(spacing, pairs, chosen)


if __name__ == "__main__":
    main()
