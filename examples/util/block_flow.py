"""Modes carried along a parameter inside exact blocks solved afresh, the continuation of `mode_flow.flow` with its search
space replaced by those blocks.

At every value the flow visits, the exact modes of a whole block of the lowest levels of the step are solved from the
ground up by whatever solve the problem has, so the carried modes have every state they could continue into at hand, and
none can fall into a level the flow does not hold. From one value to the next each carried mode is continued, as the
sister repository's flow continues it, toward its heading, the straight continuation of its path from a state about a
step back: it goes to the set of exactly degenerate block modes that holds most of its heading, and inside that set to
the combination nearest the heading (the polar factor of their overlaps). The continued modes are sums of exact modes of
one energy, so they are exact modes themselves. A step is halved, a block solved at its middle, where a mode keeps too
little of itself, where two coupled modes trade places (`mode_flow.coupled_crossing`), or where a mode bends more than
its trend allows (`mode_flow.accelerations`), as `mode_flow.flow` halves its steps; a way that a 64th of a step cannot
take stops there.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from examples.util import mode_flow
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor


class Settings(NamedTuple):
    """The settings of a block flow."""

    level_tol: float            # block modes whose energies lie within this many level spacings are one degenerate set
    least_overlap: float        # a step across which a mode keeps less of its heading than this is halved
    residual_limit: float       # a step whose continued modes leave a residual over this is halved
    coupling_floor: float       # two modes trading places, coupled by more than this share of the step, halve it
    trend: float                # a step in which a mode bends more than `trend` times its last bend ...
    trend_floor: float          # ... plus `trend_floor` is halved


class Block(NamedTuple):
    """The exact modes of a block at one value (`[K]` rows, ascending in energy, orthonormal in the conserved product),
    their energies (`[K]`), and the step there."""

    modes: Any
    energies: np.ndarray
    maps: mode_flow.Packed


def degenerate_sets(energies: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """The places of `energies` (`[K]`, ascending) in runs whose neighbours lie within `tolerance` of each other."""
    return np.split(np.arange(len(energies)), np.flatnonzero(np.diff(energies) > tolerance) + 1)


def into_sectors(maps: mode_flow.Packed, modes: Any, energies: np.ndarray, symmetry: Callable[[Any], Any], tolerance: float) -> tuple[Any, np.ndarray]:
    """The modes (`[k]` rows, of `energies`, `[k]` ascending) of each exactly degenerate set turned among themselves into
    the sectors of `symmetry` (a map of rows that squares to one and keeps the product the step conserves, such as the
    half turn about the middle), so that each mode starts with one value of the symmetry and its identity is that
    value; their values of the symmetry (`[k]`, plus or minus one up to what breaks it)."""
    pieces, signs = [], []
    for members in degenerate_sets(energies, tolerance):
        X = modes[members]
        Y = symmetry(X)
        paired = mode_flow.hermitian(maps, X, maps.step(X), Y, maps.step(Y))   # [m, m]
        values, vectors = np.linalg.eigh(0.5 * (paired + paired.conj().T))
        order = np.argsort(-values)
        pieces.append(mode_flow.combined(maps, X, vectors[:, order]))
        signs.append(values[order])
    return maps.xp.concatenate(pieces), np.concatenate(signs)


def continued(block: Block, carried: Any, heading: Any, step: float, tolerance: float) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """The carried modes (`[k]` rows) continued into `block`: each to the degenerate set of block modes that holds most of
    its `heading` (`[k]` rows), every set taking at most as many modes as it holds, and inside a set to the combination
    nearest the headings of the modes it took; each phase turned to meet the carried mode. Returns the modes, their
    energies and residuals, and how much of its heading each mode's set holds (`[k]` each)."""
    maps, B = block.maps, block.modes
    MB, MH = maps.step(B), maps.step(heading)
    overlaps = mode_flow.hermitian(maps, heading, MH, B, MB)                # [k, K]
    sizes = np.abs(mode_flow.hermitian_dots(maps, heading, MH, heading, MH))  # [k]
    sets = degenerate_sets(block.energies, tolerance)
    held = np.stack([(np.abs(overlaps[:, members]) ** 2).sum(axis=1) for members in sets], axis=1) / sizes[:, None]   # [k, n_sets]
    # Each set offered as many times as it holds modes, the carried modes given to the sets that hold most of them.
    slots = np.concatenate([np.full(len(members), number) for number, members in enumerate(sets)])
    rows, columns = linear_sum_assignment(-held[:, slots])
    chosen = np.empty(len(rows), dtype=int)
    chosen[rows] = slots[columns]
    pieces = [None] * len(chosen)
    for number in np.unique(chosen):
        taken = np.flatnonzero(chosen == number)
        members = sets[number]
        # The combination of the set nearest the headings it took: the polar factor of their overlaps.
        left, _, right = np.linalg.svd(overlaps[np.ix_(taken, members)].conj().T, full_matrices=False)
        combined = mode_flow.combined(maps, B[members], left @ right)
        for position, row in zip(taken, combined):
            pieces[position] = row
    V = maps.xp.stack(pieces)
    MV = maps.step(V)
    meets = mode_flow.hermitian_dots(maps, carried, maps.step(carried), V, MV)
    V = mode_flow.scaled(maps, V, np.exp(-1j * np.angle(meets)))
    r, mu, _ = mode_flow.residuals(maps, V, maps.step(V), step)
    return V, mode_flow.energies(mu, step), r, held[np.arange(len(chosen)), chosen]


def flow(
    solved_at: Callable[[float], tuple[Extensor, MultiChain]],
    values: np.ndarray,
    start: int,
    n_carried: int,
    template: MultiChain,
    step_of: Callable[[MultiChain, Any], MultiChain],
    parameter_at: Callable[[float], Any],
    split: ChainMap,
    turn: Any,
    symmetry: ChainMap,
    step_at: Callable[[float], float],
    spacing: Callable[[float], float],
    settings: Settings,
) -> mode_flow.Flowed:
    """The `n_carried` lowest modes at `values[start]` carried along `values` (`[n_values]`, increasing), up from the start
    and then down from it, through blocks of exact modes of the step `step_of(field, parameter_at(value))` at every value
    visited, each solved from scratch by `solved_at(value)`: a whole block of the lowest levels, its energies (`[2 K]
    Scalar+`, ascending) and its modes each beside its quarter turn (`[2 K] MultiChain`), as `exact_modes.step_modes`
    gives them. At the start each exactly degenerate set of the carried modes is turned into the sectors of `symmetry`
    (`into_sectors`), so that every mode starts with one value of it. A failing step is halved, at most six times, a
    block solved at its middle."""
    stepped_with = mode_flow.compiled(template, step_of, split, turn)
    blocks: dict[float, Block] = {}

    def block_at(value: float) -> Block:
        if value not in blocks:
            began = time.perf_counter()
            found, solved = solved_at(value)
            # The block's modes one field each, orthonormal in the product the step conserves.
            modes = solved.map(lambda chain: chain[::2])
            maps = stepped_with(parameter_at(value))
            rows, _ = mode_flow.orthonormal_by_product(maps, modes.pack(), maps.step(modes.pack()))
            energies = np.asarray(found.to_array()).ravel()[::2]
            blocks[value] = Block(rows, energies, maps)
            print(f"   block at {value:.4f}: {len(energies)} modes in {time.perf_counter() - began:.1f} s", flush=True)
        return blocks[value]

    first = float(values[start])
    at_start = block_at(first)
    V, signs = into_sectors(
        at_start.maps, at_start.modes[:n_carried], at_start.energies[:n_carried],
        lambda rows: symmetry(template.unpack(rows)).pack(), settings.level_tol * spacing(first),
    )
    print(f"start at {first:.4f}: values of the symmetry within {np.abs(np.abs(signs) - 1).max():.1e} of plus or minus one", flush=True)
    r, mu, _ = mode_flow.residuals(at_start.maps, V, at_start.maps.step(V), step_at(first))
    start_state = mode_flow.Carried(first, step_at(first), V, mode_flow.energies(mu, step_at(first)), r, [])
    print(f"start at {first:.4f}: {n_carried} of {len(at_start.energies)} modes carried, largest residual {r.max():.1e}", flush=True)
    steps: dict[float, mode_flow.Carried] = {first: start_state}
    notes: list[str] = []
    stopped: dict[str, float] = {}
    caught: list[tuple[tuple[int, int], tuple[float, float]]] = []
    crossed: list[tuple[tuple[int, int], tuple[float, float]]] = []

    def leg(direction: str, targets: np.ndarray) -> None:
        state = {"carried": start_state, "recent": [(first, V)], "bend": None}

        def advance(value: float, depth: int) -> None:
            here = state["carried"]
            block = block_at(value)
            # The heading: the straight line through the modes now and a kept state at least one step back (`Flow.to`).
            distance = abs(value - here.value)
            back = [(p, modes) for p, modes in here.history if abs(here.value - p) >= distance]
            if back or here.history:
                p, before = back[-1] if back else here.history[0]
                aligned = mode_flow.scaled(block.maps, before, np.exp(1j * np.angle(mode_flow.plain_dots(block.maps, before, here.modes))))
                heading = here.modes + (value - here.value) / (here.value - p) * (here.modes - aligned)
            else:
                heading = here.modes
            modes, energies, residuals, kept = continued(block, here.modes, heading, step_at(value), settings.level_tol * spacing(value))
            carried = mode_flow.Carried(value, step_at(value), modes, energies, residuals, mode_flow.kept(here.history + [(here.value, here.modes)]))
            between = (min(here.value, value), max(here.value, value))
            if kept.min() < settings.least_overlap or residuals.max() > settings.residual_limit:
                return halve(here, value, depth, f"a mode keeps {kept.min():.3f} of its heading, largest residual {residuals.max():.1e}")
            crossing = mode_flow.coupled_crossing(block_at(here.value).maps, block.maps, (here.modes, here.energies, here.residuals, here.step),
                                                  (modes, energies, residuals, carried.step), settings.coupling_floor)
            if crossing is not None and depth < 6:
                caught.append((crossing[1], between))
                return halve(here, value, depth, crossing[0])
            if crossing is not None:
                crossed.append((crossing[1], between))
                notes.append(f"{direction} {here.value:.4f} -> {value:.4f}: {crossing[0]} at a 64th of a step")
            bends = None
            if len(state["recent"]) == 2:
                (p0, A), (p1, B) = state["recent"]
                bends = mode_flow.accelerations(block.maps, A, B, modes, abs(p1 - p0), abs(value - p1))
                if state["bend"] is not None:
                    jump = float((bends / (settings.trend * state["bend"] + settings.trend_floor)).max())
                    if jump > 1 and depth < 6:
                        return halve(here, value, depth, f"a mode bending {jump:.1f} times its trend")
                    if jump > 1:
                        notes.append(f"{direction} {here.value:.4f} -> {value:.4f}: a mode bending {jump:.1f} times its trend at a 64th of a step")
            if bends is not None:
                state["bend"] = bends
            state["recent"] = (state["recent"] + [(value, modes)])[-2:]
            state["carried"] = carried
            steps[value] = carried
            print(f"   {value:.4f}: largest residual {residuals.max():.1e}, least kept {kept.min():.3f}", flush=True)

        def halve(here: mode_flow.Carried, value: float, depth: int, why: str) -> None:
            if depth >= 6:
                raise mode_flow.NoContinuousPath(f"no continuous path from {here.value:.6f} to {value:.6f}, even at a 64th of the step: {why}")
            print(f"   {here.value:.4f} -> {value:.4f}: {why}; halved", flush=True)
            advance(0.5 * (here.value + value), depth + 1)
            advance(value, depth + 1)

        for value in targets:
            try:
                advance(float(value), 0)
            except mode_flow.NoContinuousPath as failure:
                stopped[direction] = state["carried"].value
                notes.append(f"stopped ({direction}): {failure}")
                print(f"STOPPED ({direction}): {failure}", flush=True)
                return

    leg("up", values[start + 1:])
    leg("down", values[:start][::-1])
    taken = np.array(sorted(steps))
    order = [steps[value] for value in taken]
    scalar = template.context.multivector.scalar
    energy_rows = np.stack([carried.energies for carried in order])         # [n_taken, k]
    return mode_flow.Flowed(
        taken, scalar(energy_rows[..., None]), scalar(np.stack([carried.residuals for carried in order])[..., None]),
        template.unpack(template.context.xp.stack([carried.modes for carried in order])), notes,
        mode_flow.bounce_marks(caught, crossed, taken, energy_rows), stopped,
    )
