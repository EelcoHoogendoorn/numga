"""Staggered first-order wave equations written directly with NumPy `np.roll` differences."""

from __future__ import annotations

import numpy as np


class Difference:
    def __init__(self, fn): self.fn = fn
    def __getitem__(self, f): return self.fn(f)


class Step:
    def __init__(self, dt): self.dt = dt
    def __setitem__(self, f, r): f += self.dt * r


ed = lambda axis, w=1.0: Difference(lambda f: (np.roll(f, -1, axis=axis) - f) * w)
id = lambda axis, w=1.0: Difference(lambda f: (f - np.roll(f, +1, axis=axis)) * w)

edx, idx, edy, idy, edz, idz = ed(0), id(0), ed(1), id(1), ed(2), id(2)


def step_xyzt(phi: np.ndarray, mass: float | np.ndarray, dt: float) -> None:
    """One explicit leapfrog step of `d(phi) = mass * phi` on all sixteen blades of `x+ y+ z+ t-`."""
    edt = idt = Step(dt)
    s, xy, xz, yz, x, y, z, xyz, xt, yt, zt, xyzt, t, xyt, xzt, yzt = phi

    # spatial cells updated from temporal cells
    edt[s]    = -idx[xt]   - idy[yt]   - idz[zt]    + mass * t
    edt[xy]   = -edx[yt]   + edy[xt]   - idz[xyzt]  + mass * xyt
    edt[xz]   = -edx[zt]   + idy[xyzt] + edz[xt]    + mass * xzt
    edt[yz]   = -idx[xyzt] - edy[zt]   + edz[yt]    + mass * yzt

    edt[x]    = +edx[t]    - idy[xyt]  - idz[xzt]   - mass * xt
    edt[y]    = +idx[xyt]  + edy[t]    - idz[yzt]   - mass * yt
    edt[z]    = +idx[xzt]  + idy[yzt]  + edz[t]     - mass * zt
    edt[xyz]  = +edx[yzt]  - edy[xzt]  + edz[xyt]   - mass * xyzt

    # temporal cells updated from spatial cells
    idt[xt]   = -edx[s]    + idy[xy]   + idz[xz]    + mass * x
    idt[yt]   = -idx[xy]   - edy[s]    + idz[yz]    + mass * y
    idt[zt]   = -idx[xz]   - idy[yz]   - edz[s]     + mass * z
    idt[xyzt] = -edx[yz]   + edy[xz]   - edz[xy]    + mass * xyz

    idt[t]    = +idx[x]    + idy[y]    + idz[z]     - mass * s
    idt[xyt]  = +edx[y]    - edy[x]    + idz[xyz]   - mass * xy
    idt[xzt]  = +edx[z]    - idy[xyz]  - edz[x]     - mass * xz
    idt[yzt]  = +idx[xyz]  + edy[z]    - edz[y]     - mass * yz


def step_xt_mass(phi: np.ndarray, mass: float | np.ndarray, dt: float) -> None:
    """One explicit leapfrog step of `d(phi) = mass * phi` on `(s, x, xt, t)` of `x+ t-`."""
    edt = idt = Step(dt)
    s, x, xt, t = phi
    edt[s]  = -idx[xt] + mass * t
    edt[x]  = +edx[t]  - mass * xt
    idt[xt] = -edx[s]  + mass * x
    idt[t]  = +idx[x]  - mass * s


def step_wxt_even(phi: np.ndarray, mass: float | np.ndarray, dt: float) -> None:
    """One explicit leapfrog step of `d(phi) = 0` on `(s, wx, xt, wt)` of `w+ x+ t-` with weight `mass / 2` along `w`."""
    edt = idt = Step(dt)
    edw, idw = ed(0, mass / 2), id(0, mass / 2)
    edx, idx = ed(1), id(1)
    s, wx, xt, wt = phi
    edt[s]  = -idx[xt] - idw[wt]
    edt[wx] = +edx[wt] - edw[xt]
    idt[xt] = -edx[s]  - idw[wx]
    idt[wt] = +idx[wx] - edw[s]


def shifted_energy(step, phi: np.ndarray) -> float:
    """Conserved discrete quadratic invariant pairing the spatial half with its updated value."""
    half = phi.shape[0] // 2
    after = phi.copy()
    step(after)
    return float(np.sum(phi[:half] * after[:half]) + np.sum(phi[half:] * phi[half:]))
