"""Initial data for stimulated emission from a bound planar electron."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.fft import fft2, fftfreq, ifft2
from scipy.sparse.linalg import eigsh, spsolve

from numga.chains import MultiChain
from numga.topology import Cubical

from . import planar


def _incidence(operator):
    """SciPy uses the signed entries of the same cubical maps as the time step."""
    return sparse.csr_matrix((operator.cells.astype("f"), (operator.rows, operator.columns)), shape=operator.shape)


def excited_state(grid: Cubical, spacing: float, mass: float, frequency: float, charge: float, dt: float):
    """A circular excited orbital and its static fields solve the midpoint equations together.

    The sparse eigensolve uses one complex64 number for the two real coefficients along 1 and sa.
    The two lowest bare levels provide a fixed reference for measuring transfer to the ground shell.
    """
    mv = planar.mv
    well = planar.harmonic_well(grid, spacing, mass, frequency, 1.4)
    bands = np.concatenate([np.asarray(w.batch().to_array()) + (-1)**k*mass for k,w in well.items()])
    gradient, curl = map(_incidence, grid.d)
    divergence = _incidence(grid.d[0].adjugate())
    gather = [_incidence(table[3]) for table in grid.shifted_coboundary]
    anchors = np.concatenate(grid.anchors)
    cuts = np.cumsum(grid.n_elements[:-1])
    zeros = np.zeros(gradient.shape[0], dtype="f")

    def hamiltonian(links):
        # A near incidence stays at its anchor. A far incidence crosses one edge.
        blocks = []
        for derivative, edges in zip((gradient, curl), grid.coboundary_edges):
            phases = np.where(edges < 0, np.complex64(1), links[edges])
            blocks.append(sparse.csr_matrix((derivative.data * phases, derivative.indices, derivative.indptr),
                                            shape=derivative.shape))
        first, second = blocks
        transport = sparse.bmat([[None, -first.getH(), None], [first, None, -second.getH()],
                                 [None, second, None]], format="csc")
        return sparse.diags(bands, format="csc") + (1j / spacing)*transport

    bare = hamiltonian(np.exp(1j*zeros))
    rng = np.random.default_rng(42)
    energies, modes = eigsh(bare, k=6, sigma=mass+1.3*frequency, tol=1e-6,
                            v0=rng.standard_normal(len(bands), dtype="f").astype("F"))
    order = energies.argsort()
    modes = np.linalg.qr(modes[:,order])[0]
    energies = energies[order]
    x, y = (grid.coordinates.astype("f") - np.asarray(grid.shape, dtype="f")/2).T*spacing
    dipole = (x-1j*y)*np.exp(-.5*mass*frequency*(x*x+y*y))
    weights = modes[:grid.n_vertices,2:].conj().T @ dipole
    electron = modes[:,2:] @ (weights / np.linalg.norm(weights))
    gap = float(np.average(energies[2:], weights=abs(weights)**2) - energies[:2].mean())

    # The zero Fourier mode represents the neutralizing mean on the torus.
    kx, ky = (2*np.sin(np.pi*fftfreq(n).astype("f"))/spacing for n in grid.shape)
    stiffness = kx[:,None]**2 + ky[None,:]**2
    stiffness[0,0] = np.inf

    def poisson(source):
        return ifft2(fft2(source.reshape(-1,*grid.shape))/stiffness).real.ravel()

    def sources(orbital, midpoint, links):
        density = (abs(orbital.reshape(-1,grid.n_vertices))**2).sum(0)
        cells = np.split(midpoint, cuts)
        flux = sum(gather[k] @ (cells[k+1][rows].conj()*links[edges]*cells[k][cols]).real
                   for k,(rows,cols,edges,_) in enumerate(grid.shifted_coboundary))
        current = 2*charge/spacing**2 * flux
        transverse = current - gradient @ poisson(divergence @ current)/spacing**2
        return poisson(charge/spacing**2 * density), poisson(transverse)

    midpoint = electron
    potential = zeros
    phi, _ = sources(electron, midpoint, np.exp(1j*zeros))
    # In Coulomb gauge each anchor turns through (energy - charge * phi) * dt.
    # A midpoint has the extra cosine of half that turn. Inverse iteration
    # solves for the orbital at fixed charge while the static fields converge.
    for _ in range(32):
        links = np.exp(1j*charge*spacing*potential)
        electrostatic, magnetic = sources(electron, midpoint, links)
        phi += .45*(electrostatic-phi)
        potential = potential + .45*(magnetic-potential)
        static = charge*phi[anchors]
        operator = hamiltonian(np.exp(1j*charge*spacing*potential))
        image = operator @ midpoint
        weight = abs(midpoint)**2
        energy = (np.vdot(midpoint,image).real + weight @ static)/weight.sum()
        for _ in range(3):
            angle = .5*dt*(energy-static)
            residual = image - (2/dt)*np.tan(angle)*midpoint
            energy += np.vdot(midpoint,residual).real / np.sum(weight/np.cos(angle)**2)
        angle = .5*dt*(energy-static)
        shift = (2/dt)*np.tan(angle)
        trial = spsolve(operator - sparse.diags(shift - 1e-4), midpoint)
        alignment = np.vdot(trial, midpoint)
        trial *= alignment/abs(alignment)
        midpoint = trial / np.linalg.norm(trial/np.cos(angle))
        electron = midpoint/np.cos(angle)
    phi, potential = sources(electron, midpoint, np.exp(1j*charge*spacing*potential))
    electric = -(gradient @ phi)/spacing

    def chain(values):
        return MultiChain(*((mv.scalar(z.real[...,None]) + mv.sa*mv.scalar(z.imag[...,None])).field()
                            for z in np.split(values,cuts,axis=-1)))

    state = chain(electron), mv.scalar(potential[:,None]).field(), mv.scalar(electric[:,None]).field()
    return well, state, chain(modes[:,:2].T), gap


def packet(grid: Cubical, spacing: float, gap: float, distance: float, energy: float):
    """A transverse pulse travels towards the well from the left."""
    x,y = (grid.coordinates.astype("f") + .5 - np.asarray(grid.shape,dtype="f")/2).T*spacing
    x = x + distance
    stream = (np.sin(gap*x)*np.exp(-.5*((x/5)**2+(y/7)**2))).reshape(grid.shape)
    # The sign of the horizontal wave number selects the right-moving branch.
    kx,ky = (fftfreq(n).astype("f") for n in grid.shape)
    frequency = 2/spacing * np.hypot(np.sin(np.pi*kx[:,None]), np.sin(np.pi*ky[None,:]))
    symbol = -1j*np.sign(kx[:,None])*frequency
    magnetic = ifft2(symbol*fft2(stream)).real
    frequency[0,0] = np.inf
    flux = ifft2(fft2(magnetic)/frequency**2).real
    boundary = _incidence(grid.d[1].adjugate()) / spacing
    electric = boundary @ stream.ravel()
    potential = boundary @ flux.ravel()
    scale = np.sqrt(2*energy / (spacing**2*(electric @ electric + np.sum(magnetic**2))))
    return tuple(planar.mv.scalar(scale*values[:,None]).field() for values in (potential,electric))
