"""This module provides real spectral eigensolvers, a unitary implicit midpoint verifier, and a three-dimensional grid evaluator for relativistic fine structure, anomalous Zeeman splitting, and the Paschen–Back crossover.

`chain_eigsh_near` extracts the lowest eigenstates of a symmetric `ChainMap` closest to a target energy `floor` on a `MultiChain` subspace through matrix-free Lanczos iteration followed by Rayleigh–Ritz diagonalization, returning typed `Scalar+` energies and unpacked `MultiChain` modes.

For three-dimensional relativistic atoms, all real operator blocks are read directly from `core.py` on the blades of the even field through complementary `core.electron_duality` pairings so `core.py` remains the single source of truth for the geometric algebra. Every matrix, quadrature, eigensolve, and Fourier beat readout uses real `float64` arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import math

import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.sparse.linalg import eigsh
from scipy.special import eval_genlaguerre, gammaln, lpmv, roots_genlaguerre, roots_legendre

from examples.standard_model.fine_structure import core
from numga.chains import ChainMap, MultiChain
from numga.extensor import Extensor


# --- planar MultiChain eigensolver ----------------------------------------------------
def chain_eigsh_near(
    operator: ChainMap,
    template: MultiChain,
    floor: float,
    n_states: int,
) -> tuple[Extensor, MultiChain]:
    """The `n_states` ascending eigenvalues (`[n_states] Scalar+`) and orthonormal modes (`[n_states] MultiChain`) give the spectrum of symmetric `ChainMap` `operator` closest to `floor`."""
    shifted = operator - floor
    squared = shifted * shifted
    # ARPACK starts from a random vector of its own; a fixed start makes the basis it returns for a degenerate level,
    # and every state picked from that basis, the same in every run.
    start = np.random.default_rng(0).standard_normal(template.size)
    _, vectors = eigsh(squared.to_linear_operator(template), k=n_states, which="SA", v0=start)   # [..., n_states]
    # Rayleigh–Ritz projection of `operator` inside the converged subspace recovers signed energies.
    projected = vectors.T @ operator.to_linear_operator(template).matmat(vectors)   # [n_states, n_states]
    values, rotations = eigh(0.5 * (projected + projected.T))                 # [n_states], [n_states, n_states]
    energies = template.context.multivector.scalar(values[:, None])           # [n_states] Scalar+
    modes = template.unpack((vectors @ rotations).T)
    return energies, modes


# --- 3D relativistic Dirac–Coulomb spectral solver ------------------------------------
# Blades of the even field, on which the operator blocks are read.
(n_blades,) = core.Electron.structural_shape


@dataclass(frozen=True)
class RealDiracAtom:
    """This record stores a parity-resolved kinetic-balanced real three-dimensional Dirac operator in Laguerre and real spherical harmonic coordinates, together with basis metadata for `core.Electron` reconstruction."""

    mass: float
    parity_sign: int
    kappa_max: int
    l_max: int
    n_r: int
    lam: float
    n_large_ang: int
    n_large: int
    n_small: int
    g0: np.ndarray                                                            # [..., ...]
    gb: np.ndarray                                                            # [..., ...]
    h0: np.ndarray                                                            # [..., ...]
    hb: np.ndarray                                                            # [..., ...]
    sa: np.ndarray                                                            # [..., ...]
    lz: np.ndarray                                                            # [..., ...]
    sz: np.ndarray                                                            # [..., ...]
    jz: np.ndarray                                                            # [..., ...]
    k_op: np.ndarray                                                          # [..., ...]
    x2: np.ndarray                                                            # [..., ...]
    y2: np.ndarray                                                            # [..., ...]
    z2: np.ndarray                                                            # [..., ...]
    u_large: np.ndarray                                                       # [..., ...]
    u_small: np.ndarray                                                       # [..., ...]
    tr_sl: np.ndarray                                                         # [..., ...]
    trk_sl: np.ndarray                                                        # [..., ...]
    small_transform: np.ndarray                                               # [..., ...]


@dataclass(frozen=True)
class GridElectronEvaluator:
    """This record stores precomputed real radial and angular basis tables on a cubic `(n_grid, n_grid, n_grid)` grid for reconstructing typed `core.Electron` states."""

    atom: RealDiracAtom
    axes: np.ndarray                                                          # [...]
    spacing: float
    n_grid: int
    y_grid: np.ndarray                                                        # [..., ...]
    f_over_r: np.ndarray                                                      # [..., ...]
    df_over_r: np.ndarray                                                     # [..., ...]
    f_over_r2: np.ndarray                                                     # [..., ...]


@cache
def even_operator_blocks() -> dict[str, np.ndarray]:
    """The `[n_blades, n_blades]` real operator blocks are read from `core.py` on the blades of the even field through complementary `core.electron_duality` pairings."""
    basis = core.mv(core.Electron, np.eye(n_blades))                          # [n_blades] Electron+
    dual_b = core.electron_duality(basis)                                     # [n_blades] Electron-
    zero_deriv = 0.0 * core.mv.x * basis                                      # [n_blades] OddElectron+
    zero_pot = 0.0 * core.mv.x                                                # [] SpacetimeVector+
    zero_mass = 0.0 * core.mv.scalar()                                        # [] Scalar+
    unit_mass = core.mv.scalar()                                              # [] Scalar+
    unit_voltage = -core.mv.t                                                 # [] SpacetimeVector+

    def read_block(image: core.Electron) -> np.ndarray:
        return (dual_b[:, None] & image[None, :]).select[0].to_array()

    tx = read_block(core.dirac_generator(basis, core.mv.x * basis, zero_mass, zero_pot))
    ty = read_block(core.dirac_generator(basis, core.mv.y * basis, zero_mass, zero_pot))
    tz = read_block(core.dirac_generator(basis, core.mv.z * basis, zero_mass, zero_pot))
    tm = read_block(core.dirac_generator(basis, zero_deriv, unit_mass, zero_pot))
    av = read_block(core.dirac_generator(basis, zero_deriv, zero_mass, unit_voltage))
    mag_x = read_block(
        core.dirac_generator(basis, zero_deriv, zero_mass, core.magnetic_potential(core.mv.x.dual(), core.spin_plane))
    )
    mag_y = read_block(
        core.dirac_generator(basis, zero_deriv, zero_mass, core.magnetic_potential(core.mv.y.dual(), core.spin_plane))
    )
    tsa = read_block(core.charge_plane * basis)
    sxy = read_block(core.mv.xy * basis)
    syz = read_block(core.mv.yz * basis)
    szx = read_block(core.mv.zx * basis)
    sz = read_block(core.spin_z(basis))
    beta = read_block(core.rest_parity(basis))
    basis_up = core.spin_project(basis, 1.0)                                  # [n_blades] Electron+
    basis_dn = core.spin_project(basis, -1.0)                                 # [n_blades] Electron+
    p_up = (core.electron_duality(basis_up)[:, None] & basis_up[None, :]).select[0].to_array()
    p_dn = (core.electron_duality(basis_dn)[:, None] & basis_dn[None, :]).select[0].to_array()
    return {
        "tx": tx,
        "ty": ty,
        "tz": tz,
        "tm": tm,
        "av": av,
        "mag_x": mag_x,
        "mag_y": mag_y,
        "sa": tsa,
        "sxy": sxy,
        "syz": syz,
        "szx": szx,
        "sz": sz,
        "beta": beta,
        "p_up": p_up,
        "p_dn": p_dn,
    }


def eval_real_spherical_harmonics(
    l_max: int,
    mu: np.ndarray,
    phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Orthonormal real spherical harmonics `Y_{lm}`, azimuthal derivatives `dY/dphi`, and weighted polar derivatives `sin(theta) dY/dtheta` are evaluated at `(cos(theta), phi)` arrays."""
    y_list, dph_list, sdth_list, lm_labels = [], [], [], []
    for ell in range(l_max + 1):
        for m_val in range(-ell, ell + 1):
            am = abs(m_val)
            norm = math.sqrt((2 * ell + 1) / (4.0 * math.pi) * math.factorial(ell - am) / math.factorial(ell + am))
            p_curr = lpmv(am, ell, mu) * ((-1) ** am)
            p_prev = lpmv(am, ell - 1, mu) * ((-1) ** am) if ell > am else np.zeros_like(mu)
            sin_dp = ell * mu * p_curr - (ell + am) * p_prev
            if m_val == 0:
                y_val = norm * p_curr
                dph_val = np.zeros_like(p_curr)
                sdth_val = norm * sin_dp
            elif m_val > 0:
                scale = math.sqrt(2.0) * norm
                cos_m = np.cos(am * phi)
                sin_m = np.sin(am * phi)
                y_val = scale * p_curr * cos_m
                dph_val = -am * scale * p_curr * sin_m
                sdth_val = scale * sin_dp * cos_m
            else:
                scale = math.sqrt(2.0) * norm
                cos_m = np.cos(am * phi)
                sin_m = np.sin(am * phi)
                y_val = scale * p_curr * sin_m
                dph_val = am * scale * p_curr * cos_m
                sdth_val = scale * sin_dp * sin_m
            y_list.append(y_val)
            dph_list.append(dph_val)
            sdth_list.append(sdth_val)
            lm_labels.append((ell, m_val))
    return np.stack(y_list, axis=0), np.stack(dph_list, axis=0), np.stack(sdth_list, axis=0), lm_labels


@cache
def angular_electron_space(parity_sign: int, kappa_max: int) -> dict[str, np.ndarray | int]:
    """Real angular operators on the closed spin-orbit space `|kappa| <= kappa_max` and spatial parity `parity_sign` are projected onto upper and lower rest-parity halves."""
    blocks = even_operator_blocks()
    l_max = kappa_max + 1
    n_th = l_max + 3
    n_ph = 2 * l_max + 3
    mu_1d, w_mu = roots_legendre(n_th)
    phi_1d = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    mu_grid, phi_grid = np.meshgrid(mu_1d, phi_1d, indexing="ij")
    sin_grid = np.sqrt(np.maximum(1.0 - mu_grid ** 2, 0.0))
    w_ang = (w_mu[:, None] * np.ones((1, n_ph)) * (2.0 * np.pi / n_ph)).ravel()

    y_3d, dph_3d, sdth_3d, lm_labels = eval_real_spherical_harmonics(l_max, mu_grid, phi_grid)
    n_ang = len(lm_labels)
    y_mat = y_3d.reshape(n_ang, -1)                                           # [n_ang, ...]
    dph_mat = dph_3d.reshape(n_ang, -1)                                       # [n_ang, ...]
    sdth_mat = sdth_3d.reshape(n_ang, -1)                                     # [n_ang, ...]

    sin_q = sin_grid.ravel()
    cos_q = mu_grid.ravel()
    cph_q = np.cos(phi_grid).ravel()
    sph_q = np.sin(phi_grid).ravel()
    dth_mat = sdth_mat / sin_q[None, :]
    cot_q = cos_q / sin_q
    xh = sin_q * cph_q
    yh = sin_q * sph_q
    zh = cos_q

    x_a = (y_mat * (w_ang * xh)[None, :]) @ y_mat.T
    y_a = (y_mat * (w_ang * yh)[None, :]) @ y_mat.T
    z_a = (y_mat * (w_ang * zh)[None, :]) @ y_mat.T
    x2_a = (y_mat * (w_ang * xh ** 2)[None, :]) @ y_mat.T
    y2_a = (y_mat * (w_ang * yh ** 2)[None, :]) @ y_mat.T
    z2_a = (y_mat * (w_ang * zh ** 2)[None, :]) @ y_mat.T
    d_xy = (y_mat * w_ang[None, :]) @ dph_mat.T
    d_yz = (y_mat * w_ang[None, :]) @ (-sph_q[None, :] * dth_mat - (cot_q * cph_q)[None, :] * dph_mat).T
    d_zx = (y_mat * w_ang[None, :]) @ (cph_q[None, :] * dth_mat - (cot_q * sph_q)[None, :] * dph_mat).T

    eye_ang = np.eye(n_ang)
    eye_blades = np.eye(n_blades)
    tr_hat = np.kron(x_a, blocks["tx"]) + np.kron(y_a, blocks["ty"]) + np.kron(z_a, blocks["tz"])
    r_wedge = np.kron(d_xy, blocks["sxy"]) + np.kron(d_yz, blocks["syz"]) + np.kron(d_zx, blocks["szx"])
    k_op = np.eye(n_blades * n_ang) - r_wedge
    beta_full = np.kron(eye_ang, blocks["beta"])
    par_l = np.diag([(-1) ** ell for ell, _ in lm_labels])
    p_spatial = np.kron(par_l, blocks["beta"])
    mag_full = np.kron(x_a, blocks["mag_x"]) + np.kron(y_a, blocks["mag_y"])
    lz_full = np.kron(-d_xy, blocks["sa"])
    sz_full = np.kron(eye_ang, blocks["sz"])
    x2_full = np.kron(x2_a, eye_blades)
    y2_full = np.kron(y2_a, eye_blades)
    z2_full = np.kron(z2_a, eye_blades)

    p_evals, p_vecs = eigh(0.5 * (p_spatial + p_spatial.T))
    u_par = p_vecs[:, np.abs(p_evals - parity_sign) < 0.1]
    k_evals, k_vecs = eigh(0.5 * (u_par.T @ k_op @ u_par + (u_par.T @ k_op @ u_par).T))
    u_ang = u_par @ k_vecs[:, np.abs(k_evals) <= kappa_max + 0.1]
    b_evals, b_vecs = eigh(0.5 * (u_ang.T @ beta_full @ u_ang + (u_ang.T @ beta_full @ u_ang).T))
    u_l = u_ang @ b_vecs[:, b_evals > 0.0]
    u_s = u_ang @ b_vecs[:, b_evals < 0.0]

    def proj(left: np.ndarray, op: np.ndarray, right: np.ndarray) -> np.ndarray:
        return left.T @ op @ right

    sa_full = np.kron(eye_ang, blocks["sa"])
    av_full = np.kron(eye_ang, blocks["av"])
    tm_full = np.kron(eye_ang, blocks["tm"])
    tr_sl = proj(u_s, tr_hat, u_l)
    k_ll = proj(u_l, k_op, u_l)
    return {
        "l_max": l_max,
        "n_ang": n_ang,
        "u_l": u_l,
        "u_s": u_s,
        "tr_sl": tr_sl,
        "trk_sl": tr_sl @ k_ll,
        "k_ll": k_ll,
        "k_ss": proj(u_s, k_op, u_s),
        "sa_ll": proj(u_l, sa_full, u_l),
        "sa_ss": proj(u_s, sa_full, u_s),
        "av_ll": proj(u_l, av_full, u_l),
        "av_ss": proj(u_s, av_full, u_s),
        "tm_ll": proj(u_l, tm_full, u_l),
        "tm_ss": proj(u_s, tm_full, u_s),
        "mag_sl": proj(u_s, mag_full, u_l),
        "lz_ll": proj(u_l, lz_full, u_l),
        "lz_ss": proj(u_s, lz_full, u_s),
        "sz_ll": proj(u_l, sz_full, u_l),
        "sz_ss": proj(u_s, sz_full, u_s),
        "x2_ll": proj(u_l, x2_full, u_l),
        "x2_ss": proj(u_s, x2_full, u_s),
        "y2_ll": proj(u_l, y2_full, u_l),
        "y2_ss": proj(u_s, y2_full, u_s),
        "z2_ll": proj(u_l, z2_full, u_l),
        "z2_ss": proj(u_s, z2_full, u_s),
    }


def _assemble_atom(
    mass: float,
    parity_sign: int,
    kappa_max: int,
    n_r: int,
    lam: float,
    v_fn,
    s_fn,
    extra_quad: int,
) -> RealDiracAtom:
    """A kinetic-balanced three-dimensional `RealDiracAtom` represents an electron in radial vector potential `v_fn(r)` and radial scalar mass potential `s_fn(r)`."""
    ang = angular_electron_space(parity_sign, kappa_max)
    u_l = ang["u_l"]
    u_s = ang["u_s"]
    n_la = u_l.shape[1]
    tr_sl = ang["tr_sl"]
    trk_sl = ang["trk_sl"]

    m_q = n_r + extra_quad
    x_q, w_q = roots_genlaguerre(m_q, 0.0)
    n_arr = np.arange(n_r)
    l_q = np.stack([eval_genlaguerre(k, 2.0, x_q) for k in range(n_r)], axis=0)
    dl_q = np.zeros_like(l_q)
    for k in range(1, n_r):
        dl_q[k] = -eval_genlaguerre(k - 1, 3.0, x_q)
    norm_r = np.exp(0.5 * (np.log(2.0 * lam) + gammaln(n_arr + 1) - gammaln(n_arr + 3)))
    f_hat = (norm_r / np.sqrt(2.0 * lam))[:, None] * (x_q[None, :] * l_q)
    df_hat = (norm_r * np.sqrt(2.0 * lam))[:, None] * ((1.0 - 0.5 * x_q)[None, :] * l_q + x_q[None, :] * dl_q)
    invr_f_hat = (norm_r * np.sqrt(2.0 * lam))[:, None] * l_q

    n_large = n_la * n_r
    psi_l_2 = np.einsum("ba,nq->anbq", np.eye(n_la), f_hat).reshape(n_large, n_la * m_q)
    psi_s_2 = (
        np.einsum("ba,nq->anbq", tr_sl, df_hat) - np.einsum("ba,nq->anbq", trk_sl, invr_f_hat)
    ).reshape(n_large, n_la * m_q)
    w_full = np.tile(w_q, n_la)

    # Orthonormalize the kinetic-balanced small-component basis with respect to Gauss–Laguerre quadrature.
    s_ss = (psi_s_2 * w_full[None, :]) @ psi_s_2.T
    s_evals, s_vecs = eigh(0.5 * (s_ss + s_ss.T))
    keep = s_evals > 1e-10 * s_evals.max()
    small_transform = (s_vecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :]).T   # [..., n_large]
    q_s_2 = small_transform @ psi_s_2                                         # [..., ...]
    n_small = q_s_2.shape[0]

    def mat_elem(a_2: np.ndarray, op_ang: np.ndarray, w_rad: np.ndarray, b_2: np.ndarray) -> np.ndarray:
        b_3 = b_2.reshape(-1, n_la, m_q)
        op_b = np.einsum("bc,jcq,q->jbq", op_ang, b_3, w_rad).reshape(b_2.shape[0], -1)
        return a_2 @ op_b.T

    r_q = x_q / (2.0 * lam)
    v_w = v_fn(r_q) * w_q
    m_w = (mass + s_fn(r_q)) * w_q
    r_w = r_q * w_q

    g_kin_sl = (q_s_2 * w_full[None, :]) @ psi_s_2.T
    g_mag_sl = mat_elem(q_s_2, ang["mag_sl"], r_w, psi_l_2)

    z_ls = np.zeros((n_large, n_small))
    z_ll = np.zeros((n_large, n_large))
    z_ss = np.zeros((n_small, n_small))

    sa_tot = np.block([
        [mat_elem(psi_l_2, ang["sa_ll"], w_q, psi_l_2), z_ls],
        [z_ls.T, mat_elem(q_s_2, ang["sa_ss"], w_q, q_s_2)],
    ])
    g0 = np.block([
        [mat_elem(psi_l_2, ang["tm_ll"], m_w, psi_l_2) + mat_elem(psi_l_2, ang["av_ll"], v_w, psi_l_2), -g_kin_sl.T],
        [g_kin_sl, mat_elem(q_s_2, ang["tm_ss"], m_w, q_s_2) + mat_elem(q_s_2, ang["av_ss"], v_w, q_s_2)],
    ])
    gb = np.block([
        [z_ll, -g_mag_sl.T],
        [g_mag_sl, z_ss],
    ])
    # Enforce exact floating-point skew-adjointness and Hamiltonian symmetry.
    g0 = 0.5 * (g0 - g0.T)
    gb = 0.5 * (gb - gb.T)
    sa_tot = 0.5 * (sa_tot - sa_tot.T)
    h0 = 0.5 * (sa_tot @ g0 + (sa_tot @ g0).T)
    hb = 0.5 * (sa_tot @ gb + (sa_tot @ gb).T)

    def block_obs(key_l: str, key_s: str) -> np.ndarray:
        mat = np.block([
            [mat_elem(psi_l_2, ang[key_l], w_q, psi_l_2), z_ls],
            [z_ls.T, mat_elem(q_s_2, ang[key_s], w_q, q_s_2)],
        ])
        return 0.5 * (mat + mat.T)

    lz = block_obs("lz_ll", "lz_ss")
    sz = block_obs("sz_ll", "sz_ss")
    return RealDiracAtom(
        mass=mass,
        parity_sign=parity_sign,
        kappa_max=kappa_max,
        l_max=int(ang["l_max"]),
        n_r=n_r,
        lam=lam,
        n_large_ang=n_la,
        n_large=n_large,
        n_small=n_small,
        g0=g0,
        gb=gb,
        h0=h0,
        hb=hb,
        sa=sa_tot,
        lz=lz,
        sz=sz,
        jz=lz + sz,
        k_op=block_obs("k_ll", "k_ss"),
        x2=block_obs("x2_ll", "x2_ss"),
        y2=block_obs("y2_ll", "y2_ss"),
        z2=block_obs("z2_ll", "z2_ss"),
        u_large=u_l,
        u_small=u_s,
        tr_sl=tr_sl,
        trk_sl=trk_sl,
        small_transform=small_transform,
    )


def build_coulomb_atom(
    z_alpha: float,
    mass: float,
    parity_sign: int,
    kappa_max: int,
    n_r: int,
    lam: float,
) -> RealDiracAtom:
    """A parity-resolved kinetic-balanced hydrogen atom couples an electron of mass `mass` to the Coulomb potential `-z_alpha / r`."""
    return _assemble_atom(
        mass=mass,
        parity_sign=parity_sign,
        kappa_max=kappa_max,
        n_r=n_r,
        lam=lam,
        v_fn=lambda r: -z_alpha / r,
        s_fn=lambda r: np.zeros_like(r),
        extra_quad=6,
    )


def build_gaussian_well_atom(
    well_depth: float,
    well_radius: float,
    mass: float,
    scalar_fraction: float,
    parity_sign: int,
    kappa_max: int,
    n_r: int,
    lam: float,
) -> RealDiracAtom:
    """A parity-resolved Gaussian-well atom splits `-well_depth * exp(-(r/r0)^2)` between electrostatic vector potential `(1 - scalar_fraction) * U(r)` and scalar mass `scalar_fraction * U(r)`."""
    return _assemble_atom(
        mass=mass,
        parity_sign=parity_sign,
        kappa_max=kappa_max,
        n_r=n_r,
        lam=lam,
        v_fn=lambda r: (1.0 - scalar_fraction) * (-well_depth * np.exp(-((r / well_radius) ** 2))),
        s_fn=lambda r: scalar_fraction * (-well_depth * np.exp(-((r / well_radius) ** 2))),
        extra_quad=12,
    )


def solve_coulomb_shells_and_g(
    z_alpha: float,
    mass: float,
    kappa_max: int,
    n_r: int,
) -> dict[str, float]:
    """The lowest shells give bound energies of `1S_{1/2}`, `2S_{1/2}`, `2P_{1/2}`, and `2P_{3/2}` together with weak-field relativistic Landé `g_J` factors."""
    lam = 0.72 * mass * z_alpha
    atom_even = build_coulomb_atom(z_alpha, mass, +1, kappa_max, n_r, lam)
    atom_odd = build_coulomb_atom(z_alpha, mass, -1, kappa_max, n_r, lam)

    # One energy for each bound state, out of its `n_copies` equal eigenvalues.
    e_even = eigh(atom_even.h0, eigvals_only=True)
    e_odd = eigh(atom_odd.h0, eigvals_only=True)
    pos_e = e_even[(e_even > 0.0) & (e_even < mass)][:: core.n_copies]
    pos_o = e_odd[(e_odd > 0.0) & (e_odd < mass)][:: core.n_copies]

    # Weak-field slope probes chosen well below the fine-structure splitting at every Z*alpha.
    delta_fs = float(pos_o[2] - pos_o[0])
    mu_b = 1.0 / (2.0 * mass)
    b_weak = 0.005 * delta_fs / mu_b

    ew_even = eigh(atom_even.h0 + b_weak * atom_even.hb, eigvals_only=True)
    ew_odd = eigh(atom_odd.h0 + b_weak * atom_odd.hb, eigvals_only=True)
    pe_w = ew_even[(ew_even > 0.0) & (ew_even < mass)][:: core.n_copies]
    po_w = ew_odd[(ew_odd > 0.0) & (ew_odd < mass)][:: core.n_copies]

    return {
        "e_1s": float(pos_e[0]),
        "e_2s": float(pos_e[2]),
        "e_2p12": float(pos_o[0]),
        "e_2p32": float(pos_o[2]),
        "g_1s": float((pe_w[1] - pe_w[0]) / (mu_b * b_weak)),
        "g_2s": float((pe_w[3] - pe_w[2]) / (mu_b * b_weak)),
        "g_2p12": float((po_w[1] - po_w[0]) / (mu_b * b_weak)),
        "g_2p32": float((po_w[5] - po_w[2]) / (3.0 * mu_b * b_weak)),
    }


def solve_zeeman_crossover(
    atom_odd: RealDiracAtom,
    atom_even: RealDiracAtom,
    b_fields: np.ndarray,
) -> dict[str, np.ndarray]:
    """Adiabatic continuation by the overlap of each state's eigenspace traces the eight `n = 2` (`2P_{1/2}`, `2P_{3/2}`, and `2S_{1/2}`) Zeeman to Paschen–Back trajectories across `b_fields` inside conserved `(J_z, parity)` blocks."""
    n_b = len(b_fields)
    mu_b = 1.0 / (2.0 * atom_odd.mass)
    e_floor = 0.4 * atom_odd.mass

    j_evals_o, j_vecs_o = eigh(atom_odd.jz)
    j_evals_e, j_vecs_e = eigh(atom_even.jz)

    # Exact zero-field 2P_{3/2} - 2P_{1/2} Zeeman couplings in m_j = -1/2.
    u_m12 = j_vecs_o[:, np.abs(j_evals_o + 0.5) < 0.1]
    e0_m12, v0_m12 = eigh(0.5 * (u_m12.T @ atom_odd.h0 @ u_m12 + (u_m12.T @ atom_odd.h0 @ u_m12).T))
    pos0 = np.flatnonzero((e0_m12 > e_floor) & (e0_m12 < atom_odd.mass))
    v_12 = u_m12 @ v0_m12[:, pos0[: core.n_copies]]                           # [..., n_copies]
    v_32 = u_m12 @ v0_m12[:, pos0[core.n_copies : 2 * core.n_copies]]         # [..., n_copies]
    g_off = float(np.linalg.svd(v_12.T @ atom_odd.hb @ v_32, compute_uv=False)[0] / mu_b)
    g_12_num = float(np.mean(np.diag(v_12.T @ atom_odd.hb @ v_12)) / (-0.5 * mu_b))
    g_32_num = float(np.mean(np.diag(v_32.T @ atom_odd.hb @ v_32)) / (-0.5 * mu_b))

    branches: dict[str, np.ndarray] = {}
    lz_out: dict[str, np.ndarray] = {}
    sz2_out: dict[str, np.ndarray] = {}
    min_overlap = 1.0

    def trace_block(
        atom: RealDiracAtom,
        j_evals: np.ndarray,
        j_vecs: np.ndarray,
        mj: float,
        start_state: int,
        names: tuple[str, ...],
    ) -> None:
        nonlocal min_overlap
        u_mj = j_vecs[:, np.abs(j_evals - mj) < 0.1]
        h0_m = u_mj.T @ atom.h0 @ u_mj
        hb_m = u_mj.T @ atom.hb @ u_mj
        lz_m = u_mj.T @ atom.lz @ u_mj
        sz_m = u_mj.T @ atom.sz @ u_mj
        n_st = len(names)
        e_arr = np.empty((n_b, n_st), dtype=np.float64)
        lz_arr = np.empty((n_b, n_st), dtype=np.float64)
        sz2_arr = np.empty((n_b, n_st), dtype=np.float64)
        prev_spaces: list[np.ndarray] | None = None

        for idx, b_val in enumerate(b_fields):
            h_m = h0_m + float(b_val) * hb_m
            ev, ec = eigh(0.5 * (h_m + h_m.T))
            pos = np.flatnonzero((ev > e_floor) & (ev < atom.mass))
            # Candidate eigenspaces of `n_copies` real dimensions, one for each state in this (m_j, parity) block.
            cand_slices = [slice(core.n_copies * (start_state + k), core.n_copies * (start_state + k + 1)) for k in range(n_st)]
            cand_spaces = [ec[:, pos[span]] for span in cand_slices]
            cand_e = [float(np.mean(ev[pos[span]])) for span in cand_slices]
            if prev_spaces is None:
                order = list(range(n_st))
            else:
                # Match each previous eigenspace to its maximum-overlap successor (Frobenius overlap / core.n_copies).
                ov = np.array(
                    [[float(np.sum((p.T @ c) ** 2)) / core.n_copies for c in cand_spaces] for p in prev_spaces]
                )
                if n_st == 1:
                    order = [0]
                    min_overlap = min(min_overlap, float(ov[0, 0]))
                else:
                    if ov[0, 0] + ov[1, 1] >= ov[0, 1] + ov[1, 0]:
                        order = [0, 1]
                    else:
                        order = [1, 0]
                    min_overlap = min(min_overlap, float(ov[0, order[0]]), float(ov[1, order[1]]))
            prev_spaces = [cand_spaces[c] for c in order]
            for k, c_idx in enumerate(order):
                space = cand_spaces[c_idx]
                e_arr[idx, k] = cand_e[c_idx]
                lz_arr[idx, k] = float(np.trace(space.T @ lz_m @ space) / core.n_copies)
                sz2_arr[idx, k] = float(2.0 * np.trace(space.T @ sz_m @ space) / core.n_copies)

        for k, name in enumerate(names):
            branches[name] = e_arr[:, k]
            lz_out[name] = lz_arr[:, k]
            sz2_out[name] = sz2_arr[:, k]

    # Odd parity (2P_{1/2} and 2P_{3/2}): lowest bound states in each m_j block.
    trace_block(atom_odd, j_evals_o, j_vecs_o, -1.5, 0, ("m_32",))
    trace_block(atom_odd, j_evals_o, j_vecs_o, -0.5, 0, ("m_12_lo", "m_12_hi"))
    trace_block(atom_odd, j_evals_o, j_vecs_o, +0.5, 0, ("p_12_lo", "p_12_hi"))
    trace_block(atom_odd, j_evals_o, j_vecs_o, +1.5, 0, ("p_32",))

    # Even parity (2S_{1/2}): state index 1 (immediately above 1S_{1/2} at state index 0).
    trace_block(atom_even, j_evals_e, j_vecs_e, -0.5, 1, ("2s_m12",))
    trace_block(atom_even, j_evals_e, j_vecs_e, +0.5, 1, ("2s_p12",))

    e_2p12 = float(branches["m_12_lo"][0])
    e_2p32 = float(branches["m_12_hi"][0])
    return {
        "b_fields": b_fields,
        "e_2p12": np.asarray(e_2p12),
        "e_2p32": np.asarray(e_2p32),
        "g_12": np.asarray(g_12_num),
        "g_32": np.asarray(g_32_num),
        "g_off": np.asarray(g_off),
        "min_step_overlap": np.asarray(min_overlap),
        **{f"e_{k}": v for k, v in branches.items()},
        **{f"lz_{k}": v for k, v in lz_out.items()},
        **{f"sz2_{k}": v for k, v in sz2_out.items()},
    }


def solve_spin_symmetry_sweep(
    fractions: np.ndarray,
    well_depth: float,
    well_radius: float,
    mass: float,
    n_r: int,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The lowest `p_{1/2}` and `p_{3/2}` bound energies sweep across vector and scalar well mixing fractions `f` (`V = (1 - f) U`, `S = f U`), crossing zero spin-orbit splitting at `f = 0.5`."""
    e_p12 = np.empty_like(fractions, dtype=np.float64)
    e_p32 = np.empty_like(fractions, dtype=np.float64)
    for idx, frac in enumerate(fractions):
        atom = build_gaussian_well_atom(well_depth, well_radius, mass, float(frac), -1, 2, n_r, lam)
        ev, ec = eigh(atom.h0)
        pos = np.flatnonzero((ev > 0.0) & (ev < mass))[: 6 * core.n_copies]
        sub_e = ev[pos]
        sub_v = ec[:, pos]
        k_exp = np.diag(sub_v.T @ atom.k_op @ sub_v)
        # On the large component, K = 1 - r^grad equals -1 for p_{1/2} and +2 for p_{3/2}.
        e_p12[idx] = float(np.mean(sub_e[k_exp < 0.5]))
        e_p32[idx] = float(np.mean(sub_e[k_exp > 0.5]))
    return e_p12, e_p32


def prepare_2px_spin_up(atom_odd: RealDiracAtom) -> np.ndarray:
    """A normalized relativistic `2p_x` spin-up coefficient vector sits inside the six-state `2P` multiplet of `atom_odd`."""
    ev, ec = eigh(atom_odd.h0)
    pos = np.flatnonzero((ev > 0.4 * atom_odd.mass) & (ev < atom_odd.mass))[: 6 * core.n_copies]
    v_2p = ec[:, pos]                                                         # [..., ...]
    sz_e, sz_v = eigh(0.5 * (v_2p.T @ atom_odd.sz @ v_2p + (v_2p.T @ atom_odd.sz @ v_2p).T))
    v_up = v_2p @ sz_v[:, sz_e > 0.25]                                        # [..., ...]
    x2_sub = v_up.T @ atom_odd.x2 @ v_up
    _, x2_v = eigh(0.5 * (x2_sub + x2_sub.T))
    state = v_up @ x2_v[:, -1]
    return state / np.linalg.norm(state)


def stationary_2p_portraits(atom_odd: RealDiracAtom) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three stationary relativistic `2P` eigenstates (`2P_{1/2}, m_j=+1/2`; `2P_{3/2}, m_j=+1/2`; `2P_{3/2}, m_j=+3/2`) are extracted from `atom_odd`."""
    j_evals, j_vecs = eigh(atom_odd.jz)
    e_floor = 0.4 * atom_odd.mass

    u_p12 = j_vecs[:, np.abs(j_evals - 0.5) < 0.1]
    ev_12, ec_12 = eigh(0.5 * (u_p12.T @ atom_odd.h0 @ u_p12 + (u_p12.T @ atom_odd.h0 @ u_p12).T))
    pos_12 = np.flatnonzero((ev_12 > e_floor) & (ev_12 < atom_odd.mass))
    s_2p12_p12 = u_p12 @ ec_12[:, pos_12[0]]
    s_2p32_p12 = u_p12 @ ec_12[:, pos_12[core.n_copies]]

    u_p32 = j_vecs[:, np.abs(j_evals - 1.5) < 0.1]
    ev_32, ec_32 = eigh(0.5 * (u_p32.T @ atom_odd.h0 @ u_p32 + (u_p32.T @ atom_odd.h0 @ u_p32).T))
    pos_32 = np.flatnonzero((ev_32 > e_floor) & (ev_32 < atom_odd.mass))
    s_2p32_p32 = u_p32 @ ec_32[:, pos_32[0]]
    return s_2p12_p12, s_2p32_p12, s_2p32_p32


def evolve_precession(
    atom_odd: RealDiracAtom,
    magnetic_strength: float,
    initial_coeffs: np.ndarray,
    times: np.ndarray,
) -> dict[str, np.ndarray]:
    """Real unitary time evolution steps `initial_coeffs` under `G0 + B * GB` across `times` and records trajectories of coefficients, spin `2 S_z`, orbital momentum `L_z`, polar weight `z^2/r^2`, equatorial quadrupole `(x^2 - y^2)/r^2`, and active eigenenergies."""
    h_mat = atom_odd.h0 + magnetic_strength * atom_odd.hb
    ev, ec = eigh(0.5 * (h_mat + h_mat.T))
    c0 = ec.T @ initial_coeffs
    keep = np.abs(c0) > 1e-11
    ek = ev[keep]
    uk = ec[:, keep]
    vk = -(atom_odd.sa @ uk)
    ck = c0[keep]

    phases = np.outer(times, ek)                                              # [..., ...]
    coeffs_t = (np.cos(phases) * ck[None, :]) @ uk.T + (np.sin(phases) * ck[None, :]) @ vk.T   # [..., ...]

    sz2_t = 2.0 * np.einsum("ti,ij,tj->t", coeffs_t, atom_odd.sz, coeffs_t)
    lz_t = np.einsum("ti,ij,tj->t", coeffs_t, atom_odd.lz, coeffs_t)
    z2_t = np.einsum("ti,ij,tj->t", coeffs_t, atom_odd.z2, coeffs_t)
    xy_quad_t = np.einsum("ti,ij,tj->t", coeffs_t, atom_odd.x2 - atom_odd.y2, coeffs_t)
    norm_t = np.sum(coeffs_t ** 2, axis=-1)
    energy_t = np.einsum("ti,ij,tj->t", coeffs_t, h_mat, coeffs_t)

    weights = ck ** 2
    sig = weights > 1e-3
    return {
        "coeffs": coeffs_t,
        "sz2": sz2_t,
        "lz": lz_t,
        "z2": z2_t,
        "xy_quad": xy_quad_t,
        "norm": norm_t,
        "energy": energy_t,
        "active_energies": ek[sig],
        "active_weights": weights[sig],
    }


def midpoint_verify(
    atom_odd: RealDiracAtom,
    magnetic_strength: float,
    initial_coeffs: np.ndarray,
    duration: float,
    n_steps: int,
) -> tuple[float, float, float]:
    """Unitary fourth-order Gauss–Legendre midpoint integration of `d_t c = (G0 + B * GB) c` over `n_steps` steps checks against spectral evolution and reports `(max_l2_err, max_norm_drift, max_energy_drift)`."""
    g_mat = atom_odd.g0 + magnetic_strength * atom_odd.gb
    h_mat = atom_odd.h0 + magnetic_strength * atom_odd.hb
    dt = duration / n_steps
    times = np.linspace(0.0, duration, n_steps + 1)
    exact = evolve_precession(atom_odd, magnetic_strength, initial_coeffs, times)["coeffs"]

    eye = np.eye(g_mat.shape[0])
    dt_g = dt * g_mat
    dt_g2 = dt_g @ dt_g
    rhs_op = eye + 0.5 * dt_g + (1.0 / 12.0) * dt_g2
    lhs_lu = lu_factor(eye - 0.5 * dt_g + (1.0 / 12.0) * dt_g2)

    state = initial_coeffs.copy()
    e0 = float(state @ h_mat @ state)
    max_err = 0.0
    max_norm = 0.0
    max_energy = 0.0
    for step_idx in range(1, n_steps + 1):
        state = lu_solve(lhs_lu, rhs_op @ state)
        max_err = max(max_err, float(np.linalg.norm(state - exact[step_idx])))
        max_norm = max(max_norm, abs(float(state @ state) - 1.0))
        max_energy = max(max_energy, abs(float(state @ h_mat @ state) - e0))
    return max_err, max_norm, max_energy


def real_cosine_sine_spectrum(
    signal: np.ndarray,
    times: np.ndarray,
    omega_grid: np.ndarray,
) -> np.ndarray:
    """The Hann-windowed real cosine-sine power spectrum is evaluated on `omega_grid`."""
    centered = signal - np.mean(signal)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(len(times)) / max(len(times) - 1, 1)))
    weighted = centered * window
    phases = np.outer(omega_grid, times)                                      # [..., ...]
    c_proj = np.cos(phases) @ weighted
    s_proj = np.sin(phases) @ weighted
    norm = max(float(np.sum(window)), 1e-12)
    return 4.0 * (c_proj ** 2 + s_proj ** 2) / (norm ** 2)


def make_grid_evaluator(atom: RealDiracAtom, half_width: float, n_grid: int) -> GridElectronEvaluator:
    """Precomputed real spherical-harmonic and Laguerre radial tables cover a centred even-sized `(n_grid, n_grid, n_grid)` Cartesian box avoiding `r = 0`."""
    spacing = (2.0 * half_width) / n_grid
    axes = (np.arange(n_grid) - 0.5 * (n_grid - 1)) * spacing                 # [n_grid]
    gx, gy, gz = np.meshgrid(axes, axes, axes, indexing="ij")
    x_v = gx.ravel()
    y_v = gy.ravel()
    z_v = gz.ravel()
    r_v = np.sqrt(x_v ** 2 + y_v ** 2 + z_v ** 2)
    mu_v = z_v / r_v
    phi_v = np.arctan2(y_v, x_v)

    y_vals, _, _, _ = eval_real_spherical_harmonics(atom.l_max, mu_v, phi_v)  # [..., ...]
    lam = atom.lam
    x_lag = 2.0 * lam * r_v
    exp_half = np.exp(-lam * r_v)
    n_arr = np.arange(atom.n_r)
    norm_r = np.exp(0.5 * (np.log(2.0 * lam) + gammaln(n_arr + 1) - gammaln(n_arr + 3)))
    l_v = np.stack([eval_genlaguerre(k, 2.0, x_lag) for k in range(atom.n_r)], axis=0)
    dl_v = np.zeros_like(l_v)
    for k in range(1, atom.n_r):
        dl_v[k] = -eval_genlaguerre(k - 1, 3.0, x_lag)

    # Radial functions divided by r so electron(r) = u(r) / r is reconstructed directly.
    f_over_r = (norm_r * 2.0 * lam)[:, None] * exp_half[None, :] * l_v
    df_over_r = (norm_r * 2.0 * lam)[:, None] * (exp_half / r_v)[None, :] * (
        (1.0 - 0.5 * x_lag)[None, :] * l_v + x_lag[None, :] * dl_v
    )
    f_over_r2 = (norm_r * 2.0 * lam)[:, None] * (exp_half / r_v)[None, :] * l_v
    return GridElectronEvaluator(
        atom=atom,
        axes=axes,
        spacing=spacing,
        n_grid=n_grid,
        y_grid=y_vals,
        f_over_r=f_over_r,
        df_over_r=df_over_r,
        f_over_r2=f_over_r2,
    )


def _eval_blade_components(evaluator: GridElectronEvaluator, coeffs: np.ndarray) -> np.ndarray:
    """Two factorized contractions evaluate the real components on the blades of the even field (`[n_grid, n_grid, n_grid, n_blades]`) of `coeffs` on the Cartesian grid of `evaluator`."""
    atom = evaluator.atom
    n_la = atom.n_large_ang
    n_r = atom.n_r
    n_ang = evaluator.y_grid.shape[0]
    n_g = evaluator.n_grid

    c_l = coeffs[: atom.n_large].reshape(n_la, n_r)                           # [n_la, n_r]
    c_s_raw = (atom.small_transform.T @ coeffs[atom.n_large :]).reshape(n_la, n_r)   # [n_la, n_r]

    u_l_3 = atom.u_large.reshape(n_ang, n_blades, n_la)
    u_s_3 = atom.u_small.reshape(n_ang, n_blades, n_la)
    w_l = np.einsum("acb,bn->can", u_l_3, c_l)                                # [n_blades, n_ang, n_r]
    w_sd = np.einsum("acb,bn->can", u_s_3, atom.tr_sl @ c_s_raw)              # [n_blades, n_ang, n_r]
    w_sk = np.einsum("acb,bn->can", u_s_3, atom.trk_sl @ c_s_raw)             # [n_blades, n_ang, n_r]

    rad_all = (
        w_l.reshape(n_blades * n_ang, n_r) @ evaluator.f_over_r
        + w_sd.reshape(n_blades * n_ang, n_r) @ evaluator.df_over_r
        - w_sk.reshape(n_blades * n_ang, n_r) @ evaluator.f_over_r2
    ).reshape(n_blades, n_ang, -1)                                            # [n_blades, n_ang, ...]
    return np.einsum("cav,av->vc", rad_all, evaluator.y_grid).reshape(n_g, n_g, n_g, n_blades)


def evaluate_electron_on_grid(evaluator: GridElectronEvaluator, coeffs: np.ndarray) -> core.Electron:
    """A typed three-dimensional electron field (`[n_grid, n_grid, n_grid] core.Electron+`) is reconstructed on the precomputed Cartesian grid of `evaluator`."""
    components = _eval_blade_components(evaluator, coeffs)                    # [..., ..., ..., n_blades]
    return core.mv(core.Electron, components)


def evaluate_spin_densities(
    evaluator: GridElectronEvaluator,
    coeffs: np.ndarray,
) -> tuple[core.Scalar, core.Scalar]:
    """Typed three-dimensional spin-up and spin-down probability densities (`[n_grid, n_grid, n_grid] core.Scalar+` each) are evaluated through the complementary duality Gram forms `p_up` and `p_dn` read from `core.spin_project`."""
    components = _eval_blade_components(evaluator, coeffs)                    # [..., ..., ..., n_blades]
    blocks = even_operator_blocks()
    rho_up = np.einsum("...i,ij,...j->...", components, blocks["p_up"], components)
    rho_dn = np.einsum("...i,ij,...j->...", components, blocks["p_dn"], components)
    return (
        core.context.extensor(core.Scalar, np.maximum(rho_up, 0.0)[..., None]),
        core.context.extensor(core.Scalar, np.maximum(rho_dn, 0.0)[..., None]),
    )
