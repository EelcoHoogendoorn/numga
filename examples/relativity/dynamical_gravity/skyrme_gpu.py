"""Peak-throughput WebGPU (`numga.wgsl`) 3+1D Einstein–Skyrme Generalized Harmonic engine and curved-space
`pion_glass` volumetric geodesic ray tracer in `Algebra("x+y+z+t-") * Algebra("a+d+e+")`.

Spacetime gravity lives in Lorentzian spacetime algebra `x+ y+ z+ t-` (`SpacetimePlane+`, `SpacetimeDir-`,
spatial slice `Plane+` and `Direction-`), while the topological `SU(2)` chiral rotor `chiral: Chiral+`
(`Even+` in `a+ d+ e+`) and left-invariant `su(2)` currents `Rate+` (`Bivector+` in `a+ d+ e+`) live in
the orthogonal positive internal pion isospin space `a+ d+ e+`, never conflating internal isospin with
physical space. Harmonic clock-rate and shift momenta pair through the Lorentzian inverse metric
(`t^2 = -1`) inside the canonical 2-pass flux-divergence Hamiltonian.
"""

from __future__ import annotations

from functools import cache, cached_property
import time
from typing import Any, NamedTuple

import numpy as np
from scipy.integrate import solve_ivp

from numga import Algebra, NumpyContext, stack
from numga.wgsl import Shader, sampled
from numga.wgsl.runner import Resident, device

spacetime = Algebra("x+y+z+t-")
space = Algebra("x+y+z+")
isospin = Algebra("a+d+e+")
ga = spacetime * isospin
ctx = NumpyContext(ga)
mv = ctx.multivector

Scalar = ga.gatype.scalar()                                                     # Scalar+
SpacetimePlane = ga.gatype.vector().derive.within(spacetime)                    # Vector+
SpacetimeDir = SpacetimePlane.derive.dual                                       # Antivector-
Plane = ga.gatype.vector().derive.within(space)                                 # Vector+
Direction = Plane.derive.dual                                                   # Antivector-
Rate = ga.gatype.bivector().derive.within(isospin)                              # Bivector+
Chiral = ga.gatype.even().derive.within(isospin)                                # Even+

basis_planes = stack((mv.x, mv.y, mv.z))                                        # [3] Plane+
basis_directions = basis_planes.dual()                                          # [3] Direction-
basis_rates = stack((mv.de, mv.ea, mv.ad))                                      # [3] Rate+
facing_frame = stack((mv.x, -mv.y, mv.z)).dual()                                # [3] Direction-

# Exact `numga.wgsl` types and compile-time constants shared across all compute and render shaders.
WGSL_TYPES = dict(
    Scalar=Scalar,
    SpacetimePlane=SpacetimePlane,
    SpacetimeDir=SpacetimeDir,
    Plane=Plane,
    Direction=Direction,
    Rate=Rate,
    Chiral=Chiral,
)

QA_TET = float(1.0 / np.sqrt(5.0) + (1.0 - 1.0 / np.sqrt(5.0)) / 4.0)
QB_TET = float((1.0 - 1.0 / np.sqrt(5.0)) / 4.0)

WGSL_CONSTS = dict(
    planes=basis_planes,
    directions=basis_directions,
    rates=basis_rates,
    px=mv.x,
    py=mv.y,
    pz=mv.z,
    pt=mv.t,
    dx=mv.x.dual(),
    dy=mv.y.dual(),
    dz=mv.z.dual(),
    dt=-mv.t.dual(),
    space_vol=(mv.x.dual() & mv.y.dual()) & mv.z.dual(),
    rde=mv.de,
    rea=mv.ea,
    rad=mv.ad,
    zero_dir=(0.0 * mv.x.dual()).cast(Direction),
    zero_pln=(0.0 * mv.x).cast(Plane),
    zero_rate=(0.0 * mv.de).cast(Rate),
    zero_chiral=(0.0 * mv.scalar() + 0.0 * mv.de).cast(Chiral),
    one_chiral=(mv.scalar() + 0.0 * mv.de).cast(Chiral),
    qa_tet=np.float32(QA_TET),
    qb_tet=np.float32(QB_TET),
    qdiff_tet=np.float32(QA_TET - QB_TET),
    inv_2pi2=np.float32(1.0 / (2.0 * np.pi ** 2)),
    lamp_reach=np.float32(np.sqrt(0.62 ** 2 + 0.52 ** 2 + 0.58 ** 2)),
)


class SkyrmionProfile(NamedTuple):
    """Static spherically symmetric 3+1D Bizoń–Chmaj gravitating `B = 1` hedgehog equilibrium."""

    r: np.ndarray                                                               # [n_r] isotropic radius
    f: np.ndarray                                                               # [n_r] chiral angle f(r)
    a: np.ndarray                                                               # [n_r] log conformal factor
    nu: np.ndarray                                                              # [n_r] log lapse
    c2: float                                                                   # Dirichlet coupling
    c4: float                                                                   # Skyrme quartic coupling
    m_pi: float                                                                 # pion mass
    mass_adm: float                                                             # asymptotic ADM mass
    r_half: float                                                               # half-winding radius
    slope_origin: float                                                         # central chiral slope -f'(0)


class CurvedSkyrmeView(NamedTuple):
    """Locked perspective camera for GPU-resident curved-space Skyrmion rendering."""

    eye: Any                                                                    # [] Direction-
    toward: Any                                                                 # [] Direction-
    across: Any                                                                 # [] Direction-
    up: Any                                                                     # [] Direction-
    half_angle: float                                                           # vertical half-FOV (rad)
    reach: float                                                                # max geodesic length
    shape: tuple[int, int]                                                      # (height, width) pixels


def locked_view(
    target: tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
    half_angle: float,
    reach: float,
    shape: tuple[int, int],
) -> CurvedSkyrmeView:
    """Locked perspective camera built from rotors in `Algebra('x+y+z+t-') * Algebra('a+d+e+')` with zero camera motion."""
    turn = (mv.xy * (-azimuth / 2.0)).exp() * (mv.zx * (elevation / 2.0)).exp()
    toward, across, up = turn >> facing_frame
    center = mv(Plane, np.asarray(target, dtype=np.float64)).dual()
    return CurvedSkyrmeView(center - toward * distance, toward, across, up, half_angle, reach, shape)


# --- Shared WGSL structs & pure-GA algebra primitives ---------------------------------
SHARED_WGSL = """
struct SiteState {
    s0: Direction,
    s1: Direction,
    s2: Direction,
    p0: Plane,
    p1: Plane,
    p2: Plane,
    lapse: f32,
    pi_lapse: f32,
    shift: Direction,
    pi_shift: Plane,
    chiral: Chiral,
    pi_chiral: Chiral,
}

struct Pass1Grav {
    // Completed momentum derivatives `dH/dp` (used for `dq/dt = +dH/dp`).
    gp0: Direction,
    gp1: Direction,
    gp2: Direction,
    g_pi_lapse: f32,
    g_pi_shift: Direction,
    g_pi_chiral: Chiral,

    // Pointwise position derivatives `dH/dq_loc` (combined with fluxes in Pass 2).
    gs0: Plane,
    gs1: Plane,
    gs2: Plane,
    g_lapse: f32,
    g_shift: Plane,
    g_chiral_raw: Chiral,

    // Antisymmetric coframe field fluxes `0.5 * tau` for forward and backward differences:
    // `(tau0, tau1, tau2) = (tau[1,2], tau[2,0], tau[0,1])`.
    tau_f0: Plane,
    tau_f1: Plane,
    tau_f2: Plane,
    tau_b0: Plane,
    tau_b1: Plane,
    tau_b2: Plane,

    // Forward and backward lapse fluxes `0.5 * dW/d(D_+- N)`.
    fn_f: Plane,
    fn_b: Plane,

    // Coframe Lie-advection matrix `A_adv[b] = sum_c mt[b, c] * r[c]` (multiplied by `shift_a` in Pass 2).
    a_adv0: Plane,
    a_adv1: Plane,
    a_adv2: Plane,

    // Centered shift-gradient flux `B_shift[a]` where `B_shift[a] & bd_c = dH/d(D_c^a shift^c)`.
    b_sh0: Plane,
    b_sh1: Plane,
    b_sh2: Plane,

    // Composite harmonic gauge multipliers (`adv_lapse`, `adv_shift + pot_nyq`).
    w_fn: f32,
    u_f: Plane,
    u_b: Plane,

    // Covariant Skyrme kinetic + advection cotangents on centered chiral currents `L_c^a`.
    gl0: Rate,
    gl1: Rate,
    gl2: Rate,
}

struct Pass1Kuhn {
    g: array<Chiral, 8>,
    v_cube: f32,
    gc_diag: Plane,
    gc_off: Plane,
}

struct Sym3 {
    d00: f32, d11: f32, d22: f32,
    o01: f32, o02: f32, o12: f32,
}

struct CoframeGeom {
    s0: Direction,
    s1: Direction,
    s2: Direction,
    r0: Plane,
    r1: Plane,
    r2: Plane,
    vol: f32,
    vol_clamped: f32,
    inv_vol: f32,
    g_inv: Sym3,
}

// The periodic wrap of a site index goes by the floor of the quotient: what `%` makes of a negative integer is the
// driver's to choose.
fn site_idx(ix: i32, iy: i32, iz: i32, n: i32) -> u32 {
    let site = vec3<i32>(ix, iy, iz);
    let w = site - n * vec3<i32>(floor(vec3<f32>(site) / f32(n)));
    return u32((w.x * n + w.y) * n + w.z);
}

fn sym_coframe_cols(s0: Direction, s1: Direction, s2: Direction) -> array<Direction, 3> {
    let v0 = planes & s0;
    let v1 = planes & s1;
    let v2 = planes & s2;
    let m01 = 0.5 * (v0.y + v1.x);
    let m02 = 0.5 * (v0.z + v2.x);
    let m12 = 0.5 * (v1.z + v2.y);
    var out: array<Direction, 3>;
    out[0] = (directions * vec3<f32>(v0.x, m01, m02)).sum();
    out[1] = (directions * vec3<f32>(m01, v1.y, m12)).sum();
    out[2] = (directions * vec3<f32>(m02, m12, v2.z)).sum();
    return out;
}

fn sym_momentum_cols(p0: Plane, p1: Plane, p2: Plane) -> array<Plane, 3> {
    let u0 = p0 & directions;
    let u1 = p1 & directions;
    let u2 = p2 & directions;
    let m01 = 0.5 * (u0.y + u1.x);
    let m02 = 0.5 * (u0.z + u2.x);
    let m12 = 0.5 * (u1.z + u2.y);
    var out: array<Plane, 3>;
    out[0] = (planes * vec3<f32>(u0.x, m01, m02)).sum();
    out[1] = (planes * vec3<f32>(m01, u1.y, m12)).sum();
    out[2] = (planes * vec3<f32>(m02, m12, u2.z)).sum();
    return out;
}

fn coframe_geom(st: SiteState) -> CoframeGeom {
    let sc = sym_coframe_cols(st.s0, st.s1, st.s2);
    let s0 = sc[0];
    let s1 = sc[1];
    let s2 = sc[2];
    let c0 = s1 & s2;
    let c1 = s2 & s0;
    let c2 = s0 & s1;
    let vol = (c0 & s0) / space_vol;
    let vol_c = clamp(vol, 1e-6, 1e6);
    let inv_vol = 1.0 / vol_c;
    // Exact Cramer inverse rows `r_a = (s_{a+1} & s_{a+2}) / vol` (`Plane+`), preserving intrinsic orientation of `vol`.
    let safe_vol = space_vol * select(select(1e-6, -1e-6, vol < 0.0), vol, abs(vol) > 1e-12);
    let r0 = c0 / safe_vol;
    let r1 = c1 / safe_vol;
    let r2 = c2 / safe_vol;
    let d00 = r0 & r0.dual();
    let d11 = r1 & r1.dual();
    let d22 = r2 & r2.dual();
    let o01 = r0 & r1.dual();
    let o02 = r0 & r2.dual();
    let o12 = r1 & r2.dual();
    return CoframeGeom(s0, s1, s2, r0, r1, r2, vol, vol_c, inv_vol, Sym3(d00, d11, d22, o01, o02, o12));
}

fn sym3_get(m: Sym3, a: u32, b: u32) -> f32 {
    if (a == b) {
        if (a == 0u) { return m.d00; }
        if (a == 1u) { return m.d11; }
        return m.d22;
    }
    let lo = min(a, b);
    let hi = max(a, b);
    if (lo == 0u && hi == 1u) { return m.o01; }
    if (lo == 0u && hi == 2u) { return m.o02; }
    return m.o12;
}

fn sym3_add(m: Sym3, a: u32, b: u32, val: f32) -> Sym3 {
    var r = m;
    if (a == b) {
        if (a == 0u) { r.d00 += val; }
        else if (a == 1u) { r.d11 += val; }
        else { r.d22 += val; }
    } else {
        let lo = min(a, b);
        let hi = max(a, b);
        if (lo == 0u && hi == 1u) { r.o01 += val; }
        else if (lo == 0u && hi == 2u) { r.o02 += val; }
        else { r.o12 += val; }
    }
    return r;
}

fn apply_metric(g: CoframeGeom, v: Direction) -> Plane {
    return g.s0.dual_inverse() * (g.s0.dual_inverse() & v)
         + g.s1.dual_inverse() * (g.s1.dual_inverse() & v)
         + g.s2.dual_inverse() * (g.s2.dual_inverse() & v);
}

fn apply_inv_metric(g: CoframeGeom, p: Plane) -> Direction {
    let rd0 = g.r0.dual();
    let rd1 = g.r1.dual();
    let rd2 = g.r2.dual();
    return rd0 * (p & rd0) + rd1 * (p & rd1) + rd2 * (p & rd2);
}

fn unit_chiral(u: Chiral) -> Chiral {
    let n = clamp(u.norm(), 1e-5, 1e5);
    return u / n;
}

fn edge_current(u0: Chiral, u1: Chiral, inv_h: f32) -> Rate {
    let mr = u0 + u1;
    let m = mr / clamp(mr.norm(), 1e-5, 1e5);
    return (((u1 - u0) * inv_h) * m.reverse()).cast(Rate);
}

fn edge_current_vjp_u0(u0: Chiral, u1: Chiral, g_l: Rate, inv_h: f32) -> Chiral {
    let d = (u1 - u0) * inv_h;
    let mr = u0 + u1;
    let m_len_raw = mr.norm();
    let m_len = clamp(m_len_raw, 1e-5, 1e5);
    let m = mr / m_len;
    let g_d = g_l * m;
    let g_m = -(g_l * d);
    let g_mraw = select(
        g_m / m_len,
        (g_m - m * g_m.scalar_product(m.reverse())) / m_len,
        m_len_raw > 1e-5 && m_len_raw < 1e5,
    );
    return -g_d * inv_h + g_mraw;
}

fn edge_current_vjp_u1(u0: Chiral, u1: Chiral, g_l: Rate, inv_h: f32) -> Chiral {
    let d = (u1 - u0) * inv_h;
    let mr = u0 + u1;
    let m_len_raw = mr.norm();
    let m_len = clamp(m_len_raw, 1e-5, 1e5);
    let m = mr / m_len;
    let g_d = g_l * m;
    let g_m = -(g_l * d);
    let g_mraw = select(
        g_m / m_len,
        (g_m - m * g_m.scalar_product(m.reverse())) / m_len,
        m_len_raw > 1e-5 && m_len_raw < 1e5,
    );
    return g_d * inv_h + g_mraw;
}

fn invert_skyrme_inertia(l0: Rate, l1: Rate, l2: Rate, gi: Sym3, c2: f32, c4: f32, pi_om: Rate) -> Rate {
    let gl0 = l0 * gi.d00 + l1 * gi.o01 + l2 * gi.o02;
    let gl1 = l0 * gi.o01 + l1 * gi.d11 + l2 * gi.o12;
    let gl2 = l0 * gi.o02 + l1 * gi.o12 + l2 * gi.d22;
    let ic0 = rde * c2 + (l0.commutator(rde.commutator(gl0)) + l1.commutator(rde.commutator(gl1)) + l2.commutator(rde.commutator(gl2))) * c4;
    let ic1 = rea * c2 + (l0.commutator(rea.commutator(gl0)) + l1.commutator(rea.commutator(gl1)) + l2.commutator(rea.commutator(gl2))) * c4;
    let ic2 = rad * c2 + (l0.commutator(rad.commutator(gl0)) + l1.commutator(rad.commutator(gl1)) + l2.commutator(rad.commutator(gl2))) * c4;
    let c12 = ic1.commutator(ic2);
    let c20 = ic2.commutator(ic0);
    let c01 = ic0.commutator(ic1);
    let det_i = -(ic0 & c12.dual());
    let inv_det = 1.0 / max(det_i, 1e-12);
    let ir0 = -c12 * inv_det;
    let ir1 = -c20 * inv_det;
    let ir2 = -c01 * inv_det;
    let pd = pi_om.dual();
    return rde * (ir0 & pd) + rea * (ir1 & pd) + rad * (ir2 & pd);
}

struct CurvatureVJP {
    g_lapse: f32,
    g_vol: f32,
    g_ginv: Sym3,
    gr0: Direction,
    gr1: Direction,
    gr2: Direction,
    tau0: Plane,
    tau1: Plane,
    tau2: Plane,
    fn_vec: Plane,
}

fn v3_pair(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

fn sym3_mul(m: Sym3, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        m.d00 * v.x + m.o01 * v.y + m.o02 * v.z,
        m.o01 * v.x + m.d11 * v.y + m.o12 * v.z,
        m.o02 * v.x + m.o12 * v.y + m.d22 * v.z,
    );
}

fn sym3_cof(m: Sym3) -> Sym3 {
    return Sym3(
        m.d11 * m.d22 - m.o12 * m.o12,
        m.d00 * m.d22 - m.o02 * m.o02,
        m.d00 * m.d11 - m.o01 * m.o01,
        m.o12 * m.o02 - m.o01 * m.d22,
        m.o01 * m.o12 - m.d11 * m.o02,
        m.o01 * m.o02 - m.d00 * m.o12,
    );
}

// Pulls back `W = sum_{p,q} cof(m)_{pq} * S_{pq}` into `Sym3` gradient wrt `m` (off-diags store `dW/do_{ij}`).
fn sym3_cof_pullback(m: Sym3, s: Sym3) -> Sym3 {
    return Sym3(
        m.d22 * s.d11 + m.d11 * s.d22 - 2.0 * m.o12 * s.o12,
        m.d22 * s.d00 + m.d00 * s.d22 - 2.0 * m.o02 * s.o02,
        m.d11 * s.d00 + m.d00 * s.d11 - 2.0 * m.o01 * s.o01,
        -2.0 * m.o01 * s.d22 - 2.0 * m.d22 * s.o01 + 2.0 * m.o12 * s.o02 + 2.0 * m.o02 * s.o12,
        -2.0 * m.o02 * s.d11 + 2.0 * m.o12 * s.o01 - 2.0 * m.d11 * s.o02 + 2.0 * m.o01 * s.o12,
        -2.0 * m.o12 * s.d00 + 2.0 * m.o02 * s.o01 + 2.0 * m.o01 * s.o02 - 2.0 * m.d00 * s.o12,
    );
}

fn sym3_outer(u: vec3<f32>, v: vec3<f32>) -> Sym3 {
    return Sym3(
        u.x * v.x, u.y * v.y, u.z * v.z,
        u.x * v.y + u.y * v.x,
        u.x * v.z + u.z * v.x,
        u.y * v.z + u.z * v.y,
    );
}

fn sym3_add_s(a: Sym3, b: Sym3) -> Sym3 {
    return Sym3(a.d00 + b.d00, a.d11 + b.d11, a.d22 + b.d22, a.o01 + b.o01, a.o02 + b.o02, a.o12 + b.o12);
}

fn sym3_scale(a: Sym3, k: f32) -> Sym3 {
    return Sym3(a.d00 * k, a.d11 * k, a.d22 * k, a.o01 * k, a.o02 * k, a.o12 * k);
}

// Register-only exact VJP of the quadratic coframe-connection curvature action `weight * W(S, N, F, dN)`
// where `(t0, t1, t2) = (F_{12}, F_{20}, F_{01})` are the spatial exterior coframe differences.
fn coframe_curvature_vjp(
    g: CoframeGeom,
    lapse: f32,
    t0: Direction,
    t1: Direction,
    t2: Direction,
    dn: vec3<f32>,
    weight: f32,
) -> CurvatureVJP {
    let gi = g.g_inv;
    let cof = sym3_cof(gi);
    let fac = weight * 0.5 * lapse * g.vol;
    let vol_w = weight * g.vol;

    // 1. `w1 = 0.5 * sum_{p,q} cof(g_inv)_{pq} * (t_p . t_q)`
    let td0 = t0.dual_inverse();
    let td1 = t1.dual_inverse();
    let td2 = t2.dual_inverse();
    let s00 = 0.5 * (td0 & t0); let s11 = 0.5 * (td1 & t1); let s22 = 0.5 * (td2 & t2);
    let s01 = 0.5 * (td0 & t1); let s02 = 0.5 * (td0 & t2); let s12 = 0.5 * (td1 & t2);
    let w1 = cof.d00 * s00 + cof.d11 * s11 + cof.d22 * s22 + 2.0 * (cof.o01 * s01 + cof.o02 * s02 + cof.o12 * s12);
    var g_ginv = sym3_cof_pullback(gi, Sym3(fac * s00, fac * s11, fac * s22, fac * s01, fac * s02, fac * s12));

    // 2. `c_a = (r_a & t0, r_a & t1, r_a & t2)` -> `V[a, b]` and `w2 = 0.5 * sum <V[a,b], gi * V[b,a]>`.
    let c0 = vec3<f32>(g.r0 & t0, g.r0 & t1, g.r0 & t2);
    let c1 = vec3<f32>(g.r1 & t0, g.r1 & t1, g.r1 & t2);
    let c2 = vec3<f32>(g.r2 & t0, g.r2 & t1, g.r2 & t2);

    let v00 = vec3<f32>(0.0, c0.z, -c0.y); let v01 = vec3<f32>(-c0.z, 0.0, c0.x); let v02 = vec3<f32>(c0.y, -c0.x, 0.0);
    let v10 = vec3<f32>(0.0, c1.z, -c1.y); let v11 = vec3<f32>(-c1.z, 0.0, c1.x); let v12 = vec3<f32>(c1.y, -c1.x, 0.0);
    let v20 = vec3<f32>(0.0, c2.z, -c2.y); let v21 = vec3<f32>(-c2.z, 0.0, c2.x); let v22 = vec3<f32>(c2.y, -c2.x, 0.0);

    let u00 = sym3_mul(gi, v00); let u01 = sym3_mul(gi, v10); let u02 = sym3_mul(gi, v20);
    let u10 = sym3_mul(gi, v01); let u11 = sym3_mul(gi, v11); let u12 = sym3_mul(gi, v21);
    let u20 = sym3_mul(gi, v02); let u21 = sym3_mul(gi, v12); let u22 = sym3_mul(gi, v22);

    let w2 = 0.5 * (
        v3_pair(v00, u00) + v3_pair(v01, u01) + v3_pair(v02, u02)
      + v3_pair(v10, u10) + v3_pair(v11, u11) + v3_pair(v12, u12)
      + v3_pair(v20, u20) + v3_pair(v21, u21) + v3_pair(v22, u22)
    );
    let g_w2_gi = sym3_add_s(
        sym3_add_s(sym3_outer(v00, v00), sym3_add_s(sym3_outer(v11, v11), sym3_outer(v22, v22))),
        sym3_scale(sym3_add_s(sym3_outer(v01, v10), sym3_add_s(sym3_outer(v02, v20), sym3_outer(v12, v21))), 2.0),
    );
    g_ginv = sym3_add_s(g_ginv, sym3_scale(g_w2_gi, 0.5 * fac));

    // 3. `t_tr` (`w3` and `w_lapse`).
    let t_tr = vec3<f32>(c2.y - c1.z, c0.z - c2.x, c1.x - c0.y);
    let gi_ttr = sym3_mul(gi, t_tr);
    let gi_dn = sym3_mul(gi, dn);
    let w3 = -v3_pair(t_tr, gi_ttr);
    let w_lap = v3_pair(dn, gi_ttr);
    g_ginv = sym3_add_s(g_ginv, sym3_add_s(sym3_scale(sym3_outer(t_tr, t_tr), -fac), sym3_scale(sym3_outer(dn, t_tr), vol_w)));

    let g_ttr = gi_ttr * (-2.0 * fac) + gi_dn * vol_w;
    let fn_vec = (planes * (gi_ttr * vol_w)).sum();

    // Pull `g_v_ab = fac * u_ab` and `g_ttr` back into `g_c0, g_c1, g_c2`.
    let gc0 = vec3<f32>(u01.z - u02.y, u02.x - u00.z, u00.y - u01.x) * fac + vec3<f32>(0.0, -g_ttr.z, g_ttr.y);
    let gc1 = vec3<f32>(u11.z - u12.y, u12.x - u10.z, u10.y - u11.x) * fac + vec3<f32>(g_ttr.z, 0.0, -g_ttr.x);
    let gc2 = vec3<f32>(u21.z - u22.y, u22.x - u20.z, u20.y - u21.x) * fac + vec3<f32>(-g_ttr.y, g_ttr.x, 0.0);

    let gr0 = t0 * gc0.x + t1 * gc0.y + t2 * gc0.z;
    let gr1 = t0 * gc1.x + t1 * gc1.y + t2 * gc1.z;
    let gr2 = t0 * gc2.x + t1 * gc2.y + t2 * gc2.z;

    let tau0 = (td0 * cof.d00 + td1 * cof.o01 + td2 * cof.o02) * fac + g.r0 * gc0.x + g.r1 * gc1.x + g.r2 * gc2.x;
    let tau1 = (td0 * cof.o01 + td1 * cof.d11 + td2 * cof.o12) * fac + g.r0 * gc0.y + g.r1 * gc1.y + g.r2 * gc2.y;
    let tau2 = (td0 * cof.o02 + td1 * cof.o12 + td2 * cof.d22) * fac + g.r0 * gc0.z + g.r1 * gc1.z + g.r2 * gc2.z;

    let w_sum = w1 + w2 + w3;
    let g_lapse = weight * 0.5 * g.vol * w_sum;
    let g_vol = weight * (0.5 * lapse * w_sum + w_lap);
    return CurvatureVJP(g_lapse, g_vol, g_ginv, gr0, gr1, gr2, tau0, tau1, tau2, fn_vec);
}

// Pulls back `g_vol` (`dH/dvol`), `g_ginv` (`dH/dg^{ab}` symmetric), and `gr` (`dH/dr_c`) into `gs` (`dH/ds_k`).
fn pullback_coframe_geom(
    g: CoframeGeom,
    g_vol: f32,
    g_ginv: Sym3,
    gr0_in: Direction,
    gr1_in: Direction,
    gr2_in: Direction,
) -> array<Plane, 3> {
    let rd0 = g.r0.dual();
    let rd1 = g.r1.dual();
    let rd2 = g.r2.dual();
    // Note: `g_ginv.o01` stores `dH/d(g^{01}) + dH/d(g^{10}) = 2 * G_{01}` when accumulated over both `(a, b)` and `(b, a)`.
    let gr0 = gr0_in + rd0 * (2.0 * g_ginv.d00) + rd1 * g_ginv.o01 + rd2 * g_ginv.o02;
    let gr1 = gr1_in + rd0 * g_ginv.o01 + rd1 * (2.0 * g_ginv.d11) + rd2 * g_ginv.o12;
    let gr2 = gr2_in + rd0 * g_ginv.o02 + rd1 * g_ginv.o12 + rd2 * (2.0 * g_ginv.d22);

    var out: array<Plane, 3>;
    out[0] = g.r0 * (g_vol * g.vol) - (g.r0 * (g.r0 & gr0) + g.r1 * (g.r0 & gr1) + g.r2 * (g.r0 & gr2));
    out[1] = g.r1 * (g_vol * g.vol) - (g.r0 * (g.r1 & gr0) + g.r1 * (g.r1 & gr1) + g.r2 * (g.r1 & gr2));
    out[2] = g.r2 * (g_vol * g.vol) - (g.r0 * (g.r2 & gr0) + g.r1 * (g.r2 & gr1) + g.r2 * (g.r2 & gr2));
    return out;
}
"""


# --- Pass 1a: gravity + harmonic + covariant Skyrme kinetic fluxes (3 bindings) --------
PASS1_GRAV_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<uniform> inv_h: f32;
var<uniform> c2: f32;
var<uniform> c4: f32;
var<uniform> rho_torus: f32;

var<storage, read> state_in: array<SiteState>;
var<storage, read_write> grav_out: array<Pass1Grav>;

@compute @workgroup_size(32, 2, 1)
fn pass1_grav(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let idx = site_idx(ix, iy, iz, n);
    let st = state_in[idx];
    let g = coframe_geom(st);
    let lap_raw = st.lapse;
    let lap = clamp(lap_raw, 1e-6, 1e6);
    let lap_in_range = (lap_raw > 1e-6) && (lap_raw < 1e6);
    let vol_in_range = (g.vol > 1e-6) && (g.vol < 1e6);
    let pc = sym_momentum_cols(st.p0, st.p1, st.p2);
    let p0 = pc[0]; let p1 = pc[1]; let p2 = pc[2];

    let st_px = state_in[site_idx(ix + 1, iy, iz, n)];
    let st_mx = state_in[site_idx(ix - 1, iy, iz, n)];
    let st_py = state_in[site_idx(ix, iy + 1, iz, n)];
    let st_my = state_in[site_idx(ix, iy - 1, iz, n)];
    let st_pz = state_in[site_idx(ix, iy, iz + 1, n)];
    let st_mz = state_in[site_idx(ix, iy, iz - 1, n)];

    let g_px = coframe_geom(st_px); let g_mx = coframe_geom(st_mx);
    let g_py = coframe_geom(st_py); let g_my = coframe_geom(st_my);
    let g_pz = coframe_geom(st_pz); let g_mz = coframe_geom(st_mz);

    let lap_px = clamp(st_px.lapse, 1e-6, 1e6); let lap_mx = clamp(st_mx.lapse, 1e-6, 1e6);
    let lap_py = clamp(st_py.lapse, 1e-6, 1e6); let lap_my = clamp(st_my.lapse, 1e-6, 1e6);
    let lap_pz = clamp(st_pz.lapse, 1e-6, 1e6); let lap_mz = clamp(st_mz.lapse, 1e-6, 1e6);

    let dsf00 = (g_px.s0 - g.s0) * inv_h; let dsf01 = (g_px.s1 - g.s1) * inv_h; let dsf02 = (g_px.s2 - g.s2) * inv_h;
    let dsf10 = (g_py.s0 - g.s0) * inv_h; let dsf11 = (g_py.s1 - g.s1) * inv_h; let dsf12 = (g_py.s2 - g.s2) * inv_h;
    let dsf20 = (g_pz.s0 - g.s0) * inv_h; let dsf21 = (g_pz.s1 - g.s1) * inv_h; let dsf22 = (g_pz.s2 - g.s2) * inv_h;

    let dsb00 = (g.s0 - g_mx.s0) * inv_h; let dsb01 = (g.s1 - g_mx.s1) * inv_h; let dsb02 = (g.s2 - g_mx.s2) * inv_h;
    let dsb10 = (g.s0 - g_my.s0) * inv_h; let dsb11 = (g.s1 - g_my.s1) * inv_h; let dsb12 = (g.s2 - g_my.s2) * inv_h;
    let dsb20 = (g.s0 - g_mz.s0) * inv_h; let dsb21 = (g.s1 - g_mz.s1) * inv_h; let dsb22 = (g.s2 - g_mz.s2) * inv_h;

    let dsc00 = (dsf00 + dsb00) * 0.5; let dsc01 = (dsf01 + dsb01) * 0.5; let dsc02 = (dsf02 + dsb02) * 0.5;
    let dsc10 = (dsf10 + dsb10) * 0.5; let dsc11 = (dsf11 + dsb11) * 0.5; let dsc12 = (dsf12 + dsb12) * 0.5;
    let dsc20 = (dsf20 + dsb20) * 0.5; let dsc21 = (dsf21 + dsb21) * 0.5; let dsc22 = (dsf22 + dsb22) * 0.5;

    let dn_f = vec3<f32>(lap_px - lap, lap_py - lap, lap_pz - lap) * inv_h;
    let dn_b = vec3<f32>(lap - lap_mx, lap - lap_my, lap - lap_mz) * inv_h;

    let sh_v = planes & st.shift;
    let db0 = (st_px.shift - st_mx.shift) * (0.5 * inv_h);
    let db1 = (st_py.shift - st_my.shift) * (0.5 * inv_h);
    let db2 = (st_pz.shift - st_mz.shift) * (0.5 * inv_h);
    let db0_v = planes & db0;
    let db1_v = planes & db1;
    let db2_v = planes & db2;

    var g_lap = -rho_torus;
    var g_vol = 0.0;
    var g_vol_c = 0.0;
    var g_pi_lap = 0.0;
    var g_sh = zero_pln;
    var g_pi_sh = zero_dir;
    var gs0 = zero_pln; var gs1 = zero_pln; var gs2 = zero_pln;
    var gp0 = zero_dir; var gp1 = zero_dir; var gp2 = zero_dir;
    var gr0 = zero_dir; var gr1 = zero_dir; var gr2 = zero_dir;
    var g_ginv = Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    // 1. DeWitt metric kinetic energy + Lie advection.
    let m00 = p0 & g.s0;
    let m11 = p1 & g.s1;
    let m22 = p2 & g.s2;
    let m01 = 0.5 * ((p0 & g.s1) + (p1 & g.s0));
    let m02 = 0.5 * ((p0 & g.s2) + (p2 & g.s0));
    let m12 = 0.5 * ((p1 & g.s2) + (p2 & g.s1));

    let shift_diag = lap * st.pi_lapse;
    let mt00 = m00 + shift_diag; let mt11 = m11 + shift_diag; let mt22 = m22 + shift_diag;
    let mt01 = m01; let mt02 = m02; let mt12 = m12;
    let tr_mt = mt00 + mt11 + mt22;
    let tr_mt2 = mt00 * mt00 + mt11 * mt11 + mt22 * mt22 + 2.0 * (mt01 * mt01 + mt02 * mt02 + mt12 * mt12);
    let q_kin = tr_mt2 - 0.5 * tr_mt * tr_mt;
    let l_iv = lap * g.inv_vol;
    let kin_s = 0.5 * l_iv * q_kin;

    g_lap += 0.5 * g.inv_vol * q_kin;
    g_vol_c += -kin_s * g.inv_vol;

    var k00 = l_iv * (mt00 - 0.5 * tr_mt);
    var k11 = l_iv * (mt11 - 0.5 * tr_mt);
    var k22 = l_iv * (mt22 - 0.5 * tr_mt);
    var k01 = l_iv * mt01;
    var k02 = l_iv * mt02;
    var k12 = l_iv * mt12;

    let a_adv0 = g.r0 * mt00 + g.r1 * mt01 + g.r2 * mt02;
    let a_adv1 = g.r0 * mt01 + g.r1 * mt11 + g.r2 * mt12;
    let a_adv2 = g.r0 * mt02 + g.r1 * mt12 + g.r2 * mt22;

    let adv_ds0 = dsc00 * sh_v.x + dsc10 * sh_v.y + dsc20 * sh_v.z;
    let adv_ds1 = dsc01 * sh_v.x + dsc11 * sh_v.y + dsc21 * sh_v.z;
    let adv_ds2 = dsc02 * sh_v.x + dsc12 * sh_v.y + dsc22 * sh_v.z;

    k00 += (g.r0 & adv_ds0) + db0_v.x;
    k11 += (g.r1 & adv_ds1) + db1_v.y;
    k22 += (g.r2 & adv_ds2) + db2_v.z;
    k01 += 0.5 * ((g.r1 & adv_ds0) + (g.r0 & adv_ds1) + db0_v.y + db1_v.x);
    k02 += 0.5 * ((g.r2 & adv_ds0) + (g.r0 & adv_ds2) + db0_v.z + db2_v.x);
    k12 += 0.5 * ((g.r2 & adv_ds1) + (g.r1 & adv_ds2) + db1_v.z + db2_v.y);

    gr0 = gr0 + adv_ds0 * mt00 + adv_ds1 * mt01 + adv_ds2 * mt02;
    gr1 = gr1 + adv_ds0 * mt01 + adv_ds1 * mt11 + adv_ds2 * mt12;
    gr2 = gr2 + adv_ds0 * mt02 + adv_ds1 * mt12 + adv_ds2 * mt22;

    g_sh = g_sh + (planes * vec3<f32>(
        (a_adv0 & dsc00) + (a_adv1 & dsc01) + (a_adv2 & dsc02),
        (a_adv0 & dsc10) + (a_adv1 & dsc11) + (a_adv2 & dsc12),
        (a_adv0 & dsc20) + (a_adv1 & dsc21) + (a_adv2 & dsc22),
    )).sum();

    let tr_k = k00 + k11 + k22;
    g_lap += st.pi_lapse * tr_k;
    g_pi_lap += lap * tr_k;

    gp0 = gp0 + g.s0 * k00 + g.s1 * k01 + g.s2 * k02;
    gp1 = gp1 + g.s0 * k01 + g.s1 * k11 + g.s2 * k12;
    gp2 = gp2 + g.s0 * k02 + g.s1 * k12 + g.s2 * k22;
    gs0 = gs0 + p0 * k00 + p1 * k01 + p2 * k02;
    gs1 = gs1 + p0 * k01 + p1 * k11 + p2 * k12;
    gs2 = gs2 + p0 * k02 + p1 * k12 + p2 * k22;

    // 2. Register-only forward/backward coframe-connection curvature VJP (`t0=F12, t1=F20, t2=F01`).
    let wf = coframe_curvature_vjp(g, lap, dsf12 - dsf21, dsf20 - dsf02, dsf01 - dsf10, dn_f, 0.5);
    let wb = coframe_curvature_vjp(g, lap, dsb12 - dsb21, dsb20 - dsb02, dsb01 - dsb10, dn_b, 0.5);
    g_lap += wf.g_lapse + wb.g_lapse;
    g_vol += wf.g_vol + wb.g_vol;
    g_ginv = sym3_add_s(g_ginv, sym3_add_s(wf.g_ginv, wb.g_ginv));
    gr0 = gr0 + wf.gr0 + wb.gr0;
    gr1 = gr1 + wf.gr1 + wb.gr1;
    gr2 = gr2 + wf.gr2 + wb.gr2;

    // 3. Canonical harmonic gauge terms (Lorentzian spacetime pairing `pi_harm & inv_metric_4d(pi_harm)`).
    let n3_iv = lap * lap * lap * g.inv_vol;
    let inv_m_pb = apply_inv_metric(g, st.pi_shift);
    let pi_harm: SpacetimePlane = pt * (lap * st.pi_lapse) + st.pi_shift;
    let inv_m_harm: SpacetimeDir = inv_m_pb - dt * (st.pi_lapse / lap);
    let harm_sq = pi_harm & inv_m_harm;
    let kin_harm = -n3_iv * harm_sq;
    g_lap += -3.0 * lap * lap * g.inv_vol * harm_sq;
    g_vol_c += -kin_harm * g.inv_vol;
    g_pi_lap += 2.0 * n3_iv * st.pi_lapse;
    g_pi_sh = g_pi_sh - inv_m_pb * (2.0 * n3_iv);
    let pb_dual = st.pi_shift.dual();
    gr0 = gr0 - pb_dual * (2.0 * n3_iv * (st.pi_shift & g.r0.dual()));
    gr1 = gr1 - pb_dual * (2.0 * n3_iv * (st.pi_shift & g.r1.dual()));
    gr2 = gr2 - pb_dual * (2.0 * n3_iv * (st.pi_shift & g.r2.dual()));

    let fn_px = (px & st_px.shift) * (g_px.vol / lap_px);
    let fn_mx = (px & st_mx.shift) * (g_mx.vol / lap_mx);
    let fn_py = (py & st_py.shift) * (g_py.vol / lap_py);
    let fn_my = (py & st_my.shift) * (g_my.vol / lap_my);
    let fn_pz = (pz & st_pz.shift) * (g_pz.vol / lap_pz);
    let fn_mz = (pz & st_mz.shift) * (g_mz.vol / lap_mz);
    let div_fn = ((fn_px - fn_mx) + (fn_py - fn_my) + (fn_pz - fn_mz)) * (0.5 * inv_h);
    let w_fn = -(lap * lap * st.pi_lapse * g.inv_vol);
    g_lap += -(2.0 * lap * st.pi_lapse * g.inv_vol) * div_fn;
    g_vol_c += (lap * lap * st.pi_lapse * g.inv_vol * g.inv_vol) * div_fn;
    g_pi_lap += -(lap * lap * g.inv_vol) * div_fn;

    let nv = lap * g.vol;
    let nv_px = lap_px * g_px.vol; let nv_mx = lap_mx * g_mx.vol;
    let nv_py = lap_py * g_py.vol; let nv_my = lap_my * g_my.vol;
    let nv_pz = lap_pz * g_pz.vol; let nv_mz = lap_mz * g_mz.vol;

    let dq_fx = vec3<f32>(nv_px * g_px.g_inv.d00 - nv * g.g_inv.d00, nv_px * g_px.g_inv.o01 - nv * g.g_inv.o01, nv_px * g_px.g_inv.o02 - nv * g.g_inv.o02) * inv_h;
    let dq_fy = vec3<f32>(nv_py * g_py.g_inv.o01 - nv * g.g_inv.o01, nv_py * g_py.g_inv.d11 - nv * g.g_inv.d11, nv_py * g_py.g_inv.o12 - nv * g.g_inv.o12) * inv_h;
    let dq_fz = vec3<f32>(nv_pz * g_pz.g_inv.o02 - nv * g.g_inv.o02, nv_pz * g_pz.g_inv.o12 - nv * g.g_inv.o12, nv_pz * g_pz.g_inv.d22 - nv * g.g_inv.d22) * inv_h;
    let dq_bx = vec3<f32>(nv * g.g_inv.d00 - nv_mx * g_mx.g_inv.d00, nv * g.g_inv.o01 - nv_mx * g_mx.g_inv.o01, nv * g.g_inv.o02 - nv_mx * g_mx.g_inv.o02) * inv_h;
    let dq_by = vec3<f32>(nv * g.g_inv.o01 - nv_my * g_my.g_inv.o01, nv * g.g_inv.d11 - nv_my * g_my.g_inv.d11, nv * g.g_inv.o12 - nv_my * g_my.g_inv.o12) * inv_h;
    let dq_bz = vec3<f32>(nv * g.g_inv.o02 - nv_mz * g_mz.g_inv.o02, nv * g.g_inv.o12 - nv_mz * g_mz.g_inv.o12, nv * g.g_inv.d22 - nv_mz * g_mz.g_inv.d22) * inv_h;

    let div_qf = (directions * (dq_fx + dq_fy + dq_fz)).sum();
    let div_qb = (directions * (dq_bx + dq_by + dq_bz)).sum();
    let div_qc = (div_qf + div_qb) * 0.5;
    let div_diff = div_qf - div_qb;

    let b_adv_b = db0 * sh_v.x + db1 * sh_v.y + db2 * sh_v.z;
    g_pi_sh = g_pi_sh + b_adv_b - div_qc * l_iv;
    g_sh = g_sh + (planes * vec3<f32>(st.pi_shift & db0, st.pi_shift & db1, st.pi_shift & db2)).sum();
    let pb_dot_divq = st.pi_shift & div_qc;
    g_lap += -g.inv_vol * pb_dot_divq;
    g_vol_c += (lap * g.inv_vol * g.inv_vol) * pb_dot_divq;

    let nv_c = clamp(nv, 1e-6, 1e6);
    let inv_nv = 1.0 / nv_c;
    let nv_in_range = (nv > 1e-6) && (nv < 1e6);
    let m_dd = apply_metric(g, div_diff);
    let nyq_sq = m_dd & div_diff;
    let nyq_coeff = 0.0625 * inv_nv;
    if (nv_in_range) {
        g_lap += -nyq_coeff * (g.vol * inv_nv) * nyq_sq;
        g_vol += -nyq_coeff * (lap * inv_nv) * nyq_sq;
    }
    let dd_di = div_diff.dual_inverse();
    gs0 = gs0 + dd_di * (2.0 * nyq_coeff * (g.s0.dual_inverse() & div_diff));
    gs1 = gs1 + dd_di * (2.0 * nyq_coeff * (g.s1.dual_inverse() & div_diff));
    gs2 = gs2 + dd_di * (2.0 * nyq_coeff * (g.s2.dual_inverse() & div_diff));

    let u_f = st.pi_shift * (-0.5 * l_iv) + m_dd * (2.0 * nyq_coeff);
    let u_b = st.pi_shift * (-0.5 * l_iv) - m_dd * (2.0 * nyq_coeff);

    let b_sh0 = (planes * vec3<f32>(mt00, mt01, mt02)).sum() + st.pi_shift * sh_v.x;
    let b_sh1 = (planes * vec3<f32>(mt01, mt11, mt12)).sum() + st.pi_shift * sh_v.y;
    let b_sh2 = (planes * vec3<f32>(mt02, mt12, mt22)).sum() + st.pi_shift * sh_v.z;

    // 4. Covariant 4D Skyrme kinetic + shift advection.
    let u000 = unit_chiral(st.chiral);
    let lc0 = (edge_current(u000, unit_chiral(st_px.chiral), inv_h) + edge_current(unit_chiral(st_mx.chiral), u000, inv_h)) * 0.5;
    let lc1 = (edge_current(u000, unit_chiral(st_py.chiral), inv_h) + edge_current(unit_chiral(st_my.chiral), u000, inv_h)) * 0.5;
    let lc2 = (edge_current(u000, unit_chiral(st_pz.chiral), inv_h) + edge_current(unit_chiral(st_mz.chiral), u000, inv_h)) * 0.5;

    let pi_om = (st.pi_chiral * st.chiral.reverse()).cast(Rate);
    let om = invert_skyrme_inertia(lc0, lc1, lc2, g.g_inv, c2, c4, pi_om);
    let pi_dot_om = pi_om & om.dual();
    let kin_sk = 0.5 * l_iv * pi_dot_om;
    g_lap += 0.5 * g.inv_vol * pi_dot_om;
    g_vol_c += -kin_sk * g.inv_vol;

    let g_pi_om = om * l_iv + lc0 * sh_v.x + lc1 * sh_v.y + lc2 * sh_v.z;
    let g_pi_chiral = g_pi_om * st.chiral;
    let g_chiral_raw = -(g_pi_om * st.pi_chiral);
    g_sh = g_sh + (planes * vec3<f32>(pi_om & lc0.dual(), pi_om & lc1.dual(), pi_om & lc2.dual())).sum();

    let q0 = om.commutator(lc0);
    let q1 = om.commutator(lc1);
    let q2 = om.commutator(lc2);
    let sk_fac = -0.5 * l_iv * c4;
    g_ginv.d00 += sk_fac * (q0 & q0.dual());
    g_ginv.d11 += sk_fac * (q1 & q1.dual());
    g_ginv.d22 += sk_fac * (q2 & q2.dual());
    g_ginv.o01 += 2.0 * sk_fac * (q0 & q1.dual());
    g_ginv.o02 += 2.0 * sk_fac * (q0 & q2.dual());
    g_ginv.o12 += 2.0 * sk_fac * (q1 & q2.dual());

    let rk0 = (q0 * g.g_inv.d00 + q1 * g.g_inv.o01 + q2 * g.g_inv.o02) * (-l_iv * c4);
    let rk1 = (q0 * g.g_inv.o01 + q1 * g.g_inv.d11 + q2 * g.g_inv.o12) * (-l_iv * c4);
    let rk2 = (q0 * g.g_inv.o02 + q1 * g.g_inv.o12 + q2 * g.g_inv.d22) * (-l_iv * c4);
    let gl0 = rk0.commutator(om) + pi_om * sh_v.x;
    let gl1 = rk1.commutator(om) + pi_om * sh_v.y;
    let gl2 = rk2.commutator(om) + pi_om * sh_v.z;

    let g_vol_tot = g_vol + select(0.0, g_vol_c, vol_in_range);
    let gs_pb = pullback_coframe_geom(g, g_vol_tot, g_ginv, gr0, gr1, gr2);
    gs0 = gs0 + gs_pb[0];
    gs1 = gs1 + gs_pb[1];
    gs2 = gs2 + gs_pb[2];
    let g_lap_final = select(0.0, g_lap, lap_in_range);

    grav_out[idx] = Pass1Grav(
        gp0, gp1, gp2, g_pi_lap, g_pi_sh, g_pi_chiral,
        gs0, gs1, gs2, g_lap_final, g_sh, g_chiral_raw,
        wf.tau0, wf.tau1, wf.tau2, wb.tau0, wb.tau1, wb.tau2,
        wf.fn_vec, wb.fn_vec,
        a_adv0, a_adv1, a_adv2,
        b_sh0, b_sh1, b_sh2,
        w_fn, u_f, u_b,
        gl0, gl1, gl2,
    );
}
"""


# --- Pass 1b: register-only 6 Kuhn tetrahedra Skyrme potential per cube (3 bindings) ---
PASS1_KUHN_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<uniform> inv_h: f32;
var<uniform> c2: f32;
var<uniform> c4: f32;
var<uniform> m_pi: f32;

var<storage, read> state_in: array<SiteState>;
var<storage, read_write> kuhn_out: array<Pass1Kuhn>;

struct TetRes {
    e_tot: f32,
    gc: Sym3,
    g_xm4: Chiral,
    g_dux: Chiral,
    g_duy: Chiral,
    g_duz: Chiral,
}

fn eval_kuhn_tet(
    u0: Chiral, u1: Chiral, u2: Chiral, u3: Chiral,
    dux: Chiral, duy: Chiral, duz: Chiral,
    gic: Sym3, cof: Sym3, wt: f32, c2_v: f32, c4_v: f32, mpi2: f32,
) -> TetRes {
    let xm = (u0 + u1 + u2 + u3) * 0.25;
    let len2_raw = xm.symmetric_reverse_product();
    let len2 = clamp(len2_raw, 1e-3, 10.0);
    let len2_free = (len2_raw > 1e-3) && (len2_raw < 10.0);
    let inv_l2 = 1.0 / len2;
    let inv_l = sqrt(inv_l2);

    let l0 = (dux * xm.reverse()).cast(Rate) * inv_l2;
    let l1 = (duy * xm.reverse()).cast(Rate) * inv_l2;
    let l2 = (duz * xm.reverse()).cast(Rate) * inv_l2;

    let l0d = l0.dual(); let l1d = l1.dual(); let l2d = l2.dual();
    let ll00 = l0 & l0d; let ll11 = l1 & l1d; let ll22 = l2 & l2d;
    let ll01 = l0 & l1d; let ll02 = l0 & l2d; let ll12 = l1 & l2d;
    let e2 = 0.5 * c2_v * (gic.d00 * ll00 + gic.d11 * ll11 + gic.d22 * ll22 + 2.0 * (gic.o01 * ll01 + gic.o02 * ll02 + gic.o12 * ll12));
    let gc2 = Sym3(
        wt * 0.5 * c2_v * ll00, wt * 0.5 * c2_v * ll11, wt * 0.5 * c2_v * ll22,
        wt * c2_v * ll01, wt * c2_v * ll02, wt * c2_v * ll12,
    );

    // Quartic Skyrme `E_4 = 0.5 * c4 * sum cof(gic)_{pq} (cm_p . cm_q)` with `cm0=[l1,l2], cm1=[l2,l0], cm2=[l0,l1]`.
    let cm0 = l1.commutator(l2);
    let cm1 = l2.commutator(l0);
    let cm2 = l0.commutator(l1);
    let cm0d = cm0.dual(); let cm1d = cm1.dual(); let cm2d = cm2.dual();
    let s00 = 0.5 * (cm0 & cm0d); let s11 = 0.5 * (cm1 & cm1d); let s22 = 0.5 * (cm2 & cm2d);
    let s01 = 0.5 * (cm0 & cm1d); let s02 = 0.5 * (cm0 & cm2d); let s12 = 0.5 * (cm1 & cm2d);
    let e4 = c4_v * (cof.d00 * s00 + cof.d11 * s11 + cof.d22 * s22 + 2.0 * (cof.o01 * s01 + cof.o02 * s02 + cof.o12 * s12));
    let gc4 = sym3_cof_pullback(gic, sym3_scale(Sym3(s00, s11, s22, s01, s02, s12), wt * c4_v));

    let g_cm0 = (cm0 * cof.d00 + cm1 * cof.o01 + cm2 * cof.o02) * (wt * c4_v);
    let g_cm1 = (cm0 * cof.o01 + cm1 * cof.d11 + cm2 * cof.o12) * (wt * c4_v);
    let g_cm2 = (cm0 * cof.o02 + cm1 * cof.o12 + cm2 * cof.d22) * (wt * c4_v);

    let g_l0 = (l0 * gic.d00 + l1 * gic.o01 + l2 * gic.o02) * (wt * c2_v) + g_cm1.commutator(l2) + l1.commutator(g_cm2);
    let g_l1 = (l0 * gic.o01 + l1 * gic.d11 + l2 * gic.o12) * (wt * c2_v) + g_cm2.commutator(l0) + l2.commutator(g_cm0);
    let g_l2 = (l0 * gic.o02 + l1 * gic.o12 + l2 * gic.d22) * (wt * c2_v) + g_cm0.commutator(l1) + l0.commutator(g_cm1);

    let xm0 = xm.cast(Scalar);
    let e_pi = c2_v * mpi2 * (1.0 - xm0 * inv_l);

    let g_dux = (g_l0 * xm) * inv_l2;
    let g_duy = (g_l1 * xm) * inv_l2;
    let g_duz = (g_l2 * xm) * inv_l2;
    var g_xm = -((g_l0 * dux + g_l1 * duy + g_l2 * duz) * inv_l2);
    if (len2_free) {
        let s_sc = (g_l0 & l0d) + (g_l1 & l1d) + (g_l2 & l2d);
        g_xm = g_xm - xm * (2.0 * s_sc * inv_l2);
        g_xm = g_xm - (one_chiral * inv_l - xm * (xm0 * inv_l2 * inv_l)) * (wt * c2_v * mpi2);
    } else {
        g_xm = g_xm - one_chiral * (wt * c2_v * mpi2 * inv_l);
    }
    return TetRes(e2 + e4 + e_pi, sym3_add_s(gc2, gc4), g_xm * 0.25, g_dux, g_duy, g_duz);
}

@compute @workgroup_size(32, 2, 1)
fn pass1_kuhn(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let idx = site_idx(ix, iy, iz, n);

    let s0 = state_in[idx];
    let s1 = state_in[site_idx(ix + 1, iy, iz, n)];
    let s2 = state_in[site_idx(ix, iy + 1, iz, n)];
    let s3 = state_in[site_idx(ix, iy, iz + 1, n)];
    let s4 = state_in[site_idx(ix + 1, iy + 1, iz, n)];
    let s5 = state_in[site_idx(ix + 1, iy, iz + 1, n)];
    let s6 = state_in[site_idx(ix, iy + 1, iz + 1, n)];
    let s7 = state_in[site_idx(ix + 1, iy + 1, iz + 1, n)];

    let g0 = coframe_geom(s0); let g1 = coframe_geom(s1);
    let g2 = coframe_geom(s2); let g3 = coframe_geom(s3);
    let g4 = coframe_geom(s4); let g5 = coframe_geom(s5);
    let g6 = coframe_geom(s6); let g7 = coframe_geom(s7);

    let ndet_cube = 0.125 * (
        clamp(s0.lapse, 1e-6, 1e6) * g0.vol + clamp(s1.lapse, 1e-6, 1e6) * g1.vol
      + clamp(s2.lapse, 1e-6, 1e6) * g2.vol + clamp(s3.lapse, 1e-6, 1e6) * g3.vol
      + clamp(s4.lapse, 1e-6, 1e6) * g4.vol + clamp(s5.lapse, 1e-6, 1e6) * g5.vol
      + clamp(s6.lapse, 1e-6, 1e6) * g6.vol + clamp(s7.lapse, 1e-6, 1e6) * g7.vol
    );
    let gic = Sym3(
        0.125 * (g0.g_inv.d00 + g1.g_inv.d00 + g2.g_inv.d00 + g3.g_inv.d00 + g4.g_inv.d00 + g5.g_inv.d00 + g6.g_inv.d00 + g7.g_inv.d00),
        0.125 * (g0.g_inv.d11 + g1.g_inv.d11 + g2.g_inv.d11 + g3.g_inv.d11 + g4.g_inv.d11 + g5.g_inv.d11 + g6.g_inv.d11 + g7.g_inv.d11),
        0.125 * (g0.g_inv.d22 + g1.g_inv.d22 + g2.g_inv.d22 + g3.g_inv.d22 + g4.g_inv.d22 + g5.g_inv.d22 + g6.g_inv.d22 + g7.g_inv.d22),
        0.125 * (g0.g_inv.o01 + g1.g_inv.o01 + g2.g_inv.o01 + g3.g_inv.o01 + g4.g_inv.o01 + g5.g_inv.o01 + g6.g_inv.o01 + g7.g_inv.o01),
        0.125 * (g0.g_inv.o02 + g1.g_inv.o02 + g2.g_inv.o02 + g3.g_inv.o02 + g4.g_inv.o02 + g5.g_inv.o02 + g6.g_inv.o02 + g7.g_inv.o02),
        0.125 * (g0.g_inv.o12 + g1.g_inv.o12 + g2.g_inv.o12 + g3.g_inv.o12 + g4.g_inv.o12 + g5.g_inv.o12 + g6.g_inv.o12 + g7.g_inv.o12),
    );
    let cof = sym3_cof(gic);
    let wt = ndet_cube / 6.0;
    let mpi2 = m_pi * m_pi;

    let u0 = unit_chiral(s0.chiral); let u1 = unit_chiral(s1.chiral);
    let u2 = unit_chiral(s2.chiral); let u3 = unit_chiral(s3.chiral);
    let u4 = unit_chiral(s4.chiral); let u5 = unit_chiral(s5.chiral);
    let u6 = unit_chiral(s6.chiral); let u7 = unit_chiral(s7.chiral);

    let t0 = eval_kuhn_tet(u0, u1, u4, u7, (u1 - u0) * inv_h, (u4 - u1) * inv_h, (u7 - u4) * inv_h, gic, cof, wt, c2, c4, mpi2);
    let t1 = eval_kuhn_tet(u0, u1, u5, u7, (u1 - u0) * inv_h, (u7 - u5) * inv_h, (u5 - u1) * inv_h, gic, cof, wt, c2, c4, mpi2);
    let t2 = eval_kuhn_tet(u0, u2, u4, u7, (u4 - u2) * inv_h, (u2 - u0) * inv_h, (u7 - u4) * inv_h, gic, cof, wt, c2, c4, mpi2);
    let t3 = eval_kuhn_tet(u0, u2, u6, u7, (u7 - u6) * inv_h, (u2 - u0) * inv_h, (u6 - u2) * inv_h, gic, cof, wt, c2, c4, mpi2);
    let t4 = eval_kuhn_tet(u0, u3, u5, u7, (u5 - u3) * inv_h, (u7 - u5) * inv_h, (u3 - u0) * inv_h, gic, cof, wt, c2, c4, mpi2);
    let t5 = eval_kuhn_tet(u0, u3, u6, u7, (u7 - u6) * inv_h, (u6 - u3) * inv_h, (u3 - u0) * inv_h, gic, cof, wt, c2, c4, mpi2);

    let cg0 = t0.g_xm4 + t1.g_xm4 + t2.g_xm4 + t3.g_xm4 + t4.g_xm4 + t5.g_xm4
            - (t0.g_dux + t1.g_dux + t2.g_duy + t3.g_duy + t4.g_duz + t5.g_duz) * inv_h;
    let cg1 = t0.g_xm4 + t1.g_xm4 + (t0.g_dux + t1.g_dux - t0.g_duy - t1.g_duz) * inv_h;
    let cg2 = t2.g_xm4 + t3.g_xm4 + (t2.g_duy + t3.g_duy - t2.g_dux - t3.g_duz) * inv_h;
    let cg3 = t4.g_xm4 + t5.g_xm4 + (t4.g_duz + t5.g_duz - t4.g_dux - t5.g_duy) * inv_h;
    let cg4 = t0.g_xm4 + t2.g_xm4 + (t0.g_duy + t2.g_dux - t0.g_duz - t2.g_duz) * inv_h;
    let cg5 = t1.g_xm4 + t4.g_xm4 + (t1.g_duz + t4.g_dux - t1.g_duy - t4.g_duy) * inv_h;
    let cg6 = t3.g_xm4 + t5.g_xm4 + (t3.g_duz + t5.g_duy - t3.g_dux - t5.g_dux) * inv_h;
    let cg7 = t0.g_xm4 + t1.g_xm4 + t2.g_xm4 + t3.g_xm4 + t4.g_xm4 + t5.g_xm4
            + (t0.g_duz + t1.g_duy + t2.g_duz + t3.g_dux + t4.g_duy + t5.g_dux) * inv_h;

    let v_cube = (t0.e_tot + t1.e_tot + t2.e_tot + t3.e_tot + t4.e_tot + t5.e_tot) / 6.0;
    let gc_m = sym3_add_s(
        sym3_add_s(sym3_add_s(t0.gc, t1.gc), sym3_add_s(t2.gc, t3.gc)),
        sym3_add_s(t4.gc, t5.gc),
    );
    var arr_g: array<Chiral, 8>;
    arr_g[0] = cg0; arr_g[1] = cg1; arr_g[2] = cg2; arr_g[3] = cg3;
    arr_g[4] = cg4; arr_g[5] = cg5; arr_g[6] = cg6; arr_g[7] = cg7;
    kuhn_out[idx] = Pass1Kuhn(
        arr_g,
        v_cube,
        (planes * vec3<f32>(gc_m.d00, gc_m.d11, gc_m.d22)).sum(),
        (planes * vec3<f32>(gc_m.o01, gc_m.o02, gc_m.o12)).sum(),
    );
}
"""


# --- Pass 2: gather flux divergences + 8 Kuhn cubes + midpoint update (7 bindings) -----
PASS2_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<uniform> inv_h: f32;
var<uniform> half_dt: f32;
var<uniform> kappa_gh: f32;
var<uniform> gamma_chiral: f32;
var<uniform> use_sponge: u32;
var<uniform> write_rate_only: u32;

var<storage, read> state_base: array<SiteState>;
var<storage, read> state_mid: array<SiteState>;
var<storage, read> sponge: array<vec4<f32>>;
var<storage, read> grav_in: array<Pass1Grav>;
var<storage, read> kuhn_in: array<Pass1Kuhn>;
var<storage, read_write> state_out: array<SiteState>;

@compute @workgroup_size(32, 2, 1)
fn pass2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let idx = site_idx(ix, iy, iz, n);

    let st = state_mid[idx];
    let g = coframe_geom(st);
    let lap_raw = st.lapse;
    let lap = clamp(lap_raw, 1e-6, 1e6);
    let lap_in_range = (lap_raw > 1e-6) && (lap_raw < 1e6);

    let gr = grav_in[idx];
    let i_px = site_idx(ix + 1, iy, iz, n); let i_mx = site_idx(ix - 1, iy, iz, n);
    let i_py = site_idx(ix, iy + 1, iz, n); let i_my = site_idx(ix, iy - 1, iz, n);
    let i_pz = site_idx(ix, iy, iz + 1, n); let i_mz = site_idx(ix, iy, iz - 1, n);

    let gr_px = grav_in[i_px]; let gr_mx = grav_in[i_mx];
    let gr_py = grav_in[i_py]; let gr_my = grav_in[i_my];
    let gr_pz = grav_in[i_pz]; let gr_mz = grav_in[i_mz];

    var gs0 = gr.gs0;
    var gs1 = gr.gs1;
    var gs2 = gr.gs2;
    var g_lap = gr.g_lapse;
    var g_sh = gr.g_shift;

    // 1. Antisymmetric coframe field flux divergence (`tau0=tau[1,2], tau1=tau[2,0], tau2=tau[0,1]`).
    // Axis 0 (`a=0`): `b=1 -> +tau2`, `b=2 -> -tau1`.
    gs1 = gs1 + ((gr_mx.tau_f2 - gr.tau_f2) + (gr.tau_b2 - gr_px.tau_b2)) * inv_h;
    gs2 = gs2 - ((gr_mx.tau_f1 - gr.tau_f1) + (gr.tau_b1 - gr_px.tau_b1)) * inv_h;
    // Axis 1 (`a=1`): `b=0 -> -tau2`, `b=2 -> +tau0`.
    gs0 = gs0 - ((gr_my.tau_f2 - gr.tau_f2) + (gr.tau_b2 - gr_py.tau_b2)) * inv_h;
    gs2 = gs2 + ((gr_my.tau_f0 - gr.tau_f0) + (gr.tau_b0 - gr_py.tau_b0)) * inv_h;
    // Axis 2 (`a=2`): `b=0 -> +tau1`, `b=1 -> -tau0`.
    gs0 = gs0 + ((gr_mz.tau_f1 - gr.tau_f1) + (gr.tau_b1 - gr_pz.tau_b1)) * inv_h;
    gs1 = gs1 - ((gr_mz.tau_f0 - gr.tau_f0) + (gr.tau_b0 - gr_pz.tau_b0)) * inv_h;

    // 2. Coframe curvature lapse flux divergence.
    var g_lap_extra = (
        (((gr_mx.fn_f - gr.fn_f) + (gr.fn_b - gr_px.fn_b)) & dx)
        + (((gr_my.fn_f - gr.fn_f) + (gr.fn_b - gr_py.fn_b)) & dy)
        + (((gr_mz.fn_f - gr.fn_f) + (gr.fn_b - gr_pz.fn_b)) & dz)
    ) * inv_h;

    // 3. Coframe Lie-advection flux divergence `shift_a * A_adv[b]`.
    let st_px = state_mid[i_px]; let st_mx = state_mid[i_mx];
    let st_py = state_mid[i_py]; let st_my = state_mid[i_my];
    let st_pz = state_mid[i_pz]; let st_mz = state_mid[i_mz];
    let sh_px = px & st_px.shift; let sh_mx = px & st_mx.shift;
    let sh_py = py & st_py.shift; let sh_my = py & st_my.shift;
    let sh_pz = pz & st_pz.shift; let sh_mz = pz & st_mz.shift;

    gs0 = gs0 + ((gr_mx.a_adv0 * sh_mx - gr_px.a_adv0 * sh_px)
               + (gr_my.a_adv0 * sh_my - gr_py.a_adv0 * sh_py)
               + (gr_mz.a_adv0 * sh_mz - gr_pz.a_adv0 * sh_pz)) * (0.5 * inv_h);
    gs1 = gs1 + ((gr_mx.a_adv1 * sh_mx - gr_px.a_adv1 * sh_px)
               + (gr_my.a_adv1 * sh_my - gr_py.a_adv1 * sh_py)
               + (gr_mz.a_adv1 * sh_mz - gr_pz.a_adv1 * sh_pz)) * (0.5 * inv_h);
    gs2 = gs2 + ((gr_mx.a_adv2 * sh_mx - gr_px.a_adv2 * sh_px)
               + (gr_my.a_adv2 * sh_my - gr_py.a_adv2 * sh_py)
               + (gr_mz.a_adv2 * sh_mz - gr_pz.a_adv2 * sh_pz)) * (0.5 * inv_h);

    // 4. Centered shift-gradient flux divergence `B_shift`.
    g_sh = g_sh + ((gr_mx.b_sh0 - gr_px.b_sh0) + (gr_my.b_sh1 - gr_py.b_sh1) + (gr_mz.b_sh2 - gr_pz.b_sh2)) * (0.5 * inv_h);

    // 5. Harmonic lapse advection pullback `g_flux_n = -D_c w_fn`.
    let g_flux_n = (planes * vec3<f32>(gr_mx.w_fn - gr_px.w_fn, gr_my.w_fn - gr_py.w_fn, gr_mz.w_fn - gr_pz.w_fn)).sum() * (0.5 * inv_h);
    let g_fn_dot_b = g_flux_n & st.shift;
    g_sh = g_sh + g_flux_n * (g.vol / lap);
    var g_vol_2 = g_fn_dot_b / lap;
    g_lap_extra += -(g.vol / (lap * lap)) * g_fn_dot_b;

    // 6. Harmonic `q_harm = N * vol * g^{ab}` pullback from `(u_f, u_b)`.
    let ux = ((gr_mx.u_f - gr.u_f) + (gr.u_b - gr_px.u_b)) * inv_h;
    let uy = ((gr_my.u_f - gr.u_f) + (gr.u_b - gr_py.u_b)) * inv_h;
    let uz = ((gr_mz.u_f - gr.u_f) + (gr.u_b - gr_pz.u_b)) * inv_h;
    let ux_v = ux & directions;
    let uy_v = uy & directions;
    let uz_v = uz & directions;
    // Note: off-diagonal `Sym3` entries hold `G_{ab} + G_{ba}` directly for `pullback_coframe_geom`.
    let gq_00 = ux_v.x;
    let gq_11 = uy_v.y;
    let gq_22 = uz_v.z;
    let gq_01_sum = ux_v.y + uy_v.x;
    let gq_02_sum = ux_v.z + uz_v.x;
    let gq_12_sum = uy_v.z + uz_v.y;
    let tr_gq_ginv = gq_00 * g.g_inv.d00 + gq_11 * g.g_inv.d11 + gq_22 * g.g_inv.d22
                   + gq_01_sum * g.g_inv.o01 + gq_02_sum * g.g_inv.o02 + gq_12_sum * g.g_inv.o12;
    g_lap_extra += g.vol * tr_gq_ginv;
    g_vol_2 += lap * tr_gq_ginv;
    let nv = lap * g.vol;
    var g_ginv_2 = Sym3(
        nv * gq_00, nv * gq_11, nv * gq_22,
        nv * gq_01_sum, nv * gq_02_sum, nv * gq_12_sum,
    );

    // 7. Gather the 8 touching Kuhn cubes (`cube = site - corner_offset`).
    let i_m110 = site_idx(ix - 1, iy - 1, iz, n);
    let i_m101 = site_idx(ix - 1, iy, iz - 1, n);
    let i_m011 = site_idx(ix, iy - 1, iz - 1, n);
    let i_m111 = site_idx(ix - 1, iy - 1, iz - 1, n);

    let k0 = kuhn_in[idx];
    let k1 = kuhn_in[i_mx];
    let k2 = kuhn_in[i_my];
    let k3 = kuhn_in[i_mz];
    let k4 = kuhn_in[i_m110];
    let k5 = kuhn_in[i_m101];
    let k6 = kuhn_in[i_m011];
    let k7 = kuhn_in[i_m111];

    let v_avg = 0.125 * (k0.v_cube + k1.v_cube + k2.v_cube + k3.v_cube
                       + k4.v_cube + k5.v_cube + k6.v_cube + k7.v_cube);
    g_lap_extra += g.vol * v_avg;
    g_vol_2 += lap * v_avg;

    let gc_d_avg = ((k0.gc_diag + k1.gc_diag + k2.gc_diag + k3.gc_diag
                   + k4.gc_diag + k5.gc_diag + k6.gc_diag + k7.gc_diag) * 0.125) & directions;
    let gc_o_avg = ((k0.gc_off + k1.gc_off + k2.gc_off + k3.gc_off
                   + k4.gc_off + k5.gc_off + k6.gc_off + k7.gc_off) * 0.125) & directions;
    g_ginv_2.d00 += gc_d_avg.x; g_ginv_2.d11 += gc_d_avg.y; g_ginv_2.d22 += gc_d_avg.z;
    g_ginv_2.o01 += gc_o_avg.x; g_ginv_2.o02 += gc_o_avg.y; g_ginv_2.o12 += gc_o_avg.z;

    let gs_pb2 = pullback_coframe_geom(g, g_vol_2, g_ginv_2, zero_dir, zero_dir, zero_dir);
    gs0 = gs0 + gs_pb2[0];
    gs1 = gs1 + gs_pb2[1];
    gs2 = gs2 + gs_pb2[2];
    g_lap += select(0.0, g_lap_extra, lap_in_range);

    // 8. Chiral gradient: 8 touching Kuhn corners + 6 touching chiral edge currents `L_f, L_b`.
    var g_uhat = k0.g[0] + k1.g[1] + k2.g[2] + k3.g[3] + k4.g[4] + k5.g[5] + k6.g[6] + k7.g[7];

    let u0 = unit_chiral(st.chiral);
    g_uhat = g_uhat + edge_current_vjp_u0(u0, unit_chiral(st_px.chiral), (gr.gl0 + gr_px.gl0) * 0.5, inv_h);
    g_uhat = g_uhat + edge_current_vjp_u1(unit_chiral(st_mx.chiral), u0, (gr_mx.gl0 + gr.gl0) * 0.5, inv_h);
    g_uhat = g_uhat + edge_current_vjp_u0(u0, unit_chiral(st_py.chiral), (gr.gl1 + gr_py.gl1) * 0.5, inv_h);
    g_uhat = g_uhat + edge_current_vjp_u1(unit_chiral(st_my.chiral), u0, (gr_my.gl1 + gr.gl1) * 0.5, inv_h);
    g_uhat = g_uhat + edge_current_vjp_u0(u0, unit_chiral(st_pz.chiral), (gr.gl2 + gr_pz.gl2) * 0.5, inv_h);
    g_uhat = g_uhat + edge_current_vjp_u1(unit_chiral(st_mz.chiral), u0, (gr_mz.gl2 + gr.gl2) * 0.5, inv_h);

    let u_len_raw = st.chiral.norm();
    let u_len = clamp(u_len_raw, 1e-5, 1e5);
    let g_u_from_hat = select(
        g_uhat / u_len,
        (g_uhat - u0 * g_uhat.scalar_product(u0.reverse())) / u_len,
        u_len_raw > 1e-5 && u_len_raw < 1e5,
    );
    let g_chiral = gr.g_chiral_raw + g_u_from_hat;

    // Symmetrize coframe and momentum gradients (exact transpose of `sym_coframe_cols` / `sym_momentum_cols`).
    let gp_sym = sym_coframe_cols(gr.gp0, gr.gp1, gr.gp2);
    let gs_sym = sym_momentum_cols(gs0, gs1, gs2);

    // Symplectic Hamiltonian rates `dq/dt = +dH/dp`, `dp/dt = -dH/dq`.
    var ds0 = gp_sym[0]; var ds1 = gp_sym[1]; var ds2 = gp_sym[2];
    var dp0 = -gs_sym[0]; var dp1 = -gs_sym[1]; var dp2 = -gs_sym[2];
    var d_lap = gr.g_pi_lapse;
    var d_pi_lap = -g_lap - kappa_gh * st.pi_lapse;
    var d_sh = gr.g_pi_shift;
    var d_pi_sh = -g_sh - st.pi_shift * kappa_gh;
    var d_ch = gr.g_pi_chiral;
    var d_pi_ch = -g_chiral - st.pi_chiral * gamma_chiral;

    if (use_sponge != 0u) {
        let sp = sponge[idx];
        let sig_grav = sp.x;
        let sig_chiral = sp.w;
        if (sig_grav > 0.0) {
            let psi_ref = sp.y;
            let n_ref = sp.z;
            ds0 = ds0 - (st.s0 - dx * psi_ref) * sig_grav;
            ds1 = ds1 - (st.s1 - dy * psi_ref) * sig_grav;
            ds2 = ds2 - (st.s2 - dz * psi_ref) * sig_grav;
            dp0 = dp0 - st.p0 * sig_grav;
            dp1 = dp1 - st.p1 * sig_grav;
            dp2 = dp2 - st.p2 * sig_grav;
            d_lap -= sig_grav * (st.lapse - n_ref);
            d_pi_lap -= sig_grav * st.pi_lapse;
            d_sh = d_sh - st.shift * sig_grav;
            d_pi_sh = d_pi_sh - st.pi_shift * sig_grav;
        }
        if (sig_chiral > 0.0) {
            d_ch = d_ch - (st.chiral - one_chiral) * sig_chiral;
            d_pi_ch = d_pi_ch - st.pi_chiral * sig_chiral;
        }
    }

    if (write_rate_only != 0u) {
        state_out[idx] = SiteState(
            ds0, ds1, ds2, dp0, dp1, dp2,
            d_lap, d_pi_lap, d_sh, d_pi_sh, d_ch, d_pi_ch,
        );
        return;
    }

    let b = state_base[idx];
    state_out[idx] = SiteState(
        b.s0 + ds0 * half_dt,
        b.s1 + ds1 * half_dt,
        b.s2 + ds2 * half_dt,
        b.p0 + dp0 * half_dt,
        b.p1 + dp1 * half_dt,
        b.p2 + dp2 * half_dt,
        b.lapse + d_lap * half_dt,
        b.pi_lapse + d_pi_lap * half_dt,
        b.shift + d_sh * half_dt,
        b.pi_shift + d_pi_sh * half_dt,
        b.chiral + d_ch * half_dt,
        b.pi_chiral + d_pi_ch * half_dt,
    );
}
"""


# --- Reflect pass: `state_raw = 2 * state_mid - state_base` (4 bindings) ---------------
REFLECT_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<storage, read> state_base: array<SiteState>;
var<storage, read> state_mid: array<SiteState>;
var<storage, read_write> state_raw: array<SiteState>;

@compute @workgroup_size(32, 2, 1)
fn reflect_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let idx = site_idx(i32(gid.z), i32(gid.y), i32(gid.x), n);
    let b = state_base[idx];
    let m = state_mid[idx];
    state_raw[idx] = m * 2.0 - b;
}
"""


# --- Finish pass: 6th-order Kreiss–Oliger filter + exact S^3 manifold projection (3 bindings) ---
FINISH_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<uniform> ko_coeff: f32;
var<uniform> ko_chiral_coeff: f32;
var<storage, read> state_raw: array<SiteState>;
var<storage, read_write> state_next: array<SiteState>;

@compute @workgroup_size(32, 2, 1)
fn finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let idx = site_idx(ix, iy, iz, n);
    var st = state_raw[idx];

    if ((ko_coeff > 0.0 || ko_chiral_coeff > 0.0) && n >= 7) {
        let px1 = state_raw[site_idx(ix + 1, iy, iz, n)] + state_raw[site_idx(ix - 1, iy, iz, n)];
        let px2 = state_raw[site_idx(ix + 2, iy, iz, n)] + state_raw[site_idx(ix - 2, iy, iz, n)];
        let px3 = state_raw[site_idx(ix + 3, iy, iz, n)] + state_raw[site_idx(ix - 3, iy, iz, n)];
        let py1 = state_raw[site_idx(ix, iy + 1, iz, n)] + state_raw[site_idx(ix, iy - 1, iz, n)];
        let py2 = state_raw[site_idx(ix, iy + 2, iz, n)] + state_raw[site_idx(ix, iy - 2, iz, n)];
        let py3 = state_raw[site_idx(ix, iy + 3, iz, n)] + state_raw[site_idx(ix, iy - 3, iz, n)];
        let pz1 = state_raw[site_idx(ix, iy, iz + 1, n)] + state_raw[site_idx(ix, iy, iz - 1, n)];
        let pz2 = state_raw[site_idx(ix, iy, iz + 2, n)] + state_raw[site_idx(ix, iy, iz - 2, n)];
        let pz3 = state_raw[site_idx(ix, iy, iz + 3, n)] + state_raw[site_idx(ix, iy, iz - 3, n)];
        let p1 = px1 + py1 + pz1;
        let p2 = px2 + py2 + pz2;
        let p3 = px3 + py3 + pz3;
        let ko = st * 60.0 - p1 * 15.0 + p2 * 6.0 - p3;
        if (ko_coeff > 0.0) {
            st.s0 = st.s0 - ko.s0 * ko_coeff;
            st.s1 = st.s1 - ko.s1 * ko_coeff;
            st.s2 = st.s2 - ko.s2 * ko_coeff;
            st.p0 = st.p0 - ko.p0 * ko_coeff;
            st.p1 = st.p1 - ko.p1 * ko_coeff;
            st.p2 = st.p2 - ko.p2 * ko_coeff;
            st.lapse -= ko.lapse * ko_coeff;
            st.pi_lapse -= ko.pi_lapse * ko_coeff;
            st.shift = st.shift - ko.shift * ko_coeff;
            st.pi_shift = st.pi_shift - ko.pi_shift * ko_coeff;
        }
        if (ko_chiral_coeff > 0.0) {
            st.chiral = st.chiral - ko.chiral * ko_chiral_coeff;
            st.pi_chiral = st.pi_chiral - ko.pi_chiral * ko_chiral_coeff;
        }
    }

    // Exact projection onto `|U| == 1` (`S^3`) and cotangent space `<pi_U * ~U>_0 == 0`.
    let u_unit = unit_chiral(st.chiral);
    let pi_tan = (st.pi_chiral * u_unit.reverse()).cast(Rate) * u_unit;
    st.chiral = u_unit;
    st.pi_chiral = pi_tan;
    state_next[idx] = st;
}
"""


# --- GPU Render-Prep & Topological Baryon Density + Optical Metric Pass (6 bindings) ---
PREP_RENDER_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<uniform> inv_vol_cell: f32;
var<storage, read> state_in: array<SiteState>;
var<storage, read_write> cube_baryon: array<f32>;
var<storage, read_write> opt_diag: array<vec4<f32>>;
var<storage, read_write> opt_off: array<vec4<f32>>;

fn tet_charge(a: Chiral, b: Chiral, c: Chiral, d: Chiral, sgn: f32) -> f32 {
    let b1 = (a.reverse() * b).cast(Rate);
    let b2 = (a.reverse() * c).cast(Rate);
    let b3 = (a.reverse() * d).cast(Rate);
    let det4 = (sgn / 6.0) * (b1 & (b2.commutator(b3)).dual());
    let s_all = (a + b + c + d) * qb_tet;
    let j0 = clamp((s_all + a * qdiff_tet).symmetric_reverse_product(), 1e-4, 10.0);
    let j1 = clamp((s_all + b * qdiff_tet).symmetric_reverse_product(), 1e-4, 10.0);
    let j2 = clamp((s_all + c * qdiff_tet).symmetric_reverse_product(), 1e-4, 10.0);
    let j3 = clamp((s_all + d * qdiff_tet).symmetric_reverse_product(), 1e-4, 10.0);
    let jac = 0.25 * (1.0 / (j0 * j0) + 1.0 / (j1 * j1) + 1.0 / (j2 * j2) + 1.0 / (j3 * j3));
    return det4 * jac;
}

@compute @workgroup_size(32, 2, 1)
fn prep_cubes(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let idx = site_idx(ix, iy, iz, n);
    let st = state_in[idx];
    let g = coframe_geom(st);
    let lap = clamp(st.lapse, 1e-6, 1e6);
    let n2 = lap * lap;
    let pi_mag = sqrt(max(st.pi_chiral.symmetric_reverse_product(), 0.0));
    opt_diag[idx] = vec4<f32>(n2 * g.g_inv.d00, n2 * g.g_inv.d11, n2 * g.g_inv.d22, lap);
    opt_off[idx] = vec4<f32>(n2 * g.g_inv.o01, n2 * g.g_inv.o02, n2 * g.g_inv.o12, pi_mag);

    let u000 = unit_chiral(st.chiral);
    let u100 = unit_chiral(state_in[site_idx(ix + 1, iy, iz, n)].chiral);
    let u010 = unit_chiral(state_in[site_idx(ix, iy + 1, iz, n)].chiral);
    let u001 = unit_chiral(state_in[site_idx(ix, iy, iz + 1, n)].chiral);
    let u110 = unit_chiral(state_in[site_idx(ix + 1, iy + 1, iz, n)].chiral);
    let u101 = unit_chiral(state_in[site_idx(ix + 1, iy, iz + 1, n)].chiral);
    let u011 = unit_chiral(state_in[site_idx(ix, iy + 1, iz + 1, n)].chiral);
    let u111 = unit_chiral(state_in[site_idx(ix + 1, iy + 1, iz + 1, n)].chiral);

    let q = tet_charge(u000, u100, u110, u111, 1.0)
          + tet_charge(u000, u100, u101, u111, -1.0)
          + tet_charge(u000, u010, u110, u111, -1.0)
          + tet_charge(u000, u010, u011, u111, 1.0)
          + tet_charge(u000, u001, u101, u111, 1.0)
          + tet_charge(u000, u001, u011, u111, -1.0);
    cube_baryon[idx] = q * (inv_2pi2 * inv_vol_cell);
}
"""

PREP_READINGS_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<storage, read> state_in: array<SiteState>;
var<storage, read> cube_baryon: array<f32>;
var<storage, read_write> readings: array<vec4<f32>>;

@compute @workgroup_size(32, 2, 1)
fn prep_readings(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let idx = site_idx(ix, iy, iz, n);
    let b_dens = 0.125 * (
        cube_baryon[idx]
        + cube_baryon[site_idx(ix - 1, iy, iz, n)]
        + cube_baryon[site_idx(ix, iy - 1, iz, n)]
        + cube_baryon[site_idx(ix, iy, iz - 1, n)]
        + cube_baryon[site_idx(ix - 1, iy - 1, iz, n)]
        + cube_baryon[site_idx(ix - 1, iy, iz - 1, n)]
        + cube_baryon[site_idx(ix, iy - 1, iz - 1, n)]
        + cube_baryon[site_idx(ix - 1, iy - 1, iz - 1, n)]
    );
    let u = unit_chiral(state_in[idx].chiral);
    let p_de = rde.reverse().scalar_product(u);
    let p_ea = rea.reverse().scalar_product(u);
    let p_ad = rad.reverse().scalar_product(u);
    readings[idx] = vec4<f32>(b_dens, p_de, p_ea, p_ad);
}
"""


# --- Equatorial midplane (`z = L/2`) 3+1D transverse-traceless strain `h_tt` (4 bindings) ---
EQ_SLICE_WGSL = SHARED_WGSL + """
var<uniform> grid_n: u32;
var<storage, read> state_in: array<SiteState>;
var<storage, read> readings: array<vec4<f32>>;
var<storage, read_write> eq_slice: array<vec4<f32>>;

fn site_htt(st: SiteState, ix: i32, iy: i32, n: i32) -> vec3<f32> {
    let g = coframe_geom(st);
    let lap = clamp(st.lapse, 1e-6, 1e6);
    let g_xx = g.s0.dual_inverse() & g.s0;
    let g_yy = g.s1.dual_inverse() & g.s1;
    let g_xy = g.s0.dual_inverse() & g.s1;
    let g_zz = max(g.s2.dual_inverse() & g.s2, 1e-6);

    let pc = sym_momentum_cols(st.p0, st.p1, st.p2);
    let m00 = pc[0] & g.s0;
    let m11 = pc[1] & g.s1;
    let m22 = pc[2] & g.s2;
    let m01 = 0.5 * ((pc[0] & g.s1) + (pc[1] & g.s0));
    let m02 = 0.5 * ((pc[0] & g.s2) + (pc[2] & g.s0));
    let m12 = 0.5 * ((pc[1] & g.s2) + (pc[2] & g.s1));
    let sd = lap * st.pi_lapse;
    let mt00 = m00 + sd; let mt11 = m11 + sd; let mt22 = m22 + sd;
    let tr_mt = mt00 + mt11 + mt22;
    let l_iv = lap * g.inv_vol;
    let k00 = l_iv * (mt00 - 0.5 * tr_mt);
    let k11 = l_iv * (mt11 - 0.5 * tr_mt);
    let k22 = l_iv * (mt22 - 0.5 * tr_mt);
    let k01 = l_iv * m01;
    let k02 = l_iv * m02;
    let k12 = l_iv * m12;
    let ds0 = g.s0 * k00 + g.s1 * k01 + g.s2 * k02;
    let ds1 = g.s0 * k01 + g.s1 * k11 + g.s2 * k12;
    let ds2 = g.s0 * k02 + g.s1 * k12 + g.s2 * k22;
    let dg_xx = g.s0.dual_inverse() & ds0;
    let dg_yy = g.s1.dual_inverse() & ds1;
    let dg_xy = 0.5 * ((g.s0.dual_inverse() & ds1) + (g.s1.dual_inverse() & ds0));
    let dg_zz = g.s2.dual_inverse() & ds2;

    let rx = (f32(ix) + 0.5) - 0.5 * f32(n);
    let ry = (f32(iy) + 0.5) - 0.5 * f32(n);
    let r2 = rx * rx + ry * ry;
    let inv_r2 = 1.0 / max(r2, 1e-4);
    let c2_r = rx * rx * inv_r2;
    let s2_r = ry * ry * inv_r2;
    let cs_r = rx * ry * inv_r2;
    let w_r = r2 / (r2 + 4.0);
    let g_phi = max(w_r * (s2_r * g_xx - 2.0 * cs_r * g_xy + c2_r * g_yy) + (1.0 - w_r) * 0.5 * (g_xx + g_yy), 1e-6);
    let dg_phi = w_r * (s2_r * dg_xx - 2.0 * cs_r * dg_xy + c2_r * dg_yy) + (1.0 - w_r) * 0.5 * (dg_xx + dg_yy);
    let k_tt = dg_phi / g_phi - dg_zz / g_zz;
    return vec3<f32>(0.5 * log(g_phi / g_zz), lap, k_tt);
}

@compute @workgroup_size(8, 8, 1)
fn read_eq_slice(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n) { return; }
    let n = i32(grid_n);
    let ix = i32(gid.y);
    let iy = i32(gid.x);
    let iz0 = max(n / 2 - 1, 0);
    let iz1 = min(n / 2, n - 1);
    let i0 = site_idx(ix, iy, iz0, n);
    let i1 = site_idx(ix, iy, iz1, n);
    let h0 = site_htt(state_in[i0], ix, iy, n);
    let h1 = site_htt(state_in[i1], ix, iy, n);
    let b_eq = 0.5 * (readings[i0].x + readings[i1].x);
    eq_slice[u32(ix * n + iy)] = vec4<f32>(0.5 * (h0.x + h1.x), 0.5 * (h0.y + h1.y), b_eq, 0.5 * (h0.z + h1.z));
}
"""


# --- One-way inner-to-outer vacuum wave-box injection (`inner n_in^3 -> outer n_out^3`) ---
INJECT_OUTER_WGSL = SHARED_WGSL + """
var<uniform> inner_n: u32;
var<uniform> outer_n: u32;
var<uniform> scale_ratio: u32;
var<uniform> h_outer: f32;
var<uniform> r_core: f32;
var<uniform> r_hand: f32;
var<uniform> relax: f32;
var<storage, read> inner_state: array<SiteState>;
var<storage, read_write> outer_state: array<SiteState>;

@compute @workgroup_size(8, 4, 2)
fn inject_outer(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= outer_n || gid.y >= outer_n || gid.z >= outer_n) { return; }
    let no = i32(outer_n);
    let ni = i32(inner_n);
    let sr = i32(scale_ratio);
    let ix_o = i32(gid.z);
    let iy_o = i32(gid.y);
    let iz_o = i32(gid.x);

    let half_o = 0.5 * f32(no);
    let rx = ((f32(ix_o) + 0.5) - half_o) * h_outer;
    let ry = ((f32(iy_o) + 0.5) - half_o) * h_outer;
    let rz = ((f32(iz_o) + 0.5) - half_o) * h_outer;
    let r = sqrt(rx * rx + ry * ry + rz * rz);
    if (r >= r_hand) { return; }

    let w = relax * (1.0 - smoothstep(r_core, r_hand, r));
    if (w <= 1e-6) { return; }

    let bx = ni / 2 + (ix_o - no / 2) * sr;
    let by = ni / 2 + (iy_o - no / 2) * sr;
    let bz = ni / 2 + (iz_o - no / 2) * sr;
    if (bx < 0 || by < 0 || bz < 0 || bx + sr > ni || by + sr > ni || bz + sr > ni) { return; }

    var s0 = zero_dir; var s1 = zero_dir; var s2 = zero_dir;
    var p0 = zero_pln; var p1 = zero_pln; var p2 = zero_pln;
    var lap = 0.0; var pi_lap = 0.0;
    var sh = zero_dir; var pi_sh = zero_pln;
    for (var dx_i = 0; dx_i < sr; dx_i++) {
        for (var dy_i = 0; dy_i < sr; dy_i++) {
            for (var dz_i = 0; dz_i < sr; dz_i++) {
                let si = inner_state[site_idx(bx + dx_i, by + dy_i, bz + dz_i, ni)];
                s0 = s0 + si.s0; s1 = s1 + si.s1; s2 = s2 + si.s2;
                p0 = p0 + si.p0; p1 = p1 + si.p1; p2 = p2 + si.p2;
                lap += si.lapse; pi_lap += si.pi_lapse;
                sh = sh + si.shift; pi_sh = pi_sh + si.pi_shift;
            }
        }
    }
    let inv_cnt = 1.0 / f32(sr * sr * sr);
    let idx_o = site_idx(ix_o, iy_o, iz_o, no);
    let cur = outer_state[idx_o];
    let wc = 1.0 - w;
    let wi = w * inv_cnt;
    outer_state[idx_o] = SiteState(
        cur.s0 * wc + s0 * wi,
        cur.s1 * wc + s1 * wi,
        cur.s2 * wc + s2 * wi,
        cur.p0 * wc + p0 * wi,
        cur.p1 * wc + p1 * wi,
        cur.p2 * wc + p2 * wi,
        cur.lapse * wc + lap * wi,
        cur.pi_lapse * wc + pi_lap * wi,
        cur.shift * wc + sh * wi,
        cur.pi_shift * wc + pi_sh * wi,
        cur.chiral,
        cur.pi_chiral,
    );
}
"""


# --- Outer-to-inner rim gravity synchronization (`outer n_out^3 -> inner n_in^3` for `r >= r_rim_in`) ---
SYNC_INNER_RIM_WGSL = SHARED_WGSL + """
var<uniform> inner_n: u32;
var<uniform> outer_n: u32;
var<uniform> h_inner: f32;
var<uniform> h_outer: f32;
var<uniform> r_rim_in: f32;
var<uniform> r_rim_out: f32;
var<uniform> relax: f32;
var<storage, read> outer_state: array<SiteState>;
var<storage, read_write> inner_state: array<SiteState>;

fn lerp_site_grav(a: SiteState, b: SiteState, t: f32) -> SiteState {
    let u = 1.0 - t;
    return SiteState(
        a.s0 * u + b.s0 * t, a.s1 * u + b.s1 * t, a.s2 * u + b.s2 * t,
        a.p0 * u + b.p0 * t, a.p1 * u + b.p1 * t, a.p2 * u + b.p2 * t,
        a.lapse * u + b.lapse * t, a.pi_lapse * u + b.pi_lapse * t,
        a.shift * u + b.shift * t, a.pi_shift * u + b.pi_shift * t,
        a.chiral, a.pi_chiral,
    );
}

@compute @workgroup_size(8, 4, 2)
fn sync_inner_rim(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= inner_n || gid.y >= inner_n || gid.z >= inner_n) { return; }
    let ni = i32(inner_n);
    let no = i32(outer_n);
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);

    let half_i = 0.5 * f32(ni);
    let rx = ((f32(ix) + 0.5) - half_i) * h_inner;
    let ry = ((f32(iy) + 0.5) - half_i) * h_inner;
    let rz = ((f32(iz) + 0.5) - half_i) * h_inner;
    let r = sqrt(rx * rx + ry * ry + rz * rz);
    if (r <= r_rim_in) { return; }

    let w = relax * smoothstep(r_rim_in, r_rim_out, r);
    if (w <= 1e-6) { return; }

    let half_o = 0.5 * f32(no);
    let fx = rx / h_outer + half_o - 0.5;
    let fy = ry / h_outer + half_o - 0.5;
    let fz = rz / h_outer + half_o - 0.5;
    let x0 = i32(floor(fx)); let y0 = i32(floor(fy)); let z0 = i32(floor(fz));
    let tx = fx - floor(fx); let ty = fy - floor(fy); let tz = fz - floor(fz);

    let c000 = outer_state[site_idx(x0, y0, z0, no)];
    let c100 = outer_state[site_idx(x0 + 1, y0, z0, no)];
    let c010 = outer_state[site_idx(x0, y0 + 1, z0, no)];
    let c110 = outer_state[site_idx(x0 + 1, y0 + 1, z0, no)];
    let c001 = outer_state[site_idx(x0, y0, z0 + 1, no)];
    let c101 = outer_state[site_idx(x0 + 1, y0, z0 + 1, no)];
    let c011 = outer_state[site_idx(x0, y0 + 1, z0 + 1, no)];
    let c111 = outer_state[site_idx(x0 + 1, y0 + 1, z0 + 1, no)];

    let c00 = lerp_site_grav(c000, c100, tx);
    let c10 = lerp_site_grav(c010, c110, tx);
    let c01 = lerp_site_grav(c001, c101, tx);
    let c11 = lerp_site_grav(c011, c111, tx);
    let c0 = lerp_site_grav(c00, c10, ty);
    let c1 = lerp_site_grav(c01, c11, ty);
    let interp = lerp_site_grav(c0, c1, tz);

    let idx_i = site_idx(ix, iy, iz, ni);
    inner_state[idx_i] = lerp_site_grav(inner_state[idx_i], interp, w);
}
"""


# --- 64-lane GPU Diagnostic Reduction (total B, min lapse, max baryon, centroid & quadrupole) ---
REDUCE_STATS_WGSL = """
var<uniform> grid_n: u32;
var<uniform> h: f32;
var<uniform> box_len: f32;
var<uniform> b_thresh: f32;
var<storage, read> readings: array<vec4<f32>>;
var<storage, read> opt_diag: array<vec4<f32>>;
var<storage, read_write> buckets: array<vec4<f32>>;

@compute @workgroup_size(64)
fn reduce_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = gid.x;
    if (lane >= 64u) { return; }
    let n = grid_n;
    let total = n * n * n;
    let half_l = 0.5 * box_len;
    var b_sum = 0.0;
    var b_abs_sum = 0.0;
    var b_max = 0.0;
    var n_min = 1e6;
    var w_sum = 0.0;
    var wx = 0.0;
    var wy = 0.0;
    var wxx = 0.0;
    var wyy = 0.0;
    var wxy = 0.0;
    for (var idx = lane; idx < total; idx += 64u) {
        let r = readings[idx];
        let b = r.x;
        let b_abs = abs(b);
        let lap = opt_diag[idx].w;
        b_sum += b;
        b_abs_sum += b_abs;
        b_max = max(b_max, b_abs);
        n_min = min(n_min, lap);
        let bh = max(b_abs - b_thresh, 0.0);
        if (bh > 0.0) {
            let iz = idx % n;
            let tmp = idx / n;
            let iy = tmp % n;
            let ix = tmp / n;
            let x = (f32(ix) + 0.5) * h - half_l;
            let y = (f32(iy) + 0.5) * h - half_l;
            w_sum += bh;
            wx += bh * x;
            wy += bh * y;
            wxx += bh * x * x;
            wyy += bh * y * y;
            wxy += bh * x * y;
        }
    }
    let vol_cell = h * h * h;
    buckets[lane * 3u + 0u] = vec4<f32>(b_sum * vol_cell, b_max, n_min, w_sum);
    buckets[lane * 3u + 1u] = vec4<f32>(wx, wy, wxx, wyy);
    buckets[lane * 3u + 2u] = vec4<f32>(wxy, b_abs_sum * vol_cell, 0.0, 0.0);
}
"""


# --- Separable 2x Periodic Catmull–Rom Cubic Upsampler (`n^3 -> (2n)^3`, 3 bindings) ---
UPSAMPLE_AXIS_WGSL = """
var<uniform> in_dims: vec3<u32>;
var<uniform> axis: u32;
var<storage, read> src: array<vec4<f32>>;
var<storage, read_write> dst: array<vec4<f32>>;

fn src_idx(ix: i32, iy: i32, iz: i32) -> u32 {
    let nx = i32(in_dims.x);
    let ny = i32(in_dims.y);
    let nz = i32(in_dims.z);
    let site = vec3<i32>(ix, iy, iz);
    let n = vec3<i32>(nx, ny, nz);
    let w = site - n * vec3<i32>(floor(vec3<f32>(site) / vec3<f32>(n)));
    return u32((w.x * ny + w.y) * nz + w.z);
}

@compute @workgroup_size(32, 2, 1)
fn upsample_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = i32(gid.z);
    let iy = i32(gid.y);
    let iz = i32(gid.x);
    let nx = i32(in_dims.x);
    let ny = i32(in_dims.y);
    let nz = i32(in_dims.z);
    if (ix >= nx || iy >= ny || iz >= nz) { return; }

    var a_m1: vec4<f32>;
    var a_0 = src[src_idx(ix, iy, iz)];
    var a_p1: vec4<f32>;
    var a_p2: vec4<f32>;
    var o0: u32;
    var o1: u32;
    if (axis == 0u) {
        a_m1 = src[src_idx(ix - 1, iy, iz)];
        a_p1 = src[src_idx(ix + 1, iy, iz)];
        a_p2 = src[src_idx(ix + 2, iy, iz)];
        o0 = u32(((2 * ix) * ny + iy) * nz + iz);
        o1 = u32(((2 * ix + 1) * ny + iy) * nz + iz);
    } else if (axis == 1u) {
        a_m1 = src[src_idx(ix, iy - 1, iz)];
        a_p1 = src[src_idx(ix, iy + 1, iz)];
        a_p2 = src[src_idx(ix, iy + 2, iz)];
        let oy = 2 * ny;
        o0 = u32((ix * oy + (2 * iy)) * nz + iz);
        o1 = u32((ix * oy + (2 * iy + 1)) * nz + iz);
    } else {
        a_m1 = src[src_idx(ix, iy, iz - 1)];
        a_p1 = src[src_idx(ix, iy, iz + 1)];
        a_p2 = src[src_idx(ix, iy, iz + 2)];
        let oz = 2 * nz;
        o0 = u32((ix * ny + iy) * oz + (2 * iz));
        o1 = u32((ix * ny + iy) * oz + (2 * iz + 1));
    }
    let mid = 0.5625 * (a_0 + a_p1) - 0.0625 * (a_m1 + a_p2);
    dst[o0] = a_0;
    dst[o1] = mid;
}
"""


# --- The tracer's volumes as 3D textures of half floats (`rgba16float`), which a sampler reads between their sites ---
# A half float keeps eleven bits of a number, too few for a metric whose slopes bend the light, so every number is
# written as two: its `head`, the half float nearest it, and its `tail`, what the head leaves of it. A sampler's
# reading between sites is linear in the texels, so the head's and the tail's readings add up to the reading of the
# number itself, kept to twenty-two bits. A site `(ix, iy, iz)` is the texel `(iz, iy, ix)`: a volume's last axis
# runs along a texture's first.

# A `[nx, ny, nz]` volume of `vec4` sites into its head and tail textures (4 bindings).
SPLIT_VOLUME_WGSL = """
var<uniform> dims: vec3<u32>;
var<storage, read> src: array<vec4<f32>>;
var head: texture_storage_3d<rgba16float, write>;
var tail: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(32, 2, 1)
fn split_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.z >= dims.x || gid.y >= dims.y || gid.x >= dims.z) { return; }
    let value = src[(gid.z * dims.y + gid.y) * dims.z + gid.x];
    let nearest = quantizeToF16(value);
    textureStore(head, vec3<i32>(gid), nearest);
    textureStore(tail, vec3<i32>(gid), value - nearest);
}
"""

# A symmetric map of space, its diagonal entries `diag` and its entries `xy`, `xz`, `yz` in `off`, into three texels:
# the six heads, then the six tails.
STORE_OPTICS_WGSL = """
var packed_a: texture_storage_3d<rgba16float, write>;
var packed_b: texture_storage_3d<rgba16float, write>;
var packed_c: texture_storage_3d<rgba16float, write>;

fn store_optics(texel: vec3<i32>, diag: vec3<f32>, off: vec3<f32>) {
    let head_diag = quantizeToF16(diag);
    let head_off = quantizeToF16(off);
    let tail_diag = diag - head_diag;
    let tail_off = off - head_off;
    textureStore(packed_a, texel, vec4<f32>(head_diag, head_off.x));
    textureStore(packed_b, texel, vec4<f32>(head_off.yz, tail_diag.xy));
    textureStore(packed_c, texel, vec4<f32>(tail_diag.z, tail_off));
}
"""

# The inverse optical metric of `opt_diag` and `opt_off` into its three textures, and the pion field's rate beside
# them, the fourth number of `opt_off`, into one of its own (7 bindings).
OPTICS_VOLUME_WGSL = """
var<uniform> grid_n: u32;
var<storage, read> opt_diag: array<vec4<f32>>;
var<storage, read> opt_off: array<vec4<f32>>;
var pion_rate: texture_storage_3d<rgba16float, write>;
""" + STORE_OPTICS_WGSL + """
@compute @workgroup_size(32, 2, 1)
fn optics_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let site = (gid.z * grid_n + gid.y) * grid_n + gid.x;
    store_optics(vec3<i32>(gid), opt_diag[site].xyz, opt_off[site].xyz);
    textureStore(pion_rate, vec3<i32>(gid), vec4<f32>(opt_off[site].w, 0.0, 0.0, 0.0));
}
"""

# The slope of the inverse optical metric along one axis into three textures: its rise from each site to the next
# site `along` the axis, over the spacing, which belongs midway between the two (7 bindings).
OPTICS_SLOPE_WGSL = """
var<uniform> grid_n: u32;
var<uniform> inv_h: f32;
var<uniform> along: vec3<i32>;
var<storage, read> opt_diag: array<vec4<f32>>;
var<storage, read> opt_off: array<vec4<f32>>;
""" + STORE_OPTICS_WGSL + """
fn site_of(site: vec3<i32>) -> u32 {
    let n = i32(grid_n);
    let w = site - n * vec3<i32>(floor(vec3<f32>(site) / f32(n)));
    return u32((w.x * n + w.y) * n + w.z);
}

@compute @workgroup_size(32, 2, 1)
fn optics_slope(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= grid_n || gid.y >= grid_n || gid.z >= grid_n) { return; }
    let site = vec3<i32>(i32(gid.z), i32(gid.y), i32(gid.x));
    let here = site_of(site);
    let next = site_of(site + along);
    store_optics(
        vec3<i32>(gid), (opt_diag[next].xyz - opt_diag[here].xyz) * inv_h, (opt_off[next].xyz - opt_off[here].xyz) * inv_h);
}
"""


# --- Pure-GA WGSL Curved-Space Null-Geodesic `pion_glass` Ray Tracer (17 bindings) -----
# It reads the volumes from their head and tail textures, through a sampler that repeats them past the box: the
# readings, the inverse optical metric, the metric's slope along each axis, and the pion field's rate.
TRACE_SKYRME_WGSL = """
var readings_head: texture_3d<f32>;
var readings_tail: texture_3d<f32>;
var optics_a: texture_3d<f32>;
var optics_b: texture_3d<f32>;
var optics_c: texture_3d<f32>;
var slope_x_a: texture_3d<f32>;
var slope_x_b: texture_3d<f32>;
var slope_x_c: texture_3d<f32>;
var slope_y_a: texture_3d<f32>;
var slope_y_b: texture_3d<f32>;
var slope_y_c: texture_3d<f32>;
var slope_z_a: texture_3d<f32>;
var slope_z_b: texture_3d<f32>;
var slope_z_c: texture_3d<f32>;
var pion_rate: texture_3d<f32>;
var periodic: sampler;

var<uniform> sites: vec3<u32>;
var<uniform> sites_hi: vec3<u32>;
var<uniform> periods: vec3<f32>;
var<uniform> eye: Direction;
var<uniform> toward: Direction;
var<uniform> across: Direction;
var<uniform> up: Direction;
var<uniform> half_height: f32;
var<uniform> reach: f32;
var<uniform> grain: f32;
var<uniform> n_steps: u32;
var<uniform> slope_step: f32;
var<uniform> line_spacing: vec3<f32>;
var<uniform> r_blend: vec2<f32>;
var<uniform> m_tot: f32;
var<uniform> b_scale: f32;
var<uniform> level: f32;
var<uniform> depth_of_glass: f32;
var<uniform> opacity: f32;
var<uniform> background: vec3<f32>;
var<uniform> line_ink: vec3<f32>;
var<uniform> line_width: f32;
var<uniform> line_strength: f32;
var<uniform> pion_glow: f32;

alias Sample = vec3<f32>;

struct Light {
    colour: vec3<f32>,
    passing: f32,
}

fn near(depth: f32) -> f32 {
    let far = clamp(depth / reach, 0.0, 1.0);
    return 1.0 - far * far;
}

// A place as a volume's texture coordinates: the box is one period along each axis, a site's middle a texel's, and
// the volume's last axis the texture's first.
fn volume_place(place: Direction) -> vec3<f32> {
    return ((planes & place) / periods).zyx;
}

// The readings between the sites of their volume of `sites_hi`, whose site `2 * i` is the middle of the cell `i` of
// the `sites` when it is the Catmull–Rom doubling of them: half a fine site off the coarse volume's texels.
fn trilin_readings(place: Direction) -> vec4<f32> {
    let at = volume_place(place) + (0.5 / vec3<f32>(sites_hi) - 0.5 / vec3<f32>(sites)).zyx;
    return textureSampleLevel(readings_head, periodic, at, 0.0) + textureSampleLevel(readings_tail, periodic, at, 0.0);
}

// The pion field's rate at a place, between the sites of its volume.
fn pion_rate_at(place: Direction) -> f32 {
    return textureSampleLevel(pion_rate, periodic, volume_place(place), 0.0).x;
}

fn sphere_blend(place: Direction) -> vec2<f32> {
    let offset = (planes & place) - 0.5 * periods;
    let r = sqrt(offset.x * offset.x + offset.y * offset.y + offset.z * offset.z + 1e-8);
    let w_in = 1.0 - smoothstep(r_blend.x, r_blend.y, r);
    return vec2<f32>(r, w_in);
}

// A symmetric map of space by its diagonal entries and its entries `xy`, `xz`, `yz`: the inverse optical metric, which
// takes the plane of light's momentum to the direction it moves in, and the metric's slope along an axis.
struct Optics {
    diag: vec3<f32>,
    off: vec3<f32>,
}

// Such a map between the sites of its three textures, at a volume's texture coordinates: its heads and its tails.
fn stored_optics(packed_a: texture_3d<f32>, packed_b: texture_3d<f32>, packed_c: texture_3d<f32>, at: vec3<f32>) -> Optics {
    let a = textureSampleLevel(packed_a, periodic, at, 0.0);
    let b = textureSampleLevel(packed_b, periodic, at, 0.0);
    let c = textureSampleLevel(packed_c, periodic, at, 0.0);
    return Optics(a.xyz + vec3<f32>(b.zw, c.x), vec3<f32>(a.w, b.xy) + c.yzw);
}

// The exterior's metric is `exp(-4 m / r)` of the flat one; this is that factor's share at a distance from the box's
// middle and a weight of the stored volumes there, as `sphere_blend` gives the two.
fn exterior_share(rw: vec2<f32>) -> f32 {
    return (1.0 - rw.y) * exp(-4.0 * m_tot / max(rw.x, 0.5 * r_blend.x));
}

// The inverse optical metric at a place: the stored volumes' inside the blend sphere, the exterior's outside it,
// mixed by the sphere's weight between its two radii.
fn optics_at(place: Direction) -> Optics {
    let rw = sphere_blend(place);
    if (rw.y <= 1e-5) {
        return Optics(vec3<f32>(exterior_share(vec2<f32>(rw.x, 0.0))), vec3<f32>(0.0));
    }
    let stored = stored_optics(optics_a, optics_b, optics_c, volume_place(place));
    return Optics(stored.diag * rw.y + vec3<f32>(exterior_share(rw)), stored.off * rw.y);
}

fn opt_vel(optics: Optics, cov: Plane) -> Direction {
    let c = cov & directions;
    let d = optics.diag;
    let o = optics.off;
    let v = vec3<f32>(
        d.x * c.x + o.x * c.y + o.y * c.z,
        o.x * c.x + d.y * c.y + o.z * c.z,
        o.y * c.x + o.z * c.y + d.z * c.z,
    );
    return (directions * v).sum();
}

fn opt_ham2(optics: Optics, cov: Plane) -> f32 {
    return cov & opt_vel(optics, cov);
}

// The force on light of momentum `cov` at a place: minus the difference of its Hamiltonian
// `opt_ham2(optics_at(place), cov)` between the places `eps` ahead and behind along each axis, over four `eps`,
// with `eps` half the volumes' spacing.
fn opt_force(place: Direction, cov: Plane, eps: f32) -> Plane {
    // Exact analytic Schwarzschild exterior force outside `r_blend.y + eps` (no volume read).
    let offset = (planes & place) - 0.5 * periods;
    let r2 = offset.x * offset.x + offset.y * offset.y + offset.z * offset.z + 1e-8;
    let r = sqrt(r2);
    let c2_norm = cov & cov.dual();
    if (r > r_blend.y + eps) {
        let m_ext = exp(-4.0 * m_tot / r);
        let fac = -2.0 * m_tot * m_ext * c2_norm / (r * r2);
        return (planes * (offset * fac)).sum();
    }
    // The stored metric's difference between those two places is its slope midway, read where the slope's texels
    // sit, half a site back along its axis, times the spacing between them.
    let at = volume_place(place);
    let half_site = 0.5 / vec3<f32>(sites);
    let rises = vec3<f32>(
        opt_ham2(stored_optics(slope_x_a, slope_x_b, slope_x_c, at - vec3<f32>(0.0, 0.0, half_site.x)), cov),
        opt_ham2(stored_optics(slope_y_a, slope_y_b, slope_y_c, at - vec3<f32>(0.0, half_site.y, 0.0)), cov),
        opt_ham2(stored_optics(slope_z_a, slope_z_b, slope_z_c, at - vec3<f32>(half_site.z, 0.0, 0.0)), cov),
    ) * (2.0 * eps);
    let inv2e = 0.25 / eps;
    if (r < r_blend.x - eps) {
        return (planes * (rises * (-inv2e))).sum();
    }
    // Across the blend sphere's shell the stored metric's weight and the exterior's share differ between the two
    // places as well: the stored metric there is taken as its mean `stored` with half its rise to either side.
    let stored = opt_ham2(stored_optics(optics_a, optics_b, optics_c, at), cov);
    let ahead_x = sphere_blend(place + dx * eps);
    let behind_x = sphere_blend(place - dx * eps);
    let ahead_y = sphere_blend(place + dy * eps);
    let behind_y = sphere_blend(place - dy * eps);
    let ahead_z = sphere_blend(place + dz * eps);
    let behind_z = sphere_blend(place - dz * eps);
    let weights = vec3<f32>(ahead_x.y + behind_x.y, ahead_y.y + behind_y.y, ahead_z.y + behind_z.y) * 0.5;
    let weight_rises = vec3<f32>(ahead_x.y - behind_x.y, ahead_y.y - behind_y.y, ahead_z.y - behind_z.y);
    let exterior_rises = vec3<f32>(
        exterior_share(ahead_x) - exterior_share(behind_x),
        exterior_share(ahead_y) - exterior_share(behind_y),
        exterior_share(ahead_z) - exterior_share(behind_z),
    );
    return (planes * ((weights * rises + weight_rises * stored + exterior_rises * c2_norm) * (-inv2e))).sum();
}

fn relief_slope(place: Direction, eps: f32) -> Plane {
    let ex = dx * eps;
    let ey = dy * eps;
    let ez = dz * eps;
    let rise = vec3<f32>(
        abs(trilin_readings(place + ex).x) - abs(trilin_readings(place - ex).x),
        abs(trilin_readings(place + ey).x) - abs(trilin_readings(place - ey).x),
        abs(trilin_readings(place + ez).x) - abs(trilin_readings(place - ez).x),
    );
    return (planes * rise).sum();
}

fn pion_colour(pv: vec3<f32>) -> vec3<f32> {
    let plen = max(sqrt(pv.x * pv.x + pv.y * pv.y + pv.z * pv.z), 1e-6);
    let u = pv / plen;
    let around = 1.0 / max(sqrt(max(1.0 - u.z * u.z, 0.0)), 0.14);
    let w = clamp(vec3<f32>(
        u.x * around,
        (-0.5 * u.x + 0.8660254 * u.y) * around,
        (-0.5 * u.x - 0.8660254 * u.y) * around,
    ), vec3<f32>(-1.0), vec3<f32>(1.0));
    let wheel = pow(max(vec3<f32>(0.5) + 0.5 * w, vec3<f32>(1e-6)), vec3<f32>(0.80));
    let pole = select(vec3<f32>(1.00, 0.34, 0.20), vec3<f32>(0.36, 0.94, 1.00), u.z >= 0.0);
    let w_pole = pow(abs(u.z), 1.25) * 0.72;
    return mix(wheel, pole, w_pole);
}

fn cross_web(light_in: Light, p0: vec2<f32>, dp: vec2<f32>, sp: vec2<f32>, depth: f32, seg_len: f32) -> Light {
    if (line_strength <= 0.0) { return light_in; }
    let run2 = dot(dp, dp);
    if (run2 < 1e-10) { return light_in; }
    let p_mid = p0 + 0.5 * dp;
    let grid_pt = round(p_mid / sp) * sp;
    let to_g = grid_pt - p0;
    let t_star = dot(to_g, dp) / run2;
    if (t_star < 0.0 || t_star >= 1.0) { return light_in; }
    let away = length(to_g - t_star * dp);
    let d_hit = depth + t_star * seg_len;
    if (d_hit <= 1e-4 || d_hit >= reach) { return light_in; }
    let half = 0.5 * line_width * d_hit * grain;
    let cover = line_strength * near(d_hit) * (1.0 - smoothstep(0.5 * half, 1.5 * half, away));
    if (cover <= 0.0) { return light_in; }
    return Light(light_in.colour + light_in.passing * cover * line_ink, light_in.passing * (1.0 - cover));
}

fn sky_backdrop(ray_dir: Direction) -> vec3<f32> {
    let d = planes & ray_dir;
    let lon = atan2(d.y, d.x);
    let lat = asin(clamp(d.z, -1.0, 1.0));
    let cuv = vec2<f32>(lon, lat) * 20.0;
    let cid = floor(cuv);
    let cf = fract(cuv) - vec2<f32>(0.5, 0.5);
    let h1 = fract(sin(dot(cid, vec2<f32>(127.1, 311.7))) * 43758.5453);
    let h2 = fract(sin(dot(cid, vec2<f32>(269.5, 183.3))) * 43758.5453);
    let h3 = fract(sin(dot(cid, vec2<f32>(419.2, 73.1))) * 43758.5453);
    let s_pos = (vec2<f32>(h1, h2) - vec2<f32>(0.5, 0.5)) * 0.64;
    let s_d = length(cf - s_pos);
    let star_b = select(0.0, (1.0 - smoothstep(0.018, 0.078, s_d)) * (0.35 + 0.85 * h1 * h1), h2 > 0.58);
    let star_tint = mix(vec3<f32>(0.82, 0.90, 1.00), vec3<f32>(1.00, 0.92, 0.80), h3);
    return background + star_b * star_tint;
}

fn sample(pixel: vec2<f32>) -> Sample {
    let aim = screen(pixel) * half_height;
    let shares = vec3<f32>(1.0, aim) / sqrt(1.0 + dot(aim, aim));
    let dir0 = toward * shares.x + across * shares.y + up * shares.z;
    let lamp = (up * 0.62 - across * 0.52 - toward * 0.58) / lamp_reach;

    var place = eye;
    var last_dir = dir0;
    let cov0 = dir0.dual_inverse();
    // The metric where the light is, read once a step: it ends the step that arrives and begins the one that leaves.
    var optics = optics_at(place);
    var cov = cov0 / sqrt(max(opt_ham2(optics, cov0), 1e-5));

    let ds = reach / f32(n_steps);
    let grad_eps = 0.5 * slope_step;
    var depth = 0.0;
    var light = Light(vec3<f32>(0.0), 1.0);
    let spec_white = vec3<f32>(0.96, 0.98, 1.00);
    var f0 = opt_force(place, cov, grad_eps);

    for (var step = 0u; step < n_steps; step++) {
        let k_half = cov + f0 * (0.5 * ds);
        let v_mid = opt_vel(optics, k_half);
        let v_len = sqrt(max(abs(v_mid.dual_inverse() & v_mid), 1e-10));
        let ray_dir = v_mid / v_len;
        last_dir = ray_dir;
        let step_pt = ray_dir * ds;
        let next_place = place + step_pt;
        let f1 = opt_force(next_place, k_half, grad_eps);
        let k_raw = k_half + f1 * (0.5 * ds);
        optics = optics_at(next_place);
        let inv_h2 = 1.0 / max(opt_ham2(optics, k_raw), 1e-5);
        cov = k_raw * sqrt(inv_h2);
        // Reuse quadratic-homogeneous force evaluation across steps (`opt_force(x, s * k) == s^2 * opt_force(x, k)`).
        f0 = f1 * inv_h2;

        let p0_3 = planes & place;
        let dp_3 = planes & step_pt;
        light = cross_web(light, p0_3.yz, dp_3.yz, line_spacing.yz, depth, ds);
        light = cross_web(light, p0_3.zx, dp_3.zx, line_spacing.zx, depth, ds);
        light = cross_web(light, p0_3.xy, dp_3.xy, line_spacing.xy, depth, ds);

        let mid_place = place + step_pt * 0.5;
        let mid_depth = depth + 0.5 * ds;
        let rw = sphere_blend(mid_place);
        if (rw.y > 1e-4) {
            let rd = trilin_readings(mid_place);
            let height = rw.y * abs(rd.x) / max(b_scale, 1e-6);
            let excess = max(height - level, 0.0) / max(depth_of_glass, 1e-5);
            if (excess > 1e-4) {
                let slope = relief_slope(mid_place, 1.15 * slope_step);
                let steepest = max(slope.norm(), 1e-6);
                let to_lamp = (slope & lamp) / steepest;
                let to_ray = (slope & ray_dir) / steepest;
                let mirrored = sqrt(max(2.0 - 2.0 * (lamp.dual_inverse() & ray_dir), 1e-6));
                let surf_x = 0.5 - 0.5 * to_lamp;
                let surf_y = abs(to_ray);
                let surf_z = max((to_ray - to_lamp) / mirrored, 0.0);

                let tint = pion_colour(rd.yzw);
                let rim_f = pow(max(1.0 - surf_y, 0.0), 2.2);
                let lit = tint * (0.40 + 0.56 * surf_x + 0.42 * rim_f) + spec_white * (0.44 * pow(surf_z, 24.0));
                let inside_shell = smoothstep(0.0, 0.36, excess);
                let inner = tint * (0.48 * smoothstep(0.45, 1.45, excess))
                          + vec3<f32>(0.14 * smoothstep(1.10, 2.20, excess));
                let near_m = near(mid_depth);
                let hidden = 1.0 - exp(-opacity * (1.85 * inside_shell + pow(excess, 1.35)) * ds * near_m);
                light = Light(
                    light.colour + light.passing * hidden * (0.84 + 0.16 * near_m) * (lit + inner),
                    light.passing * (1.0 - hidden),
                );
            }
            if (pion_glow > 0.0) {
                let pv_rate = (rates * rd.yzw).sum();
                let sin2_f = pv_rate.symmetric_reverse_product();
                let out_of_core = 1.0 - smoothstep(0.10 * level, 0.85 * level, height);
                if (sin2_f > 0.006 && out_of_core > 1e-3) {
                    let pi_mag = pion_rate_at(mid_place);
                    let wave_em = pion_glow * rw.y * out_of_core * smoothstep(0.008, 0.22, sin2_f) * smoothstep(0.0020, 0.020, pi_mag);
                    if (wave_em > 1e-4) {
                        let p_tint = mix(pion_colour(rd.yzw), spec_white, 0.14);
                        let near_w = near(mid_depth);
                        let glow_h = 1.0 - exp(-0.68 * wave_em * ds * near_w);
                        light = Light(
                            light.colour + light.passing * glow_h * (0.88 * p_tint),
                            light.passing * (1.0 - 0.58 * glow_h),
                        );
                    }
                }
            }
        }
        place = next_place;
        depth += ds;
        if (light.passing < 0.004) { break; }
    }
    return clamp(light.colour + light.passing * sky_backdrop(last_dir), vec3<f32>(0.0), vec3<f32>(1.0));
}
"""


@cache
def _shaders() -> dict[str, Shader]:
    """Compiles and caches every 3+1D Einstein–Skyrme WebGPU compute and render shader once."""
    return dict(
        pass1_grav=Shader(PASS1_GRAV_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        pass1_kuhn=Shader(PASS1_KUHN_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        pass2=Shader(PASS2_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        reflect=Shader(REFLECT_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        finish=Shader(FINISH_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        prep_cubes=Shader(PREP_RENDER_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        prep_readings=Shader(PREP_READINGS_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        eq_slice=Shader(EQ_SLICE_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        inject_outer=Shader(INJECT_OUTER_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        sync_inner_rim=Shader(SYNC_INNER_RIM_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        reduce_stats=Shader(REDUCE_STATS_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        upsample_axis=Shader(UPSAMPLE_AXIS_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        split_volume=Shader(SPLIT_VOLUME_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        optics_volume=Shader(OPTICS_VOLUME_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        optics_slope=Shader(OPTICS_SLOPE_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        trace_ss2=Shader(sampled(2) + TRACE_SKYRME_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
        trace_ss1=Shader(sampled(1) + TRACE_SKYRME_WGSL, ga, WGSL_TYPES, WGSL_CONSTS),
    )


class EinsteinSkyrmeGPU:
    """GPU-resident 3+1D Einstein–Skyrme Generalized Harmonic integrator and curved-space renderer."""

    def __init__(
        self,
        n_grid: int,
        length: float,
        c2: float,
        c4: float,
        m_pi: float,
        rho_torus: float = 0.0,
        kappa_gh: float = 0.0,
        gamma_chiral: float = 0.0,
        use_sponge: bool = True,
    ) -> None:
        import wgpu

        self.n_grid = int(n_grid)
        self.length = float(length)
        self.h = self.length / self.n_grid
        self.inv_h = 1.0 / self.h
        self.c2 = float(c2)
        self.c4 = float(c4)
        self.m_pi = float(m_pi)
        self.rho_torus = float(rho_torus)
        self.kappa_gh = float(kappa_gh)
        self.gamma_chiral = float(gamma_chiral)
        self.use_sponge = bool(use_sponge)

        self.sh = _shaders()
        self.dev = device()
        self.shape3 = (self.n_grid, self.n_grid, self.n_grid)
        self.n_sites = self.n_grid ** 3

        lay = self.sh["pass2"].layout
        self.state_stride = lay.stride("SiteState")
        self.grav_stride = lay.stride("Pass1Grav")
        self.kuhn_stride = lay.stride("Pass1Kuhn")

        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST

        def alloc(n_bytes: int) -> Resident:
            buf = self.dev.create_buffer(size=max(n_bytes, 16), usage=usage)
            return Resident(buf, max(n_bytes, 16))

        self.state_a = alloc(self.n_sites * self.state_stride)
        self.state_b = alloc(self.n_sites * self.state_stride)
        self.mid_a = alloc(self.n_sites * self.state_stride)
        self.mid_b = alloc(self.n_sites * self.state_stride)
        self.grav = alloc(self.n_sites * self.grav_stride)
        self.kuhn = alloc(self.n_sites * self.kuhn_stride)
        self.sponge = alloc(self.n_sites * 16)
        self.cube_baryon = alloc(self.n_sites * 4)
        self.readings = alloc(self.n_sites * 16)
        self.up_tmp0 = alloc(self.n_sites * 2 * 16)
        self.up_tmp1 = alloc(self.n_sites * 4 * 16)
        self.readings_hi = alloc(self.n_sites * 8 * 16)
        self.opt_diag = alloc(self.n_sites * 16)
        self.opt_off = alloc(self.n_sites * 16)
        self.eq_slice = alloc(self.n_grid * self.n_grid * 16)
        self.buckets = alloc(64 * 3 * 16)
        self.active = 0                                                         # 0 -> state_a, 1 -> state_b
        self._key = (id(self),)

    @cached_property
    def trace_textures(self) -> dict[str, Any]:
        """The 3D textures of half floats the tracer samples, made when a frame is first traced, by the names it
        binds them under: the three of the inverse optical metric `optics_a`, `optics_b`, `optics_c`, the three of
        its slope along each axis, and `pion_rate`, at the engine's sites; under `readings` and `readings_hi` the
        head and tail textures of the readings at those sites and at twice as many a side; and the `periodic`
        sampler that reads all of them between their sites and repeats them past the box."""
        import wgpu

        def volume(n_side: int) -> Any:
            return self.dev.create_texture(
                size=(n_side, n_side, n_side), dimension="3d", format="rgba16float",
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING)

        n = self.n_grid
        packed = {f"{name}_{part}": volume(n) for name in ("optics", "slope_x", "slope_y", "slope_z") for part in "abc"}
        return packed | dict(
            pion_rate=volume(n), readings=(volume(n), volume(n)), readings_hi=(volume(2 * n), volume(2 * n)),
            periodic=self.dev.create_sampler(
                mag_filter="linear", min_filter="linear",
                address_mode_u="repeat", address_mode_v="repeat", address_mode_w="repeat"),
        )

    @property
    def current_state(self) -> Resident:
        return self.state_a if self.active == 0 else self.state_b

    @property
    def next_state(self) -> Resident:
        return self.state_b if self.active == 0 else self.state_a

    def upload_state(self, state_dict: dict[str, Any]) -> None:
        raw = self.sh["pass2"].layout.array("SiteState", state_dict)
        self.dev.queue.write_buffer(self.current_state.buffer, 0, raw)

    def upload_sponge(self, sponge_vec4: np.ndarray) -> None:
        raw = np.ascontiguousarray(sponge_vec4, dtype=np.float32).tobytes()
        self.dev.queue.write_buffer(self.sponge.buffer, 0, raw)

    def download_state(self, resident: Resident | None = None) -> dict[str, Any]:
        import wgpu

        target = self.current_state if resident is None else resident
        n_bytes = self.n_sites * self.state_stride
        staging = self.dev.create_buffer(size=n_bytes, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc = self.dev.create_command_encoder()
        enc.copy_buffer_to_buffer(target.buffer, 0, staging, 0, n_bytes)
        self.dev.queue.submit([enc.finish()])
        staging.map_sync(wgpu.MapMode.READ, 0, n_bytes)
        raw = np.frombuffer(staging.read_mapped(0, n_bytes), dtype=np.uint8).reshape(self.n_sites, self.state_stride).copy()
        staging.unmap()
        return self.sh["pass2"].unpack("SiteState", raw, self.shape3)

    def eval_rates(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        """Evaluates exact symplectic Hamiltonian rates `(dH/dp, -dH/dq)` on GPU for verification."""
        self.upload_state(state_dict)
        enc = self.dev.create_command_encoder()
        self.sh["pass1_grav"].encode(
            enc, self.shape3, ("rate_p1g",),
            dict(
                grid_n=np.uint32(self.n_grid), inv_h=np.float32(self.inv_h),
                c2=np.float32(self.c2), c4=np.float32(self.c4),
                rho_torus=np.float32(self.rho_torus),
                state_in=self.current_state, grav_out=self.grav,
            ),
        )
        self.sh["pass1_kuhn"].encode(
            enc, self.shape3, ("rate_p1k",),
            dict(
                grid_n=np.uint32(self.n_grid), inv_h=np.float32(self.inv_h),
                c2=np.float32(self.c2), c4=np.float32(self.c4), m_pi=np.float32(self.m_pi),
                state_in=self.current_state, kuhn_out=self.kuhn,
            ),
        )
        self.sh["pass2"].encode(
            enc, self.shape3, ("rate_p2",),
            dict(
                grid_n=np.uint32(self.n_grid), inv_h=np.float32(self.inv_h),
                half_dt=np.float32(0.0), kappa_gh=np.float32(self.kappa_gh),
                gamma_chiral=np.float32(self.gamma_chiral),
                use_sponge=np.uint32(1 if self.use_sponge else 0),
                write_rate_only=np.uint32(1),
                state_base=self.current_state, state_mid=self.current_state,
                sponge=self.sponge, grav_in=self.grav, kuhn_in=self.kuhn,
                state_out=self.mid_a,
            ),
        )
        self.dev.queue.submit([enc.finish()])
        return self.download_state(self.mid_a)

    def _dispatch(self, enc: Any, shader: Shader, group: Any, shape: tuple[int, ...]) -> None:
        threads = (*shape[::-1], *(1,) * (3 - len(shape)))
        for pipeline, size in shader.pipelines:
            cpass = enc.begin_compute_pass()
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, group)
            cpass.dispatch_workgroups(-(-threads[0] // size[0]), -(-threads[1] // size[1]), -(-threads[2] // size[2]))
            cpass.end()

    def _bind_step_groups(
        self,
        dt: float,
        n_fixed_point: int,
        eps_ko: float,
        eps_ko_chiral: float,
    ) -> dict[str, Any]:
        sh1g, sh1k = self.sh["pass1_grav"], self.sh["pass1_kuhn"]
        sh2, sh_ref, sh_fin = self.sh["pass2"], self.sh["reflect"], self.sh["finish"]
        u_p1g = dict(
            grid_n=np.uint32(self.n_grid), inv_h=np.float32(self.inv_h),
            c2=np.float32(self.c2), c4=np.float32(self.c4),
            rho_torus=np.float32(self.rho_torus),
            grav_out=self.grav,
        )
        u_p1k = dict(
            grid_n=np.uint32(self.n_grid), inv_h=np.float32(self.inv_h),
            c2=np.float32(self.c2), c4=np.float32(self.c4), m_pi=np.float32(self.m_pi),
            kuhn_out=self.kuhn,
        )
        u_p2 = dict(
            grid_n=np.uint32(self.n_grid), inv_h=np.float32(self.inv_h),
            half_dt=np.float32(0.5 * dt), kappa_gh=np.float32(self.kappa_gh),
            gamma_chiral=np.float32(self.gamma_chiral),
            use_sponge=np.uint32(1 if self.use_sponge else 0),
            write_rate_only=np.uint32(0),
            sponge=self.sponge, grav_in=self.grav, kuhn_in=self.kuhn,
        )
        u_ref = dict(grid_n=np.uint32(self.n_grid))
        u_fin = dict(
            grid_n=np.uint32(self.n_grid),
            ko_coeff=np.float32(dt * eps_ko / (64.0 * self.h)),
            ko_chiral_coeff=np.float32(dt * eps_ko_chiral / (64.0 * self.h)),
        )
        is_vac = (self.c2 == 0.0) and (self.c4 == 0.0)
        if n_fixed_point % 2 == 1:
            final_mid, raw_mid = self.mid_a, self.mid_b
        else:
            final_mid, raw_mid = self.mid_b, self.mid_a
        kp = self._key
        bgs = dict(
            n_fp=n_fixed_point,
            is_vac=is_vac,
            p1g_a=sh1g.bind(self.shape3, u_p1g | dict(state_in=self.state_a), kp + ("step_p1g",))[0],
            p1g_b=sh1g.bind(self.shape3, u_p1g | dict(state_in=self.state_b), kp + ("step_p1g",))[0],
            p1g_ma=sh1g.bind(self.shape3, u_p1g | dict(state_in=self.mid_a), kp + ("step_p1g",))[0],
            p1g_mb=sh1g.bind(self.shape3, u_p1g | dict(state_in=self.mid_b), kp + ("step_p1g",))[0],
            p2_a_a_ma=sh2.bind(self.shape3, u_p2 | dict(state_base=self.state_a, state_mid=self.state_a, state_out=self.mid_a), kp + ("step_p2",))[0],
            p2_a_ma_mb=sh2.bind(self.shape3, u_p2 | dict(state_base=self.state_a, state_mid=self.mid_a, state_out=self.mid_b), kp + ("step_p2",))[0],
            p2_a_mb_ma=sh2.bind(self.shape3, u_p2 | dict(state_base=self.state_a, state_mid=self.mid_b, state_out=self.mid_a), kp + ("step_p2",))[0],
            p2_b_b_ma=sh2.bind(self.shape3, u_p2 | dict(state_base=self.state_b, state_mid=self.state_b, state_out=self.mid_a), kp + ("step_p2",))[0],
            p2_b_ma_mb=sh2.bind(self.shape3, u_p2 | dict(state_base=self.state_b, state_mid=self.mid_a, state_out=self.mid_b), kp + ("step_p2",))[0],
            p2_b_mb_ma=sh2.bind(self.shape3, u_p2 | dict(state_base=self.state_b, state_mid=self.mid_b, state_out=self.mid_a), kp + ("step_p2",))[0],
            ref_a=sh_ref.bind(self.shape3, u_ref | dict(state_base=self.state_a, state_mid=final_mid, state_raw=raw_mid), kp + ("step_ref",))[0],
            ref_b=sh_ref.bind(self.shape3, u_ref | dict(state_base=self.state_b, state_mid=final_mid, state_raw=raw_mid), kp + ("step_ref",))[0],
            fin_to_b=sh_fin.bind(self.shape3, u_fin | dict(state_raw=raw_mid, state_next=self.state_b), kp + ("step_fin",))[0],
            fin_to_a=sh_fin.bind(self.shape3, u_fin | dict(state_raw=raw_mid, state_next=self.state_a), kp + ("step_fin",))[0],
        )
        if not is_vac:
            bgs["p1k_a"] = sh1k.bind(self.shape3, u_p1k | dict(state_in=self.state_a), kp + ("step_p1k",))[0]
            bgs["p1k_b"] = sh1k.bind(self.shape3, u_p1k | dict(state_in=self.state_b), kp + ("step_p1k",))[0]
            bgs["p1k_ma"] = sh1k.bind(self.shape3, u_p1k | dict(state_in=self.mid_a), kp + ("step_p1k",))[0]
            bgs["p1k_mb"] = sh1k.bind(self.shape3, u_p1k | dict(state_in=self.mid_b), kp + ("step_p1k",))[0]
        return bgs

    def _encode_one_step(self, enc: Any, bgs: dict[str, Any]) -> None:
        sh1g, sh1k = self.sh["pass1_grav"], self.sh["pass1_kuhn"]
        sh2, sh_ref, sh_fin = self.sh["pass2"], self.sh["reflect"], self.sh["finish"]
        is_vac = bgs["is_vac"]
        n_fp = bgs["n_fp"]
        if self.active == 0:
            self._dispatch(enc, sh1g, bgs["p1g_a"], self.shape3)
            if not is_vac:
                self._dispatch(enc, sh1k, bgs["p1k_a"], self.shape3)
            self._dispatch(enc, sh2, bgs["p2_a_a_ma"], self.shape3)
            for fp in range(1, n_fp):
                if fp % 2 == 1:
                    self._dispatch(enc, sh1g, bgs["p1g_ma"], self.shape3)
                    if not is_vac:
                        self._dispatch(enc, sh1k, bgs["p1k_ma"], self.shape3)
                    self._dispatch(enc, sh2, bgs["p2_a_ma_mb"], self.shape3)
                else:
                    self._dispatch(enc, sh1g, bgs["p1g_mb"], self.shape3)
                    if not is_vac:
                        self._dispatch(enc, sh1k, bgs["p1k_mb"], self.shape3)
                    self._dispatch(enc, sh2, bgs["p2_a_mb_ma"], self.shape3)
            self._dispatch(enc, sh_ref, bgs["ref_a"], self.shape3)
            self._dispatch(enc, sh_fin, bgs["fin_to_b"], self.shape3)
            self.active = 1
        else:
            self._dispatch(enc, sh1g, bgs["p1g_b"], self.shape3)
            if not is_vac:
                self._dispatch(enc, sh1k, bgs["p1k_b"], self.shape3)
            self._dispatch(enc, sh2, bgs["p2_b_b_ma"], self.shape3)
            for fp in range(1, n_fp):
                if fp % 2 == 1:
                    self._dispatch(enc, sh1g, bgs["p1g_ma"], self.shape3)
                    if not is_vac:
                        self._dispatch(enc, sh1k, bgs["p1k_ma"], self.shape3)
                    self._dispatch(enc, sh2, bgs["p2_b_ma_mb"], self.shape3)
                else:
                    self._dispatch(enc, sh1g, bgs["p1g_mb"], self.shape3)
                    if not is_vac:
                        self._dispatch(enc, sh1k, bgs["p1k_mb"], self.shape3)
                    self._dispatch(enc, sh2, bgs["p2_b_mb_ma"], self.shape3)
            self._dispatch(enc, sh_ref, bgs["ref_b"], self.shape3)
            self._dispatch(enc, sh_fin, bgs["fin_to_a"], self.shape3)
            self.active = 0

    def advance(
        self,
        n_steps: int,
        dt: float,
        n_fixed_point: int = 4,
        eps_ko: float = 0.035,
        eps_ko_chiral: float = 0.0,
    ) -> None:
        """Encodes `n_steps` full implicit symplectic midpoint steps into one GPU submission with zero host copies."""
        if n_steps <= 0:
            return
        bgs = self._bind_step_groups(dt, n_fixed_point, eps_ko, eps_ko_chiral)
        enc = self.dev.create_command_encoder()
        for _ in range(n_steps):
            self._encode_one_step(enc, bgs)
        self.dev.queue.submit([enc.finish()])

    def advance_coupled(
        self,
        outer: EinsteinSkyrmeGPU,
        scale_ratio: int,
        sub_cnt: int,
        n_steps: int,
        dt: float,
        r_core: float,
        r_hand: float,
        relax: float = 0.65,
        n_fixed_point: int = 4,
        eps_ko: float = 0.035,
        eps_ko_chiral: float = 0.0,
    ) -> int:
        """Encodes `n_steps` inner Einstein–Skyrme steps plus synchronized outer vacuum-wave handoffs
        into a single GPU command buffer submission."""
        if n_steps <= 0:
            return sub_cnt
        bgs_in = self._bind_step_groups(dt, n_fixed_point, eps_ko, eps_ko_chiral)
        bgs_out = outer._bind_step_groups(scale_ratio * dt, n_fixed_point, max(eps_ko, 0.09), 0.0)
        sh_inj = self.sh["inject_outer"]
        sh_rim = self.sh["sync_inner_rim"]
        u_inj = dict(
            inner_n=np.uint32(self.n_grid),
            outer_n=np.uint32(outer.n_grid),
            scale_ratio=np.uint32(scale_ratio),
            h_outer=np.float32(outer.h),
            r_core=np.float32(r_core),
            r_hand=np.float32(r_hand),
            relax=np.float32(relax),
        )
        half_in = 0.5 * self.length
        u_rim = dict(
            inner_n=np.uint32(self.n_grid),
            outer_n=np.uint32(outer.n_grid),
            h_inner=np.float32(self.h),
            h_outer=np.float32(outer.h),
            r_rim_in=np.float32(max(r_hand + 1.5, 0.72 * half_in)),
            r_rim_out=np.float32(0.95 * half_in),
            relax=np.float32(0.75),
        )
        inj_bgs = {
            (ai, ao): sh_inj.bind(
                outer.shape3,
                u_inj | dict(
                    inner_state=self.state_a if ai == 0 else self.state_b,
                    outer_state=outer.state_a if ao == 0 else outer.state_b,
                ),
                self._key + outer._key + ("inj_out",),
            )[0]
            for ai in (0, 1)
            for ao in (0, 1)
        }
        rim_bgs = {
            (ai, ao): sh_rim.bind(
                self.shape3,
                u_rim | dict(
                    outer_state=outer.state_a if ao == 0 else outer.state_b,
                    inner_state=self.state_a if ai == 0 else self.state_b,
                ),
                self._key + outer._key + ("sync_rim",),
            )[0]
            for ai in (0, 1)
            for ao in (0, 1)
        }
        enc = self.dev.create_command_encoder()
        for _ in range(n_steps):
            self._encode_one_step(enc, bgs_in)
            sub_cnt += 1
            if sub_cnt == scale_ratio:
                self._dispatch(enc, sh_inj, inj_bgs[(self.active, outer.active)], outer.shape3)
                outer._encode_one_step(enc, bgs_out)
                self._dispatch(enc, sh_rim, rim_bgs[(self.active, outer.active)], self.shape3)
                sub_cnt = 0
        self.dev.queue.submit([enc.finish()])
        return sub_cnt

    def inject_into_outer(
        self,
        outer: EinsteinSkyrmeGPU,
        scale_ratio: int,
        r_core: float = 13.5,
        r_hand: float = 21.5,
        relax: float = 0.65,
    ) -> None:
        """One-way GPU relaxation injection of coarse-filtered inner gravity state into a wide outer vacuum grid."""
        enc = self.dev.create_command_encoder()
        self.sh["inject_outer"].encode(
            enc, outer.shape3, ("inj_out",),
            dict(
                inner_n=np.uint32(self.n_grid),
                outer_n=np.uint32(outer.n_grid),
                scale_ratio=np.uint32(scale_ratio),
                h_outer=np.float32(outer.h),
                r_core=np.float32(r_core),
                r_hand=np.float32(r_hand),
                relax=np.float32(relax),
                inner_state=self.current_state,
                outer_state=outer.current_state,
            ),
        )
        self.dev.queue.submit([enc.finish()])

    def read_eq_slice_only(self) -> dict[str, np.ndarray]:
        """Reads only the 2D equatorial (`z = L/2`) metric/wave slice (`eq_htt`, `eq_lapse`, `eq_ktt`) on a vacuum grid."""
        import wgpu

        enc = self.dev.create_command_encoder()
        self.sh["eq_slice"].encode(
            enc, (self.n_grid, self.n_grid), self._key + ("eq_s",),
            dict(
                grid_n=np.uint32(self.n_grid),
                state_in=self.current_state,
                readings=self.readings,
                eq_slice=self.eq_slice,
            ),
        )
        eq_bytes = self.n_grid * self.n_grid * 16
        eq_staging = self.dev.create_buffer(size=eq_bytes, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc.copy_buffer_to_buffer(self.eq_slice.buffer, 0, eq_staging, 0, eq_bytes)
        self.dev.queue.submit([enc.finish()])
        eq_staging.map_sync(wgpu.MapMode.READ, 0, eq_bytes)
        eq_raw = np.frombuffer(eq_staging.read_mapped(0, eq_bytes), dtype=np.float32).reshape(self.n_grid, self.n_grid, 4).copy()
        eq_staging.unmap()
        return dict(eq_htt=eq_raw[..., 0], eq_lapse=eq_raw[..., 1], eq_baryon=eq_raw[..., 2], eq_ktt=eq_raw[..., 3])

    def prepare_observables(self, b_thresh: float = 0.0) -> dict[str, float]:
        """Computes GPU-resident baryon density, pion vector, and optical metric, plus 64-lane telemetry."""
        import wgpu

        enc = self.dev.create_command_encoder()
        kp = self._key
        self.sh["prep_cubes"].encode(
            enc, self.shape3, kp + ("prep_c",),
            dict(
                grid_n=np.uint32(self.n_grid),
                inv_vol_cell=np.float32(1.0 / (self.h ** 3)),
                state_in=self.current_state,
                cube_baryon=self.cube_baryon,
                opt_diag=self.opt_diag,
                opt_off=self.opt_off,
            ),
        )
        self.sh["prep_readings"].encode(
            enc, self.shape3, kp + ("prep_r",),
            dict(
                grid_n=np.uint32(self.n_grid),
                state_in=self.current_state,
                cube_baryon=self.cube_baryon,
                readings=self.readings,
            ),
        )
        self.sh["eq_slice"].encode(
            enc, (self.n_grid, self.n_grid), kp + ("eq_s",),
            dict(
                grid_n=np.uint32(self.n_grid),
                state_in=self.current_state,
                readings=self.readings,
                eq_slice=self.eq_slice,
            ),
        )
        self.sh["reduce_stats"].encode(
            enc, (64,), kp + ("red_s",),
            dict(
                grid_n=np.uint32(self.n_grid),
                h=np.float32(self.h),
                box_len=np.float32(self.length),
                b_thresh=np.float32(b_thresh),
                readings=self.readings,
                opt_diag=self.opt_diag,
                buckets=self.buckets,
            ),
        )
        n_bytes = 64 * 3 * 16
        eq_bytes = self.n_grid * self.n_grid * 16
        staging = self.dev.create_buffer(size=n_bytes, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        eq_staging = self.dev.create_buffer(size=eq_bytes, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc.copy_buffer_to_buffer(self.buckets.buffer, 0, staging, 0, n_bytes)
        enc.copy_buffer_to_buffer(self.eq_slice.buffer, 0, eq_staging, 0, eq_bytes)
        self.dev.queue.submit([enc.finish()])
        staging.map_sync(wgpu.MapMode.READ, 0, n_bytes)
        raw = np.frombuffer(staging.read_mapped(0, n_bytes), dtype=np.float32).reshape(64, 3, 4).copy()
        staging.unmap()
        eq_staging.map_sync(wgpu.MapMode.READ, 0, eq_bytes)
        eq_raw = np.frombuffer(eq_staging.read_mapped(0, eq_bytes), dtype=np.float32).reshape(self.n_grid, self.n_grid, 4).copy()
        eq_staging.unmap()

        b_total = float(np.sum(raw[:, 0, 0]))
        b_abs_total = float(np.sum(raw[:, 2, 1]))
        b_max = float(np.max(raw[:, 0, 1]))
        n_min = float(np.min(raw[:, 0, 2]))
        w_raw = float(np.sum(raw[:, 0, 3]))
        if w_raw > 0.02:
            w_sum = w_raw + 1e-12
            cx = float(np.sum(raw[:, 1, 0])) / w_sum
            cy = float(np.sum(raw[:, 1, 1])) / w_sum
            qxx = float(np.sum(raw[:, 1, 2])) / w_sum - cx * cx
            qyy = float(np.sum(raw[:, 1, 3])) / w_sum - cy * cy
            qxy = float(np.sum(raw[:, 2, 0])) / w_sum - cx * cy
            ang_deg = 0.5 * float(np.degrees(np.arctan2(2.0 * qxy, qxx - qyy)))
            sep = 2.0 * float(np.sqrt(max(qxx + qyy, 0.0)))
            q_aniso = float(np.sqrt(max((qxx - qyy) ** 2 + 4.0 * qxy * qxy, 0.0)))
            qsep = 2.0 * float(np.sqrt(q_aniso))
        else:
            cx = cy = ang_deg = sep = qsep = 0.0
        return dict(
            baryon=b_total, b_abs=b_abs_total, b_max=b_max, n_min=n_min,
            ang_deg=ang_deg, sep=sep, qsep=qsep, cx=cx, cy=cy,
            eq_htt=eq_raw[..., 0], eq_lapse=eq_raw[..., 1], eq_baryon=eq_raw[..., 2], eq_ktt=eq_raw[..., 3],
        )

    def download_render_volumes(self) -> dict[str, np.ndarray]:
        """Reads GPU-resident `readings`, `opt_diag`, and `opt_off` as `float16` `[n, n, n, 4]` arrays for disk caching."""
        import wgpu

        vol_bytes = self.n_sites * 16
        total_bytes = 3 * vol_bytes
        staging = self.dev.create_buffer(size=total_bytes, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc = self.dev.create_command_encoder()
        enc.copy_buffer_to_buffer(self.readings.buffer, 0, staging, 0, vol_bytes)
        enc.copy_buffer_to_buffer(self.opt_diag.buffer, 0, staging, vol_bytes, vol_bytes)
        enc.copy_buffer_to_buffer(self.opt_off.buffer, 0, staging, 2 * vol_bytes, vol_bytes)
        self.dev.queue.submit([enc.finish()])
        staging.map_sync(wgpu.MapMode.READ, 0, total_bytes)
        raw = np.frombuffer(staging.read_mapped(0, total_bytes), dtype=np.float32).reshape(3, *self.shape3, 4).astype(np.float16)
        staging.unmap()
        return dict(readings=raw[0].copy(), opt_diag=raw[1].copy(), opt_off=raw[2].copy())

    def upload_render_volumes(self, readings: np.ndarray, opt_diag: np.ndarray, opt_off: np.ndarray) -> None:
        """Restores cached `[n, n, n, 4]` render volumes (`readings`, `opt_diag`, `opt_off`) onto the GPU for fast re-raytracing."""
        for resident, volume in ((self.readings, readings), (self.opt_diag, opt_diag), (self.opt_off, opt_off)):
            self.dev.queue.write_buffer(resident.buffer, 0, np.ascontiguousarray(volume, dtype=np.float32))

    def trace_volumes(self, upsample_2x: bool) -> dict[str, Any]:
        """Writes the GPU-resident `readings`, `opt_diag`, and `opt_off` into the textures the tracer samples, the
        `readings` doubled along each axis by the periodic Catmull–Rom upsampler when `upsample_2x`, the inverse
        optical metric with its slope along each axis, and returns what the tracer binds of them by name: the
        textures, their sampler, and the site counts `sites` and `sites_hi` of the metric and of the readings."""
        n = self.n_grid
        textures = dict(self.trace_textures)
        readings, readings_hi = textures.pop("readings"), textures.pop("readings_hi")
        enc = self.dev.create_command_encoder()
        if upsample_2x:
            sh_up = self.sh["upsample_axis"]
            sh_up.encode(
                enc, (n, n, n), ("up_x",),
                dict(in_dims=np.array([n, n, n], dtype=np.uint32), axis=np.uint32(0), src=self.readings, dst=self.up_tmp0),
            )
            sh_up.encode(
                enc, (2 * n, n, n), ("up_y",),
                dict(in_dims=np.array([2 * n, n, n], dtype=np.uint32), axis=np.uint32(1), src=self.up_tmp0, dst=self.up_tmp1),
            )
            sh_up.encode(
                enc, (2 * n, 2 * n, n), ("up_z",),
                dict(in_dims=np.array([2 * n, 2 * n, n], dtype=np.uint32), axis=np.uint32(2), src=self.up_tmp1, dst=self.readings_hi),
            )
            rd_buf, (rd_head, rd_tail), n_hi = self.readings_hi, readings_hi, 2 * n
        else:
            rd_buf, (rd_head, rd_tail), n_hi = self.readings, readings, n
        self.sh["split_volume"].encode(
            enc, (n_hi, n_hi, n_hi), ("split_r",),
            dict(dims=np.array([n_hi, n_hi, n_hi], dtype=np.uint32), src=rd_buf, head=rd_head, tail=rd_tail),
        )
        metric = dict(grid_n=np.uint32(n), opt_diag=self.opt_diag, opt_off=self.opt_off)
        self.sh["optics_volume"].encode(
            enc, (n, n, n), ("optics",),
            metric | dict(pion_rate=textures["pion_rate"]) | {f"packed_{part}": textures[f"optics_{part}"] for part in "abc"},
        )
        for place, axis in enumerate("xyz"):
            self.sh["optics_slope"].encode(
                enc, (n, n, n), ("slope_" + axis,),
                metric | dict(inv_h=np.float32(self.inv_h), along=np.eye(3, dtype=np.int32)[place])
                | {f"packed_{part}": textures[f"slope_{axis}_{part}"] for part in "abc"},
            )
        self.dev.queue.submit([enc.finish()])
        return textures | dict(
            readings_head=rd_head, readings_tail=rd_tail,
            sites=np.array([n, n, n], dtype=np.uint32), sites_hi=np.array([n_hi, n_hi, n_hi], dtype=np.uint32),
        )

    def render_frame(
        self,
        view: CurvedSkyrmeView,
        b_scale: float,
        m_tot: float,
        r_blend_fracs: tuple[float, float] = (0.70, 0.94),
        level: float = 0.28,
        depth_of_glass: float = 0.36,
        opacity: float = 1.4,
        web_spacing_frac: float = 0.20,
        web_width: float = 1.05,
        web_strength: float = 0.36,
        pion_glow: float = 0.0,
        supersample: int = 2,
        upsample_2x: bool = True,
    ) -> np.ndarray:
        """Traces one curved-space null-geodesic `pion_glass` frame directly from GPU-resident buffers."""
        half_h = float(np.tan(view.half_angle))
        half_l = 0.5 * self.length
        n_steps = int(np.ceil(1.55 * view.reach / self.h))
        tracer = self.sh["trace_ss2"] if supersample >= 2 else self.sh["trace_ss1"]
        image = tracer(
            view.shape,
            **self.trace_volumes(upsample_2x),
            periods=np.full(3, self.length, dtype=np.float32),
            eye=view.eye,
            toward=view.toward,
            across=view.across,
            up=view.up,
            half_height=np.float32(half_h),
            reach=np.float32(view.reach),
            grain=np.float32(2.0 * half_h / view.shape[0]),
            n_steps=np.uint32(n_steps),
            slope_step=np.float32(self.h),
            line_spacing=np.full(3, web_spacing_frac * self.length, dtype=np.float32),
            r_blend=np.array([r_blend_fracs[0] * half_l, r_blend_fracs[1] * half_l], dtype=np.float32),
            m_tot=np.float32(m_tot),
            b_scale=np.float32(b_scale),
            level=np.float32(level),
            depth_of_glass=np.float32(depth_of_glass),
            opacity=np.float32(opacity),
            background=np.array([0.010, 0.014, 0.026], dtype=np.float32),
            line_ink=np.full(3, 0.54, dtype=np.float32),
            line_width=np.float32(web_width),
            line_strength=np.float32(web_strength),
            pion_glow=np.float32(pion_glow),
        )["image"]
        return np.round(np.clip(np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) * 255.0).astype(np.uint8)


# --- 1D radial Bizoń–Chmaj Einstein–Skyrme equilibrium solver & 3D binary stamper -----
def _integrate_skyrmion_ode(s0: float, c2: float, c4: float, m_pi: float, r_max: float):
    """Integrates the coupled 3+1D isotropic radial Bizoń–Chmaj Einstein–Skyrme ODE from `f(0) = pi`."""
    r0 = 1e-4
    rho2_0 = 1.5 * c2 * (s0 ** 2)
    rho4_0 = 1.5 * c4 * (s0 ** 4)
    rho0_0 = 2.0 * c2 * (m_pi ** 2)
    a2 = -0.5 * (rho2_0 + rho4_0 + rho0_0) / 3.0
    nu2 = (rho4_0 - rho0_0) / 3.0
    y0 = [np.pi - s0 * r0, -s0, 0.5 * a2 * (r0 ** 2), a2 * r0, 0.5 * nu2 * (r0 ** 2), nu2 * r0]

    def rhs(r: float, y):
        f, fp, a, ap, nu, nup = y
        if abs(a) > 12.0 or abs(nu) > 12.0:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        e2a = np.exp(2.0 * a)
        em2a = np.exp(-2.0 * a)
        sf = np.sin(f)
        sf2 = sf * sf
        s2f = np.sin(2.0 * f)
        rho2 = 0.5 * c2 * em2a * (fp * fp + 2.0 * sf2 / (r * r))
        rho4 = 0.5 * c4 * em2a * em2a * (sf2 / (r * r)) * (2.0 * fp * fp + sf2 / (r * r))
        rho0 = c2 * (m_pi ** 2) * (1.0 - np.cos(f))
        app = -0.5 * e2a * (rho2 + rho4 + rho0) - (2.0 / r) * ap - 0.5 * ap * ap
        nupp = e2a * (rho4 - rho0) - (2.0 / r + ap + nup) * nup
        denom = c2 * r * r + 2.0 * c4 * em2a * sf2
        num = (
            -(c2 * r * (2.0 + r * (nup + ap)) + 2.0 * c4 * em2a * (nup - ap) * sf2) * fp
            + s2f * (c2 + c4 * em2a * (sf2 / (r * r) - fp * fp))
            + c2 * (m_pi ** 2) * e2a * r * r * sf
        )
        return [fp, num / denom, ap, app, nup, nupp]

    def stop_zero(_r: float, y) -> float:
        return y[0]
    stop_zero.terminal = True
    stop_zero.direction = -1.0

    def stop_turn(_r: float, y) -> float:
        return y[1]
    stop_turn.terminal = True
    stop_turn.direction = 1.0

    sol = solve_ivp(
        rhs, (r0, r_max), y0,
        events=[stop_zero, stop_turn], rtol=1e-10, atol=1e-12, max_step=0.05,
    )
    return len(sol.t_events[0]) > 0, sol


@cache
def solve_skyrmion_profile(c2: float, c4: float, m_pi: float, r_max: float = 48.0) -> SkyrmionProfile:
    """Solves the 3+1D radial Bizoń–Chmaj Einstein–Skyrme equilibrium (`f(0) = pi -> f(inf) = 0`) by shooting."""
    scale_guess = float(np.sqrt(c2 / max(c4, 1e-8)))
    # Gentle central slopes turn back before the winding is undone and steeper ones overshoot it; steeper still, the
    # winding turns back again. The bracket walks up from a gentle slope to the first that overshoots, so that the
    # bisection closes on the profile between those two.
    lo = 0.15 * scale_guess
    hi = 1.15 * lo
    while not _integrate_skyrmion_ode(hi, c2, c4, m_pi, r_max)[0] and hi < 80.0 * scale_guess:
        lo, hi = hi, 1.15 * hi
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _integrate_skyrmion_ode(mid, c2, c4, m_pi, r_max)[0]:
            hi = mid
        else:
            lo = mid
    _, sol = _integrate_skyrmion_ode(lo, c2, c4, m_pi, r_max)
    r, f, a, nu = sol.t, np.clip(sol.y[0], 0.0, np.pi), sol.y[2], sol.y[4]

    r_end = float(r[-1])
    a_inf = float(np.clip(a[-1] + r_end * sol.y[3, -1], -18.0, 18.0))
    nu_inf = float(np.clip(nu[-1] + r_end * sol.y[5, -1], -18.0, 18.0))
    scale_r = max(float(np.exp(a_inf)), 1e-6)
    r_phys = np.concatenate(([0.0], r * scale_r))
    f_phys = np.concatenate(([np.pi], f))
    a_phys = np.concatenate(([float(a[0] - a_inf)], a - a_inf))
    nu_phys = np.concatenate(([float(nu[0] - nu_inf)], nu - nu_inf))

    m_a = -r_end * r_end * float(sol.y[3, -1]) * scale_r
    m_nu = r_end * r_end * float(sol.y[5, -1]) * scale_r
    r_last = float(r_phys[-1])
    r_ext = np.linspace(r_last + 0.1, max(r_last + 60.0, 100.0), 180)
    kappa = max(float(m_pi), 0.0)
    f_ext = (
        f_phys[-1]
        * ((r_last / r_ext) ** 2)
        * ((1.0 + kappa * r_ext) / (1.0 + kappa * r_last))
        * np.exp(-kappa * (r_ext - r_last))
    )
    a_ext = m_a / r_ext
    nu_ext = -m_nu / r_ext

    r_all = np.concatenate((r_phys, r_ext))
    f_all = np.concatenate((f_phys, f_ext))
    a_all = np.concatenate((a_phys, a_ext))
    nu_all = np.concatenate((nu_phys, nu_ext))
    r_half = float(r_phys[int(np.argmin(np.abs(f_phys - 0.5 * np.pi)))])
    return SkyrmionProfile(
        r=r_all, f=f_all, a=a_all, nu=nu_all,
        c2=c2, c4=c4, m_pi=m_pi, mass_adm=m_nu, r_half=r_half,
        slope_origin=float(lo / scale_r),
    )


def _dir_from_vec(arr: np.ndarray):
    """Builds a `Direction-` batch from `[..., 3]` coordinate components along `(dx, dy, dz)`."""
    return mv(Plane, np.asarray(arr, dtype=np.float64)).dual()


def _pln_from_vec(arr: np.ndarray):
    """Builds a `Plane+` batch from `[..., 3]` coordinate components along `(px, py, pz)`."""
    return mv(Plane, np.asarray(arr, dtype=np.float64))


def _chiral_from_isospin(q: np.ndarray):
    """Builds a `Chiral` (`Even+` in `a+d+e+`) batch from `[..., 4]` coefficients along `(1, de, ea, ad)`."""
    q64 = np.asarray(q, dtype=np.float64)
    sc = lambda a: mv.scalar(a[..., None])
    return (sc(q64[..., 0]) + sc(q64[..., 1]) * mv.de + sc(q64[..., 2]) * mv.ea + sc(q64[..., 3]) * mv.ad).cast(Chiral)


def pack_vacuum_state_from_core(core3: Any, state: Any) -> dict[str, Any]:
    """Packs a 3+1D vacuum `core.GravityState` into a `SiteState` dictionary for `EinsteinSkyrmeGPU`."""
    planes = core3.basis_planes
    dirs = core3.basis_directions
    s_cols = [
        np.stack([np.asarray((planes[b] & state.coframe_steps[a]).to_array(), dtype=np.float64) for b in range(3)], axis=-1)
        for a in range(3)
    ]
    p_cols = [
        np.stack([np.asarray((state.coframe_momentum[a] & dirs[b]).to_array(), dtype=np.float64) for b in range(3)], axis=-1)
        for a in range(3)
    ]
    shift_vec = np.stack([np.asarray((planes[b] & state.shift).to_array(), dtype=np.float64) for b in range(3)], axis=-1)
    pshift_vec = np.stack([np.asarray((state.shift_momentum & dirs[b]).to_array(), dtype=np.float64) for b in range(3)], axis=-1)
    lapse = np.asarray(state.lapse.to_array(), dtype=np.float32)
    pi_lapse = np.asarray(state.lapse_momentum.to_array(), dtype=np.float32)
    shape = lapse.shape
    u_id = np.zeros(shape + (4,), dtype=np.float64)
    u_id[..., 0] = 1.0
    u_zero = np.zeros(shape + (4,), dtype=np.float64)
    return dict(
        s0=_dir_from_vec(s_cols[0]), s1=_dir_from_vec(s_cols[1]), s2=_dir_from_vec(s_cols[2]),
        p0=_pln_from_vec(p_cols[0]), p1=_pln_from_vec(p_cols[1]), p2=_pln_from_vec(p_cols[2]),
        lapse=lapse, pi_lapse=pi_lapse,
        shift=_dir_from_vec(shift_vec), pi_shift=_pln_from_vec(pshift_vec),
        chiral=_chiral_from_isospin(u_id), pi_chiral=_chiral_from_isospin(u_zero),
    )


def build_skyrmion_binary_state(
    n_grid: int,
    length: float,
    separation: float,
    c2: float,
    c4: float,
    m_pi: float,
    orbit_factor: float,
    infall_fraction: float = 0.0,
    relative_isospin_z: float = np.pi,
    baryon_per_cluster: int = 1,
    baryon_signs: tuple[int, int] = (1, 1),
    isospin_axis: str = "x",
    v_orb_override: float | None = None,
    r_in_frac: float = 0.74,
    r_out_frac: float = 0.98,
    sigma_max: float = 0.35,
    vacuum_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray, SkyrmionProfile]:
    """Stamps two boosted gravitating 3+1D Skyrmions (or proton–antiproton pair) and their outer radiative sponge."""
    h = length / n_grid
    profile = solve_skyrmion_profile(c2=c2, c4=c4, m_pi=m_pi)
    b_scale_mass = float(baryon_per_cluster) * (0.95 if baryon_per_cluster == 2 else 1.0)
    r_stretch = float(baryon_per_cluster ** 0.36)
    m_single = b_scale_mass * profile.mass_adm

    if v_orb_override is not None:
        v_orb = min(float(v_orb_override), 0.35)
    else:
        v_orb = min(float(orbit_factor * np.sqrt(m_single / max(2.0 * separation, 1e-6))), 0.35)
    v_in = infall_fraction * v_orb
    c_mid = 0.5 * length
    centers = [(c_mid - 0.5 * separation, c_mid, c_mid), (c_mid + 0.5 * separation, c_mid, c_mid)]
    velocities = [(+v_in, +v_orb, 0.0), (-v_in, -v_orb, 0.0)]
    iso_rots = [0.0, relative_isospin_z]
    tilts_x = [0.0, 0.0] if baryon_per_cluster == 1 else [+0.38, -0.38]

    xs = (np.arange(n_grid, dtype=np.float64) + 0.5) * h
    xg, yg, zg = np.meshgrid(xs, xs, xs, indexing="ij")

    def wrap(delta: np.ndarray) -> np.ndarray:
        return ((delta + c_mid) % length) - c_mid

    da_dr = np.gradient(profile.a, profile.r)
    shape = (n_grid, n_grid, n_grid)
    a_tot = np.zeros(shape, dtype=np.float64)
    nu_tot = np.zeros(shape, dtype=np.float64)
    da_dt = np.zeros(shape, dtype=np.float64)
    beta_tot = np.zeros(shape + (3,), dtype=np.float64)

    for (cx, cy, cz), (vx, vy, vz) in zip(centers, velocities):
        dx, dy, dz = xg - cx, yg - cy, zg - cz
        v2 = vx * vx + vy * vy + vz * vz
        v_mag = float(np.sqrt(v2))
        gv = 1.0 / float(np.sqrt(max(1.0 - v2, 1e-6)))
        if v_mag > 1e-12:
            v_dot = (vx * dx + vy * dy + vz * dz) / v_mag
            dx_p = dx - v_dot * (vx / v_mag)
            dy_p = dy - v_dot * (vy / v_mag)
            dz_p = dz - v_dot * (vz / v_mag)
            r_raw = np.sqrt(dx_p ** 2 + dy_p ** 2 + dz_p ** 2 + (gv * v_dot) ** 2)
            dr_dt = -(gv * gv * (vx * dx + vy * dy + vz * dz)) / (r_stretch * np.maximum(r_raw, 1e-8))
        else:
            r_raw = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            dr_dt = np.zeros_like(r_raw)
        r_loc = r_raw / r_stretch
        a_l = b_scale_mass * np.interp(r_loc, profile.r, profile.a)
        nu_l = b_scale_mass * np.interp(r_loc, profile.r, profile.nu)
        a_tot += a_l
        nu_tot += nu_l
        da_dt += b_scale_mass * np.interp(r_loc, profile.r, da_dr) * dr_dt
        fac_b = 1.0 - np.exp(nu_l - 3.0 * a_l)
        beta_tot[..., 0] += -vx * fac_b
        beta_tot[..., 1] += -vy * fac_b
        beta_tot[..., 2] += -vz * fac_b

    r_box = np.sqrt(wrap(xg - c_mid) ** 2 + wrap(yg - c_mid) ** 2 + wrap(zg - c_mid) ** 2)
    r_in, r_out = r_in_frac * c_mid, r_out_frac * c_mid
    t_w = np.clip((r_box - r_in) / max(r_out - r_in, 1e-6), 0.0, 1.0)
    ramp = t_w * t_w * (3.0 - 2.0 * t_w)
    w_int = 1.0 - ramp
    r_safe = np.maximum(r_box, 0.25 * c_mid)
    n_mass_init = len(centers) * b_scale_mass
    a_init_mono = n_mass_init * np.interp(r_safe, profile.r, profile.a)
    nu_init_mono = n_mass_init * np.interp(r_safe, profile.r, profile.nu)
    a_tot = w_int * a_tot + (1.0 - w_int) * a_init_mono
    nu_tot = w_int * nu_tot + (1.0 - w_int) * nu_init_mono
    da_dt = w_int * da_dt
    beta_tot = w_int[..., None] * beta_tot

    n_eff_sponge = abs(sum(baryon_signs)) * b_scale_mass
    a_sp = n_eff_sponge * np.interp(r_safe, profile.r, profile.a)
    nu_sp = n_eff_sponge * np.interp(r_safe, profile.r, profile.nu)
    sig_ramp = (sigma_max * (ramp ** 2)).astype(np.float32)
    sponge_vec4 = np.zeros(shape + (4,), dtype=np.float32)
    sponge_vec4[..., 0] = sig_ramp
    sponge_vec4[..., 1] = np.exp(a_sp).astype(np.float32)
    sponge_vec4[..., 2] = np.exp(nu_sp).astype(np.float32)
    sponge_vec4[..., 3] = sig_ramp

    def cluster_rotor(
        cx: float,
        cy: float,
        cz: float,
        vel: tuple[float, float, float],
        tilt_x: float,
        iso_phi: float,
        b_sign: int,
        is_second: bool,
        t_eval: float,
    ) -> np.ndarray:
        vx, vy, vz = vel
        dx = (xg - cx) - vx * t_eval
        dy = (yg - cy) - vy * t_eval
        dz = (zg - cz) - vz * t_eval
        v2 = vx * vx + vy * vy + vz * vz
        v_mag = float(np.sqrt(v2))
        gv = 1.0 / float(np.sqrt(max(1.0 - v2, 1e-6)))
        if v_mag > 1e-12:
            v_dot = (vx * dx + vy * dy + vz * dz) / v_mag
            bx = dx + (gv - 1.0) * v_dot * (vx / v_mag)
            by0 = dy + (gv - 1.0) * v_dot * (vy / v_mag)
            bz0 = dz + (gv - 1.0) * v_dot * (vz / v_mag)
        else:
            bx, by0, bz0 = dx, dy, dz
        ct, st = np.cos(tilt_x), np.sin(tilt_x)
        by = ct * by0 - st * bz0
        bz = st * by0 + ct * bz0
        r_raw = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
        f_loc = float(b_sign) * w_int * np.interp(r_raw / r_stretch, profile.r, profile.f)
        inv_r = 1.0 / np.maximum(r_raw, 1e-12)
        nx_h, ny_h, nz_h = bx * inv_r, by * inv_r, bz * inv_r
        if baryon_per_cluster == 2:
            denom = 1.0 + nz_h * nz_h
            mx = (nx_h * nx_h - ny_h * ny_h) / denom
            my = (2.0 * nx_h * ny_h) / denom
            mz = (2.0 * nz_h) / denom
        else:
            mx, my, mz = nx_h, ny_h, nz_h
        cp, sp = np.cos(iso_phi), np.sin(iso_phi)
        if is_second and isospin_axis == "x":
            mx_rot = mx
            my_rot = cp * my - sp * mz
            mz_rot = sp * my + cp * mz
        elif is_second and isospin_axis == "y":
            mx_rot = cp * mx + sp * mz
            my_rot = my
            mz_rot = -sp * mx + cp * mz
        else:
            mx_rot = cp * mx - sp * my
            my_rot = sp * mx + cp * my
            mz_rot = mz
        sf = np.sin(f_loc)
        return np.stack((np.cos(f_loc), mx_rot * sf, my_rot * sf, mz_rot * sf), axis=-1)

    def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        a0, a1, a2, a3 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        b0, b1, b2, b3 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
        return np.stack((
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 - a2 * b3 + a3 * b2,
            a0 * b2 + a2 * b0 - a3 * b1 + a1 * b3,
            a0 * b3 + a3 * b0 - a1 * b2 + a2 * b1,
        ), axis=-1)

    def composite_rotor(t_eval: float) -> np.ndarray:
        r0 = cluster_rotor(*centers[0], velocities[0], tilts_x[0], iso_rots[0], baryon_signs[0], False, t_eval)
        r1 = cluster_rotor(*centers[1], velocities[1], tilts_x[1], iso_rots[1], baryon_signs[1], True, t_eval)
        u_raw = 0.5 * (quat_mul(r0, r1) + quat_mul(r1, r0))
        return u_raw / np.maximum(np.linalg.norm(u_raw, axis=-1, keepdims=True), 1e-12)

    dt_fd = 1e-5
    if vacuum_only:
        u0_arr = np.zeros(shape + (4,), dtype=np.float64)
        u0_arr[..., 0] = 1.0
        du_dt_arr = np.zeros(shape + (4,), dtype=np.float64)
    else:
        u0_arr = composite_rotor(0.0)
        du_dt_arr = (composite_rotor(+dt_fd) - composite_rotor(-dt_fd)) / (2.0 * dt_fd)

    psi = np.exp(a_tot)
    lapse_arr = np.exp(nu_tot)
    det_s = psi ** 3

    def d_cent(arr: np.ndarray, axis: int) -> np.ndarray:
        return (np.roll(arr, -1, axis=axis) - np.roll(arr, +1, axis=axis)) / (2.0 * h)

    dpsi = [d_cent(psi, a) for a in range(3)]
    dbeta = [[d_cent(beta_tot[..., b], a) for b in range(3)] for a in range(3)]
    adv_psi = sum(beta_tot[..., a] * dpsi[a] for a in range(3)) / np.maximum(psi, 1e-6)
    diag_adv = da_dt - adv_psi
    a_rem = np.zeros(shape + (3, 3), dtype=np.float64)
    for i in range(3):
        a_rem[..., i, i] = diag_adv
        for j in range(3):
            a_rem[..., i, j] -= 0.5 * (dbeta[j][i] + dbeta[i][j])
    tr_a = a_rem[..., 0, 0] + a_rem[..., 1, 1] + a_rem[..., 2, 2]
    scale = (det_s / np.maximum(lapse_arr * psi, 1e-6))[..., None, None]
    p_mat = scale * (a_rem - tr_a[..., None, None] * np.eye(3))

    # Covariant Skyrme conjugate momentum `pi_chiral = det(S) * I((L_t - beta^i L_i) / N) * U` in pure NumPy.
    # Compute `L_c^a` on `u0_arr` using exact `Even+` product (`yz*zx = -xy`).
    def q_rev(q: np.ndarray) -> np.ndarray:
        out = q.copy()
        out[..., 1:] = -out[..., 1:]
        return out

    def edge_cur_np(ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        m = ua + ub
        m = m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-5)
        return quat_mul((ub - ua) / h, q_rev(m))[..., 1:]

    lc = []
    for axis in range(3):
        uf = np.roll(u0_arr, -1, axis=axis)
        ub = np.roll(u0_arr, +1, axis=axis)
        lc.append(0.5 * (edge_cur_np(u0_arr, uf) + edge_cur_np(ub, u0_arr)))
    l_t = quat_mul(du_dt_arr, q_rev(u0_arr))[..., 1:]
    l_adv = sum(beta_tot[..., a:a + 1] * lc[a] for a in range(3))
    l_perp = (l_t - l_adv) / np.maximum(lapse_arr, 1e-5)[..., None]

    # For conformal metric `g^{ij} = psi^{-2} delta^{ij}`, `I(w) = c2 w + c4 psi^{-2} sum_i [L_i, [w, L_i]]`.
    # In `Even+` (`[a, b] = -(a x b)` for `(yz, zx, xy)`), `[L_i, [w, L_i]] = |L_i|^2 w - (w . L_i) L_i`.
    inv_psi2 = 1.0 / np.maximum(psi * psi, 1e-8)
    pi_om = c2 * l_perp
    for a in range(3):
        la = lc[a]
        la2 = np.sum(la * la, axis=-1, keepdims=True)
        w_dot = np.sum(l_perp * la, axis=-1, keepdims=True)
        pi_om = pi_om + (c4 * inv_psi2[..., None]) * (la2 * l_perp - w_dot * la)
    pi_om = det_s[..., None] * pi_om
    pi_om_q = np.concatenate((np.zeros(shape + (1,), dtype=np.float64), pi_om), axis=-1)
    pi_chiral_arr = quat_mul(pi_om_q, u0_arr)

    s_diag = np.zeros(shape + (3, 3), dtype=np.float64)
    for a in range(3):
        s_diag[..., a, a] = psi

    state_dict = dict(
        s0=_dir_from_vec(s_diag[..., 0]),
        s1=_dir_from_vec(s_diag[..., 1]),
        s2=_dir_from_vec(s_diag[..., 2]),
        p0=_pln_from_vec(p_mat[..., 0]),
        p1=_pln_from_vec(p_mat[..., 1]),
        p2=_pln_from_vec(p_mat[..., 2]),
        lapse=lapse_arr.astype(np.float32),
        pi_lapse=np.zeros(shape, dtype=np.float32),
        shift=_dir_from_vec(beta_tot),
        pi_shift=_pln_from_vec(np.zeros(shape + (3,), dtype=np.float64)),
        chiral=_chiral_from_isospin(u0_arr),
        pi_chiral=_chiral_from_isospin(pi_chiral_arr),
    )
    return state_dict, sponge_vec4, profile
