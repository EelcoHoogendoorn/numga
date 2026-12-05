"""Standalone interactive WebGPU page builder for a fourteen-dimensional toy universe.

Compiles fourteen-dimensional fermion and six-dimensional colour Yang–Mills compute shaders directly via
`numga.wgsl` across closed minimal-ideal subspaces (`96`-blade `LeptonHiggs` holding the electron and neutrino,
`96`-blade `QuarkTriplet` holding the three quark colours, and `32`-blade `ColorRotor` gluon links) alongside a
live two-component charged `W` boson field, a live `B = +1` Skyrmion proton surface, sparse quadratic
energy-density projection, a toggleable `z = 0` equatorial field slice, and a free-flight three-sphere portal
volumetric ray tracer. Every shader stays within WebGPU's guaranteed eight-storage-buffer baseline limit,
validates on the local `wgpu` device, and writes a self-contained interactive browser page to
`toy_universe_webgpu.html` via `python -m examples.standard_model.toy_universe.web`.
"""

from __future__ import annotations

import base64
from functools import cache
from pathlib import Path
import time

import numpy as np

from examples.standard_model.toy_universe import core, render, scenarios
from numga import stack
from numga.chains import MultiChain
from numga.wgsl import Shader
from numga.wgsl.page import encoded, packed, write_page
from numga.wgsl.runner import device

page_size = (480, 480)
page_path = Path(__file__).parent / "toy_universe_webgpu.html"

# Interactive directional W^+ packet parameters (launched from screen left `-x` toward the atom).
web_g_weak = 46.0
web_w_angle = 0.44
web_w_width = 0.68
web_w_kx = 1.75
web_w_charge = 2.4

# =============================================================================
# 1. Full 14D Cl(13, 1) and SU(3)_C GPU compute shaders (numga.wgsl)
# =============================================================================

_lepton_higgs_shader_source = """
struct DiracEntry {
    col: u32,
    val: f32,
    edge_info: u32,
}

struct SiteInfo {
    phi_half: f32,
    electron_1s: f32,
    electron_2px: f32,
    electron_2py: f32,
    parity: f32,
    quark_mode: f32,
    hodge_w: f32,
    anchor_v: u32,
}

var<storage, read> d_row: array<u32>;
var<storage, read> d_entries: array<DiracEntry>;
var<storage, read> site_pack: array<SiteInfo>;
var<storage, read> w_field: array<vec4<f32>>;
var<storage, read_write> state_a: array<Lepton>;
var<storage, read_write> state_b: array<Lepton>;
var<storage, read_write> simplex_out: array<vec4<f32>>;
var<uniform> dt: f32;
var<uniform> g_weak: f32;
var<uniform> c_s: f32;
var<uniform> c_p: f32;

fn apply_dirac(i: u32, use_b: u32) -> Lepton {
    let start = d_row[i];
    let stop = d_row[i + 1u];
    var acc = 0.0 * zero_lh;
    for (var k = start; k < stop; k++) {
        let entry = d_entries[k];
        if (use_b == 0u) {
            acc = acc + entry.val * state_a[entry.col];
        } else {
            acc = acc + entry.val * state_b[entry.col];
        }
    }
    return acc;
}

fn sinc_f(x: f32) -> f32 {
    if (abs(x) <= 1e-4) {
        return 1.0 - (x * x) / 6.0;
    }
    return sin(x) / x;
}

fn rho_el_of(a: Lepton, b: Lepton) -> f32 {
    let a0 = a.scalar_product(el_rev);
    let a1 = a.scalar_product(el_p_rev);
    let b0 = b.scalar_product(el_rev);
    let b1 = b.scalar_product(el_p_rev);
    return a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
}

fn rho_er_of(a: Lepton, b: Lepton) -> f32 {
    let a0 = a.scalar_product(er_rev);
    let a1 = a.scalar_product(er_p_rev);
    let b0 = b.scalar_product(er_rev);
    let b1 = b.scalar_product(er_p_rev);
    return a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
}

fn rho_nu_of(a: Lepton, b: Lepton) -> f32 {
    let a0 = a.scalar_product(nu_rev);
    let a1 = a.scalar_product(nu_p_rev);
    let b0 = b.scalar_product(nu_rev);
    let b1 = b.scalar_product(nu_p_rev);
    return a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
}

@compute @workgroup_size(64)
fn init_state(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let s = site_pack[i];
    let s2 = 0.70710678;
    let re_v = c_s * s.electron_1s + c_p * s.electron_2px;
    let im_v = c_p * s.electron_2py;
    let a_val = (s2 * re_v) * e_dirac_b + (s2 * im_v) * e_dirac_p;
    let b_val = (s2 * s.parity * re_v) * e_dirac_p - (s2 * s.parity * im_v) * e_dirac_b;
    state_a[i] = (a_val + 0.0 * zero_lh).cast(Lepton);
    state_b[i] = (b_val + 0.0 * zero_lh).cast(Lepton);
}

@compute @workgroup_size(64)
fn kick_b(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let a_i = state_a[i];
    let da = apply_dirac(i, 0u);
    let ma = (mass_op * a_i).cast(Lepton);
    state_b[i] = state_b[i] + (0.5 * dt) * (da + ma);
}

@compute @workgroup_size(64)
fn drift_a(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let b_i = state_b[i];
    let db = apply_dirac(i, 1u);
    let mb = (mass_op * b_i).cast(Lepton);
    state_a[i] = state_a[i] - dt * (-db + mb);
}

@compute @workgroup_size(64)
fn em_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let phi = site_pack[i].phi_half;
    let c1 = cos(0.5 * phi);
    let s1 = sin(0.5 * phi);
    let c2 = cos(-(1.0 / 6.0) * phi);
    let s2 = sin(-(1.0 / 6.0) * phi);

    var a_i = state_a[i];
    a_i = ((c1 * one + s1 * b_de) * a_i).cast(Lepton);
    a_i = ((c2 * one + s2 * b_ru) * a_i).cast(Lepton);
    a_i = ((c2 * one + s2 * b_gv) * a_i).cast(Lepton);
    a_i = ((c2 * one + s2 * b_bw) * a_i).cast(Lepton);
    state_a[i] = a_i;

    var b_i = state_b[i];
    b_i = ((c1 * one + s1 * b_de) * b_i).cast(Lepton);
    b_i = ((c2 * one + s2 * b_ru) * b_i).cast(Lepton);
    b_i = ((c2 * one + s2 * b_gv) * b_i).cast(Lepton);
    b_i = ((c2 * one + s2 * b_bw) * b_i).cast(Lepton);
    state_b[i] = b_i;
}

@compute @workgroup_size(64)
fn weak_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let s = site_pack[i];
    let wf = w_field[s.anchor_v];
    let w1 = wf.x;
    let w2 = wf.y;
    let r2 = w1 * w1 + w2 * w2;
    let dt_w = 0.5 * dt;

    let a_i = state_a[i];
    let b_i = state_b[i];
    let q_old = -(rho_el_of(a_i, b_i) + rho_er_of(a_i, b_i));

    let w1a = (w1_op * a_i).cast(Lepton);
    let w2a = (w2_op * a_i).cast(Lepton);
    let w1b = (w1_op * b_i).cast(Lepton);
    let w2b = (w2_op * b_i).cast(Lepton);
    let j1 = (w1a * phase_j).scalar_product(a_i.reverse()) + (w1b * phase_j).scalar_product(b_i.reverse());
    let j2 = (w2a * phase_j).scalar_product(a_i.reverse()) + (w2b * phase_j).scalar_product(b_i.reverse());

    let r = sqrt(r2 + 1e-30);
    let alpha = 0.5 * dt_w * g_weak * r;
    let c1 = (dt_w * g_weak) * sinc_f(alpha);
    let sh = sinc_f(0.5 * alpha);
    let c2 = 0.5 * (dt_w * g_weak) * (dt_w * g_weak) * sh * sh;
    let r2c = 0.25 * c2 * r2;

    let a_new = a_i - c1 * (w1 * w1a + w2 * w2a) - r2c * (pl_op * a_i).cast(Lepton);
    let b_new = b_i - c1 * (w1 * w1b + w2 * w2b) - r2c * (pl_op * b_i).cast(Lepton);
    state_a[i] = a_new;
    state_b[i] = b_new;

    let q_new = -(rho_el_of(a_new, b_new) + rho_er_of(a_new, b_new));
    simplex_out[i] = vec4<f32>(j1, j2, q_new - q_old, 0.0);
}

@compute @workgroup_size(64)
fn simplex_density(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let a_i = state_a[i];
    let b_i = state_b[i];
    let rel = rho_el_of(a_i, b_i);
    let rer = rho_er_of(a_i, b_i);
    let rnu = rho_nu_of(a_i, b_i);
    simplex_out[i] = vec4<f32>(rel, rer, rnu, -(rel + rer));
}
"""

_ym_face_shader_source = """
struct FaceInfo {
    e0: u32,
    e1: u32,
    e2: u32,
    signs_mask: u32,
    w_f: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

var<storage, read> face_info: array<FaceInfo>;
var<storage, read> u_edge: array<ColorRotor>;
var<storage, read_write> face_projs: array<ColorBiv>;
var<storage, read_write> face_curv: array<f32>;
var<uniform> n_faces: u32;

fn proj_su3(b: ColorBiv) -> ColorBiv {
    let p0 = (2.0 * b.scalar_product(g0)) * g0 + (2.0 * b.scalar_product(g1)) * g1;
    let p1 = (2.0 * b.scalar_product(g2)) * g2 + (2.0 * b.scalar_product(g3)) * g3;
    let p2 = (2.0 * b.scalar_product(g4)) * g4 + (2.0 * b.scalar_product(g5)) * g5;
    let p3 = (2.0 * b.scalar_product(g6)) * g6 + (2.0 * b.scalar_product(g7)) * g7;
    return (p0 + p1) + (p2 + p3);
}

@compute @workgroup_size(64)
fn face_force(@builtin(global_invocation_id) id: vec3<u32>) {
    let f = id.x;
    if (f >= n_faces) { return; }
    let fi = face_info[f];
    var l0 = u_edge[fi.e0];
    if ((fi.signs_mask & 1u) == 0u) { l0 = l0.reverse(); }
    var l1 = u_edge[fi.e1];
    if ((fi.signs_mask & 2u) == 0u) { l1 = l1.reverse(); }
    var l2 = u_edge[fi.e2];
    if ((fi.signs_mask & 4u) == 0u) { l2 = l2.reverse(); }

    let h0 = ((l0 * l1).cast(ColorRotor) * l2).cast(ColorRotor);
    let b0 = h0.cast(ColorBiv);
    let t1 = (l0.reverse() * b0).cast(ColorRotor);
    let b1 = (t1 * l0).cast(ColorBiv);
    let t2 = (l2 * b0).cast(ColorRotor);
    let b2 = (t2 * l2.reverse()).cast(ColorBiv);

    face_projs[3u * f + 0u] = fi.w_f * proj_su3(b0);
    face_projs[3u * f + 1u] = fi.w_f * proj_su3(b1);
    face_projs[3u * f + 2u] = fi.w_f * proj_su3(b2);
    let sc = h0.scalar_product(one_r);
    face_curv[f] = sqrt(max(2.0 * (1.0 - sc), 0.0));
}
"""

# edge_geom = (w_e, r_mid, pulse_dist, 0) where pulse_dist is geodesic distance from an asymmetric core lobe.
_ym_edge_shader_source = """
var<storage, read> ef_row: array<u32>;
var<storage, read> ef_entries: array<vec2<u32>>;
var<storage, read> edge_geom: array<vec4<f32>>;
var<storage, read> face_projs: array<ColorBiv>;
var<storage, read_write> u_edge: array<ColorRotor>;
var<storage, read_write> e_gluon: array<ColorBiv>;
var<storage, read_write> edge_mat: array<vec4<f32>>;
var<uniform> dt: f32;
var<uniform> g_ym: f32;
var<uniform> r_center: f32;
var<uniform> width: f32;
var<uniform> scale_rg: f32;
var<uniform> scale_gb: f32;
var<uniform> excite_scale: f32;

fn exp_su3(biv: ColorBiv) -> ColorRotor {
    let bs = 0.0625 * biv;
    let b2 = (bs * bs).cast(ColorRotor);
    let b3 = (b2 * bs).cast(ColorRotor);
    let b4 = (b2 * b2).cast(ColorRotor);
    var u = one_r + bs.cast(ColorRotor) + 0.5 * b2 + (1.0 / 6.0) * b3 + (1.0 / 24.0) * b4;
    u = (u * u).cast(ColorRotor);
    u = (u * u).cast(ColorRotor);
    u = (u * u).cast(ColorRotor);
    return (u * u).cast(ColorRotor);
}

fn rot_vec(u: ColorRotor, ur: ColorRotor, v: ColorVec) -> ColorVec {
    let t = (ur * v).cast(ColorOdd);
    return (t * u).cast(ColorVec) - v;
}

fn write_mat(e: u32, u: ColorRotor, eg: ColorBiv, w_e: f32) {
    let ur = u.reverse();
    let d0 = rot_vec(u, ur, v0);
    let d1 = rot_vec(u, ur, v1);
    let d2 = rot_vec(u, ur, v2);
    let d3 = rot_vec(u, ur, v3);
    let d4 = rot_vec(u, ur, v4);
    let d5 = rot_vec(u, ur, v5);
    var m = array<f32, 36>(
        d0.scalar_product(v0), d1.scalar_product(v0), d2.scalar_product(v0), d3.scalar_product(v0), d4.scalar_product(v0), d5.scalar_product(v0),
        d0.scalar_product(v1), d1.scalar_product(v1), d2.scalar_product(v1), d3.scalar_product(v1), d4.scalar_product(v1), d5.scalar_product(v1),
        d0.scalar_product(v2), d1.scalar_product(v2), d2.scalar_product(v2), d3.scalar_product(v2), d4.scalar_product(v2), d5.scalar_product(v2),
        d0.scalar_product(v3), d1.scalar_product(v3), d2.scalar_product(v3), d3.scalar_product(v3), d4.scalar_product(v3), d5.scalar_product(v3),
        d0.scalar_product(v4), d1.scalar_product(v4), d2.scalar_product(v4), d3.scalar_product(v4), d4.scalar_product(v4), d5.scalar_product(v4),
        d0.scalar_product(v5), d1.scalar_product(v5), d2.scalar_product(v5), d3.scalar_product(v5), d4.scalar_product(v5), d5.scalar_product(v5)
    );
    let base = 10u * e;
    for (var k = 0u; k < 9u; k++) {
        edge_mat[base + k] = vec4<f32>(m[4u * k], m[4u * k + 1u], m[4u * k + 2u], m[4u * k + 3u]);
    }
    let e_sq = max(eg.scalar_product(eg.reverse()), 0.0);
    let e_density_sq = (g_ym * g_ym) * e_sq / max(w_e * w_e, 1e-12);
    edge_mat[base + 9u] = vec4<f32>(e_density_sq, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn init_ym(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= arrayLength(&edge_geom)) { return; }
    let eg = edge_geom[e];
    let z = (eg.y - r_center) / width;
    let env = exp(-0.5 * z * z);
    let biv = ((scale_rg * env) * g0 + (scale_gb * env) * g5).cast(ColorBiv);
    let u = exp_su3(biv);
    u_edge[e] = u;
    e_gluon[e] = zero_biv;
    write_mat(e, u, zero_biv, eg.x);
}

@compute @workgroup_size(64)
fn excite_gluon(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= arrayLength(&edge_geom)) { return; }
    let eg = edge_geom[e];
    // Compact asymmetric SU(3) chromoelectric impulse focused beside the proton core.
    let z = eg.z / 0.52;
    let env = exp(-0.5 * z * z);
    let kick = ((excite_scale * env) * (0.90 * g0 + 0.70 * g5 + 0.45 * g3)).cast(ColorBiv);
    let eg_new = e_gluon[e] + eg.x * kick;
    e_gluon[e] = eg_new;
    write_mat(e, u_edge[e], eg_new, eg.x);
}

@compute @workgroup_size(64)
fn ym_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= arrayLength(&edge_geom)) { return; }
    let w_e = edge_geom[e].x;
    let start = ef_row[e];
    let stop = ef_row[e + 1u];
    var force = zero_biv;
    for (var k = start; k < stop; k++) {
        let ent = ef_entries[k];
        if (ent.y == 0u) {
            force = force + face_projs[ent.x];
        } else {
            force = force - face_projs[ent.x];
        }
    }
    let eg_next = e_gluon[e] + (dt / (g_ym * g_ym)) * force;
    let biv = ((dt * g_ym * g_ym) / max(w_e, 1e-8)) * eg_next;
    var u_next = (exp_su3(biv) * u_edge[e]).cast(ColorRotor);
    let n2 = max(u_next.scalar_product(u_next.reverse()), 1e-12);
    u_next = (1.0 / sqrt(n2)) * u_next;
    e_gluon[e] = eg_next;
    u_edge[e] = u_next;
    write_mat(e, u_next, eg_next, w_e);
}
"""

_quark_shader_source = """
struct DiracEntry {
    col: u32,
    val: f32,
    edge_info: u32,
}

struct SiteInfo {
    phi_half: f32,
    electron_1s: f32,
    electron_2px: f32,
    electron_2py: f32,
    parity: f32,
    quark_mode: f32,
    hodge_w: f32,
    anchor_v: u32,
}

var<storage, read> d_row: array<u32>;
var<storage, read> d_entries: array<DiracEntry>;
var<storage, read> site_pack: array<SiteInfo>;
var<storage, read> v_bag_mass: array<vec4<f32>>;
var<storage, read> edge_mat: array<vec4<f32>>;
var<storage, read_write> state_a: array<Quark>;
var<storage, read_write> state_b: array<Quark>;
var<uniform> dt: f32;

fn mat_elem(base: u32, r: u32, c: u32) -> f32 {
    let idx = r * 6u + c;
    let v = edge_mat[base + (idx >> 2u)];
    return v[idx & 3u];
}

fn apply_dirac_su3(i: u32, use_b: u32) -> Quark {
    let start = d_row[i];
    let stop = d_row[i + 1u];
    var acc = 0.0 * zero_q;
    var dc = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k = start; k < stop; k++) {
        let entry = d_entries[k];
        var st = state_a[entry.col];
        if (use_b != 0u) {
            st = state_b[entry.col];
        }
        acc = acc + entry.val * st;
        let dir_code = entry.edge_info & 3u;
        if (dir_code != 0u) {
            let e_base = 10u * (entry.edge_info >> 2u);
            var c_in = array<f32, 6>(
                st.scalar_product(q0_r), st.scalar_product(q1_r),
                st.scalar_product(q2_r), st.scalar_product(q3_r),
                st.scalar_product(q4_r), st.scalar_product(q5_r)
            );
            for (var r = 0u; r < 6u; r++) {
                var s_val = 0.0;
                for (var c = 0u; c < 6u; c++) {
                    let m_rc = select(mat_elem(e_base, c, r), mat_elem(e_base, r, c), dir_code == 1u);
                    s_val += m_rc * c_in[c];
                }
                dc[r] += entry.val * s_val;
            }
        }
    }
    let su3_corr = (dc[0] * q0 + dc[1] * q1 + dc[2] * q2 + dc[3] * q3 + dc[4] * q4 + dc[5] * q5).cast(Quark);
    return acc + su3_corr;
}

@compute @workgroup_size(64)
fn init_state(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let s = site_pack[i];
    let s2 = 0.70710678;
    state_a[i] = ((s2 * s.quark_mode) * q0 + 0.0 * zero_q).cast(Quark);
    state_b[i] = ((s2 * s.parity * s.quark_mode) * q1 + 0.0 * zero_q).cast(Quark);
}

@compute @workgroup_size(64)
fn kick_b(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let s = site_pack[i];
    let mq = v_bag_mass[s.anchor_v].x;
    let a_i = state_a[i];
    state_b[i] = state_b[i] + (0.5 * dt) * (apply_dirac_su3(i, 0u) + mq * a_i);
}

@compute @workgroup_size(64)
fn em_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let phi = site_pack[i].phi_half;
    let c1 = cos(0.5 * phi);
    let s1 = sin(0.5 * phi);
    let c2 = cos(-(1.0 / 6.0) * phi);
    let s2 = sin(-(1.0 / 6.0) * phi);

    var a_i = state_a[i];
    a_i = ((c1 * one + s1 * b_de) * a_i).cast(Quark);
    a_i = ((c2 * one + s2 * b_ru) * a_i).cast(Quark);
    a_i = ((c2 * one + s2 * b_gv) * a_i).cast(Quark);
    a_i = ((c2 * one + s2 * b_bw) * a_i).cast(Quark);
    state_a[i] = a_i;

    var b_i = state_b[i];
    b_i = ((c1 * one + s1 * b_de) * b_i).cast(Quark);
    b_i = ((c2 * one + s2 * b_ru) * b_i).cast(Quark);
    b_i = ((c2 * one + s2 * b_gv) * b_i).cast(Quark);
    b_i = ((c2 * one + s2 * b_bw) * b_i).cast(Quark);
    state_b[i] = b_i;
}

@compute @workgroup_size(64)
fn drift_a(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&site_pack)) { return; }
    let s = site_pack[i];
    let mq = v_bag_mass[s.anchor_v].x;
    let b_i = state_b[i];
    state_a[i] = state_a[i] - dt * (-apply_dirac_su3(i, 1u) + mq * b_i);
}
"""

_quark_density_shader_source = """
var<storage, read> state_a: array<Quark>;
var<storage, read> state_b: array<Quark>;
var<storage, read_write> quark_dens: array<vec4<f32>>;
var<uniform> n_simplices: u32;

@compute @workgroup_size(64)
fn simplex_density(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= n_simplices) { return; }
    let a_i = state_a[i];
    let b_i = state_b[i];
    let ar0 = a_i.scalar_product(q0_r); let ar1 = a_i.scalar_product(q1_r);
    let br0 = b_i.scalar_product(q0_r); let br1 = b_i.scalar_product(q1_r);
    let ag0 = a_i.scalar_product(q2_r); let ag1 = a_i.scalar_product(q3_r);
    let bg0 = b_i.scalar_product(q2_r); let bg1 = b_i.scalar_product(q3_r);
    let ab0 = a_i.scalar_product(q4_r); let ab1 = a_i.scalar_product(q5_r);
    let bb0 = b_i.scalar_product(q4_r); let bb1 = b_i.scalar_product(q5_r);
    let rr = ar0 * ar0 + ar1 * ar1 + br0 * br0 + br1 * br1;
    let rg = ag0 * ag0 + ag1 * ag1 + bg0 * bg0 + bg1 * bg1;
    let rb = ab0 * ab0 + ab1 * ab1 + bb0 * bb0 + bb1 * bb1;
    quark_dens[i] = vec4<f32>(rr, rg, rb, rr + rg + rb);
}
"""

# =============================================================================
# 2. Live W boson, live B = +1 Skyrmion, sparse quadratic projection, and tracer
# =============================================================================

# Live charged W boson field `(W_1, W_2, Pi_1, Pi_2)` on vertices (7 storage buffers + 1 uniform).
w_boson_shader_source = """
struct SparseEntry {
    col: u32,
    val: f32,
}

struct VertexGeom {
    hodge0: f32,
    radius: f32,
    phi_em_half: f32,
    shell_gain: f32,
    w1_init: f32,
    w2_init: f32,
    p1_init: f32,
    p2_init: f32,
}

struct WParams {
    dt: f32,
    m_w_sq: f32,
    g_weak: f32,
    inject_scale: f32,
}

@group(0) @binding(0) var<storage, read> lw_row: array<u32>;
@group(0) @binding(1) var<storage, read> lw_entries: array<SparseEntry>;
@group(0) @binding(2) var<storage, read> a_row: array<u32>;
@group(0) @binding(3) var<storage, read> a_entries: array<SparseEntry>;
@group(0) @binding(4) var<storage, read> v_geom: array<VertexGeom>;
@group(0) @binding(5) var<storage, read> simplex_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> w_field: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> params: WParams;

@compute @workgroup_size(64)
fn w_init_packet(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    let g = v_geom[v];
    w_field[v] = vec4<f32>(g.w1_init, g.w2_init, g.p1_init, g.p2_init);
}

@compute @workgroup_size(64)
fn w_init_zero(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    w_field[v] = vec4<f32>(0.0);
}

@compute @workgroup_size(64)
fn w_inject_packet(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    let g = v_geom[v];
    w_field[v] = w_field[v] + params.inject_scale * vec4<f32>(g.w1_init, g.w2_init, g.p1_init, g.p2_init);
}

@compute @workgroup_size(64)
fn w_kg_kick(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    let start = lw_row[v];
    let stop = lw_row[v + 1u];
    var lap1 = 0.0;
    var lap2 = 0.0;
    for (var k = start; k < stop; k++) {
        let ent = lw_entries[k];
        let wf = w_field[ent.col];
        lap1 += ent.val * wf.x;
        lap2 += ent.val * wf.y;
    }
    let h0 = v_geom[v].hodge0;
    var cur = w_field[v];
    cur.z -= (0.5 * params.dt) * (lap1 + params.m_w_sq * h0 * cur.x);
    cur.w -= (0.5 * params.dt) * (lap2 + params.m_w_sq * h0 * cur.y);
    w_field[v] = cur;
}

@compute @workgroup_size(64)
fn w_em_half(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    let ang = v_geom[v].phi_em_half;
    let ca = cos(ang);
    let sa = sin(ang);
    let cur = w_field[v];
    w_field[v] = vec4<f32>(
        ca * cur.x - sa * cur.y,
        sa * cur.x + ca * cur.y,
        ca * cur.z - sa * cur.w,
        sa * cur.z + ca * cur.w,
    );
}

@compute @workgroup_size(64)
fn w_backreact(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    let start = a_row[v];
    let stop = a_row[v + 1u];
    var j1_v = 0.0;
    var j2_v = 0.0;
    var dq_v = 0.0;
    for (var k = start; k < stop; k++) {
        let ent = a_entries[k];
        let so = simplex_out[ent.col];
        j1_v += ent.val * so.x;
        j2_v += ent.val * so.y;
        dq_v += ent.val * so.z;
    }
    var cur = w_field[v];
    let w1 = cur.x;
    let w2 = cur.y;
    let r2 = w1 * w1 + w2 * w2;
    let dt_w = 0.5 * params.dt;
    let int_par = (dt_w * params.g_weak) * (w1 * j1_v + w2 * j2_v);
    let int_perp = -dq_v;
    var dp1 = (dt_w * params.g_weak) * j1_v;
    var dp2 = (dt_w * params.g_weak) * j2_v;
    if (r2 > 1e-18) {
        dp1 = (w1 * int_par - w2 * int_perp) / r2;
        dp2 = (w2 * int_par + w1 * int_perp) / r2;
    }
    cur.z += dp1;
    cur.w += dp2;
    w_field[v] = cur;
}

@compute @workgroup_size(64)
fn w_drift(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    let inv_h0 = 1.0 / max(v_geom[v].hodge0, 1e-8);
    var cur = w_field[v];
    cur.x += params.dt * (cur.z * inv_h0);
    cur.y += params.dt * (cur.w * inv_h0);
    w_field[v] = cur;
}
"""

# Live B = +1 Skyrmion tetrahedral Skyrme potential gradient (3 storage buffers + 1 uniform).
skyrme_tet_shader_source = """
struct SkyrmeTet {
    corners: vec4<u32>,
    phys_vol: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    gram: array<vec4<f32>, 4>,
}

struct SkyrmeParams {
    c4: f32,
    pion_mass_sq: f32,
    pad0: f32,
    pad1: f32,
}

@group(0) @binding(0) var<storage, read> skyrme_tets: array<SkyrmeTet>;
@group(0) @binding(1) var<storage, read> u_skyrme: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> tet_grad: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: SkyrmeParams;

@compute @workgroup_size(64)
fn tet_force(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x;
    if (t >= arrayLength(&skyrme_tets)) { return; }
    let st = skyrme_tets[t];
    var U = array<vec4<f32>, 4>(
        u_skyrme[st.corners.x],
        u_skyrme[st.corners.y],
        u_skyrme[st.corners.z],
        u_skyrme[st.corners.w],
    );
    let um = 0.25 * (U[0] + U[1] + U[2] + U[3]);
    let l2 = dot(um, um);
    let s = 1.0 / (l2 + 1e-8);

    var M: array<vec4<f32>, 4>;
    for (var a = 0u; a < 4u; a++) {
        M[a] = vec4<f32>(dot(U[a], U[0]), dot(U[a], U[1]), dot(U[a], U[2]), dot(U[a], U[3]));
    }
    var KM: array<vec4<f32>, 4>;
    for (var a = 0u; a < 4u; a++) {
        let ka = st.gram[a];
        KM[a] = vec4<f32>(
            dot(ka, vec4<f32>(M[0].x, M[1].x, M[2].x, M[3].x)),
            dot(ka, vec4<f32>(M[0].y, M[1].y, M[2].y, M[3].y)),
            dot(ka, vec4<f32>(M[0].z, M[1].z, M[2].z, M[3].z)),
            dot(ka, vec4<f32>(M[0].w, M[1].w, M[2].w, M[3].w)),
        );
    }
    var KMK: array<vec4<f32>, 4>;
    for (var a = 0u; a < 4u; a++) {
        let kma = KM[a];
        KMK[a] = vec4<f32>(
            dot(kma, st.gram[0]),
            dot(kma, st.gram[1]),
            dot(kma, st.gram[2]),
            dot(kma, st.gram[3]),
        );
    }
    let T1 = KM[0].x + KM[1].y + KM[2].z + KM[3].w;
    var T2 = 0.0;
    for (var a = 0u; a < 4u; a++) {
        T2 += dot(KM[a], vec4<f32>(KM[0][a], KM[1][a], KM[2][a], KM[3][a]));
    }
    let diff = T1 * T1 - T2;
    let s2 = s * s;
    let s4 = s2 * s2;
    let e2 = 0.5 * s2 * T1;
    let e4 = 0.5 * params.c4 * s4 * max(diff, 0.0);
    let a1 = 0.5 * s2 + select(0.0, params.c4 * s4 * T1, diff > 0.0);
    let a2 = select(0.0, -params.c4 * s4, diff > 0.0);

    let L = sqrt(l2 + 1e-12);
    let uhat = um / L;
    let pi_vec = (-0.25 * params.pion_mass_sq / L) * (vec4<f32>(1.0, 0.0, 0.0, 0.0) - uhat.x * uhat);
    let barrier_vec = (-0.5 * s * (2.0 * e2 + 4.0 * e4)) * um;

    let base = 4u * t;
    for (var a = 0u; a < 4u; a++) {
        let w_row = a1 * st.gram[a] + a2 * KMK[a];
        let wu = w_row.x * U[0] + w_row.y * U[1] + w_row.z * U[2] + w_row.w * U[3];
        tet_grad[base + a] = st.phys_vol * (2.0 * wu + barrier_vec + pi_vec);
    }
}
"""

# Live B = +1 Skyrmion geodesic velocity-Verlet stepper (7 storage buffers + 1 uniform).
skyrme_verlet_shader_source = """
struct SkyrmeInit {
    u_eq: vec4<f32>,
    v_breath: vec4<f32>,
    hodge0: f32,
    radius: f32,
    pad0: f32,
    pad1: f32,
}

struct VerletParams {
    dt: f32,
    m_vac: f32,
    m_core: f32,
    perturb_scale: f32,
}

@group(0) @binding(0) var<storage, read> v_tet_row: array<u32>;
@group(0) @binding(1) var<storage, read> v_tet_entries: array<u32>;
@group(0) @binding(2) var<storage, read> tet_grad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> skyrme_init: array<SkyrmeInit>;
@group(0) @binding(4) var<storage, read_write> u_skyrme: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> v_skyrme: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> v_bag_mass: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> params: VerletParams;

fn sinc_f(x: f32) -> f32 {
    if (abs(x) <= 1e-4) { return 1.0 - (x * x) / 6.0; }
    return sin(x) / x;
}

fn gather_grad(v: u32) -> vec4<f32> {
    let start = v_tet_row[v];
    let stop = v_tet_row[v + 1u];
    var g = vec4<f32>(0.0);
    for (var k = start; k < stop; k++) {
        g += tet_grad[v_tet_entries[k]];
    }
    return g;
}

fn write_bag(v: u32, u: vec4<f32>, si: SkyrmeInit) {
    let blend = clamp(0.5 * (1.0 + u.x), 0.0, 1.0);
    let mq = params.m_core + (params.m_vac - params.m_core) * blend;
    let cw = max(-u.x, 0.0) * si.hodge0;
    v_bag_mass[v] = vec4<f32>(mq, cw, cw * si.radius, u.x);
}

@compute @workgroup_size(64)
fn init_skyrmion(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&skyrme_init)) { return; }
    let si = skyrme_init[v];
    u_skyrme[v] = si.u_eq;
    v_skyrme[v] = vec4<f32>(0.0);
    write_bag(v, si.u_eq, si);
}

@compute @workgroup_size(64)
fn perturb_proton(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&skyrme_init)) { return; }
    let si = skyrme_init[v];
    let u = u_skyrme[v];
    var v_new = v_skyrme[v] + params.perturb_scale * si.v_breath;
    v_new = v_new - dot(v_new, u) * u;
    v_skyrme[v] = v_new;
}

@compute @workgroup_size(64)
fn verlet_half_drift(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&skyrme_init)) { return; }
    let si = skyrme_init[v];
    let u = u_skyrme[v];
    let vel = v_skyrme[v];
    let g_raw = gather_grad(v);
    let g_tan = g_raw - dot(g_raw, u) * u;
    let f0 = -g_tan / max(si.hodge0, 1e-8);
    let v_half = vel + (0.5 * params.dt) * f0;
    let spd = length(v_half);
    let ang = params.dt * spd;
    var u_next = cos(ang) * u + (params.dt * sinc_f(ang)) * v_half;
    let v_rot = (-sin(ang) * spd) * u + cos(ang) * v_half;
    u_next = u_next / max(length(u_next), 1e-8);
    u_skyrme[v] = u_next;
    v_skyrme[v] = v_rot;
    write_bag(v, u_next, si);
}

@compute @workgroup_size(64)
fn verlet_half_kick(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&skyrme_init)) { return; }
    let si = skyrme_init[v];
    let u = u_skyrme[v];
    let g_raw = gather_grad(v);
    let g_tan = g_raw - dot(g_raw, u) * u;
    let f1 = -g_tan / max(si.hodge0, 1e-8);
    var v_next = v_skyrme[v] + (0.5 * params.dt) * f1;
    v_next = v_next - dot(v_next, u) * u;
    v_skyrme[v] = v_next;
}
"""

# Vertex quadratic gluon energy density + static metric cache `(u_gluon_sq, shell_gain, inv_h0_sq, 0)` (8 storage + 1 uniform).
gluon_vertex_shader_source = """
struct SparseEntry {
    col: u32,
    val: f32,
}

struct VertexGeom {
    hodge0: f32,
    radius: f32,
    phi_em_half: f32,
    shell_gain: f32,
    w1_init: f32,
    w2_init: f32,
    p1_init: f32,
    p2_init: f32,
}

struct GluonParams {
    inv_g_ym_sq: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<storage, read> vf_row: array<u32>;
@group(0) @binding(1) var<storage, read> vf_entries: array<SparseEntry>;
@group(0) @binding(2) var<storage, read> ve_row: array<u32>;
@group(0) @binding(3) var<storage, read> ve_entries: array<SparseEntry>;
@group(0) @binding(4) var<storage, read> face_curv: array<f32>;
@group(0) @binding(5) var<storage, read> edge_mat: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> v_geom: array<VertexGeom>;
@group(0) @binding(7) var<storage, read_write> v_gluon: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> params: GluonParams;

@compute @workgroup_size(64)
fn gather_gluon(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_geom)) { return; }
    var b_curv = 0.0;
    let fs = vf_row[v];
    let fe = vf_row[v + 1u];
    for (var k = fs; k < fe; k++) {
        let ent = vf_entries[k];
        b_curv += ent.val * face_curv[ent.col];
    }
    var e_sq = 0.0;
    let es = ve_row[v];
    let ee = ve_row[v + 1u];
    for (var k = es; k < ee; k++) {
        let ent = ve_entries[k];
        e_sq += ent.val * edge_mat[10u * ent.col + 9u].x;
    }
    let energy_sq = max(b_curv * b_curv * params.inv_g_ym_sq + e_sq, 0.0);
    let h0 = max(v_geom[v].hodge0, 1e-6);
    v_gluon[v] = vec4<f32>(energy_sq, v_geom[v].shell_gain, 1.0 / (h0 * h0), 0.0);
}
"""

# Compact 3-storage-buffer pass packing live Skyrmion core `0.5*(1 - u_s)` and signed `(W_1, W_2)` for slice/isosurface.
meta_pack_shader_source = """
struct MetaParams {
    w_scale: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<storage, read> u_skyrme: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> v_meta: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: MetaParams;

@compute @workgroup_size(64)
fn pack_meta(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&u_skyrme)) { return; }
    let core_f = 0.5 * (1.0 - u_skyrme[v].x);
    let wf = w_field[v];
    let s = max(params.w_scale, 1e-6);
    v_meta[v] = vec4<f32>(core_f, clamp(wf.x / s, -1.5, 1.5), clamp(wf.y / s, -1.5, 1.5), 0.0);
}
"""

# Sparse quadratic energy-density vertex projection pass (8 storage buffers + 1 uniform).
project_shader_source = """
struct GatherEntry {
    col: u32,
    weight: f32,
}

struct ProjParams {
    elec_scale: f32,
    nu_sq_scale: f32,
    quark_scale: f32,
    gluon_sq_scale: f32,
    w_energy_scale: f32,
    m_w_sq: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<storage, read> v_row: array<u32>;
@group(0) @binding(1) var<storage, read> v_entries: array<GatherEntry>;
@group(0) @binding(2) var<storage, read> lep_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> quark_dens: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> w_field: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> v_gluon: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> v_fields: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> v_quark: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> params: ProjParams;

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&v_gluon)) { return; }
    let start = v_row[v];
    let stop = v_row[v + 1u];
    var el = 0.0;
    var nu = 0.0;
    var qr = vec4<f32>(0.0);
    for (var k = start; k < stop; k++) {
        let e = v_entries[k];
        let lo = lep_out[e.col];
        el += e.weight * (lo.x + lo.y);
        nu += e.weight * lo.z;
        qr += e.weight * quark_dens[e.col];
    }
    let gl = v_gluon[v];
    let inv_h0_sq = gl.z;
    let wf = w_field[v];
    // Quadratic Klein-Gordon W^+ energy density, quadratic neutrino density, and quadratic SU(3) energy.
    let u_w = 0.5 * ((wf.z * wf.z + wf.w * wf.w) * inv_h0_sq + params.m_w_sq * (wf.x * wf.x + wf.y * wf.y));
    let u_nu = nu * nu;
    let u_gl = gl.x;

    let el_r = max(el / max(params.elec_scale, 1e-10), 0.0);
    let nu_r = max(u_nu / max(params.nu_sq_scale, 1e-12), 0.0);
    let gl_r = max(u_gl / max(params.gluon_sq_scale, 1e-10), 0.0);
    let wk_r = max(u_w / max(params.w_energy_scale, 1e-10), 0.0);

    let el_n = 1.25 * el_r / (1.0 + 0.45 * el_r);
    let nu_n = 1.25 * nu_r / (1.0 + 0.55 * nu_r);
    let gl_n = 1.25 * gl_r / (1.0 + 0.55 * gl_r);
    let wk_n = 1.25 * wk_r / (1.0 + 0.55 * wk_r);
    v_fields[v] = vec4<f32>(el_n, nu_n, gl_n, wk_n);

    let qs = max(params.quark_scale, 1e-10);
    let qn = clamp(qr / qs, vec4<f32>(0.0), vec4<f32>(1.5));
    v_quark[v] = vec4<f32>(qn.x, qn.y, qn.z, clamp(qn.x + qn.y + qn.z, 0.0, 1.5));
}
"""

# Single-thread live observable reduction (7 storage buffers).
stats_shader_source = """
struct SparseEntry {
    col: u32,
    val: f32,
}

@group(0) @binding(0) var<storage, read> a_row: array<u32>;
@group(0) @binding(1) var<storage, read> a_entries: array<SparseEntry>;
@group(0) @binding(2) var<storage, read> lep_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> quark_dens: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> w_field: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> v_bag_mass: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stats_out: array<f32>;

@compute @workgroup_size(1)
fn reduce_stats(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x > 0u) { return; }
    let n_v = arrayLength(&w_field);
    var p_e = 0.0;
    var p_nu = 0.0;
    var q_lep = 0.0;
    var q_w = 0.0;
    var p_r = 0.0;
    var p_g = 0.0;
    var p_b = 0.0;
    var cw_sum = 0.0;
    var cwr_sum = 0.0;
    for (var v = 0u; v < n_v; v++) {
        let wf = w_field[v];
        q_w += wf.x * wf.w - wf.y * wf.z;
        let bm = v_bag_mass[v];
        cw_sum += bm.y;
        cwr_sum += bm.z;
        let start = a_row[v];
        let stop = a_row[v + 1u];
        for (var k = start; k < stop; k++) {
            let ent = a_entries[k];
            let lo = lep_out[ent.col];
            let qd = quark_dens[ent.col];
            p_e += ent.val * (lo.x + lo.y);
            p_nu += ent.val * lo.z;
            q_lep += ent.val * lo.w;
            p_r += ent.val * qd.x;
            p_g += ent.val * qd.y;
            p_b += ent.val * qd.z;
        }
    }
    stats_out[0] = p_e;
    stats_out[1] = p_nu;
    stats_out[2] = q_w;
    stats_out[3] = q_lep;
    stats_out[4] = p_r;
    stats_out[5] = p_g;
    stats_out[6] = p_b;
    stats_out[7] = cwr_sum / max(cw_sum, 1e-8);
}
"""

# Eight-storage-buffer live S^3 portal volumetric tracer with real live Skyrmion isosurface and z = 0 field slice.
web_tracer_source = """
struct Tet {
    corners: array<u32, 4>,
    neighbours: array<u32, 4>,
    entries: array<u32, 4>,
    coframe: array<Plane, 4>,
}

var<storage, read> tets: array<Tet>;
var<storage, read> v_fields: array<vec4<f32>>;
var<storage, read> v_quark: array<vec4<f32>>;
var<storage, read> v_meta: array<vec4<f32>>;
var<storage, read> cell_verts: array<Point>;
var<storage, read> cell_edges: array<Point>;
var<storage, read_write> image: array<vec3<f32>>;
var<uniform> pixels: vec2<u32>;
var<uniform> camera_rotor: Motor;
var<uniform> start_tet: u32;
var<uniform> half_height: f32;
var<uniform> slice_on: f32;
var<uniform> proton_glass: f32;
var<uniform> elec_opacity: f32;
var<uniform> nu_opacity: f32;
var<uniform> quark_opacity: f32;
var<uniform> gluon_opacity: f32;
var<uniform> weak_opacity: f32;
var<uniform> grid_gain: f32;

fn p_dot(a: Point, b: Point) -> f32 {
    return a.dual_inverse() & b;
}

fn p_unit(a: Point) -> Point {
    return a / max(a.dual_inverse().norm(), 1e-7);
}

fn along(place: Point, toward: Point) -> Point {
    let tangent = toward - place * p_dot(place, toward);
    return p_unit(tangent);
}

fn vivid_skyrmion_colour(place: Point) -> vec3<f32> {
    let h = p_dot(place, origin);
    let radial = place - origin * h;
    let mag = max(radial.dual_inverse().norm(), 1e-6);
    let u = radial / mag;
    let nx = -(axis_x & u);
    let ny = -(axis_y & u);
    let nz = -(axis_z & u);
    let eq_scale = 1.0 / max(sqrt(max(1.0 - nz * nz, 0.0)), 0.16);
    let c0 = nx * eq_scale;
    let c1 = (-0.5 * nx + 0.8660254 * ny) * eq_scale;
    let c2 = (-0.5 * nx - 0.8660254 * ny) * eq_scale;
    let wheel = 0.5 + 0.5 * clamp(vec3<f32>(c0, c1, c2), vec3<f32>(-1.0), vec3<f32>(1.0));
    let vivid = pow(max(wheel, vec3<f32>(0.0)), vec3<f32>(1.15));
    let north = vec3<f32>(0.08, 0.94, 1.00);
    let south = vec3<f32>(1.00, 0.22, 0.28);
    let pole = select(south, north, nz >= 0.0);
    return mix(vivid, pole, pow(abs(nz), 1.15) * 0.68);
}

fn trace_600_cell(pos0: Point, fwd0: Point, right0: Point, up0: Point, across: vec2<f32>) -> vec3<f32> {
    if (grid_gain <= 1e-5) { return scene_bg; }
    var wire = vec3<f32>(0.0);
    let line_col = vec3<f32>(0.18, 0.24, 0.36);
    let node_col = vec3<f32>(0.34, 0.44, 0.60);
    let width = 0.0026 * half_height;
    let width_cut = width * 1.45;
    let n_edges = arrayLength(&cell_edges) / 2u;
    for (var i = 0u; i < n_edges; i++) {
        let a = cell_edges[2u * i];
        let b = cell_edges[2u * i + 1u];
        let af = p_dot(fwd0, a);
        let bf = p_dot(fwd0, b);
        if (af <= 0.02 || bf <= 0.02) { continue; }
        let pa = vec2<f32>(p_dot(right0, a), p_dot(up0, a)) / af;
        let pb = vec2<f32>(p_dot(right0, b), p_dot(up0, b)) / bf;
        let ab = pb - pa;
        let t = clamp(dot(across - pa, ab) / max(dot(ab, ab), 1e-10), 0.0, 1.0);
        let pix_dist = length(across - (pa + ab * t));
        if (pix_dist < width_cut) {
            let wa = (1.0 - t) / af;
            let wb = t / bf;
            let p_hit = p_unit(a * wa + b * wb);
            let theta = acos(clamp(p_dot(pos0, p_hit), -1.0, 1.0));
            let line_cov = 1.0 - smoothstep(width * 0.42, width * 1.35, pix_dist);
            let depth_fade = exp(-0.50 * theta) * smoothstep(3.14159, 3.04, theta);
            wire = max(wire, line_col * (line_cov * depth_fade));
        }
    }
    let rad = 0.0044 * half_height;
    let rad_cut = rad * 1.45;
    let n_verts = arrayLength(&cell_verts);
    for (var j = 0u; j < n_verts; j++) {
        let v = cell_verts[j];
        let vf = p_dot(fwd0, v);
        if (vf <= 0.02) { continue; }
        let pv = vec2<f32>(p_dot(right0, v), p_dot(up0, v)) / vf;
        let v_dist = length(across - pv);
        if (v_dist < rad_cut) {
            let theta = acos(clamp(p_dot(pos0, v), -1.0, 1.0));
            let node_cov = 1.0 - smoothstep(rad * 0.42, rad * 1.35, v_dist);
            let depth_fade = exp(-0.48 * theta) * smoothstep(3.14159, 3.04, theta);
            wire = max(wire, node_col * (node_cov * depth_fade));
        }
    }
    return max(scene_bg, wire * grid_gain);
}

fn shade_skyrmion_shell(place: Point, normal: Point, to_eye: Point, tint: vec3<f32>, light: Point, fill_light: Point, clear_glass: f32) -> vec4<f32> {
    let facing = normal * select(-1.0, 1.0, p_dot(normal, to_eye) >= 0.0);
    let to_key = along(place, light);
    let to_fill = along(place, fill_light);
    let key_diff = max(p_dot(facing, to_key), 0.0);
    let fill_diff = max(p_dot(facing, to_fill), 0.0);
    let ndv = clamp(p_dot(facing, to_eye), 0.0, 1.0);
    let fresnel = pow(clamp(1.0 - ndv, 0.0, 1.0), 2.3);
    let half_k = along(place, to_key + to_eye);
    let half_f = along(place, to_fill + to_eye);
    let spec_k = pow(clamp(p_dot(facing, half_k), 0.0, 1.0), 60.0);
    let spec_f = pow(clamp(p_dot(facing, half_f), 0.0, 1.0), 26.0);
    // Both modes render the live Skyrmion surface as translucent glass: rich iridescent tint when
    // Quark Core is Off, and ultra-clear Fresnel glass revealing the inner RGB quarks when On.
    let rim_tint = mix(tint, mix(vec3<f32>(0.80, 0.92, 1.00), tint, 0.32), clear_glass);
    let body_gain = mix(0.55, 0.16, clear_glass);
    let col = rim_tint * (0.14 + body_gain * key_diff + 0.22 * fill_diff + 1.15 * fresnel)
            + vec3<f32>(1.00, 0.99, 0.98) * (0.92 * spec_k + 0.18 * spec_f);
    let base_alpha = mix(0.20, 0.008, clear_glass);
    let rim_alpha = mix(0.46, 0.34, clear_glass);
    let alpha = clamp(base_alpha + rim_alpha * fresnel + 0.32 * spec_k, 0.0, mix(0.72, 0.42, clear_glass));
    return vec4<f32>(col, alpha);
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pixels.x || id.y >= pixels.y) { return; }
    let pixel = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    let dims = vec2<f32>(f32(pixels.x), f32(pixels.y));
    let across = vec2<f32>(2.0 * pixel.x - dims.x, dims.y - 2.0 * pixel.y) * (half_height / dims.y);

    let eye_frame = camera_rotor;
    let light = eye_frame >> key_local;
    let fill_light = eye_frame >> fill_local;

    var pos = eye_frame >> origin;
    let tangent = (frame * vec3<f32>(0.0, across.x, across.y)).sum();
    var dir = eye_frame >> p_unit(forward + tangent);
    let pos0 = pos;
    let fwd0 = eye_frame >> forward;
    let right0 = eye_frame >> right_dir;
    let up0 = eye_frame >> up_dir;

    var tet = start_tet;
    var entry_face = 4u;
    var total_angle = 0.0;
    var colour = vec3<f32>(0.0);
    var transmission = 1.0;

    // Sparse noise floors: empty space is strictly black; only localized energy concentrations glow.
    let e_floor = 0.22;
    let nu_floor = 0.08;
    let q_floor = 0.38;
    let g_floor = 0.34;
    let w_floor = 0.09;
    let iso_skyrme = 0.84;

    for (var step = 0u; step < n_portal_steps; step++) {
        let cell = tets[tet];
        let c0 = cell.coframe[0];
        let c1 = cell.coframe[1];
        let c2 = cell.coframe[2];
        let c3 = cell.coframe[3];

        let l = vec4<f32>(c0 & pos, c1 & pos, c2 & pos, c3 & pos);
        let dl = vec4<f32>(c0 & dir, c1 & dir, c2 & dir, c3 & dir);
        var u_exit = 1e30;
        var exit_face = 0u;
        for (var face = 0u; face < 4u; face++) {
            if (face != entry_face && dl[face] < -1e-7) {
                let distance = max(0.0, -l[face] / dl[face]);
                if (distance < u_exit) { u_exit = distance; exit_face = face; }
            }
        }
        if (u_exit > 1e20) { break; }
        let interval = clamp(min(atan(u_exit), view_distance - total_angle), 0.0, 1.50);
        let next_angle = total_angle + interval;

        let f0 = v_fields[cell.corners[0]];
        let f1 = v_fields[cell.corners[1]];
        let f2 = v_fields[cell.corners[2]];
        let f3 = v_fields[cell.corners[3]];
        let fmax = max(max(f0, f1), max(f2, f3));
        let q0 = v_quark[cell.corners[0]];
        let q1 = v_quark[cell.corners[1]];
        let q2 = v_quark[cell.corners[2]];
        let q3 = v_quark[cell.corners[3]];
        let max_q = max(max(q0.w, q1.w), max(q2.w, q3.w));
        let m0 = v_meta[cell.corners[0]];
        let m1 = v_meta[cell.corners[1]];
        let m2 = v_meta[cell.corners[2]];
        let m3 = v_meta[cell.corners[3]];
        let s_min = min(min(m0.x, m1.x), min(m2.x, m3.x));
        let s_max = max(max(m0.x, m1.x), max(m2.x, m3.x));
        let has_iso_cand = (s_min <= iso_skyrme) && (s_max >= iso_skyrme);

        let sum_c = c0 + c1 + c2 + c3;
        let s0 = sum_c & pos;
        let ds = sum_c & dir;

        // 1. Live Skyrmion proton isosurface `0.5 * (1 - u_s) == 0.84` directly from `u_skyrme`.
        if (has_iso_cand && interval > 1e-5) {
            let n0 = m0.x * l.x + m1.x * l.y + m2.x * l.z + m3.x * l.w;
            let n1 = m0.x * dl.x + m1.x * dl.y + m2.x * dl.z + m3.x * dl.w;
            let denom = n1 - iso_skyrme * ds;
            if (abs(denom) > 1e-6) {
                let u_iso = (iso_skyrme * s0 - n0) / denom;
                if (u_iso >= 0.0 && u_iso <= u_exit) {
                    let ang_iso = atan(u_iso);
                    if (ang_iso <= interval) {
                        let place_p = p_unit(pos * cos(ang_iso) + dir * sin(ang_iso));
                        let to_eye_p = p_unit(-dir * cos(ang_iso) + pos * sin(ang_iso));
                        let grad_pl = (m0.x - iso_skyrme) * c0 + (m1.x - iso_skyrme) * c1 + (m2.x - iso_skyrme) * c2 + (m3.x - iso_skyrme) * c3;
                        let grad_pt = grad_pl.dual();
                        let n_tet = p_unit(-grad_pt + place_p * p_dot(place_p, grad_pt));
                        let n_rad = along(place_p, -origin);
                        let norm_p = p_unit(n_rad * 0.86 + n_tet * 0.14);
                        let tint = vivid_skyrmion_colour(place_p);
                        let depth_p = exp(-0.08 * (total_angle + ang_iso));
                        let gl = shade_skyrmion_shell(place_p, norm_p, to_eye_p, tint, light, fill_light, proton_glass);
                        let side_gain = select(0.55, 1.0, denom > 0.0);
                        let shell_fade = smoothstep(0.01, 0.05, total_angle + ang_iso);
                        let a_sh = side_gain * shell_fade * gl.w;
                        colour = colour + transmission * a_sh * gl.xyz * depth_p;
                        transmission = transmission * (1.0 - a_sh);
                    }
                }
            }
        }

        // 2. Toggleable equatorial `z = 0` field slice plane `(axis_z & place) == 0` in the northern hemisphere.
        if (slice_on > 0.5 && interval > 1e-5) {
            let z0 = axis_z & pos;
            let dz = axis_z & dir;
            if (abs(dz) > 1e-6) {
                let u_sl = -z0 / dz;
                if (u_sl >= 0.0 && u_sl <= u_exit) {
                    let ang_sl = atan(u_sl);
                    if (ang_sl <= interval) {
                        let place_sl = p_unit(pos * cos(ang_sl) + dir * sin(ang_sl));
                        let w_hemi = p_dot(place_sl, origin);
                        if (w_hemi > 0.14) {
                            let w_sl = l + dl * u_sl;
                            let inv_sl = 1.0 / max(s0 + ds * u_sl, 1e-6);
                            let fv_sl = max((f0 * w_sl.x + f1 * w_sl.y + f2 * w_sl.z + f3 * w_sl.w) * inv_sl, vec4<f32>(0.0));
                            let mv_sl = (m0 * w_sl.x + m1 * w_sl.y + m2 * w_sl.z + m3 * w_sl.w) * inv_sl;
                            let theta_sl = acos(clamp(w_hemi, -1.0, 1.0));
                            let edge_fade = smoothstep(0.14, 0.34, w_hemi);
                            let ring_grid = pow(max(0.0, cos(theta_sl * 18.0)), 18.0) * 0.16;

                            var sl_col = vec3<f32>(0.08, 0.14, 0.24) * (0.35 + 2.2 * ring_grid);
                            var sl_alpha = (0.06 + 0.14 * ring_grid) * edge_fade;

                            // Signed W_1 phase ripples: violet (+) vs warm gold (-).
                            let w1_s = mv_sl.y;
                            let w_mag = smoothstep(0.06, 0.60, abs(w1_s));
                            if (w_mag > 1e-3) {
                                let w_c = select(vec3<f32>(1.00, 0.72, 0.18), vec3<f32>(0.78, 0.24, 1.00), w1_s >= 0.0);
                                let crest = 0.35 + 0.65 * pow(abs(sin(w1_s * 5.0)), 2.0);
                                sl_col = sl_col + w_c * (1.25 * w_mag * crest);
                                sl_alpha = max(sl_alpha, 0.58 * w_mag * edge_fade);
                            }
                            // Emerald neutrino front on the slice.
                            let nu_s = smoothstep(0.04, 0.65, fv_sl.y);
                            if (nu_s > 1e-3) {
                                sl_col = sl_col + vec3<f32>(0.10, 0.98, 0.58) * (1.15 * nu_s);
                                sl_alpha = max(sl_alpha, 0.52 * nu_s * edge_fade);
                            }
                            // Copper-amber SU(3) gluon energy on the slice when Quark Core is On.
                            if (gluon_opacity > 1e-4) {
                                let gl_s = smoothstep(0.28, 0.90, fv_sl.z);
                                if (gl_s > 1e-3) {
                                    sl_col = sl_col + vec3<f32>(0.98, 0.38, 0.04) * (0.90 * gl_s);
                                    sl_alpha = max(sl_alpha, 0.38 * gl_s * edge_fade);
                                }
                            }
                            colour = colour + transmission * sl_alpha * sl_col;
                            transmission = transmission * (1.0 - 0.50 * sl_alpha);
                        }
                    }
                }
            }
        }

        // 3. Sparse quadratic energy-density volume integration across this tetrahedron.
        let active = (elec_opacity > 1e-4 && fmax.x >= e_floor)
            || (nu_opacity > 1e-4 && fmax.y >= nu_floor)
            || (gluon_opacity > 1e-4 && fmax.z >= g_floor)
            || (weak_opacity > 1e-4 && fmax.w >= w_floor)
            || (quark_opacity > 1e-4 && max_q >= q_floor);

        if (active && interval > 1e-5) {
            let spacing = interval / f32(n_vol_samples);
            for (var s_idx = 0u; s_idx < n_vol_samples; s_idx++) {
                let ang = (f32(s_idx) + 0.5) * spacing;
                let ray_dist = total_angle + ang;
                let u = tan(ang);
                let w = l + dl * u;
                let inv_d = 1.0 / max(s0 + ds * u, 1e-6);
                let depth_v = exp(-0.10 * ray_dist);
                let lens_fade = smoothstep(0.02, 0.10, ray_dist);
                let fv = max((f0 * w.x + f1 * w.y + f2 * w.z + f3 * w.w) * inv_d, vec4<f32>(0.0));

                // Translucent electric-cyan bound electron orbital shell (zero outer fog).
                if (elec_opacity > 1e-4 && fv.x > e_floor) {
                    let exc = smoothstep(e_floor, 1.05, fv.x);
                    let rim = exp(-pow((fv.x - 0.48) / 0.11, 2.0)) * smoothstep(e_floor, 0.34, fv.x);
                    let el_col = mix(vec3<f32>(0.02, 0.48, 1.00), vec3<f32>(0.26, 0.94, 1.00), clamp(0.45 * exc + 0.55 * rim, 0.0, 1.0));
                    let alpha_e = 1.0 - exp(-(0.58 * exc * exc + 0.42 * rim) * elec_opacity * lens_fade * spacing);
                    colour = colour + transmission * alpha_e * el_col * (0.95 * depth_v);
                    transmission = transmission * (1.0 - 0.30 * alpha_e);
                }
                // Crisp emerald-gold escaping neutrino energy packet (quadratic density).
                if (nu_opacity > 1e-4 && fv.y > nu_floor && lens_fade > 1e-3) {
                    let exc_n = smoothstep(nu_floor, 0.95, fv.y);
                    let nu_col = mix(vec3<f32>(0.06, 0.92, 0.54), vec3<f32>(0.92, 1.00, 0.44), exc_n);
                    let alpha_n = 1.0 - exp(-1.65 * nu_opacity * lens_fade * (exc_n * exc_n) * spacing);
                    colour = colour + transmission * alpha_n * nu_col * (1.18 * depth_v);
                    transmission = transmission * (1.0 - 0.34 * alpha_n);
                }
                // Tight glowing violet-magenta directional W^+ energy packet (quadratic energy density).
                if (weak_opacity > 1e-4 && fv.w > w_floor && lens_fade > 1e-3) {
                    let exc_w = smoothstep(w_floor, 0.95, fv.w);
                    let shell_w = exp(-pow((fv.w - 0.46) / 0.16, 2.0)) * smoothstep(w_floor, 0.20, fv.w);
                    let wk_col = mix(vec3<f32>(0.58, 0.06, 1.00), vec3<f32>(1.00, 0.24, 0.86), clamp(exc_w + 0.3 * shell_w, 0.0, 1.0));
                    let alpha_w = 1.0 - exp(-1.75 * weak_opacity * lens_fade * (exc_w * exc_w + 0.55 * shell_w) * spacing);
                    colour = colour + transmission * alpha_w * wk_col * (1.22 * depth_v);
                    transmission = transmission * (1.0 - 0.36 * alpha_w);
                }
                // Jewel-toned Ruby / Emerald / Sapphire inner quark packet inside the glass Skyrmion.
                if (quark_opacity > 1e-4 && max_q >= q_floor) {
                    let qv = max((q0 * w.x + q1 * w.y + q2 * w.z + q3 * w.w) * inv_d, vec4<f32>(0.0));
                    if (qv.w > q_floor) {
                        let rgb_sum = max(qv.x + qv.y + qv.z, 1e-5);
                        let frac = pow(max(qv.xyz / rgb_sum, vec3<f32>(0.0)), vec3<f32>(2.4));
                        let fsum = max(frac.x + frac.y + frac.z, 1e-5);
                        let q_tint = (vec3<f32>(1.00, 0.04, 0.06) * frac.x + vec3<f32>(0.02, 0.98, 0.24) * frac.y + vec3<f32>(0.06, 0.34, 1.00) * frac.z) / fsum;
                        let exc_q = smoothstep(q_floor, 1.28, qv.w);
                        let rim_q = exp(-pow((qv.w - 0.68) / 0.11, 2.0)) * smoothstep(q_floor, 0.50, qv.w);
                        let q_fade = smoothstep(0.03, 0.12, ray_dist);
                        let alpha_q = 1.0 - exp(-(1.35 * exc_q * exc_q + 0.72 * rim_q) * quark_opacity * q_fade * spacing);
                        colour = colour + transmission * alpha_q * q_tint * (1.28 * depth_v);
                        transmission = transmission * (1.0 - 0.42 * alpha_q);
                    }
                }
                // Crisp copper-amber non-abelian SU(3) gluon energy arcs (quadratic B^2 + E^2).
                if (gluon_opacity > 1e-4 && fv.z > g_floor && lens_fade > 1e-3) {
                    let exc_g = smoothstep(g_floor, 1.05, fv.z);
                    let g_col = mix(vec3<f32>(0.94, 0.24, 0.02), vec3<f32>(1.00, 0.56, 0.06), exc_g);
                    let alpha_g = 1.0 - exp(-0.82 * gluon_opacity * lens_fade * (exc_g * exc_g) * spacing);
                    colour = colour + transmission * alpha_g * g_col * (0.92 * depth_v);
                    transmission = transmission * (1.0 - 0.24 * alpha_g);
                }
            }
        }

        total_angle = next_angle;
        if (transmission < 0.005 || total_angle >= view_distance - 1e-5) { break; }
        let inv_len = inverseSqrt(1.0 + u_exit * u_exit);
        let next_pos = (pos + dir * u_exit) * inv_len;
        dir = (dir - pos * u_exit) * inv_len;
        pos = next_pos;
        entry_face = cell.entries[exit_face];
        tet = cell.neighbours[exit_face];
    }

    if (transmission > 0.005) {
        colour = colour + transmission * trace_600_cell(pos0, fwd0, right0, up0, across);
    }
    let exposed = colour * 0.94;
    let lum = 0.2126 * exposed.x + 0.7152 * exposed.y + 0.0722 * exposed.z;
    let reinhard = exposed * ((lum / (1.0 + 0.72 * lum)) / max(lum, 1e-6));
    let aces = (exposed * (2.51 * exposed + 0.03)) / (exposed * (2.43 * exposed + 0.59) + 0.14);
    let mapped = mix(reinhard, aces, 0.42);
    image[id.y * pixels.x + id.x] = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 1.05));
}
"""

display_shader_source = """
struct View {
    columns: u32,
    stride: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> pixels: array<f32>;
@group(0) @binding(1) var<uniform> view: View;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let base = (u32(at.y) * view.columns + u32(at.x)) * view.stride;
    let rgb = vec3<f32>(pixels[base], pixels[base + 1u], pixels[base + 2u]);
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"""


# =============================================================================
# 3. Shader compilation and validation
# =============================================================================

@cache
def lepton_higgs_shader() -> Shader:
    """Compiled 96-blade 14D lepton shader evolving the electron and neutrino with Higgs mass
    coupling `charged_lepton_projector * s` and exact Rodrigues live charged `W` interaction."""
    lh_type = core.lepton_higgs_sector.gatype
    el, er, nul = core.e_left, core.e_right, core.nu_left                     # [] Even+, Odd+, Even+
    el_p, er_p, nul_p = el * core.phase_plane, er * core.phase_plane, nul * core.phase_plane
    e_d_b = core.e_dirac                                                      # [] Multivector+
    e_d_p = core.e_dirac * core.phase_plane                                   # [] Multivector+
    zero_lh = (0 * core.lepton_higgs_sector).cast(lh_type)                    # [] Multivector+
    return Shader(
        _lepton_higgs_shader_source,
        core.ga,
        dict(Lepton=lh_type),
        dict(
            one=core.mv.scalar(),
            zero_lh=zero_lh,
            e_dirac_b=e_d_b,
            e_dirac_p=e_d_p,
            el_rev=el.reverse(),
            el_p_rev=el_p.reverse(),
            er_rev=er.reverse(),
            er_p_rev=er_p.reverse(),
            nu_rev=nul.reverse(),
            nu_p_rev=nul_p.reverse(),
            mass_op=core.lepton_mass_operator * scenarios.electron_mass,
            w1_op=core.weak_ladder,
            w2_op=core.weak_ladder_phase,
            pl_op=core.left_chirality_projector,
            phase_j=core.phase_plane,
            b_de=core.mv.de,
            b_ru=core.mv.ru,
            b_gv=core.mv.gv,
            b_bw=core.mv.bw,
        ),
    )


@cache
def ym_face_shader() -> Shader:
    """Compiled 6D `color_ga` shader evaluating triangular Wilson plaquette forces and curvature."""
    return Shader(
        _ym_face_shader_source,
        core.color_ga,
        dict(ColorRotor=core.ColorRotor, ColorBiv=core.ColorBivector),
        dict(
            one_r=core.cmv.scalar().cast(core.ColorRotor),
            **{f"g{i}": core.color_gluons[i] for i in range(8)},
        ),
    )


@cache
def ym_edge_shader() -> Shader:
    """Compiled 6D `color_ga` shader evolving colour edge links and chromoelectric momenta and
    writing the live `6x6` real parallel-transport matrices for the quark shader."""
    return Shader(
        _ym_edge_shader_source,
        core.color_ga,
        dict(
            ColorRotor=core.ColorRotor,
            ColorBiv=core.ColorBivector,
            ColorVec=core.ColorVector,
            ColorOdd=core.color_ga.gatype.odd(),
        ),
        dict(
            one_r=core.cmv.scalar().cast(core.ColorRotor),
            zero_biv=(0.0 * core.color_gluons[0]).cast(core.ColorBivector),
            g0=core.color_gluons[0],
            g3=core.color_gluons[3],
            g5=core.color_gluons[5],
            **{f"v{i}": core.color_vec_basis[i].cast(core.ColorVector) for i in range(6)},
        ),
    )


@cache
def quark_shader() -> Shader:
    """Compiled 96-blade 14D three-colour quark packet shader reading live colour edge transport
    matrices and the live Skyrmion chiral bag mass."""
    q_type = core.quark_triplet_sector.gatype
    zero_q = (0 * core.quark_triplet_sector).cast(q_type)                     # [] Even+
    return Shader(
        _quark_shader_source,
        core.ga,
        dict(Quark=q_type),
        dict(
            one=core.mv.scalar(),
            zero_q=zero_q,
            b_de=core.mv.de,
            b_ru=core.mv.ru,
            b_gv=core.mv.gv,
            b_bw=core.mv.bw,
            **{f"q{k}": core.quark_basis_six[k] for k in range(6)},
            **{f"q{k}_r": core.quark_basis_six_rev[k] for k in range(6)},
        ),
    )


@cache
def quark_density_shader() -> Shader:
    """Compiled 4-buffer 14D shader projecting per-simplex Ruby, Emerald, and Sapphire quark densities."""
    return Shader(
        _quark_density_shader_source,
        core.ga,
        dict(Quark=core.quark_triplet_sector.gatype),
        dict(**{f"q{k}_r": core.quark_basis_six_rev[k] for k in range(6)}),
    )


@cache
def web_tracer_shader() -> Shader:
    """Compiled eight-storage-buffer three-sphere portal volumetric ray tracer in `core.space_ga`."""
    key_offset = core.origin + core.smv.x.dual() * 0.14 + core.smv.y.dual() * 0.56 + core.smv.z.dual() * 0.50    # [] Point-
    fill_offset = core.origin - core.smv.x.dual() * 0.10 - core.smv.y.dual() * 0.62 - core.smv.z.dual() * 0.34   # [] Point-
    return Shader(
        web_tracer_source,
        core.space_ga,
        dict(Point=core.Point, Plane=core.Plane, Motor=core.Motor),
        dict(
            key_local=(key_offset / key_offset.dual_inverse().norm()),
            fill_local=(fill_offset / fill_offset.dual_inverse().norm()),
            origin=core.origin,
            frame=stack((core.smv.x, core.smv.y, core.smv.z)).dual(),
            forward=core.smv.x.dual(),
            right_dir=core.smv.y.dual(),
            up_dir=core.smv.z.dual(),
            axis_x=core.smv.x,
            axis_y=core.smv.y,
            axis_z=core.smv.z,
            scene_bg=render.scene_background,
            view_distance=np.float32(2.85),
            n_portal_steps=np.uint32(render.n_portal_steps),
            n_vol_samples=np.uint32(6),
        ),
    )


# =============================================================================
# 4. CSR table packing and standalone HTML export
# =============================================================================

def _face_cycles(manifold: core.SphereDomain) -> tuple[np.ndarray, np.ndarray]:
    """Closed head-to-tail boundary edge cycles `[F, 3]` and signs `[F, 3]` for triangular faces."""
    inc21 = manifold.topology.incidence[2, 1]
    e_k = [inc21.columns[inc21.cells[k] != 0] for k in range(3)]
    f_e = np.stack((e_k[2], e_k[0], e_k[1]), axis=-1)
    f_s = np.broadcast_to(np.array([1, 1, -1], dtype=np.intp), f_e.shape)
    return f_e, f_s


def _flatten_chain_scalar(chain: MultiChain) -> np.ndarray:
    """Flattens a 4-grade `SpaceScalar` `MultiChain` into a contiguous `[N_total]` `float32` vector."""
    return np.concatenate([render.scalar_array(chain[g]).ravel() for g in range(len(chain))]).astype(np.float32)


def _build_csr(n_rows: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    row_ptr = np.zeros(n_rows + 1, dtype=np.uint32)
    np.add.at(row_ptr[1:], rows, 1)
    np.cumsum(row_ptr, out=row_ptr)
    return row_ptr, cols.astype(np.uint32), vals.astype(np.float32)


def _pack_sparse_entries(cols: np.ndarray, vals: np.ndarray) -> bytes:
    """Interleaves `(u32 col, f32 val)` pairs matching WGSL `struct SparseEntry` / `GatherEntry`."""
    arr = np.empty((len(cols), 2), dtype=np.uint32)
    arr[:, 0] = cols
    arr[:, 1] = vals.astype(np.float32).view(np.uint32)
    return arr.tobytes()


def _build_skew_su3_csr(manifold: core.SphereDomain) -> tuple[np.ndarray, bytes]:
    """Packs the scalar skew-adjoint 3D fermion derivative `D = d - d_star` with per-entry shifted
    `SU(3)` edge transport metadata into CSR `(row_ptr, DiracEntry bytes)`."""
    skew_plain, _, _ = core.plain_skew_operator(manifold)
    counts = manifold.n_elements
    offsets = np.cumsum((0,) + counts)
    n_total = int(offsets[-1])

    shift_lookup: dict[tuple[int, int, int], int] = {}
    for g, (s_rows, s_cols, s_edges, _) in enumerate(manifold.topology.shifted_coboundary):
        for r_i, c_i, e_i in zip(s_rows, s_cols, s_edges):
            shift_lookup[(g, int(r_i), int(c_i))] = int(e_i)

    rows_list, cols_list, vals_list, info_list = [], [], [], []
    for (dst, src), block in skew_plain.blocks.items():
        entries = render.scalar_array(block.cells).ravel() if hasattr(block.cells, "gatype") else np.asarray(block.cells, float).ravel()
        b_rows = block.rows
        b_cols = block.columns
        info = np.zeros(len(b_rows), dtype=np.uint32)
        if dst == src + 1:
            g = src
            for k in range(len(b_rows)):
                e_id = shift_lookup.get((g, int(b_rows[k]), int(b_cols[k])), -1)
                if e_id >= 0:
                    info[k] = (np.uint32(e_id) << np.uint32(2)) | np.uint32(1)
        elif src == dst + 1:
            g = dst
            for k in range(len(b_rows)):
                e_id = shift_lookup.get((g, int(b_cols[k]), int(b_rows[k])), -1)
                if e_id >= 0:
                    info[k] = (np.uint32(e_id) << np.uint32(2)) | np.uint32(2)
        rows_list.append(b_rows + offsets[dst])
        cols_list.append(b_cols + offsets[src])
        vals_list.append(entries)
        info_list.append(info)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    infos = np.concatenate(info_list)
    order = np.lexsort((cols, rows))
    rows, cols, vals, infos = rows[order], cols[order], vals[order], infos[order]
    row_ptr = np.zeros(n_total + 1, dtype=np.uint32)
    np.add.at(row_ptr[1:], rows, 1)
    np.cumsum(row_ptr, out=row_ptr)

    packed_entries = np.empty((len(cols), 3), dtype=np.uint32)
    packed_entries[:, 0] = cols.astype(np.uint32)
    packed_entries[:, 1] = vals.astype(np.float32).view(np.uint32)
    packed_entries[:, 2] = infos
    return row_ptr, packed_entries.tobytes()


def _build_vertex_gather_csr(manifold: core.SphereDomain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packs the Hodge-integral-preserving multi-grade simplex-to-vertex projection into CSR arrays."""
    topology = manifold.topology
    counts = manifold.n_elements
    V = counts[0]
    offsets = np.cumsum((0,) + counts)
    m_arrs = [render.scalar_array(manifold.hodge[g]).ravel() for g in range(4)]
    m0 = m_arrs[0]

    rows_list = [np.arange(V, dtype=np.intp)]
    cols_list = [np.arange(V, dtype=np.intp)]
    vals_list = [np.ones(V, dtype=np.float64)]
    for g in range(1, 4):
        elems = topology.elements[g]
        n_g = elems.shape[0]
        v_ids = elems.reshape(-1)
        s_ids = np.repeat(np.arange(n_g, dtype=np.intp), g + 1) + offsets[g]
        w_vals = np.repeat(m_arrs[g] / (g + 1), g + 1) / m0[v_ids]
        rows_list.append(v_ids)
        cols_list.append(s_ids)
        vals_list.append(w_vals)
    return _build_csr(V, np.concatenate(rows_list), np.concatenate(cols_list), np.concatenate(vals_list))


def _build_anchor_gather_csr(manifold: core.SphereDomain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packs the exact anchor-vertex gather `(simplex_id, hodge_w)` per vertex for `W` backreaction
    and global observable reductions."""
    counts = manifold.n_elements
    V = counts[0]
    offsets = np.cumsum((0,) + counts)
    m_arrs = [render.scalar_array(manifold.hodge[g]).ravel() for g in range(4)]
    anchors = manifold.topology.anchors
    rows_list, cols_list, vals_list = [], [], []
    for g in range(4):
        rows_list.append(anchors[g])
        cols_list.append(np.arange(counts[g], dtype=np.intp) + offsets[g])
        vals_list.append(m_arrs[g])
    return _build_csr(V, np.concatenate(rows_list), np.concatenate(cols_list), np.concatenate(vals_list))


def _build_w_laplacian_csr(manifold: core.SphereDomain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packs the positive semidefinite vertex Hodge Laplacian `L_W = d0^* M_1 d0` into CSR arrays."""
    V, E, F, T = manifold.n_elements
    w1 = render.scalar_array(manifold.hodge[1]).ravel()
    tails, heads = manifold.topology.elements[1][:, 0], manifold.topology.elements[1][:, 1]
    diag = np.zeros(V, dtype=np.float64)
    np.add.at(diag, tails, w1)
    np.add.at(diag, heads, w1)
    rows = np.concatenate((np.arange(V, dtype=np.intp), tails, heads))
    cols = np.concatenate((np.arange(V, dtype=np.intp), heads, tails))
    vals = np.concatenate((diag, -w1, -w1))
    return _build_csr(V, rows, cols, vals)


def _build_edge_face_csr(manifold: core.SphereDomain) -> tuple[np.ndarray, bytes]:
    """Packs face-to-edge Yang–Mills plaquette force gathers `(proj_idx, sign_flag)` per oriented edge."""
    V, E, F, T = manifold.n_elements
    f_e, f_s = _face_cycles(manifold)
    rows_l, proj_l, sign_l = [], [], []
    for k in range(3):
        f_ids = np.arange(F, dtype=np.intp)
        pos = f_s[:, k] > 0
        neg = ~pos
        rows_l.append(f_e[pos, k])
        proj_l.append(3 * f_ids[pos] + k)
        sign_l.append(np.zeros(int(pos.sum()), dtype=np.uint32))
        rows_l.append(f_e[neg, k])
        proj_l.append(3 * f_ids[neg] + ((k + 1) % 3))
        sign_l.append(np.ones(int(neg.sum()), dtype=np.uint32))
    rows = np.concatenate(rows_l)
    projs = np.concatenate(proj_l).astype(np.uint32)
    signs = np.concatenate(sign_l).astype(np.uint32)
    order = np.lexsort((projs, rows))
    rows, projs, signs = rows[order], projs[order], signs[order]
    row_ptr = np.zeros(E + 1, dtype=np.uint32)
    np.add.at(row_ptr[1:], rows, 1)
    np.cumsum(row_ptr, out=row_ptr)
    pairs = np.stack((projs, signs), axis=-1).astype(np.uint32)
    return row_ptr, pairs.tobytes()


def _build_gluon_vertex_csrs(manifold: core.SphereDomain):
    """Pre-normalized face-to-vertex and edge-to-vertex Hodge gather CSRs for live gluon energy."""
    V, E, F, T = manifold.n_elements
    wf = render.scalar_array(manifold.hodge[2]).ravel()
    f_verts = manifold.topology.elements[2]                                   # [F, 3]
    fv_rows = f_verts.reshape(-1)
    fv_cols = np.repeat(np.arange(F, dtype=np.intp), 3)
    fv_weights = np.repeat(wf / 3.0, 3)
    fv_sum = np.zeros(V, dtype=np.float64)
    np.add.at(fv_sum, fv_rows, fv_weights)
    vf_row, vf_col, vf_val = _build_csr(V, fv_rows, fv_cols, fv_weights / np.maximum(fv_sum[fv_rows], 1e-12))

    we = render.scalar_array(manifold.hodge[1]).ravel()
    e_verts = manifold.topology.elements[1]                                   # [E, 2]
    ev_rows = e_verts.reshape(-1)
    ev_cols = np.repeat(np.arange(E, dtype=np.intp), 2)
    ev_weights = np.repeat(we / 2.0, 2)
    ev_sum = np.zeros(V, dtype=np.float64)
    np.add.at(ev_sum, ev_rows, ev_weights)
    ve_row, ve_col, ve_val = _build_csr(V, ev_rows, ev_cols, ev_weights / np.maximum(ev_sum[ev_rows], 1e-12))
    return (vf_row, vf_col, vf_val), (ve_row, ve_col, ve_val)


def _seed_directional_w_packet(
    manifold: core.SphereDomain,
    angle_left: float,
    width: float,
    k_x: float,
    w_mass: float,
    target_charge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Localized positively charged `W^+` packet centered off-axis at `(-sin(angle_left), 0, 0)`
    with envelope-boosted group velocity `+v_g` directed straight across `origin` toward `+x`."""
    verts = manifold.vertices
    w_c = render.scalar_array(core.smv.w & verts).ravel()
    x_c = render.scalar_array(core.smv.x & verts).ravel()
    h0 = render.scalar_array(manifold.hodge[0]).ravel()

    c0, s0 = float(np.cos(angle_left)), float(np.sin(angle_left))
    dist_p0 = np.arccos(np.clip(c0 * w_c - s0 * x_c, -1.0, 1.0)) * manifold.radius
    x_phys = np.arctan2(x_c, np.maximum(w_c, 1e-6)) * manifold.radius
    dx = x_phys + angle_left * manifold.radius

    omega = float(np.sqrt(k_x * k_x + w_mass * w_mass))
    v_g = k_x / omega
    env = np.exp(-0.5 * (dist_p0 / width) ** 2)
    denv_dx = -(dx / (width * width)) * env
    phase = -k_x * dx
    cp, sp = np.cos(phase), np.sin(phase)

    w1 = env * cp
    w2 = env * sp
    p1 = h0 * (-v_g * denv_dx * cp - omega * w2)
    p2 = h0 * (-v_g * denv_dx * sp + omega * w1)
    q_init = float(np.sum(w1 * p2 - w2 * p1))
    sc = float(np.sqrt(abs(target_charge) / max(abs(q_init), 1e-12)))
    return (sc * w1).astype(np.float32), (sc * w2).astype(np.float32), (sc * p1).astype(np.float32), (sc * p2).astype(np.float32)


def _build_skyrmion_buffers(manifold: core.SphereDomain, mass_dir, skyrmion_vel) -> tuple[bytes, np.ndarray, np.ndarray, bytes]:
    """Packs `SkyrmeTet`, vertex-to-tet CSR, and `SkyrmeInit` (carrying radial breathing plus subtle
    quadrupole tangent velocity for `Perturb Proton`) for live GPU Skyrmion geodesic Verlet."""
    V, E, F, T = manifold.n_elements
    elems = manifold.topology.elements[3]                                     # [T, 4]
    gram_arr = render.scalar_array(manifold.tet_gram).transpose(2, 0, 1)      # [T, 4, 4]
    vol_arr = render.scalar_array(manifold.physical_volumes).ravel()          # [T]

    tet_words = np.zeros((T, 24), dtype=np.uint32)
    tet_words[:, 0:4] = elems.astype(np.uint32)
    tet_words[:, 4] = vol_arr.astype(np.float32).view(np.uint32)
    tet_words[:, 8:24] = gram_arr.reshape(T, 16).astype(np.float32).view(np.uint32)

    vt_rows = elems.reshape(-1)
    vt_idx = np.arange(4 * T, dtype=np.uint32)
    order = np.lexsort((vt_idx, vt_rows))
    vt_rows, vt_idx = vt_rows[order], vt_idx[order]
    vt_row_ptr = np.zeros(V + 1, dtype=np.uint32)
    np.add.at(vt_row_ptr[1:], vt_rows, 1)
    np.cumsum(vt_row_ptr, out=vt_row_ptr)

    sade_basis = (core.dmv.s, core.dmv.a, core.dmv.d, core.dmv.e)
    u_arr = np.stack([render.scalar_array(mass_dir.scalar_product(b)).ravel() for b in sade_basis], axis=-1)
    v_breath = np.stack([render.scalar_array(skyrmion_vel.scalar_product(b)).ravel() for b in sade_basis], axis=-1)

    # Add a gentle Y_20 quadrupole modulation to the radial breathing kick so Perturb Proton visibly ripples.
    coords = render.scalar_array(core.tangent_planes[:, None] & manifold.vertices.batch()[None, :])   # [3, V]
    r2_xyz = np.maximum(np.sum(coords * coords, axis=0), 1e-8)
    y20 = (coords[0] * coords[0] + coords[1] * coords[1] - 2.0 * coords[2] * coords[2]) / r2_xyz
    v_kick = v_breath * (2.4 + 0.85 * y20[:, None])
    v_kick = v_kick - np.sum(v_kick * u_arr, axis=-1, keepdims=True) * u_arr

    h0_arr = render.scalar_array(manifold.hodge[0]).ravel()
    r_arr = render.scalar_array(manifold.radii).ravel()
    init_f32 = np.zeros((V, 12), dtype=np.float32)
    init_f32[:, 0:4] = u_arr.astype(np.float32)
    init_f32[:, 4:8] = v_kick.astype(np.float32)
    init_f32[:, 8] = h0_arr.astype(np.float32)
    init_f32[:, 9] = r_arr.astype(np.float32)
    return tet_words.tobytes(), vt_row_ptr, vt_idx, init_f32.tobytes()


def _binding_meta(shader: Shader) -> list[dict]:
    return [
        dict(
            index=b.index,
            kind=b.kind,
            name=b.name,
            writable=(b.kind == "storage" and b.access == "read_write"),
        )
        for b in shader.program.bindings
    ]


def validate_web_shaders() -> dict[str, object]:
    """Compiles and validates every WGSL compute, projection, ray-tracing, and display shader on the
    local `wgpu` device, returning compiled WGSL sizes and storage-buffer counts."""
    dev = device()
    t0 = time.perf_counter()
    sh_lh = lepton_higgs_shader()
    sh_ymf = ym_face_shader()
    sh_yme = ym_edge_shader()
    sh_q = quark_shader()
    sh_qd = quark_density_shader()
    sh_tr = web_tracer_shader()
    t_compile = time.perf_counter() - t0

    for sh, entries in (
        (sh_lh, ("init_state", "kick_b", "drift_a", "em_half", "weak_half", "simplex_density")),
        (sh_ymf, ("face_force",)),
        (sh_yme, ("init_ym", "excite_gluon", "ym_step")),
        (sh_q, ("init_state", "kick_b", "em_half", "drift_a")),
        (sh_qd, ("simplex_density",)),
        (sh_tr, ("trace",)),
    ):
        mod = dev.create_shader_module(code=sh.code)
        for ep in entries:
            dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})

    for raw_src, entries in (
        (w_boson_shader_source, ("w_init_packet", "w_init_zero", "w_inject_packet", "w_kg_kick", "w_em_half", "w_backreact", "w_drift")),
        (skyrme_tet_shader_source, ("tet_force",)),
        (skyrme_verlet_shader_source, ("init_skyrmion", "perturb_proton", "verlet_half_drift", "verlet_half_kick")),
        (gluon_vertex_shader_source, ("gather_gluon",)),
        (meta_pack_shader_source, ("pack_meta",)),
        (project_shader_source, ("project",)),
        (stats_shader_source, ("reduce_stats",)),
    ):
        mod = dev.create_shader_module(code=raw_src)
        for ep in entries:
            dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})

    disp_mod = dev.create_shader_module(code=display_shader_source)
    dev.create_render_pipeline(
        layout="auto",
        vertex={"module": disp_mod, "entry_point": "vertex"},
        fragment={"module": disp_mod, "entry_point": "fragment", "targets": [{"format": "bgra8unorm"}]},
        primitive={"topology": "triangle-list"},
    )

    def n_bufs(sh: Shader) -> int:
        return sum(1 for b in sh.program.bindings if b.kind in ("storage", "uniforms"))

    return dict(
        compile_s=t_compile,
        lepton_higgs_bytes=len(sh_lh.code),
        ym_face_bytes=len(sh_ymf.code),
        ym_edge_bytes=len(sh_yme.code),
        quark_bytes=len(sh_q.code),
        quark_density_bytes=len(sh_qd.code),
        tracer_bytes=len(sh_tr.code),
        lepton_storage_buffers=n_bufs(sh_lh),
        ym_face_storage_buffers=n_bufs(sh_ymf),
        ym_edge_storage_buffers=n_bufs(sh_yme),
        quark_storage_buffers=n_bufs(sh_q),
        quark_density_storage_buffers=n_bufs(sh_qd),
        tracer_storage_buffers=n_bufs(sh_tr),
    )


def verify_web_gpu_physics(n_steps: int = 56) -> dict[str, float]:
    """Executes all compiled live 14D WebGPU compute, Yang–Mills, Skyrmion, directional `W^+` boson,
    sparse energy projection, and ray-tracing shaders on the local `wgpu` device."""
    import wgpu

    dev = device()
    data = contents()
    buf_usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
    uni_usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
    n_sim = int(data["n_simplices"])
    n_verts = int(data["n_verts"])
    n_edges = int(data["n_edges"])
    n_faces = int(data["n_faces"])
    n_tets = int(data["n_tets"])
    w_pix, h_pix = 64, 64

    def make_buf(raw: bytes) -> wgpu.GPUBuffer:
        b = dev.create_buffer(size=len(raw), usage=buf_usage)
        dev.queue.write_buffer(b, 0, raw)
        return b

    def make_empty(size: int) -> wgpu.GPUBuffer:
        return dev.create_buffer(size=size, usage=buf_usage)

    def make_uni(arr: np.ndarray) -> wgpu.GPUBuffer:
        raw = arr.astype(np.float32).tobytes()
        b = dev.create_buffer(size=len(raw), usage=uni_usage)
        dev.queue.write_buffer(b, 0, raw)
        return b

    raw_bufs = {k: make_buf(base64.b64decode(v)) for k, v in data["buffers"].items()}
    state_a_l = make_empty(n_sim * data["lepton_higgs"]["state_stride"])
    state_b_l = make_empty(n_sim * data["lepton_higgs"]["state_stride"])
    lep_out = make_empty(n_sim * 16)
    w_field = make_empty(n_verts * 16)
    u_skyrme = make_empty(n_verts * 16)
    v_skyrme = make_empty(n_verts * 16)
    tet_grad = make_empty(4 * n_tets * 16)
    v_bag_mass = make_empty(n_verts * 16)
    u_edge = make_empty(n_edges * data["ym_edge"]["rotor_stride"])
    e_gluon = make_empty(n_edges * data["ym_edge"]["biv_stride"])
    face_projs = make_empty(3 * n_faces * data["ym_edge"]["biv_stride"])
    face_curv = make_empty(n_faces * 4)
    edge_mat = make_empty(10 * n_edges * 16)
    state_a_q = make_empty(n_sim * data["quark"]["state_stride"])
    state_b_q = make_empty(n_sim * data["quark"]["state_stride"])
    quark_dens = make_empty(n_sim * 16)
    v_gluon = make_empty(n_verts * 16)
    v_meta = make_empty(n_verts * 16)
    v_fields = make_empty(n_verts * 16)
    v_quark = make_empty(n_verts * 16)
    stats_out = make_empty(32)
    image = make_empty(w_pix * h_pix * data["tracer"]["image_stride"])

    def build_numga(spec: dict, res_map: dict, entries: tuple[str, ...]):
        mod = dev.create_shader_module(code=spec["code"])
        bgl = dev.create_bind_group_layout(entries=[
            dict(
                binding=b["index"],
                visibility=wgpu.ShaderStage.COMPUTE,
                buffer=dict(type="storage" if b["writable"] else "read-only-storage"),
            )
            for b in spec["bindings"]
        ])
        pl = dev.create_pipeline_layout(bind_group_layouts=[bgl])
        pipes = {ep: dev.create_compute_pipeline(layout=pl, compute={"module": mod, "entry_point": ep}) for ep in entries}
        u_raw = bytearray(base64.b64decode(spec["uniforms"]))
        u_buf = make_buf(bytes(u_raw))
        bg = dev.create_bind_group(layout=bgl, entries=[
            dict(binding=b["index"], resource={"buffer": u_buf if b["kind"] == "uniforms" else res_map[b["name"]]})
            for b in spec["bindings"]
        ])
        return pipes, bg, u_buf, u_raw, spec["offsets"]

    def build_raw(code: str, entries: tuple[str, ...], bind_specs: list[tuple[int, str, wgpu.GPUBuffer]]):
        mod = dev.create_shader_module(code=code)
        bgl = dev.create_bind_group_layout(entries=[
            dict(binding=idx, visibility=wgpu.ShaderStage.COMPUTE, buffer=dict(type=kind))
            for idx, kind, _ in bind_specs
        ])
        pl = dev.create_pipeline_layout(bind_group_layouts=[bgl])
        pipes = {ep: dev.create_compute_pipeline(layout=pl, compute={"module": mod, "entry_point": ep}) for ep in entries}
        bg = dev.create_bind_group(layout=bgl, entries=[
            dict(binding=idx, resource={"buffer": buf}) for idx, _, buf in bind_specs
        ])
        return pipes, bg

    lh_pipes, lh_bg, _, _, _ = build_numga(
        data["lepton_higgs"],
        dict(d_row=raw_bufs["d_row"], d_entries=raw_bufs["d_entries"], site_pack=raw_bufs["site_pack"],
             w_field=w_field, state_a=state_a_l, state_b=state_b_l, simplex_out=lep_out),
        ("init_state", "kick_b", "drift_a", "em_half", "weak_half", "simplex_density"),
    )
    ymf_pipes, ymf_bg, _, _, _ = build_numga(
        data["ym_face"],
        dict(face_info=raw_bufs["face_info"], u_edge=u_edge, face_projs=face_projs, face_curv=face_curv),
        ("face_force",),
    )
    yme_pipes, yme_bg, _, _, _ = build_numga(
        data["ym_edge"],
        dict(ef_row=raw_bufs["ef_row"], ef_entries=raw_bufs["ef_entries"], edge_geom=raw_bufs["edge_geom"],
             face_projs=face_projs, u_edge=u_edge, e_gluon=e_gluon, edge_mat=edge_mat),
        ("init_ym", "excite_gluon", "ym_step"),
    )
    q_pipes, q_bg, _, _, _ = build_numga(
        data["quark"],
        dict(d_row=raw_bufs["d_row"], d_entries=raw_bufs["d_entries"], site_pack=raw_bufs["site_pack"],
             v_bag_mass=v_bag_mass, edge_mat=edge_mat, state_a=state_a_q, state_b=state_b_q),
        ("init_state", "kick_b", "em_half", "drift_a"),
    )
    qd_pipes, qd_bg, _, _, _ = build_numga(
        data["quark_density"],
        dict(state_a=state_a_q, state_b=state_b_q, quark_dens=quark_dens),
        ("simplex_density",),
    )
    tr_pipes, tr_bg, tr_ubuf, tr_uraw, tr_off = build_numga(
        data["tracer"],
        dict(tets=raw_bufs["tets"], v_fields=v_fields, v_quark=v_quark, v_meta=v_meta,
             cell_verts=raw_bufs["cell_verts"], cell_edges=raw_bufs["cell_edges"], image=image),
        ("trace",),
    )
    tr_uraw[tr_off["pixels"]:tr_off["pixels"] + 8] = np.array([w_pix, h_pix], dtype=np.uint32).tobytes()
    dev.queue.write_buffer(tr_ubuf, 0, bytes(tr_uraw))

    w_ubuf = make_uni(np.array([data["dt"], data["w_mass"] ** 2, data["g_weak"], 1.0]))
    w_pipes, w_bg = build_raw(
        data["w_boson"]["code"],
        ("w_init_packet", "w_init_zero", "w_inject_packet", "w_kg_kick", "w_em_half", "w_backreact", "w_drift"),
        [
            (0, "read-only-storage", raw_bufs["lw_row"]),
            (1, "read-only-storage", raw_bufs["lw_entries"]),
            (2, "read-only-storage", raw_bufs["a_row"]),
            (3, "read-only-storage", raw_bufs["a_entries"]),
            (4, "read-only-storage", raw_bufs["v_geom"]),
            (5, "read-only-storage", lep_out),
            (6, "storage", w_field),
            (7, "uniform", w_ubuf),
        ],
    )
    st_ubuf = make_uni(np.array([data["skyrme_c4"], data["skyrme_pion_mass"] ** 2, 0.0, 0.0]))
    st_pipes, st_bg = build_raw(
        data["skyrme_tet"]["code"],
        ("tet_force",),
        [
            (0, "read-only-storage", raw_bufs["skyrme_tets"]),
            (1, "read-only-storage", u_skyrme),
            (2, "storage", tet_grad),
            (3, "uniform", st_ubuf),
        ],
    )
    sv_ubuf = make_uni(np.array([data["dt"], data["quark_mass_vac"], data["quark_mass_core"], 1.0]))
    sv_pipes, sv_bg = build_raw(
        data["skyrme_verlet"]["code"],
        ("init_skyrmion", "perturb_proton", "verlet_half_drift", "verlet_half_kick"),
        [
            (0, "read-only-storage", raw_bufs["v_tet_row"]),
            (1, "read-only-storage", raw_bufs["v_tet_entries"]),
            (2, "read-only-storage", tet_grad),
            (3, "read-only-storage", raw_bufs["skyrme_init"]),
            (4, "storage", u_skyrme),
            (5, "storage", v_skyrme),
            (6, "storage", v_bag_mass),
            (7, "uniform", sv_ubuf),
        ],
    )
    gl_ubuf = make_uni(np.array([1.0 / (data["g_ym"] ** 2), 0.0, 0.0, 0.0]))
    gl_pipes, gl_bg = build_raw(
        data["gluon_vertex"]["code"],
        ("gather_gluon",),
        [
            (0, "read-only-storage", raw_bufs["vf_row"]),
            (1, "read-only-storage", raw_bufs["vf_entries"]),
            (2, "read-only-storage", raw_bufs["ve_row"]),
            (3, "read-only-storage", raw_bufs["ve_entries"]),
            (4, "read-only-storage", face_curv),
            (5, "read-only-storage", edge_mat),
            (6, "read-only-storage", raw_bufs["v_geom"]),
            (7, "storage", v_gluon),
            (8, "uniform", gl_ubuf),
        ],
    )
    sc = data["scales"]
    mp_ubuf = make_uni(np.array([sc["w_scale"], 0.0, 0.0, 0.0]))
    mp_pipes, mp_bg = build_raw(
        data["meta_pack"]["code"],
        ("pack_meta",),
        [
            (0, "read-only-storage", u_skyrme),
            (1, "read-only-storage", w_field),
            (2, "storage", v_meta),
            (3, "uniform", mp_ubuf),
        ],
    )
    pr_ubuf = make_uni(np.array([
        sc["elec"], sc["nu_sq"], sc["quark"], sc["gluon_sq"], sc["w_energy"], data["w_mass"] ** 2, 0.0, 0.0,
    ]))
    pr_pipes, pr_bg = build_raw(
        data["project"]["code"],
        ("project",),
        [
            (0, "read-only-storage", raw_bufs["v_row"]),
            (1, "read-only-storage", raw_bufs["v_entries"]),
            (2, "read-only-storage", lep_out),
            (3, "read-only-storage", quark_dens),
            (4, "read-only-storage", w_field),
            (5, "read-only-storage", v_gluon),
            (6, "storage", v_fields),
            (7, "storage", v_quark),
            (8, "uniform", pr_ubuf),
        ],
    )
    rs_pipes, rs_bg = build_raw(
        data["stats"]["code"],
        ("reduce_stats",),
        [
            (0, "read-only-storage", raw_bufs["a_row"]),
            (1, "read-only-storage", raw_bufs["a_entries"]),
            (2, "read-only-storage", lep_out),
            (3, "read-only-storage", quark_dens),
            (4, "read-only-storage", w_field),
            (5, "read-only-storage", v_bag_mass),
            (6, "storage", stats_out),
        ],
    )

    wg_sim = (n_sim + 63) // 64
    wg_v = (n_verts + 63) // 64
    wg_e = (n_edges + 63) // 64
    wg_f = (n_faces + 63) // 64
    wg_t = (n_tets + 63) // 64

    # 1. Verify quiet startup state (`W = 0`, calm `B = +1` Skyrmion, bound electron).
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(lh_pipes["init_state"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
    cp.set_pipeline(w_pipes["w_init_zero"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(sv_pipes["init_skyrmion"]); cp.set_bind_group(0, sv_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(yme_pipes["init_ym"]); cp.set_bind_group(0, yme_bg); cp.dispatch_workgroups(wg_e)
    cp.set_pipeline(ymf_pipes["face_force"]); cp.set_bind_group(0, ymf_bg); cp.dispatch_workgroups(wg_f)
    cp.set_pipeline(gl_pipes["gather_gluon"]); cp.set_bind_group(0, gl_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(q_pipes["init_state"]); cp.set_bind_group(0, q_bg); cp.dispatch_workgroups(wg_sim)
    cp.set_pipeline(lh_pipes["simplex_density"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
    cp.set_pipeline(qd_pipes["simplex_density"]); cp.set_bind_group(0, qd_bg); cp.dispatch_workgroups(wg_sim)
    cp.set_pipeline(rs_pipes["reduce_stats"]); cp.set_bind_group(0, rs_bg); cp.dispatch_workgroups(1)
    cp.end()
    dev.queue.submit([enc.finish()])
    quiet = np.frombuffer(dev.queue.read_buffer(stats_out), dtype=np.float32).copy()

    # 2. Inject directional W^+ packet, proton perturbation, and asymmetric gluon pulse, then evolve n_steps.
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(w_pipes["w_inject_packet"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(sv_pipes["perturb_proton"]); cp.set_bind_group(0, sv_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(yme_pipes["excite_gluon"]); cp.set_bind_group(0, yme_bg); cp.dispatch_workgroups(wg_e)
    cp.set_pipeline(rs_pipes["reduce_stats"]); cp.set_bind_group(0, rs_bg); cp.dispatch_workgroups(1)
    cp.end()
    dev.queue.submit([enc.finish()])
    stats0 = np.frombuffer(dev.queue.read_buffer(stats_out), dtype=np.float32).copy()
    q_tot0 = float(stats0[2] + stats0[3])
    r_core0 = float(stats0[7])

    t_sim0 = time.perf_counter()
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    for _ in range(n_steps):
        cp.set_pipeline(w_pipes["w_kg_kick"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(w_pipes["w_em_half"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(lh_pipes["em_half"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(lh_pipes["weak_half"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(w_pipes["w_backreact"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(w_pipes["w_drift"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(lh_pipes["kick_b"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(lh_pipes["drift_a"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(lh_pipes["kick_b"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(lh_pipes["weak_half"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(w_pipes["w_backreact"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(lh_pipes["em_half"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(w_pipes["w_em_half"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(w_pipes["w_kg_kick"]); cp.set_bind_group(0, w_bg); cp.dispatch_workgroups(wg_v)

        cp.set_pipeline(st_pipes["tet_force"]); cp.set_bind_group(0, st_bg); cp.dispatch_workgroups(wg_t)
        cp.set_pipeline(sv_pipes["verlet_half_drift"]); cp.set_bind_group(0, sv_bg); cp.dispatch_workgroups(wg_v)
        cp.set_pipeline(st_pipes["tet_force"]); cp.set_bind_group(0, st_bg); cp.dispatch_workgroups(wg_t)
        cp.set_pipeline(sv_pipes["verlet_half_kick"]); cp.set_bind_group(0, sv_bg); cp.dispatch_workgroups(wg_v)

        cp.set_pipeline(q_pipes["kick_b"]); cp.set_bind_group(0, q_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(q_pipes["em_half"]); cp.set_bind_group(0, q_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(ymf_pipes["face_force"]); cp.set_bind_group(0, ymf_bg); cp.dispatch_workgroups(wg_f)
        cp.set_pipeline(yme_pipes["ym_step"]); cp.set_bind_group(0, yme_bg); cp.dispatch_workgroups(wg_e)
        cp.set_pipeline(q_pipes["drift_a"]); cp.set_bind_group(0, q_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(q_pipes["em_half"]); cp.set_bind_group(0, q_bg); cp.dispatch_workgroups(wg_sim)
        cp.set_pipeline(q_pipes["kick_b"]); cp.set_bind_group(0, q_bg); cp.dispatch_workgroups(wg_sim)

    cp.set_pipeline(lh_pipes["simplex_density"]); cp.set_bind_group(0, lh_bg); cp.dispatch_workgroups(wg_sim)
    cp.set_pipeline(qd_pipes["simplex_density"]); cp.set_bind_group(0, qd_bg); cp.dispatch_workgroups(wg_sim)
    cp.set_pipeline(ymf_pipes["face_force"]); cp.set_bind_group(0, ymf_bg); cp.dispatch_workgroups(wg_f)
    cp.set_pipeline(gl_pipes["gather_gluon"]); cp.set_bind_group(0, gl_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(mp_pipes["pack_meta"]); cp.set_bind_group(0, mp_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(pr_pipes["project"]); cp.set_bind_group(0, pr_bg); cp.dispatch_workgroups(wg_v)
    cp.set_pipeline(rs_pipes["reduce_stats"]); cp.set_bind_group(0, rs_bg); cp.dispatch_workgroups(1)
    cp.set_pipeline(tr_pipes["trace"]); cp.set_bind_group(0, tr_bg); cp.dispatch_workgroups((w_pix + 7) // 8, (h_pix + 7) // 8)
    cp.end()
    dev.queue.submit([enc.finish()])

    stats1 = np.frombuffer(dev.queue.read_buffer(stats_out), dtype=np.float32).copy()
    img_arr = np.frombuffer(dev.queue.read_buffer(image), dtype=np.float32).copy()
    t_sim = time.perf_counter() - t_sim0

    # 3. Verify free-flight Spin(4) camera flown right inside the glass proton with Quark Core On.
    eye0, _, _ = render.s3_camera_frame(1.02, float(np.pi * 0.5), 0.24)
    fly_in = (np.cos(0.5 * 0.85) * core.smv.scalar() + np.sin(0.5 * 0.85) * core.smv.xw).cast(core.Motor)
    eye_in = (eye0 * fly_in).cast(core.Motor)
    in_pos = eye_in >> core.origin
    coframe_wxyz = np.frombuffer(base64.b64decode(data["buffers"]["coframe_wxyz"]), dtype=np.float32).reshape(n_tets, 4, 4)
    in_wxyz = np.array([
        float(render.scalar_array(b.dual_inverse() & in_pos))
        for b in (core.smv.w.dual(), core.smv.x.dual(), core.smv.y.dual(), core.smv.z.dual())
    ], dtype=np.float32)
    in_tet = int(np.einsum("tfk,k->tf", coframe_wxyz, in_wxyz).min(axis=1).argmax())
    in_u, in_off = packed(web_tracer_shader(), dict(
        pixels=[w_pix, h_pix],
        camera_rotor=eye_in,
        start_tet=np.uint32(in_tet),
        half_height=np.float32(np.tan(np.deg2rad(84.0 * 0.5))),
        slice_on=np.float32(0.0),
        proton_glass=np.float32(1.0),
        elec_opacity=np.float32(0.52),
        nu_opacity=np.float32(0.55),
        quark_opacity=np.float32(1.65),
        gluon_opacity=np.float32(0.45),
        weak_opacity=np.float32(0.45),
        grid_gain=np.float32(0.56),
    ))
    dev.queue.write_buffer(tr_ubuf, 0, in_u)
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(tr_pipes["trace"]); cp.set_bind_group(0, tr_bg); cp.dispatch_workgroups((w_pix + 7) // 8, (h_pix + 7) // 8)
    cp.end()
    dev.queue.submit([enc.finish()])
    img_in = np.frombuffer(dev.queue.read_buffer(image), dtype=np.float32).copy()

    q_tot1 = float(stats1[2] + stats1[3])
    return dict(
        gpu_ms_per_step=(t_sim / n_steps) * 1e3,
        quiet_q_w=float(quiet[2]),
        quiet_p_nu=float(quiet[1]),
        p_e=float(stats1[0]),
        p_nu=float(stats1[1]),
        q_w=float(stats1[2]),
        q_lep=float(stats1[3]),
        dq_tot=abs(q_tot1 - q_tot0),
        p_qr=float(stats1[4]),
        p_qg=float(stats1[5]),
        p_qb=float(stats1[6]),
        r_core_start=r_core0,
        r_core_end=float(stats1[7]),
        img_mean=float(img_arr.mean()),
        img_max=float(img_arr.max()),
        img_interior_max=float(img_in.max()),
    )


def contents() -> dict:
    """Assembles all compiled 14D and 6D colour WGSL shaders, focused three-sphere CSR tables, live
    Skyrmion and directional `W^+` initial buffers, and uniform layouts for `toy_universe_webgpu.html`."""
    setup = scenarios.build_universe_setup()
    manifold = setup.sphere
    V, E, F, T = manifold.n_elements
    n_total = sum(manifold.n_elements)

    sh_lh = lepton_higgs_shader()
    sh_ymf = ym_face_shader()
    sh_yme = ym_edge_shader()
    sh_q = quark_shader()
    sh_qd = quark_density_shader()
    sh_tr = web_tracer_shader()

    d_row, d_entries_bytes = _build_skew_su3_csr(manifold)
    v_row, v_col, v_w = _build_vertex_gather_csr(manifold)
    a_row, a_col, a_w = _build_anchor_gather_csr(manifold)
    lw_row, lw_col, lw_val = _build_w_laplacian_csr(manifold)
    ef_row, ef_entries_bytes = _build_edge_face_csr(manifold)
    (vf_row, vf_col, vf_val), (ve_row, ve_col, ve_val) = _build_gluon_vertex_csrs(manifold)
    skyrme_tets_bytes, vt_row, vt_idx, skyrme_init_bytes = _build_skyrmion_buffers(
        manifold, setup.mass_direction, setup.skyrmion_velocity,
    )

    step = float(scenarios.w_step)
    e_charge = float(setup.e_charge)
    shells = setup.shells

    phi_v_arr = render.scalar_array(setup.phi_nuc).ravel()
    anchor_all = np.concatenate(manifold.topology.anchors).astype(np.uint32)
    phi_half_all = (-0.5 * step * e_charge * phi_v_arr[anchor_all]).astype(np.float32)
    parity_all = np.concatenate([
        np.full(c, 1.0 if g % 2 == 0 else -1.0, dtype=np.float32) for g, c in enumerate(manifold.n_elements)
    ])
    hodge_all = _flatten_chain_scalar(manifold.hodge)
    site_words = np.empty((n_total, 8), dtype=np.uint32)
    site_words[:, 0] = phi_half_all.view(np.uint32)
    site_words[:, 1] = _flatten_chain_scalar(shells.electron_1s).view(np.uint32)
    site_words[:, 2] = _flatten_chain_scalar(shells.electron_2p[0]).view(np.uint32)
    site_words[:, 3] = _flatten_chain_scalar(shells.electron_2p[1]).view(np.uint32)
    site_words[:, 4] = parity_all.view(np.uint32)
    site_words[:, 5] = _flatten_chain_scalar(setup.quark_mode).view(np.uint32)
    site_words[:, 6] = hodge_all.view(np.uint32)
    site_words[:, 7] = anchor_all

    # Pack VertexGeom `[V, 8]` float32 carrying the directional off-centre W^+ packet aimed +x.
    w1_arr, w2_arr, p1_arr, p2_arr = _seed_directional_w_packet(
        manifold, web_w_angle, web_w_width, web_w_kx, scenarios.w_mass, web_w_charge,
    )
    h0_arr = render.scalar_array(manifold.hodge[0]).ravel()
    r_v_arr = render.scalar_array(manifold.radii).ravel()
    shell_gain_arr = render.scalar_array(render.radial_shell_gain(manifold)).ravel()
    v_geom = np.stack((
        h0_arr,
        r_v_arr,
        0.5 * step * e_charge * phi_v_arr,
        shell_gain_arr,
        w1_arr,
        w2_arr,
        p1_arr,
        p2_arr,
    ), axis=-1).astype(np.float32)

    # Pack FaceInfo `[F, 8]` words and EdgeGeom `[E, 4]` float32 (`w_e, r_mid, pulse_dist, 0`).
    f_e, f_s = _face_cycles(manifold)
    wf_arr = render.scalar_array(manifold.hodge[2]).ravel()
    signs_mask = (
        (f_s[:, 0] > 0).astype(np.uint32)
        | ((f_s[:, 1] > 0).astype(np.uint32) << np.uint32(1))
        | ((f_s[:, 2] > 0).astype(np.uint32) << np.uint32(2))
    )
    face_words = np.zeros((F, 8), dtype=np.uint32)
    face_words[:, 0] = f_e[:, 0].astype(np.uint32)
    face_words[:, 1] = f_e[:, 1].astype(np.uint32)
    face_words[:, 2] = f_e[:, 2].astype(np.uint32)
    face_words[:, 3] = signs_mask
    face_words[:, 4] = wf_arr.astype(np.float32).view(np.uint32)

    we_arr = render.scalar_array(manifold.hodge[1]).ravel()
    edge_tails, edge_heads = manifold.topology.elements[1][:, 0], manifold.topology.elements[1][:, 1]
    r_mid_arr = 0.5 * (r_v_arr[edge_tails] + r_v_arr[edge_heads])
    # Geodesic distance from an asymmetric core lobe at `(cos 0.30, +0.26, +0.14, 0)` for `Excite Gluon Field`.
    w_v = render.scalar_array(core.smv.w & manifold.vertices).ravel()
    x_v = render.scalar_array(core.smv.x & manifold.vertices).ravel()
    y_v = render.scalar_array(core.smv.y & manifold.vertices).ravel()
    p_lobe = np.array([0.955, 0.258, 0.145, 0.0])
    p_lobe /= np.linalg.norm(p_lobe)
    v_dot = np.clip(p_lobe[0] * w_v + p_lobe[1] * x_v + p_lobe[2] * y_v, -1.0, 1.0)
    v_lobe_d = np.arccos(v_dot) * manifold.radius
    e_lobe_d = 0.5 * (v_lobe_d[edge_tails] + v_lobe_d[edge_heads])
    edge_geom = np.zeros((E, 4), dtype=np.float32)
    edge_geom[:, 0] = we_arr.astype(np.float32)
    edge_geom[:, 1] = r_mid_arr.astype(np.float32)
    edge_geom[:, 2] = e_lobe_d.astype(np.float32)

    # Sparse quadratic energy normalization scales.
    a_l0, b_l0 = core.embed_orbiting_electron(
        shells.electron_1s, shells.electron_2p, core.e_dirac, core.lepton_higgs_sector, scenarios.electron_p_weight,
    )
    a_q0, b_q0 = core.embed_core_quark(setup.quark_mode, core.u_red_left, core.quark_triplet_sector)
    e0_arr = (
        render.scalar_array(core.species_density_vertices(manifold, a_l0, b_l0, core.e_left)).ravel()
        + render.scalar_array(core.species_density_vertices(manifold, a_l0, b_l0, core.e_right)).ravel()
    )
    q0_arr = render.scalar_array(core.species_density_vertices(manifold, a_q0, b_q0, core.u_red_left)).ravel()
    g0_arr = render.scalar_array(core.gluon_energy_density(
        manifold, setup.u_edge0, setup.e_gluon0, scenarios.g_ym,
    )).ravel()
    u_w0 = 0.5 * ((p1_arr ** 2 + p2_arr ** 2) / np.maximum(h0_arr ** 2, 1e-12) + (scenarios.w_mass ** 2) * (w1_arr ** 2 + w2_arr ** 2))
    elec_scale = max(float(e0_arr.max()) * 0.72, 1e-10)
    nu_sq_scale = max(float((e0_arr.max() * 0.14) ** 2), 1e-12)
    quark_scale = max(float(q0_arr.max()) * 0.65, 1e-10)
    gluon_sq_scale = max(float(g0_arr.max() ** 2) * 1.95, 1e-10)
    w_energy_scale = max(float(u_w0.max()) * 0.58, 1e-10)
    w_scale = max(float(np.max(np.hypot(w1_arr, w2_arr))) * 0.65, 1e-6)
    r_core_ref = max(float(render.scalar_array(core.skyrmion_core_radius(manifold, setup.mass_direction))), 1e-6)

    neighbours, entries = manifold.topology.neighbours
    tet_dict = dict(
        corners=manifold.topology.elements[3].astype(np.uint32),
        neighbours=neighbours.astype(np.uint32),
        entries=entries.astype(np.uint32),
        coframe=stack(tuple(manifold.coframe.batch()), axis=-1),
    )
    tets_bytes = sh_tr.layout.array("Tet", tet_dict)
    vr, ea, eb = render.build_600_cell_web()
    edge_pairs = np.empty((2 * len(ea), 4), dtype=np.float64)
    edge_pairs[0::2] = ea
    edge_pairs[1::2] = eb
    cell_verts_bytes = sh_tr.layout.array(core.Point, render.points_from_wxyz(vr))
    cell_edges_bytes = sh_tr.layout.array(core.Point, render.points_from_wxyz(edge_pairs))

    c_s = float(np.sqrt(1.0 - scenarios.electron_p_weight))
    c_p = float(np.sqrt(0.5 * scenarios.electron_p_weight))
    lh_u_bytes, lh_offsets = packed(sh_lh, dict(
        dt=np.float32(step), g_weak=np.float32(web_g_weak), c_s=np.float32(c_s), c_p=np.float32(c_p),
    ))
    ymf_u_bytes, ymf_offsets = packed(sh_ymf, dict(n_faces=np.uint32(F)))
    yme_u_bytes, yme_offsets = packed(sh_yme, dict(
        dt=np.float32(step),
        g_ym=np.float32(scenarios.g_ym),
        r_center=np.float32(0.76),
        width=np.float32(0.46),
        scale_rg=np.float32(scenarios.gluon_scale_rg),
        scale_gb=np.float32(scenarios.gluon_scale_gb),
        excite_scale=np.float32(2.3),
    ))
    q_u_bytes, q_offsets = packed(sh_q, dict(dt=np.float32(step)))
    qd_u_bytes, qd_offsets = packed(sh_qd, dict(n_simplices=np.uint32(n_total)))

    # Starting Spin(4) camera rotor looking at origin (`theta = 1.02`, screen LEFT = `-x`, RIGHT = `+x`).
    cam_dist0, cam_az0, cam_el0 = 1.02, float(np.pi * 0.5), 0.24
    eye0, _, _ = render.s3_camera_frame(cam_dist0, cam_az0, cam_el0)          # [] Motor+, Point-, Point-
    eye_pos0 = eye0 >> core.origin                                            # [] Point-
    start_tet0 = int((manifold.coframe & eye_pos0).min(axis=0).batch().argmax())
    half_h0 = float(np.tan(np.deg2rad(84.0 * 0.5)))
    tr_u_bytes, tr_offsets = packed(sh_tr, dict(
        pixels=[page_size[0], page_size[1]],
        camera_rotor=eye0,
        start_tet=np.uint32(start_tet0),
        half_height=np.float32(half_h0),
        slice_on=np.float32(0.0),
        proton_glass=np.float32(0.0),
        elec_opacity=np.float32(0.95),
        nu_opacity=np.float32(1.10),
        quark_opacity=np.float32(0.0),
        gluon_opacity=np.float32(0.0),
        weak_opacity=np.float32(1.05),
        grid_gain=np.float32(0.56),
    ))
    start_rotor = np.frombuffer(
        tr_u_bytes[tr_offsets["camera_rotor"]:tr_offsets["camera_rotor"] + 32],
        dtype=np.float32,
    ).tolist()

    coframe_wxyz = np.stack([
        (manifold.coframe.batch() & b).to_array()
        for b in (core.smv.w.dual(), core.smv.x.dual(), core.smv.y.dual(), core.smv.z.dual())
    ], axis=-1).transpose(1, 0, 2).astype(np.float32)

    return dict(
        size=list(page_size),
        n_simplices=n_total,
        n_verts=V,
        n_edges=E,
        n_faces=F,
        n_tets=T,
        dt=step,
        w_mass=float(scenarios.w_mass),
        g_weak=float(web_g_weak),
        g_ym=float(scenarios.g_ym),
        skyrme_c4=float(scenarios.skyrme_c4),
        skyrme_pion_mass=float(scenarios.skyrme_pion_mass),
        quark_mass_vac=float(scenarios.quark_mass_vac),
        quark_mass_core=float(scenarios.quark_mass_core),
        r_core_ref=r_core_ref,
        start_rotor=start_rotor,
        scales=dict(
            elec=elec_scale,
            nu_sq=nu_sq_scale,
            quark=quark_scale,
            gluon_sq=gluon_sq_scale,
            w_energy=w_energy_scale,
            w_scale=w_scale,
        ),
        lepton_higgs=dict(
            code=sh_lh.code,
            bindings=_binding_meta(sh_lh),
            uniforms=encoded(lh_u_bytes),
            offsets=lh_offsets,
            state_stride=sh_lh.layout.stride(core.lepton_higgs_sector.gatype),
        ),
        ym_face=dict(
            code=sh_ymf.code,
            bindings=_binding_meta(sh_ymf),
            uniforms=encoded(ymf_u_bytes),
            offsets=ymf_offsets,
        ),
        ym_edge=dict(
            code=sh_yme.code,
            bindings=_binding_meta(sh_yme),
            uniforms=encoded(yme_u_bytes),
            offsets=yme_offsets,
            rotor_stride=sh_yme.layout.stride(core.ColorRotor),
            biv_stride=sh_yme.layout.stride(core.ColorBivector),
        ),
        quark=dict(
            code=sh_q.code,
            bindings=_binding_meta(sh_q),
            uniforms=encoded(q_u_bytes),
            offsets=q_offsets,
            state_stride=sh_q.layout.stride(core.quark_triplet_sector.gatype),
        ),
        quark_density=dict(
            code=sh_qd.code,
            bindings=_binding_meta(sh_qd),
            uniforms=encoded(qd_u_bytes),
            offsets=qd_offsets,
        ),
        w_boson=dict(code=w_boson_shader_source),
        skyrme_tet=dict(code=skyrme_tet_shader_source),
        skyrme_verlet=dict(code=skyrme_verlet_shader_source),
        gluon_vertex=dict(code=gluon_vertex_shader_source),
        meta_pack=dict(code=meta_pack_shader_source),
        project=dict(code=project_shader_source),
        stats=dict(code=stats_shader_source),
        tracer=dict(
            code=sh_tr.code,
            bindings=_binding_meta(sh_tr),
            uniforms=encoded(tr_u_bytes),
            offsets=tr_offsets,
            image_stride=sh_tr.layout.stride("vec3<f32>"),
        ),
        display=dict(code=display_shader_source),
        buffers=dict(
            d_row=encoded(d_row.tobytes()),
            d_entries=encoded(d_entries_bytes),
            v_row=encoded(v_row.tobytes()),
            v_entries=encoded(_pack_sparse_entries(v_col, v_w)),
            a_row=encoded(a_row.tobytes()),
            a_entries=encoded(_pack_sparse_entries(a_col, a_w)),
            lw_row=encoded(lw_row.tobytes()),
            lw_entries=encoded(_pack_sparse_entries(lw_col, lw_val)),
            ef_row=encoded(ef_row.tobytes()),
            ef_entries=encoded(ef_entries_bytes),
            vf_row=encoded(vf_row.tobytes()),
            vf_entries=encoded(_pack_sparse_entries(vf_col, vf_val)),
            ve_row=encoded(ve_row.tobytes()),
            ve_entries=encoded(_pack_sparse_entries(ve_col, ve_val)),
            site_pack=encoded(site_words.tobytes()),
            v_geom=encoded(v_geom.tobytes()),
            face_info=encoded(face_words.tobytes()),
            edge_geom=encoded(edge_geom.tobytes()),
            skyrme_tets=encoded(skyrme_tets_bytes),
            v_tet_row=encoded(vt_row.tobytes()),
            v_tet_entries=encoded(vt_idx.tobytes()),
            skyrme_init=encoded(skyrme_init_bytes),
            tets=encoded(tets_bytes),
            cell_verts=encoded(cell_verts_bytes),
            cell_edges=encoded(cell_edges_bytes),
            coframe_wxyz=encoded(coframe_wxyz.tobytes()),
        ),
    )


def page() -> dict[str, object]:
    """Validates every WGSL shader on `wgpu` and writes `toy_universe_webgpu.html` from `web_template.html`."""
    stats = validate_web_shaders()
    write_page(Path(__file__).parent / "web_template.html", page_path, contents())
    stats["html_kb"] = page_path.stat().st_size / 1e3
    print(
        f"[WebGPU 14D] validated all shaders in {stats['compile_s']:.2f}s | "
        f"LeptonHiggs={stats['lepton_higgs_bytes']/1e3:.1f}kB ({stats['lepton_storage_buffers']} bufs), "
        f"YM={stats['ym_face_bytes']/1e3:.1f}+{stats['ym_edge_bytes']/1e3:.1f}kB ({stats['ym_edge_storage_buffers']} bufs), "
        f"Quark={stats['quark_bytes']/1e3:.1f}kB ({stats['quark_storage_buffers']} bufs), "
        f"Tracer={stats['tracer_bytes']/1e3:.1f}kB ({stats['tracer_storage_buffers']} bufs), "
        f"page={stats['html_kb']:.0f}kB",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    page()
