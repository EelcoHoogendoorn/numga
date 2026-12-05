"""Standalone interactive WebGPU page builder for the three-sphere polyhedral Skyrmion universe.

Compiles pure `numga.wgsl` compute shaders over `x+ y+ z+ w+` and `a+ d+ e+` for tetrahedral `E_2 + E_4 + E_pion`
Skyrme forces, symplectic geodesic velocity-Verlet stepping on internal rotors, `S^3` great-circle ray-picking
and translational click-to-poke recoil, proximity camera bumping, smooth vertex-averaged surface normals,
parallel topological winding and energy reductions, and dual-mode (`Pion RGB Glass` and `Blue-Gold Energy &
Pressure`) portal volumetric ray-tracing. Every shader stays within WebGPU's eight-storage-buffer baseline limit,
validates on the local `wgpu` device, and writes a self-contained HTML page to `skyrmion_universe_webgpu.html`
via `python -m examples.standard_model.nuclear_skyrmions.universe_web`.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cache
import gzip
from pathlib import Path
import time

import numpy as np

from numga import stack
from numga.topology import Simplicial
from numga.wgsl import Shader, template
from numga.wgsl.page import encoded, packed, write_page
from numga.wgsl.runner import device
from examples.standard_model.nuclear_skyrmions import universe as core, universe_render as render, universe_scenarios as scenarios

mv = core.mv
page_size = (720, 480)
web_view_distance = 2.15
page_path = Path(__file__).parent / "skyrmion_universe_webgpu.html"
template_path = Path(__file__).parent / "universe_web_template.html"

# Exact grade-3 chiral current (`Plane ^ Rate`) and grade-4 quartic Skyrme curvature (`(Current * Current).restrict[4]`).
_c_sample = ((mv.w + mv.x + mv.y + mv.z) * (mv.de + mv.ea + mv.ad)).restrict[3]
Current = _c_sample.gatype
Swept = (_c_sample * _c_sample).restrict[4].gatype

QA = float(1.0 / np.sqrt(5.0) + (1.0 - 1.0 / np.sqrt(5.0)) / 4.0)
QB = float((1.0 - 1.0 / np.sqrt(5.0)) / 4.0)

SKYRME_TYPES = dict(
    Point=core.Point,
    Plane=core.Plane,
    Chiral=core.Chiral,
    Rate=core.Rate,
    Scalar=core.Scalar,
    Motor=core.Motor,
    Current=Current,
    Swept=Swept,
    SpatialVolume=core.SpatialVolume,
)

SKYRME_CONSTS = dict(
    origin=core.origin,
    xyzw_dual=mv.xyzw.dual(),
    one_chiral=(mv.scalar() + 0.0 * mv.de).cast(core.Chiral),
    zero_chiral=(0.0 * mv.scalar() + 0.0 * mv.de).cast(core.Chiral),
    zero_rate=(0.0 * mv.de).cast(core.Rate),
    zero_plane=(0.0 * mv.w).cast(core.Plane),
    zero_point=(0.0 * core.origin).cast(core.Point),
    target_rotor=scenarios.target.cast(core.Chiral),
    qa=np.float32(QA),
    qb=np.float32(QB),
    qdiff=np.float32(QA - QB),
    inv_6pi2=np.float32(1.0 / (6.0 * np.pi ** 2)),
)

# Shared WGSL structs (vec4 members lead for exact 16-byte alignment across every shader).
STRUCTS_SOURCE = """
struct TetGeom {
    corners: vec4<u32>,
    neighbours: vec4<u32>,
    entries: vec4<u32>,
    radial_scales: vec4<f32>,
    coframe: array<Plane, 4>,
    positions: array<Point, 4>,
    tangential: array<Plane, 4>,
    unit_vol: f32,
}

struct VertState {
    field: Chiral,
    rate: Rate,
    accel: Rate,
    slope: Plane,
    unit_cell: f32,
    baryon: f32,
    e_pot: f32,
    e_kin: f32,
    pressure: f32,
}

struct CornerOut {
    grad: Chiral,
    baryon_w: f32,
    epot_w: f32,
    pressure_w: f32,
}

struct PokeHit {
    hit_pos: Point,
    push_dir: Point,
    strength: f32,
    wobble: f32,
    width: f32,
    mode: u32,
    b_gate: f32,
}
"""

# --- Startup Pass 1: build unit-sphere `TetGeom` simplex gradients, radial scales, tangential coframes & volumes (4 bufs) ---
SETUP_TETS_SOURCE = STRUCTS_SOURCE + """
struct Simplex {
    corners: vec4<u32>,
    neighbours: vec4<u32>,
    entries: vec4<u32>,
}

var<storage, read> simplices: array<Simplex>;
var<storage, read> places: array<Point>;
var<storage, read_write> tets: array<TetGeom>;
var<storage, read_write> corner_vol: array<f32>;

@compute @workgroup_size(64)
fn setup_tets(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x;
    if (t >= arrayLength(&simplices)) { return; }
    let s = simplices[t];
    var p: array<Point, 4>;
    for (var j = 0u; j < 4u; j++) {
        p[j] = places[s.corners[j]];
    }
    var cof: array<Plane, 4>;
    var uvol = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let f = faces[j];
        let facet = p[f.x] & p[f.y] & p[f.z];
        let denom = facet & p[j];
        if (j == 0u) {
            uvol = denom.dual_inverse().norm() / 6.0;
        }
        cof[j] = facet / denom;
    }
    let radial = cof[0] + cof[1] + cof[2] + cof[3];
    let r_dual = radial.dual();
    let r_norm2 = radial & r_dual;
    let p_sum = p[0] + p[1] + p[2] + p[3];
    var rsc = vec4<f32>(0.0);
    var tang: array<Plane, 4>;
    for (var j = 0u; j < 4u; j++) {
        let samp = p_sum * qb + p[j] * qdiff;
        rsc[j] = samp.dual_inverse().norm();
        tang[j] = cof[j] - radial * ((cof[j] & r_dual) / r_norm2);
        corner_vol[t * 4u + j] = uvol * 0.25;
    }
    tets[t] = TetGeom(s.corners, s.neighbours, s.entries, rsc, cof, p, tang, uvol);
}
"""

# --- Startup Pass 2: gather vertex `unit_cell` volumes via static CSR (4 bufs) ---
SETUP_VERTS_SOURCE = STRUCTS_SOURCE + """
var<storage, read> csr_offsets: array<u32>;
var<storage, read> csr_slots: array<u32>;
var<storage, read> corner_vol: array<f32>;
var<storage, read_write> verts: array<VertState>;

@compute @workgroup_size(64)
fn setup_verts(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    let start = csr_offsets[v];
    let stop = csr_offsets[v + 1u];
    var cv = 0.0;
    for (var k = start; k < stop; k++) {
        cv = cv + corner_vol[csr_slots[k]];
    }
    verts[v].unit_cell = cv;
}
"""

# --- Scene loader: copies uploaded `(init_field, init_rate)` into `verts`, keeping `unit_cell` (3 bufs) ---
LOAD_STATE_SOURCE = STRUCTS_SOURCE + """
var<storage, read> init_field: array<Chiral>;
var<storage, read> init_rate: array<Rate>;
var<storage, read_write> verts: array<VertState>;

@compute @workgroup_size(64)
fn load_state(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    var vs = verts[v];
    let f = init_field[v].normalized();
    let r = init_rate[v];
    vs.field = f;
    vs.rate = r;
    vs.accel = zero_rate;
    vs.slope = zero_plane;
    vs.baryon = 0.0;
    vs.e_pot = 0.0;
    vs.e_kin = r & r.dual();
    vs.pressure = 0.0;
    verts[v] = vs;
}
"""

# --- Physics Pass 1: exact 4-point quadrature `E_2 + E_4 + E_pion` tet gradient + baryon & potential density (4 bufs) ---
TET_FORCE_SOURCE = STRUCTS_SOURCE + """
var<uniform> radius: f32;
var<uniform> pion_mass: f32;
var<storage, read> tets: array<TetGeom>;
var<storage, read> verts: array<VertState>;
var<storage, read_write> corner_out: array<CornerOut>;

@compute @workgroup_size(64)
fn tet_force(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x;
    if (t >= arrayLength(&tets)) { return; }
    let tet = tets[t];
    var u: array<Chiral, 4>;
    var local: array<Chiral, 4>;
    var bary: array<f32, 4>;
    for (var j = 0u; j < 4u; j++) {
        u[j] = verts[tet.corners[j]].field;
        local[j] = zero_chiral;
    }
    let inv_r = 1.0 / radius;
    let vol = tet.unit_vol * (radius * radius * radius);
    let mpi2 = pion_mass * pion_mass;
    let deriv = (tet.coframe[0] * u[0] + tet.coframe[1] * u[1]
               + tet.coframe[2] * u[2] + tet.coframe[3] * u[3]) * inv_r;

    // Signed spatial baryon winding density at each corner.
    for (var j = 0u; j < 4u; j++) {
        let curr_j = (deriv * u[j].reverse()).cast(Current);
        let sw_j = (curr_j * curr_j).cast(Swept) * 0.5;
        let vol3 = (sw_j * curr_j).cast(SpatialVolume);
        bary[j] = ((tet.positions[j].dual_inverse() ^ vol3) & xyzw_dual) * inv_6pi2;
    }

    // 4-point symmetric interior normalized quadrature for Dirichlet + quartic Skyrme + pion-mass potential & Derrick pressure.
    let u_sum = u[0] + u[1] + u[2] + u[3];
    var pot_sum = 0.0;
    var prs_sum = 0.0;

    let s0 = u_sum * qb + u[0] * qdiff;
    let l0 = max(s0.norm(), 1e-7);
    let il02 = 1.0 / (l0 * l0);
    let rs0 = tet.radial_scales.x;
    let rs04 = (rs0 * rs0) * (rs0 * rs0);
    let wt0 = vol / rs04;
    let fac0 = rs0 * il02;
    let c_q0 = (deriv * s0.reverse()).cast(Current) * fac0;
    let sw_q0 = (c_q0 * c_q0).cast(Swept) * 0.5;
    let rp_q0 = (c_q0.anticommutator(sw_q0).cast(Current) - c_q0) * 2.0;
    var dr_pot = (rp_q0 * s0) * (wt0 * fac0 * 0.25);
    let sr0 = (rp_q0.reverse() * deriv).cast(Chiral) * fac0
            - s0 * (2.0 * (c_q0 & rp_q0.dual()) * il02)
            + (one_chiral * (1.0 / l0) - s0 * (s0.cast(Scalar) * il02 / l0)) * (2.0 * mpi2);
    let wsr0 = sr0 * (wt0 * 0.25);
    local[0] = local[0] + wsr0 * qa;
    local[1] = local[1] + wsr0 * qb;
    local[2] = local[2] + wsr0 * qb;
    local[3] = local[3] + wsr0 * qb;
    let e2_0 = c_q0 & c_q0.dual();
    let e4_0 = sw_q0 & sw_q0.dual();
    let em_0 = 2.0 * mpi2 * (1.0 - s0.cast(Scalar) / l0);
    pot_sum = pot_sum + (e2_0 + e4_0 + em_0) * (0.25 / rs04);
    prs_sum = prs_sum + (e4_0 - e2_0 - 3.0 * em_0) * (0.25 / (3.0 * rs04));

    for (var q = 1u; q < 4u; q++) {
        let sq = u_sum * qb + u[q] * qdiff;
        let lq = max(sq.norm(), 1e-7);
        let ilq2 = 1.0 / (lq * lq);
        let rsq = tet.radial_scales[q];
        let rsq4 = (rsq * rsq) * (rsq * rsq);
        let wtq = vol / rsq4;
        let facq = rsq * ilq2;
        let c_q = (deriv * sq.reverse()).cast(Current) * facq;
        let sw_q = (c_q * c_q).cast(Swept) * 0.5;
        let rp_q = (c_q.anticommutator(sw_q).cast(Current) - c_q) * 2.0;
        dr_pot = dr_pot + (rp_q * sq) * (wtq * facq * 0.25);
        let srq = (rp_q.reverse() * deriv).cast(Chiral) * facq
                - sq * (2.0 * (c_q & rp_q.dual()) * ilq2)
                + (one_chiral * (1.0 / lq) - sq * (sq.cast(Scalar) * ilq2 / lq)) * (2.0 * mpi2);
        let wsrq = srq * (wtq * 0.25);
        for (var j = 0u; j < 4u; j++) {
            local[j] = local[j] + wsrq * select(qb, qa, j == q);
        }
        let e2_q = c_q & c_q.dual();
        let e4_q = sw_q & sw_q.dual();
        let em_q = 2.0 * mpi2 * (1.0 - sq.cast(Scalar) / lq);
        pot_sum = pot_sum + (e2_q + e4_q + em_q) * (0.25 / rsq4);
        prs_sum = prs_sum + (e4_q - e2_q - 3.0 * em_q) * (0.25 / (3.0 * rsq4));
    }

    let base = t * 4u;
    let epot_w = vol * pot_sum * 0.25;
    let prs_w = vol * prs_sum * 0.25;
    for (var j = 0u; j < 4u; j++) {
        local[j] = local[j] + (tet.coframe[j] | dr_pot) * inv_r;
        corner_out[base + j] = CornerOut(local[j], vol * bary[j] * 0.25, epot_w, prs_w);
    }
}
"""

# --- Physics Pass 2: symplectic geodesic velocity-Verlet on `Spin(3)` (5 bufs) ---
# Entry points: `init_accel` (after load), `kick_drift` (half-kick + geodesic drift), `finish_kick` (gather + half-kick).
VERT_VERLET_SOURCE = STRUCTS_SOURCE + """
var<uniform> dt: f32;
var<uniform> radius: f32;
var<storage, read_write> verts: array<VertState>;
var<storage, read> csr_offsets: array<u32>;
var<storage, read> csr_slots: array<u32>;
var<storage, read> corner_out: array<CornerOut>;

@compute @workgroup_size(64)
fn init_accel(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    let start = csr_offsets[v];
    let stop = csr_offsets[v + 1u];
    var grad = zero_chiral;
    var bary_sum = 0.0;
    var epot_sum = 0.0;
    var prs_sum = 0.0;
    for (var k = start; k < stop; k++) {
        let co = corner_out[csr_slots[k]];
        grad = grad + co.grad;
        bary_sum = bary_sum + co.baryon_w;
        epot_sum = epot_sum + co.epot_w;
        prs_sum = prs_sum + co.pressure_w;
    }
    var vs = verts[v];
    let cell_vol = max(vs.unit_cell * (radius * radius * radius), 1e-12);
    let inv_cv = 1.0 / cell_vol;
    vs.accel = (grad * vs.field.reverse()).cast(Rate) * (0.5 * inv_cv);
    vs.baryon = bary_sum * inv_cv;
    vs.e_pot = max(epot_sum * inv_cv, 0.0);
    vs.e_kin = vs.rate & vs.rate.dual();
    vs.pressure = prs_sum * inv_cv;
    verts[v] = vs;
}

@compute @workgroup_size(64)
fn kick_drift(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    var vs = verts[v];
    let r_half = vs.rate + vs.accel * (0.5 * dt);
    vs.field = ((r_half * dt).exp() * vs.field).normalized();
    vs.rate = r_half;
    verts[v] = vs;
}

@compute @workgroup_size(64)
fn finish_kick(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    let start = csr_offsets[v];
    let stop = csr_offsets[v + 1u];
    var grad = zero_chiral;
    var bary_sum = 0.0;
    var epot_sum = 0.0;
    var prs_sum = 0.0;
    for (var k = start; k < stop; k++) {
        let co = corner_out[csr_slots[k]];
        grad = grad + co.grad;
        bary_sum = bary_sum + co.baryon_w;
        epot_sum = epot_sum + co.epot_w;
        prs_sum = prs_sum + co.pressure_w;
    }
    var vs = verts[v];
    let cell_vol = max(vs.unit_cell * (radius * radius * radius), 1e-12);
    let inv_cv = 1.0 / cell_vol;
    let new_accel = (grad * vs.field.reverse()).cast(Rate) * (0.5 * inv_cv);
    let new_rate = vs.rate + new_accel * (0.5 * dt);
    vs.accel = new_accel;
    vs.rate = new_rate;
    vs.baryon = bary_sum * inv_cv;
    vs.e_pot = max(epot_sum * inv_cv, 0.0);
    vs.e_kin = new_rate & new_rate.dual();
    vs.pressure = prs_sum * inv_cv;
    verts[v] = vs;
}
"""

# --- Interactive 1-thread `S^3` Ray-Pick + Camera-Bump Setup (4 bufs) ---
RAY_PICK_SOURCE = STRUCTS_SOURCE + """
var<uniform> camera_rotor: Motor;
var<uniform> start_tet: u32;
var<uniform> across: vec2<f32>;
var<uniform> b_thresh: f32;
var<uniform> strength: f32;
var<uniform> wobble: f32;
var<uniform> width: f32;
var<uniform> mode: u32;
var<storage, read> tets: array<TetGeom>;
var<storage, read> verts: array<VertState>;
var<storage, read_write> poke_hit: array<PokeHit>;

fn p_unit(a: Point) -> Point {
    return a / max(a.dual_inverse().norm(), 1e-7);
}

@compute @workgroup_size(1)
fn ray_pick() {
    let eye_pos = camera_rotor >> origin;
    let eye_fwd = camera_rotor >> forward;
    if (mode == 2u) {
        // Proximity camera bump: push any nearby nucleus gently away from `eye_pos`.
        poke_hit[0] = PokeHit(eye_pos, eye_fwd, strength, wobble, width, 2u, b_thresh);
        return;
    }
    let tangent = (frame * vec3<f32>(0.0, across.x, across.y)).sum();
    let plane = forward_plane ^ tangent.dual_inverse();
    var pos = eye_pos;
    var dir = camera_rotor >> ((plane * -0.5).exp() >> forward);
    var tet_idx = start_tet;
    var entry_face = 4u;
    var total_angle = 0.0;

    var found = false;
    var first_angle = 0.0;
    var hit_pos = p_unit(pos * cos(0.45) + dir * sin(0.45));
    var hit_dir = p_unit(-pos * sin(0.45) + dir * cos(0.45));
    var mid_pos = zero_point;
    var mid_dir = zero_point;
    var mid_weight = 0.0;
    var best_b = 0.0;
    var best_pos = hit_pos;
    var best_dir = hit_dir;
    let gentle_center = wobble <= 1e-5;

    for (var step = 0u; step < n_portal_steps; step++) {
        let tet = tets[tet_idx];
        let c0 = tet.coframe[0]; let c1 = tet.coframe[1];
        let c2 = tet.coframe[2]; let c3 = tet.coframe[3];
        let l = vec4<f32>(c0 & pos, c1 & pos, c2 & pos, c3 & pos);
        let dl = vec4<f32>(c0 & dir, c1 & dir, c2 & dir, c3 & dir);
        var u_exit = 1e30;
        var exit_face = 0u;
        for (var face = 0u; face < 4u; face++) {
            if (face != entry_face && dl[face] < -1e-7) {
                let d_f = max(0.0, -l[face] / dl[face]);
                if (d_f < u_exit) {
                    u_exit = d_f;
                    exit_face = face;
                }
            }
        }
        if (u_exit > 1e20) { break; }
        let interval = min(atan(u_exit), view_distance - total_angle);
        if (interval > 1e-5) {
            let b0 = abs(verts[tet.corners.x].baryon);
            let b1 = abs(verts[tet.corners.y].baryon);
            let b2 = abs(verts[tet.corners.z].baryon);
            let b3 = abs(verts[tet.corners.w].baryon);
            let bmax = max(max(b0, b1), max(b2, b3));
            if (bmax > 0.05 * b_thresh) {
                let sum_c = c0 + c1 + c2 + c3;
                let spacing = interval / 6.0;
                for (var s = 0u; s < 6u; s++) {
                    let ang = (f32(s) + 0.5) * spacing;
                    let u = tan(ang);
                    let w = l + dl * u;
                    let inv_s = 1.0 / max(sum_c & (pos + dir * u), 1e-6);
                    let b_val = (b0 * w.x + b1 * w.y + b2 * w.z + b3 * w.w) * inv_s;
                    let sample_pos = p_unit(pos + dir * u);
                    let sample_dir = p_unit(dir - pos * u);
                    if (b_val > best_b) {
                        best_b = b_val;
                        best_pos = sample_pos;
                        best_dir = sample_dir;
                    }
                    if (!found && b_val >= b_thresh) {
                        found = true;
                        first_angle = total_angle + ang;
                        hit_pos = sample_pos;
                        hit_dir = sample_dir;
                        if (!gentle_center) { break; }
                    }
                    // For a coherent gentle shove, integrate baryon-weighted midpoint across both walls of a hollow cage.
                    if (found && gentle_center && (total_angle + ang - first_angle) <= 0.85 && b_val >= 0.30 * b_thresh) {
                        mid_pos = mid_pos + sample_pos * b_val;
                        mid_dir = mid_dir + sample_dir * b_val;
                        mid_weight = mid_weight + b_val;
                    }
                }
            }
        }
        if (found && (!gentle_center || total_angle - first_angle > 0.85)) { break; }
        total_angle = total_angle + interval;
        if (total_angle >= view_distance - 1e-5) { break; }
        let inv_len = inverseSqrt(1.0 + u_exit * u_exit);
        let next_pos = (pos + dir * u_exit) * inv_len;
        dir = (dir - pos * u_exit) * inv_len;
        pos = next_pos;
        entry_face = tet.entries[exit_face];
        tet_idx = tet.neighbours[exit_face];
    }
    if (found && gentle_center && mid_weight > 1e-6) {
        hit_pos = p_unit(mid_pos);
        let dir_raw = mid_dir - hit_pos * (hit_pos.dual_inverse() & mid_dir);
        hit_dir = p_unit(dir_raw);
    } else if (!found && best_b > 0.12 * b_thresh) {
        found = true;
        hit_pos = best_pos;
        hit_dir = best_dir;
    }
    // Clicking empty vacuum writes `mode = 0u` so stray clicks inject zero energy into the universe.
    let out_mode = select(0u, 1u, found);
    poke_hit[0] = PokeHit(hit_pos, hit_dir, strength, wobble, width, out_mode, b_thresh);
}
"""

# --- Interactive Poke / Bump Pass 1: exact `SO(4)` Killing-field translation + radial wobble (5 bufs) ---
TET_POKE_SOURCE = STRUCTS_SOURCE + """
var<uniform> radius: f32;
var<storage, read> tets: array<TetGeom>;
var<storage, read> verts: array<VertState>;
var<storage, read> poke_hit: array<PokeHit>;
var<storage, read_write> corner_out: array<CornerOut>;

fn p_dot(a: Point, b: Point) -> f32 {
    return a.dual_inverse() & b;
}

fn p_unit(a: Point) -> Point {
    return a / max(a.dual_inverse().norm(), 1e-7);
}

@compute @workgroup_size(64)
fn tet_poke(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x;
    if (t >= arrayLength(&tets)) { return; }
    let ph = poke_hit[0];
    let tet = tets[t];
    let base = t * 4u;
    if (ph.mode == 0u || ph.strength <= 1e-6) {
        for (var j = 0u; j < 4u; j++) {
            corner_out[base + j] = CornerOut(zero_chiral, 0.0, 0.0, 0.0);
        }
        return;
    }

    let center = p_unit(tet.positions[0] + tet.positions[1] + tet.positions[2] + tet.positions[3]);
    let cos_d = clamp(p_dot(ph.hit_pos, center), -1.0, 1.0);
    let dist = acos(cos_d);
    let u_d = dist / max(ph.width, 1e-4);
    let u2 = u_d * u_d;
    // Flat-top quartic super-Gaussian moves the entire struck polyhedron rigidly with zero internal shear or neighbor spillover.
    let is_gentle = (ph.mode == 1u) && (ph.wobble <= 1e-5);
    let env = select(exp(-0.5 * u2), exp(-0.5 * u2 * u2), is_gentle);
    if (env < 1e-3) {
        for (var j = 0u; j < 4u; j++) {
            corner_out[base + j] = CornerOut(zero_chiral, 0.0, 0.0, 0.0);
        }
        return;
    }

    // In camera-bump mode (`mode == 2`), skip empty vacuum so flying through empty space creates zero noise.
    if (ph.mode == 2u) {
        let b_avg = 0.25 * (
            abs(verts[tet.corners.x].baryon) + abs(verts[tet.corners.y].baryon)
          + abs(verts[tet.corners.z].baryon) + abs(verts[tet.corners.w].baryon)
        );
        if (b_avg < 0.05 * ph.b_gate) {
            for (var j = 0u; j < 4u; j++) {
                corner_out[base + j] = CornerOut(zero_chiral, 0.0, 0.0, 0.0);
            }
            return;
        }
    }

    let out_raw = center * cos_d - ph.hit_pos;
    let out_dir = p_unit(out_raw);
    // Exact `SO(4)` Killing vector field along the great circle `(hit_pos, push_dir)` is an isometry of `S^3`.
    let killing = ph.push_dir * cos_d - ph.hit_pos * p_dot(center, ph.push_dir);
    var flow_vel = (killing * ph.strength + out_dir * ph.wobble) * env;
    if (ph.mode == 2u) {
        flow_vel = (out_dir * (0.78 * ph.strength) + killing * (0.28 * ph.strength)) * env;
    }

    let inv_r = 1.0 / max(radius, 1e-4);
    let du_tet = (verts[tet.corners.x].field * (tet.coframe[0] & flow_vel)
                + verts[tet.corners.y].field * (tet.coframe[1] & flow_vel)
                + verts[tet.corners.z].field * (tet.coframe[2] & flow_vel)
                + verts[tet.corners.w].field * (tet.coframe[3] & flow_vel)) * inv_r;
    let w_du = du_tet * (tet.unit_vol * 0.25);
    for (var j = 0u; j < 4u; j++) {
        corner_out[base + j] = CornerOut(w_du, 0.0, 0.0, 0.0);
    }
}
"""

# --- Interactive Poke / Bump Pass 2: gather vertex directional derivative into exact translational rate impulse (5 bufs) ---
VERT_POKE_SOURCE = STRUCTS_SOURCE + """
var<storage, read_write> verts: array<VertState>;
var<storage, read> csr_offsets: array<u32>;
var<storage, read> csr_slots: array<u32>;
var<storage, read> corner_out: array<CornerOut>;
var<storage, read> poke_hit: array<PokeHit>;

@compute @workgroup_size(64)
fn vert_poke(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    let ph = poke_hit[0];
    if (ph.mode == 0u || ph.strength <= 1e-6) { return; }
    let start = csr_offsets[v];
    let stop = csr_offsets[v + 1u];
    var du_sum = zero_chiral;
    for (var k = start; k < stop; k++) {
        du_sum = du_sum + corner_out[csr_slots[k]].grad;
    }
    var vs = verts[v];
    let inv_uc = 1.0 / max(vs.unit_cell, 1e-12);
    // Zero-mode translational velocity `-((du/ds) * U~)` slides the struck nucleus cleanly along `push_dir`.
    var dr = -((du_sum * inv_uc) * vs.field.reverse()).cast(Rate);
    // Softly bound impulse magnitude per event so repeated rapid clicks stay cleanly within the Verlet CFL stability bound.
    let mag = dr.norm();
    let max_kick = select(0.65, 0.22, ph.mode == 2u);
    if (mag > max_kick) {
        dr = dr * (max_kick / mag);
    }
    let next_rate = vs.rate + dr;
    vs.rate = next_rate;
    vs.e_kin = next_rate & next_rate.dual();
    verts[v] = vs;
}
"""

# --- Smooth Vertex Normals (runs once per display frame for the active render mode, 4 bufs each) ---
TET_SLOPE_SOURCE = STRUCTS_SOURCE + """
var<uniform> render_mode: u32;
var<uniform> p_pos_ref: f32;
var<uniform> p_neg_ref: f32;
var<storage, read> tets: array<TetGeom>;
var<storage, read> verts: array<VertState>;
var<storage, read_write> corner_slopes: array<Plane>;

fn bal_p(p: f32) -> f32 {
    return select(0.56 * p / max(p_neg_ref, 1e-6), 1.60 * p / max(p_pos_ref, 1e-6), p >= 0.0);
}

@compute @workgroup_size(64)
fn tet_slope(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x;
    if (t >= arrayLength(&tets)) { return; }
    let tet = tets[t];
    let v0 = verts[tet.corners.x]; let v1 = verts[tet.corners.y];
    let v2 = verts[tet.corners.z]; let v3 = verts[tet.corners.w];
    let s0 = select(abs(bal_p(v0.pressure)), abs(v0.baryon), render_mode == 0u);
    let s1 = select(abs(bal_p(v1.pressure)), abs(v1.baryon), render_mode == 0u);
    let s2 = select(abs(bal_p(v2.pressure)), abs(v2.baryon), render_mode == 0u);
    let s3 = select(abs(bal_p(v3.pressure)), abs(v3.baryon), render_mode == 0u);
    let cell_slope = (tet.tangential[0] * s0 + tet.tangential[1] * s1
                    + tet.tangential[2] * s2 + tet.tangential[3] * s3) * (tet.unit_vol * 0.25);
    let base = t * 4u;
    for (var j = 0u; j < 4u; j++) {
        corner_slopes[base + j] = cell_slope;
    }
}
"""

VERT_SLOPE_SOURCE = STRUCTS_SOURCE + """
var<storage, read_write> verts: array<VertState>;
var<storage, read> csr_offsets: array<u32>;
var<storage, read> csr_slots: array<u32>;
var<storage, read> corner_slopes: array<Plane>;

@compute @workgroup_size(64)
fn vert_slope(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&verts)) { return; }
    let start = csr_offsets[v];
    let stop = csr_offsets[v + 1u];
    var s = zero_plane;
    for (var k = start; k < stop; k++) {
        s = s + corner_slopes[csr_slots[k]];
    }
    verts[v].slope = s / max(verts[v].unit_cell, 1e-12);
}
"""

# --- Parallel 64-lane Reduction: exact integer topological baryon winding `B`, `E_kin`, `E_pot` (4 bufs) ---
STATS_REDUCE_SOURCE = STRUCTS_SOURCE + """
var<uniform> radius: f32;
var<storage, read> tets: array<TetGeom>;
var<storage, read> verts: array<VertState>;
var<storage, read_write> stats_buckets: array<vec4<f32>>;

fn oriented_vol(a: Chiral, b: Chiral, c: Chiral, d: Chiral) -> f32 {
    let rb = (a.reverse() * b).cast(Rate);
    let rc = (a.reverse() * c).cast(Rate);
    let rd = (a.reverse() * d).cast(Rate);
    return -(rb.commutator(rc) & rd.dual());
}

@compute @workgroup_size(64)
fn reduce_stats(@builtin(global_invocation_id) id: vec3<u32>) {
    let lane = id.x;
    if (lane >= 64u) { return; }
    let n_tets = arrayLength(&tets);
    let n_verts = arrayLength(&verts);
    var wind = 0.0;
    for (var t = lane; t < n_tets; t = t + 64u) {
        let c = tets[t].corners;
        let u0 = verts[c.x].field;
        let u1 = verts[c.y].field;
        let u2 = verts[c.z].field;
        let u3 = verts[c.w].field;
        let det = oriented_vol(u0, u1, u2, u3);
        if (abs(det) > 1e-10) {
            let inv_det = 1.0 / det;
            let w0 = oriented_vol(target_rotor, u1, u2, u3) * inv_det;
            let w1 = oriented_vol(u0, target_rotor, u2, u3) * inv_det;
            let w2 = oriented_vol(u0, u1, target_rotor, u3) * inv_det;
            let w3 = oriented_vol(u0, u1, u2, target_rotor) * inv_det;
            if (w0 > 0.0 && w1 > 0.0 && w2 > 0.0 && w3 > 0.0) {
                wind = wind + select(-1.0, 1.0, det > 0.0);
            }
        }
    }
    let r3 = radius * radius * radius;
    var e_kin = 0.0;
    var e_pot = 0.0;
    var max_b = 0.0;
    for (var v = lane; v < n_verts; v = v + 64u) {
        let vs = verts[v];
        let cv = vs.unit_cell * r3;
        e_kin = e_kin + cv * vs.e_kin;
        e_pot = e_pot + cv * vs.e_pot;
        max_b = max(max_b, abs(vs.baryon));
    }
    stats_buckets[lane] = vec4<f32>(wind, e_kin, e_pot, max_b);
}
"""

# --- Dual-Mode Interactive `S^3` Portal Volumetric Ray-Tracer + Crisp 600-Cell Web (6 bufs total!) ---
TRACER_SOURCE = STRUCTS_SOURCE + """
var<storage, read> tets: array<TetGeom>;
var<storage, read> verts: array<VertState>;
var<storage, read> cell_verts: array<Point>;
var<storage, read> cell_edges: array<Point>;
var<storage, read_write> image: array<vec3<f32>>;
var<uniform> pixels: vec2<u32>;
var<uniform> camera_rotor: Motor;
var<uniform> start_tet: u32;
var<uniform> half_height: f32;
var<uniform> render_mode: u32;
var<uniform> b_floor: f32;
var<uniform> b_scale: f32;
var<uniform> p_pos_ref: f32;
var<uniform> p_neg_ref: f32;
var<uniform> p_floor: f32;
var<uniform> p_scale: f32;
var<uniform> opacity: f32;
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

fn bal_pressure(p: f32) -> f32 {
    // Balance broader inward confining pion tension (`0.56x`) against compact outward quartic Skyrme core (`1.60x`).
    return select(0.56 * p / max(p_neg_ref, 1e-6), 1.60 * p / max(p_pos_ref, 1e-6), p >= 0.0);
}

fn signed_pressure_colour(reading: f32, exc: f32) -> vec3<f32> {
    // Exact Derrick virial mechanical pressure palette:
    // Positive = outward Skyrme core pressure (molten amber -> blazing cream-gold),
    // Negative = inward confining pion tension (translucent deep sapphire -> electric cyan).
    let t = clamp(exc / 1.45, 0.0, 1.0);
    let pos = mix(vec3<f32>(0.98, 0.42, 0.06), vec3<f32>(1.00, 0.94, 0.62), t);
    let neg = mix(vec3<f32>(0.08, 0.30, 0.96), vec3<f32>(0.34, 0.96, 1.00), t);
    return select(neg, pos, reading >= 0.0);
}

fn bivector_colour(turning: Rate) -> vec3<f32> {
    let unit = turning / max(turning.norm(), 1e-6);
    let nx = unit & axis_de;
    let ny = unit & axis_ea;
    let nz = unit & axis_ad;
    let eq_scale = 1.0 / max(sqrt(max(1.0 - nz * nz, 0.0)), 0.14);
    let c0 = nx * eq_scale;
    let c1 = (-0.5 * nx + 0.8660254 * ny) * eq_scale;
    let c2 = (-0.5 * nx - 0.8660254 * ny) * eq_scale;
    let wheel = 0.5 + 0.5 * clamp(vec3<f32>(c0, c1, c2), vec3<f32>(-1.0), vec3<f32>(1.0));
    let vivid = pow(wheel, vec3<f32>(0.80));
    let north = vec3<f32>(0.36, 0.94, 1.00);
    let south = vec3<f32>(1.00, 0.34, 0.20);
    let pole = select(south, north, nz >= 0.0);
    return mix(vivid, pole, pow(abs(nz), 1.25) * 0.72);
}

fn hypot_2(a: f32, b: f32) -> f32 {
    return sqrt(a * a + b * b);
}

fn project_eq(fwd0: Point, right0: Point, up0: Point, p: Point) -> vec2<f32> {
    let px = p_dot(right0, p);
    let py = p_dot(up0, p);
    let pf = p_dot(fwd0, p);
    let rp = hypot_2(px, py);
    let ang = atan2(rp, pf);
    return vec2<f32>(px, py) * (ang / max(rp, 1e-6));
}

fn chord_cov(pos0: Point, across: vec2<f32>, a: Point, b: Point, pa: vec2<f32>, pb: vec2<f32>, width: f32, width_cut: f32) -> f32 {
    let ab = pb - pa;
    let t = clamp(dot(across - pa, ab) / max(dot(ab, ab), 1e-10), 0.0, 1.0);
    let pix_dist = length(across - (pa + ab * t));
    if (pix_dist >= width_cut) { return 0.0; }
    let p_hit = p_unit(a * (1.0 - t) + b * t);
    let theta = acos(clamp(p_dot(pos0, p_hit), -1.0, 1.0));
    let line_cov = 1.0 - smoothstep(width * 0.38, width * 1.35, pix_dist);
    let depth_fade = exp(-0.42 * theta) * smoothstep(3.14159, 3.04, theta);
    return line_cov * depth_fade;
}

fn trace_600_cell(pos0: Point, fwd0: Point, right0: Point, up0: Point, across: vec2<f32>) -> vec3<f32> {
    if (grid_gain <= 1e-5) { return scene_bg; }
    // Non-stacking `max()` anti-aliased 600-cell geodesic wireframe across all of `S^3`,
    // clipped strictly off-screen (`af = -0.75`, ~138 deg) and split into 2 geodesic chords per edge.
    var wire = vec3<f32>(0.0);
    let line_col = vec3<f32>(0.25, 0.28, 0.35);
    let node_col = vec3<f32>(0.42, 0.46, 0.56);
    let pix_step = (2.0 * half_height) / max(f32(pixels.y), 1.0);
    let width = max(0.0028 * half_height, 0.95 * pix_step);
    let width_cut = width * 1.45;
    let clip_f = -0.75;
    let n_edges = arrayLength(&cell_edges) / 2u;
    for (var i = 0u; i < n_edges; i++) {
        let a = cell_edges[2u * i];
        let b = cell_edges[2u * i + 1u];
        let af = p_dot(fwd0, a);
        let bf = p_dot(fwd0, b);
        if (af <= clip_f && bf <= clip_f) { continue; }
        var ea = a;
        var eb = b;
        if (af < clip_f) {
            let s_clip = (clip_f - af) / max(bf - af, 1e-7);
            ea = p_unit(a * (1.0 - s_clip) + b * s_clip);
        } else if (bf < clip_f) {
            let s_clip = (clip_f - bf) / max(af - bf, 1e-7);
            eb = p_unit(b * (1.0 - s_clip) + a * s_clip);
        }
        let em = p_unit(ea + eb);
        let pa = project_eq(fwd0, right0, up0, ea);
        let pm = project_eq(fwd0, right0, up0, em);
        let pb = project_eq(fwd0, right0, up0, eb);
        let c1 = chord_cov(pos0, across, ea, em, pa, pm, width, width_cut);
        let c2 = chord_cov(pos0, across, em, eb, pm, pb, width, width_cut);
        let cov = max(c1, c2);
        if (cov > 1e-5) {
            wire = max(wire, line_col * cov);
        }
    }
    let rad = max(0.0044 * half_height, 1.50 * pix_step);
    let rad_cut = rad * 1.45;
    let n_verts = arrayLength(&cell_verts);
    for (var j = 0u; j < n_verts; j++) {
        let v = cell_verts[j];
        let vf = p_dot(fwd0, v);
        if (vf <= clip_f) { continue; }
        let pv = project_eq(fwd0, right0, up0, v);
        let v_dist = length(across - pv);
        if (v_dist < rad_cut) {
            let theta = acos(clamp(p_dot(pos0, v), -1.0, 1.0));
            let node_cov = 1.0 - smoothstep(rad * 0.40, rad * 1.35, v_dist);
            let depth_fade = exp(-0.40 * theta) * smoothstep(3.14159, 3.04, theta);
            wire = max(wire, node_col * (node_cov * depth_fade));
        }
    }
    return max(scene_bg, wire * grid_gain);
}

fn tonemap(col: vec3<f32>) -> vec3<f32> {
    let lum = 0.2126 * col.x + 0.7152 * col.y + 0.0722 * col.z;
    let mapped = col * ((lum / (1.0 + 0.22 * lum)) / max(lum, 1e-6));
    return clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pixels.x || id.y >= pixels.y) { return; }
    let pixel = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    let dims = vec2<f32>(f32(pixels.x), f32(pixels.y));
    let across = vec2<f32>(2.0 * pixel.x - dims.x, dims.y - 2.0 * pixel.y) * (half_height / dims.y);

    let eye_frame = camera_rotor;
    let light = eye_frame >> lamp_local;
    let fill_light = eye_frame >> fill_local;
    var pos = eye_frame >> origin;
    let tangent = (frame * vec3<f32>(0.0, across.x, across.y)).sum();
    let plane = forward_plane ^ tangent.dual_inverse();
    var dir = eye_frame >> ((plane * -0.5).exp() >> forward);

    let pos0 = pos;
    let fwd0 = eye_frame >> forward;
    let right0 = eye_frame >> right_dir;
    let up0 = eye_frame >> up_dir;

    var tet_idx = start_tet;
    var entry_face = 4u;
    var total_angle = 0.0;
    var colour = vec3<f32>(0.0);
    var transmission = 1.0;

    for (var step = 0u; step < n_portal_steps; step++) {
        let tet = tets[tet_idx];
        let c0 = tet.coframe[0]; let c1 = tet.coframe[1];
        let c2 = tet.coframe[2]; let c3 = tet.coframe[3];
        let l = vec4<f32>(c0 & pos, c1 & pos, c2 & pos, c3 & pos);
        let dl = vec4<f32>(c0 & dir, c1 & dir, c2 & dir, c3 & dir);
        var u_exit = 1e30;
        var exit_face = 0u;
        for (var face = 0u; face < 4u; face++) {
            if (face != entry_face && dl[face] < -1e-7) {
                let d_f = max(0.0, -l[face] / dl[face]);
                if (d_f < u_exit) {
                    u_exit = d_f;
                    exit_face = face;
                }
            }
        }
        if (u_exit > 1e20) { break; }
        let interval = clamp(min(atan(u_exit), view_distance - total_angle), 0.0, 1.50);

        if (interval > 1e-5) {
            let v0 = verts[tet.corners.x]; let v1 = verts[tet.corners.y];
            let v2 = verts[tet.corners.z]; let v3 = verts[tet.corners.w];
            let bmax = max(max(abs(v0.baryon), abs(v1.baryon)), max(abs(v2.baryon), abs(v3.baryon)));
            let pb0 = bal_pressure(v0.pressure);
            let pb1 = bal_pressure(v1.pressure);
            let pb2 = bal_pressure(v2.pressure);
            let pb3 = bal_pressure(v3.pressure);
            let pmax = max(max(abs(pb0), abs(pb1)), max(abs(pb2), abs(pb3)));
            let active = select(pmax > p_floor, bmax > b_floor, render_mode == 0u);
            if (active) {
                let sum_c = c0 + c1 + c2 + c3;
                let spacing = interval / f32(n_vol_samples);
                for (var s_idx = 0u; s_idx < n_vol_samples; s_idx++) {
                    let ang = (f32(s_idx) + 0.5) * spacing;
                    let u = tan(ang);
                    let w = l + dl * u;
                    let inv_s = 1.0 / max(sum_c & (pos + dir * u), 1e-6);
                    let dist_here = total_angle + ang;
                    let depth = exp(-0.12 * dist_here) * smoothstep(view_distance, view_distance * 0.78, dist_here);

                    if (render_mode == 0u) {
                        let b_val = abs((abs(v0.baryon) * w.x + abs(v1.baryon) * w.y
                                       + abs(v2.baryon) * w.z + abs(v3.baryon) * w.w) * inv_s);
                        let excess = max(b_val - b_floor, 0.0) / max(b_scale, 1e-6);
                        if (excess > 1e-4) {
                            let place = p_unit(pos + dir * u);
                            let spin = v0.field * w.x + v1.field * w.y + v2.field * w.z + v3.field * w.w;
                            let tint = bivector_colour(spin.cast(Rate));
                            let sl = v0.slope * w.x + v1.slope * w.y + v2.slope * w.z + v3.slope * w.w;
                            let normal = along(place, sl.dual());
                            let to_light = along(place, light);
                            let to_eye = -((dir - pos * u) / sqrt(1.0 + u * u));
                            let facing = normal * select(-1.0, 1.0, p_dot(normal, to_eye) >= 0.0);
                            let diffuse = max(p_dot(facing, to_light), 0.0);
                            let rim = pow(max(1.0 - max(p_dot(facing, to_eye), 0.0), 0.0), 2.3);
                            let halfway = along(place, to_light + to_eye);
                            let spec = pow(max(p_dot(facing, halfway), 0.0), 24.0);
                            let lit = tint * (0.36 + 0.56 * diffuse + 0.44 * rim) + vec3<f32>(0.96, 0.98, 1.0) * (0.38 * spec);
                            let shell = 0.58 * exp(-20.0 * (excess - 0.42) * (excess - 0.42));
                            let emit = tint * (0.56 * smoothstep(0.50, 1.55, excess)) + vec3<f32>(0.16) * smoothstep(1.15, 2.25, excess);
                            let optical = pow(excess, 1.45) + shell;
                            let alpha = 1.0 - exp(-opacity * optical * spacing);
                            colour = colour + transmission * alpha * (lit + emit) * depth;
                            transmission = transmission * (1.0 - alpha);
                        }
                    } else {
                        // Exact single-layer signed Derrick virial pressure optical transfer:
                        // glassy sapphire-cyan inward confining skin (`P < 0`) cradling molten-gold outward cores (`P > 0`).
                        let p_raw = (pb0 * w.x + pb1 * w.y + pb2 * w.z + pb3 * w.w) * inv_s;
                        let exc = max(abs(p_raw) - p_floor, 0.0) / max(p_scale, 1e-5);
                        if (exc > 1e-4) {
                            let sigma = 15.0 * pow(exc, 1.45);
                            let alpha = 1.0 - exp(-sigma * spacing);
                            if (alpha > 1e-5) {
                                let place = p_unit(pos + dir * u);
                                let tint = signed_pressure_colour(p_raw, exc);
                                let sl = v0.slope * w.x + v1.slope * w.y + v2.slope * w.z + v3.slope * w.w;
                                let normal = along(place, sl.dual());
                                let to_eye = -((dir - pos * u) / sqrt(1.0 + u * u));
                                let facing = normal * select(-1.0, 1.0, p_dot(normal, to_eye) >= 0.0);
                                let to_key = along(place, light);
                                let to_fill = along(place, fill_light);
                                let key_diff = max(p_dot(facing, to_key), 0.0);
                                let fill_diff = max(p_dot(facing, to_fill), 0.0);
                                let ndv = max(p_dot(facing, to_eye), 0.0);
                                let fresnel = pow(max(1.0 - ndv, 0.0), 2.3);
                                let half_k = along(place, to_key + to_eye);
                                let half_f = along(place, to_fill + to_eye);
                                let spec_k = pow(max(p_dot(facing, half_k), 0.0), 32.0);
                                let spec_kb = pow(max(p_dot(facing, half_k), 0.0), 12.0);
                                let spec_f = pow(max(p_dot(facing, half_f), 0.0), 20.0);
                                let lit = tint * (0.18 + 0.86 * key_diff + 0.24 * fill_diff)
                                        + mix(tint, vec3<f32>(0.96, 0.99, 1.0), 0.35) * (0.36 * fresnel)
                                        + vec3<f32>(1.00, 0.99, 0.97) * (0.42 * spec_k + 0.12 * spec_kb)
                                        + mix(tint, vec3<f32>(1.0, 0.96, 0.92), 0.35) * (0.14 * spec_f);
                                let emit = tint * (0.52 * smoothstep(0.10, 0.90, exc));
                                colour = colour + transmission * alpha * (lit + emit) * depth;
                                transmission = transmission * (1.0 - alpha);
                            }
                        }
                    }
                    if (transmission < 0.004) { break; }
                }
            }
        }

        total_angle = total_angle + interval;
        if (transmission < 0.004 || total_angle >= view_distance - 1e-5) { break; }
        let inv_len = inverseSqrt(1.0 + u_exit * u_exit);
        let next_pos = (pos + dir * u_exit) * inv_len;
        dir = (dir - pos * u_exit) * inv_len;
        pos = next_pos;
        entry_face = tet.entries[exit_face];
        tet_idx = tet.neighbours[exit_face];
    }

    if (transmission > 0.004) {
        colour = colour + transmission * trace_600_cell(pos0, fwd0, right0, up0, across);
    }
    image[id.y * pixels.x + id.x] = tonemap(colour);
}
"""

DISPLAY_SOURCE = """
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


def _faces_const(topology: Simplicial) -> str:
    entries = ", ".join(f"vec3<u32>({a}u, {b}u, {c}u)" for a, b, c in topology.corners[3, 2].T)
    return f"\nconst faces = array<vec3<u32>, 4>({entries});\n"


def setup_tets_shader(topology: Simplicial) -> Shader:
    """Startup shader computing simplex gradients, radial scales, tangential coframes, and unit volumes."""
    return Shader(_faces_const(topology) + SETUP_TETS_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def setup_verts_shader() -> Shader:
    """Startup shader gathering vertex dual cell volumes via static CSR."""
    return Shader(SETUP_VERTS_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def load_state_shader() -> Shader:
    """Preset loader shader copying uploaded `(field, rate)` into GPU `verts`."""
    return Shader(LOAD_STATE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def tet_force_shader() -> Shader:
    """Per-tetrahedron exact `E_2 + E_4 + E_pion` Skyrme force, baryon density, and potential energy shader."""
    return Shader(TET_FORCE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def vert_verlet_shader() -> Shader:
    """Symplectic geodesic velocity-Verlet shader on `Spin(3)` with `init_accel`, `kick_drift`, and `finish_kick`."""
    return Shader(VERT_VERLET_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def ray_pick_shader() -> Shader:
    """One-thread `S^3` great-circle ray-picker locating clicked nucleus surfaces or camera-bump centers."""
    return Shader(
        RAY_PICK_SOURCE,
        core.ga,
        SKYRME_TYPES,
        SKYRME_CONSTS | dict(
            frame=stack((mv.x, mv.y, mv.z)).dual(),
            forward=mv.x.dual(),
            forward_plane=mv.x,
            view_distance=np.float32(web_view_distance),
            n_portal_steps=np.uint32(180),
        ),
    )


@cache
def tet_poke_shader() -> Shader:
    """Per-tetrahedron directional derivative shader for physical translational recoil and camera bumps."""
    return Shader(TET_POKE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def vert_poke_shader() -> Shader:
    """Per-vertex gather shader injecting localized translational velocity `-((du/ds) * U~)` into `verts.rate`."""
    return Shader(VERT_POKE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def tet_slope_shader() -> Shader:
    """Per-tetrahedron tangential gradient shader for smooth blown-glass normals in both visual modes."""
    return Shader(TET_SLOPE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def vert_slope_shader() -> Shader:
    """Per-vertex gather shader averaging smooth surface normals into `verts.slope`."""
    return Shader(VERT_SLOPE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def stats_reduce_shader() -> Shader:
    """Parallel 64-lane reduction computing exact integer baryon winding `B`, `E_kin`, and `E_pot`."""
    return Shader(STATS_REDUCE_SOURCE, core.ga, SKYRME_TYPES, SKYRME_CONSTS)


@cache
def tracer_shader() -> Shader:
    """Dual-mode `S^3` portal volumetric ray-tracer (`Pion RGB Glass` and `Blue-Gold Derrick Pressure`) in 6 storage buffers."""
    lamp_offset = core.origin + mv.y.dual() * 0.48 + mv.z.dual() * 0.44 + mv.x.dual() * 0.12   # [] Point-
    fill_offset = core.origin - mv.y.dual() * 0.45 - mv.z.dual() * 0.48 - mv.x.dual() * 0.12   # [] Point-
    return Shader(
        TRACER_SOURCE,
        core.ga,
        SKYRME_TYPES,
        SKYRME_CONSTS | dict(
            lamp_local=lamp_offset / lamp_offset.dual_inverse().norm(),
            fill_local=fill_offset / fill_offset.dual_inverse().norm(),
            frame=stack((mv.x, mv.y, mv.z)).dual(),
            forward=mv.x.dual(),
            forward_plane=mv.x,
            right_dir=mv.y.dual(),
            up_dir=mv.z.dual(),
            axis_de=mv.de.dual(),
            axis_ea=mv.ea.dual(),
            axis_ad=mv.ad.dual(),
            scene_bg=render.background,
            view_distance=np.float32(web_view_distance),
            n_portal_steps=np.uint32(180),
            n_vol_samples=np.uint32(6),
        ),
    )


def _gzip_b64(data: bytes) -> str:
    return base64.b64encode(gzip.compress(data, compresslevel=9)).decode("ascii")


def _element(shader: Shader, name: str) -> object:
    return shader.layout.resolve(template(next(b.type for b in shader.program.bindings if b.name == name))[1][0])


def _binding_meta(shader: Shader, block: bytes) -> list[dict]:
    return [
        dict(
            index=b.index,
            kind=b.kind,
            name=b.name,
            writable=(b.kind == "storage" and b.access == "read_write"),
            least=len(block) if b.kind == "uniforms" else shader.layout.stride(_element(shader, b.name)),
        )
        for b in shader.program.bindings
    ]


def _pack_i16_chiral(shader: Shader, field: core.Chiral) -> str:
    arr = np.frombuffer(shader.layout.array(core.Chiral, field.batch()), dtype=np.float32).reshape(-1, 4)
    q = np.clip(np.round(arr * 32767.0), -32767, 32767).astype(np.int16)
    return _gzip_b64(q.tobytes())


def _pack_i16_rate(shader: Shader, rate: core.Rate) -> dict:
    arr = np.frombuffer(shader.layout.array(core.Rate, rate.batch()), dtype=np.float32).reshape(-1, 3)
    scale = float(np.abs(arr).max())
    if scale < 1e-8:
        return dict(scale=0.0, data="")
    q = np.clip(np.round(arr / scale * 32767.0), -32767, 32767).astype(np.int16)
    return dict(scale=scale, data=_gzip_b64(q.tobytes()))


def _all_shaders(topology: Simplicial) -> dict[str, Shader]:
    return dict(
        setup_tets=setup_tets_shader(topology),
        setup_verts=setup_verts_shader(),
        load_state=load_state_shader(),
        tet_force=tet_force_shader(),
        vert_verlet=vert_verlet_shader(),
        ray_pick=ray_pick_shader(),
        tet_poke=tet_poke_shader(),
        vert_poke=vert_poke_shader(),
        tet_slope=tet_slope_shader(),
        vert_slope=vert_slope_shader(),
        stats_reduce=stats_reduce_shader(),
        tracer=tracer_shader(),
    )


@dataclass(frozen=True)
class ShaderValidation:
    """Compilation timing, storage-buffer peak, and per-shader WGSL sizes from local `wgpu` validation."""

    compile_s: float
    max_storage_buffers: int
    shader_bytes: dict[str, int]


@dataclass(frozen=True)
class GpuVerification:
    """Live `wgpu` physics verification metrics across Verlet stepping, click-to-poke recoil, and scene renders."""

    gpu_ms_per_step: float
    winding_start: float
    winding_after_steps: float
    winding_after_poke: float
    energy_rel_drift: float
    ek_before_poke: float
    ek_after_poke: float
    scene_windings: dict[str, float]
    scene_renders: dict[str, tuple[np.ndarray, np.ndarray]]


def validate_web_shaders(n_axis: int = scenarios.default_n_axis) -> ShaderValidation:
    """Compiles and validates every WGSL compute and display shader on the local `wgpu` device."""
    dev = device()
    t0 = time.perf_counter()
    topology, _ = core.uniform_universe(n_axis)
    shaders = _all_shaders(topology)
    t_compile = time.perf_counter() - t0

    max_bufs = 0
    sizes = {}
    for name, sh in shaders.items():
        n_bufs = len(sh.program.bindings)
        assert n_bufs <= 8, f"Shader {name} binds {n_bufs} storage buffers (> WebGPU 8-buffer baseline limit)"
        max_bufs = max(max_bufs, n_bufs)
        sizes[name] = len(sh.code)
        mod = dev.create_shader_module(code=sh.code)
        for ep, _ in sh.program.entry_points:
            dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": ep})

    disp_mod = dev.create_shader_module(code=DISPLAY_SOURCE)
    dev.create_render_pipeline(
        layout="auto",
        vertex={"module": disp_mod, "entry_point": "vertex"},
        fragment={"module": disp_mod, "entry_point": "fragment", "targets": [{"format": "bgra8unorm"}]},
        primitive={"topology": "triangle-list"},
    )
    return ShaderValidation(compile_s=t_compile, max_storage_buffers=max_bufs, shader_bytes=sizes)


def _pack_i16_from_f32_chiral(arr_f32: np.ndarray) -> str:
    q = np.clip(np.round(arr_f32.reshape(-1, 4) * 32767.0), -32767, 32767).astype(np.int16)
    return _gzip_b64(q.tobytes())


def _pack_i16_from_f32_rate(arr_f32: np.ndarray) -> dict:
    arr = arr_f32.reshape(-1, 3)
    scale = float(np.abs(arr).max())
    if scale < 1e-8:
        return dict(scale=0.0, data="")
    q = np.clip(np.round(arr / scale * 32767.0), -32767, 32767).astype(np.int16)
    return dict(scale=scale, data=_gzip_b64(q.tobytes()))


def _coframe_wxyz_from_places(places_f32: np.ndarray, corners_u16: np.ndarray) -> np.ndarray:
    """Computes exact `[T, 4, 4]` unit-sphere tetrahedron coframe in `(w, x, y, z)` order from WGSL `Point` buffers."""
    # `core.Point` WGSL layout stores `[-w, z, -y, x]`.
    p_wxyz = np.stack((-places_f32[:, 0], places_f32[:, 3], -places_f32[:, 2], places_f32[:, 1]), axis=-1)   # [V, 4]
    mats = p_wxyz[corners_u16].transpose(0, 2, 1)                    # [T, 4, 4] columns = corners
    return np.linalg.inv(mats.astype(np.float64)).astype(np.float32) # [T, 4, 4] rows = coframe faces


def _web_start_camera(
    sid: str,
    n_verts: int,
    eye_distance: float,
    azimuth: float,
    elevation: float,
    fov_deg: float,
) -> tuple[core.Motor, float]:
    """Places every interactive WebGPU camera strictly inside the `< 80°` local hemisphere so backing up shrinks nuclei."""
    if sid == "zoo" and n_verts >= 6000:
        # Positions the observer at `65°–79°` from all four zoo nuclei, framing `^7Li`, `^4He`, and `^2H` unclipped ahead.
        eye0 = (
            (mv.xw * (2.13 / 2.0)).exp()
            * (mv.xz * (np.pi / 4.0)).exp()
            * (mv.xw * (-0.96 / 2.0)).exp()
            * (mv.xz * (np.radians(14.0) / 2.0)).exp()
        ).normalized()
        return eye0, 124.0
    if sid == "li7":
        eye0, _ = render.camera_frame(min(eye_distance, 1.12), azimuth, elevation)
        return eye0, max(fov_deg, 104.0)
    if sid == "c12":
        eye0, _ = render.camera_frame(min(eye_distance, 1.18), azimuth, elevation)
        return eye0, max(fov_deg, 108.0)
    if sid == "fusion":
        eye0, _ = render.camera_frame(min(eye_distance, 1.12), azimuth, elevation)
        return eye0, max(fov_deg, 102.0)
    eye0, _ = render.camera_frame(eye_distance, azimuth, elevation)
    return eye0, fov_deg


def _pressure_refs(
    topology: Simplicial,
    vertices: core.Point,
    radius: float,
    pion_mass: float,
    field: core.Chiral,
    coframe: core.Plane | None = None,
    volumes: core.Scalar | None = None,
    cells: core.Scalar | None = None,
    radial_scales: core.Scalar | None = None,
) -> tuple[float, float]:
    """Symmetric `99.92`th percentiles of outward core pressure (`P > 0`) and inward pion tension (`P < 0`)."""
    if coframe is None:
        coframe, volumes, cells, radial_scales = core.tetrahedra(topology, vertices, radius)
    p_vert = core.virial_pressure(topology, coframe, volumes, cells, radial_scales, radius, pion_mass, field)
    p_arr = np.asarray(p_vert.to_array(), dtype=np.float64).ravel()
    p_pos = max(float(np.percentile(np.maximum(p_arr, 0.0), 99.92)), 1e-4)
    p_neg = max(float(np.percentile(np.maximum(-p_arr, 0.0), 99.92)), 1e-4)
    return p_pos, p_neg


def _scene_presets(
    topology: Simplicial,
    vertices: core.Point,
    sh_load: Shader,
    sh_tr: Shader,
    n_relax: int,
    presets_npz: Path | None = None,
) -> list[dict]:
    """Builds or loads all four interactive scenes (`Polyhedral Zoo`, `^7Li`, `^12C`, `^2H + ^2H` Fusion)."""
    if presets_npz is not None:
        import json

        archive = np.load(presets_npz, allow_pickle=False)
        meta_list = json.loads(str(archive["meta_json"]))
        packed_presets = []
        for meta in meta_list:
            sid = meta["id"]
            eye0, web_fov = _web_start_camera(
                sid, topology.n_vertices, meta["eye_distance"], meta["azimuth"], meta["elevation"], float(meta["fov_deg"]),
            )
            rotor_f32 = np.frombuffer(sh_tr.layout.array(core.Motor, eye0[None]), dtype=np.float32).tolist()
            # Convert `(w, de, ea, ad)` / `(de, ea, ad)` arrays directly via WGSL layout so basis order always matches.
            field_values = np.asarray(archive[f"{sid}_field"], dtype=np.float64).reshape(topology.n_vertices, 4)
            rate_values = np.asarray(archive[f"{sid}_rate"], dtype=np.float64).reshape(topology.n_vertices, 3)
            f_mv = (core.rotor_axes * field_values).sum(axis=-1).normalized().field()
            rate_axes = stack((mv.de, mv.ea, mv.ad))
            r_mv = (rate_axes * rate_values).sum(axis=-1).field()
            p_pos_ref, p_neg_ref = _pressure_refs(
                topology, vertices, float(meta["radius"]), float(meta["pion_mass"]), f_mv,
            )
            packed_presets.append(dict(
                id=sid,
                label=meta["label"],
                desc=meta["desc"],
                baryon_expected=int(meta["baryon_expected"]),
                radius=float(meta["radius"]),
                pion_mass=float(meta["pion_mass"]),
                dt=float(meta["dt"]),
                substeps=int(meta["substeps"]),
                fov_deg=float(web_fov),
                b_floor_frac=float(meta["b_floor_frac"]),
                p_floor_frac=float(meta["p_floor_frac"]),
                start_rotor=rotor_f32,
                b_ref=float(meta["b_ref"]),
                p_ref=float(meta["p_ref"]),
                k_ref=float(meta["k_ref"]),
                p_pos_ref=float(p_pos_ref),
                p_neg_ref=float(p_neg_ref),
                field=_pack_i16_chiral(sh_load, f_mv),
                rate=_pack_i16_rate(sh_load, r_mv),
            ))
            print(
                f"  [loaded {sid:>6s}] B=+{meta['baryon_expected']}, b_ref={meta['b_ref']:.4f}, "
                f"P+=+{p_pos_ref:.2f}, P-=-{p_neg_ref:.2f}",
                flush=True,
            )
        return packed_presets

    builders = (
        lambda topo, verts, nr: scenarios.zoo_scene(topo, verts, nr, topo.n_vertices >= 8000),
        scenarios.dodecahedron_scene,
        scenarios.fullerene_scene,
        scenarios.fusion_scene,
    )
    packed_presets = []
    for builder in builders:
        t0 = time.perf_counter()
        scene = builder(topology, vertices, n_relax)
        w_val = float(core.winding(topology, scene.field, scenarios.target).to_array())
        bd = core.baryon_density(topology, scene.coframe, vertices, scene.radius, scene.field)
        pot_c = core.potential_density(
            topology, scene.coframe, scene.radial_scales, scene.radius, scene.pion_mass, scene.field,
        )
        kin_v = scene.rate & scene.rate.dual()
        b_ref, p_ref, k_ref = render.read_scales(topology, scene.volumes, scene.cells, bd, pot_c, kin_v)
        k_ref = max(k_ref, 0.08 * p_ref)
        p_pos_ref, p_neg_ref = _pressure_refs(
            topology, vertices, scene.radius, scene.pion_mass, scene.field,
            coframe=scene.coframe, volumes=scene.volumes, cells=scene.cells, radial_scales=scene.radial_scales,
        )
        eye0, web_fov = _web_start_camera(
            scene.scene_id, topology.n_vertices, scene.eye_distance, scene.azimuth, scene.elevation,
            float(scene.field_of_view_degrees),
        )
        rotor_f32 = np.frombuffer(sh_tr.layout.array(core.Motor, eye0[None]), dtype=np.float32).tolist()
        packed_presets.append(dict(
            id=scene.scene_id,
            label=scene.label,
            desc=scene.description,
            baryon_expected=scene.baryon_expected,
            radius=float(scene.radius),
            pion_mass=float(scene.pion_mass),
            dt=float(scene.dt),
            substeps=int(scene.n_substeps),
            fov_deg=float(web_fov),
            b_floor_frac=float(scene.baryon_floor_share),
            p_floor_frac=float(scene.potential_floor_share),
            start_rotor=rotor_f32,
            b_ref=float(b_ref),
            p_ref=float(p_ref),
            k_ref=float(k_ref),
            p_pos_ref=float(p_pos_ref),
            p_neg_ref=float(p_neg_ref),
            field=_pack_i16_chiral(sh_load, scene.field),
            rate=_pack_i16_rate(sh_load, scene.rate),
        ))
        print(
            f"  [preset {scene.scene_id:>6s}] B={w_val:+.0f} (expected +{scene.baryon_expected}), "
            f"b_ref={b_ref:.4f}, p_ref={p_ref:.3f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        assert round(w_val) == scene.baryon_expected, (
            f"Preset {scene.scene_id} winding {w_val} != {scene.baryon_expected}"
        )
    return packed_presets


def contents(
    n_axis: int = scenarios.default_n_axis,
    n_relax: int = 120,
    presets_npz: Path | None = None,
) -> tuple[dict, Simplicial, core.Point]:
    """Assembles compiled WGSL shaders, gzipped uniform `S^3` tables, and all four packed presets."""
    if presets_npz is not None:
        archive = np.load(presets_npz, allow_pickle=False)
        n_axis = int(archive["n_axis"])
    topology, vertices = core.uniform_universe(n_axis)
    n_verts = int(topology.n_vertices)
    n_tets = int(len(topology.elements[-1]))
    assert n_verts < 65536 and n_tets < 65536, "Triangulation exceeds uint16 index range"

    shaders = _all_shaders(topology)
    sh_setup = shaders["setup_tets"]
    sh_load = shaders["load_state"]
    sh_tr = shaders["tracer"]
    sh_force = shaders["tet_force"]
    sh_verlet = shaders["vert_verlet"]

    presets = _scene_presets(topology, vertices, sh_load, sh_tr, n_relax, presets_npz=presets_npz)
    p0 = presets[0]
    corners_u16 = np.asarray(topology.elements[-1], dtype=np.uint16)
    places_bytes = sh_setup.layout.array(core.Point, vertices.batch())
    places_f32 = np.frombuffer(places_bytes, dtype=np.float32).reshape(n_verts, 4)
    coframe_wxyz = _coframe_wxyz_from_places(places_f32, corners_u16)
    r0 = p0["start_rotor"]
    origin0 = np.array([
        r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2] + r0[3]*r0[3] - r0[4]*r0[4] - r0[5]*r0[5] - r0[6]*r0[6] - r0[7]*r0[7],
        2*(r0[0]*r0[4] + r0[1]*r0[5] + r0[2]*r0[6] + r0[3]*r0[7]),
        2*(r0[0]*r0[5] - r0[1]*r0[4] - r0[2]*r0[7] + r0[3]*r0[6]),
        2*(r0[0]*r0[6] + r0[1]*r0[7] - r0[2]*r0[4] - r0[3]*r0[5]),
    ], dtype=np.float32)
    start_tet0 = int(np.einsum("tfk,k->tf", coframe_wxyz, origin0).min(axis=1).argmax())
    half_h0 = float(np.radians(p0["fov_deg"]) / 2.0)

    init_uniforms = dict(
        setup_tets={},
        setup_verts={},
        load_state={},
        tet_force=dict(radius=np.float32(p0["radius"]), pion_mass=np.float32(p0["pion_mass"])),
        vert_verlet=dict(dt=np.float32(p0["dt"]), radius=np.float32(p0["radius"])),
        ray_pick=dict(
            camera_rotor=mv.scalar().cast(core.Motor),
            start_tet=np.uint32(start_tet0),
            across=[0.0, 0.0],
            b_thresh=np.float32(0.26 * p0["b_ref"]),
            strength=np.float32(0.22),
            wobble=np.float32(0.0),
            width=np.float32(0.62),
            mode=np.uint32(1),
        ),
        tet_poke=dict(radius=np.float32(p0["radius"])),
        vert_poke={},
        tet_slope=dict(
            render_mode=np.uint32(0),
            p_pos_ref=np.float32(p0["p_pos_ref"]),
            p_neg_ref=np.float32(p0["p_neg_ref"]),
        ),
        vert_slope={},
        stats_reduce=dict(radius=np.float32(p0["radius"])),
        tracer=dict(
            pixels=[page_size[0], page_size[1]],
            camera_rotor=mv.scalar().cast(core.Motor),
            start_tet=np.uint32(start_tet0),
            half_height=np.float32(half_h0),
            render_mode=np.uint32(0),
            b_floor=np.float32(p0["b_floor_frac"] * p0["b_ref"]),
            b_scale=np.float32(0.18 * p0["b_ref"]),
            p_pos_ref=np.float32(p0["p_pos_ref"]),
            p_neg_ref=np.float32(p0["p_neg_ref"]),
            p_floor=np.float32(0.15),
            p_scale=np.float32(0.36),
            opacity=np.float32(7.4),
            grid_gain=np.float32(0.92),
        ),
    )

    shader_specs = {}
    for name, sh in shaders.items():
        u_bytes, u_offsets = packed(sh, init_uniforms[name])
        shader_specs[name] = dict(
            code=sh.code,
            uniforms=encoded(u_bytes),
            offsets=u_offsets,
            entry_points=[[entry, list(sz[:2])] for entry, sz in sh.program.entry_points],
            bindings=_binding_meta(sh, u_bytes),
        )

    neighbours, entries = topology.neighbours
    nb_u16 = np.asarray(neighbours, dtype=np.uint16)
    en_u8 = np.asarray(entries, dtype=np.uint8)
    en_packed = (en_u8[:, 0] | (en_u8[:, 1] << 2) | (en_u8[:, 2] << 4) | (en_u8[:, 3] << 6)).astype(np.uint8)

    v600, ea600, eb600 = render.build_600_cell_web()
    e600_pairs = stack((ea600, eb600), axis=-1).reshape(-1)
    v600_bytes = sh_tr.layout.array(core.Point, v600)
    e600_bytes = sh_tr.layout.array(core.Point, e600_pairs)

    outputs = dict(
        tets=n_tets * sh_force.layout.stride("TetGeom"),
        corner_vol=n_tets * 4 * 4,
        verts=n_verts * sh_verlet.layout.stride("VertState"),
        corner_out=n_tets * 4 * sh_force.layout.stride("CornerOut"),
        corner_slopes=n_tets * 4 * shaders["tet_slope"].layout.stride(core.Plane),
        poke_hit=shaders["ray_pick"].layout.stride("PokeHit"),
        stats_buckets=64 * 16,
        init_field=n_verts * sh_load.layout.stride(core.Chiral),
        init_rate=n_verts * sh_load.layout.stride(core.Rate),
    )

    data = dict(
        size=list(page_size),
        shaders=shader_specs,
        display=DISPLAY_SOURCE,
        sphere=dict(
            n_verts=n_verts,
            n_tets=n_tets,
            simplex_stride=sh_setup.layout.stride("Simplex"),
            places=_gzip_b64(places_bytes),
            corners=_gzip_b64(corners_u16.tobytes()),
            neighbours=_gzip_b64(nb_u16.tobytes()),
            entries=_gzip_b64(en_packed.tobytes()),
            cell_verts=_gzip_b64(v600_bytes),
            cell_edges=_gzip_b64(e600_bytes),
        ),
        outputs=outputs,
        image_stride=sh_tr.layout.stride(_element(sh_tr, "image")),
        presets=presets,
    )
    return data, topology, vertices


def verify_web_gpu_physics(
    data: dict | None = None,
    n_steps: int = 30,
    render_size: tuple[int, int] = (240, 160),
    n_axis: int = scenarios.default_n_axis,
    n_relax: int = 120,
    render_all_scenes: bool = False,
) -> GpuVerification:
    """Executes every live WebGPU compute, Verlet, click-to-poke, stats, and dual-mode tracer shader on `wgpu`."""
    import wgpu

    dev = device()
    if data is None:
        data, _, _ = contents(n_axis=n_axis, n_relax=n_relax)

    sphere = data["sphere"]
    n_verts = int(sphere["n_verts"])
    n_tets = int(sphere["n_tets"])
    render_w, render_h = (render_size, render_size) if isinstance(render_size, int) else render_size
    rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC

    def gunzip_b64(text: str) -> bytes:
        return gzip.decompress(base64.b64decode(text))

    places_bytes = gunzip_b64(sphere["places"])
    places_f32 = np.frombuffer(places_bytes, dtype=np.float32).reshape(n_verts, 4)
    corners_u16 = np.frombuffer(gunzip_b64(sphere["corners"]), dtype=np.uint16).reshape(n_tets, 4)
    nb_u16 = np.frombuffer(gunzip_b64(sphere["neighbours"]), dtype=np.uint16).reshape(n_tets, 4)
    en_packed = np.frombuffer(gunzip_b64(sphere["entries"]), dtype=np.uint8)
    en_u32 = np.stack([(en_packed >> (2 * k)) & 3 for k in range(4)], axis=-1).astype(np.uint32)
    coframe_wxyz = _coframe_wxyz_from_places(places_f32, corners_u16)
    v600_bytes = gunzip_b64(sphere["cell_verts"])
    e600_bytes = gunzip_b64(sphere["cell_edges"])

    s_stride_w = int(sphere["simplex_stride"]) // 4
    simplex_words = np.zeros((n_tets, s_stride_w), dtype=np.uint32)
    simplex_words[:, 0:4] = corners_u16.astype(np.uint32)
    simplex_words[:, 4:8] = nb_u16.astype(np.uint32)
    simplex_words[:, 8:12] = en_u32

    flat_c = corners_u16.reshape(-1).astype(np.uint32)
    slots = np.arange(len(flat_c), dtype=np.uint32)
    order = np.argsort(flat_c, kind="stable")
    counts = np.bincount(flat_c, minlength=n_verts)
    csr_off = np.zeros(n_verts + 1, dtype=np.uint32)
    np.cumsum(counts, out=csr_off[1:])
    csr_sl = slots[order].astype(np.uint32)

    def make_buf(payload: bytes) -> wgpu.GPUBuffer:
        b = dev.create_buffer(size=len(payload), usage=rw)
        dev.queue.write_buffer(b, 0, payload)
        return b

    buffers = dict(
        simplices=make_buf(simplex_words.tobytes()),
        places=make_buf(places_bytes),
        csr_offsets=make_buf(csr_off.tobytes()),
        csr_slots=make_buf(csr_sl.tobytes()),
        cell_verts=make_buf(v600_bytes),
        cell_edges=make_buf(e600_bytes),
    )
    for name, size in data["outputs"].items():
        buffers[name] = dev.create_buffer(size=int(size), usage=rw)
    buffers["image"] = dev.create_buffer(size=render_w * render_h * int(data["image_stride"]), usage=rw)

    progs = {}
    for name, spec in data["shaders"].items():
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
        pipes = {ep: dev.create_compute_pipeline(layout=pl, compute={"module": mod, "entry_point": ep}) for ep, _ in spec["entry_points"]}
        uniform_bytes = bytearray(base64.b64decode(spec["uniforms"]))
        u_buf = make_buf(bytes(uniform_bytes)) if any(b["kind"] == "uniforms" for b in spec["bindings"]) else None
        bg = dev.create_bind_group(layout=bgl, entries=[
            dict(binding=b["index"], resource={"buffer": u_buf if b["kind"] == "uniforms" else buffers[b["name"]]})
            for b in spec["bindings"]
        ])
        progs[name] = dict(pipes=pipes, bg=bg, u_buf=u_buf, uniform_bytes=uniform_bytes, offsets=spec["offsets"])

    def write_u(name: str, **vals) -> None:
        p = progs[name]
        for k, v in vals.items():
            off = p["offsets"][k]
            arr = np.asarray(v)
            p["uniform_bytes"][off:off + arr.nbytes] = arr.tobytes()
        dev.queue.write_buffer(p["u_buf"], 0, bytes(p["uniform_bytes"]))

    def disp(cp, name: str, ep: str, nx: int, ny: int = 1) -> None:
        cp.set_pipeline(progs[name]["pipes"][ep])
        cp.set_bind_group(0, progs[name]["bg"])
        cp.dispatch_workgroups(nx, ny, 1)

    wg_t = (n_tets + 63) // 64
    wg_v = (n_verts + 63) // 64

    # 1. Startup unit-sphere geometry passes on GPU.
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    disp(cp, "setup_tets", "setup_tets", wg_t)
    disp(cp, "setup_verts", "setup_verts", wg_v)
    cp.end()
    dev.queue.submit([enc.finish()])

    def rotor_origin(r: list[float]) -> np.ndarray:
        return np.array([
            r[0]*r[0] + r[1]*r[1] + r[2]*r[2] + r[3]*r[3] - r[4]*r[4] - r[5]*r[5] - r[6]*r[6] - r[7]*r[7],
            2*(r[0]*r[4] + r[1]*r[5] + r[2]*r[6] + r[3]*r[7]),
            2*(r[0]*r[5] - r[1]*r[4] - r[2]*r[7] + r[3]*r[6]),
            2*(r[0]*r[6] + r[1]*r[7] - r[2]*r[4] - r[3]*r[5]),
        ], dtype=np.float32)

    def load_preset(preset: dict) -> int:
        f_i16 = np.frombuffer(gunzip_b64(preset["field"]), dtype=np.int16)
        f_f32 = (f_i16.astype(np.float32) / 32767.0).tobytes()
        r_f32 = np.zeros(n_verts * 3, dtype=np.float32)
        if preset["rate"]["scale"] > 0.0 and preset["rate"]["data"]:
            r_i16 = np.frombuffer(gunzip_b64(preset["rate"]["data"]), dtype=np.int16)
            r_f32 = r_i16.astype(np.float32) * (float(preset["rate"]["scale"]) / 32767.0)
        dev.queue.write_buffer(buffers["init_field"], 0, f_f32)
        dev.queue.write_buffer(buffers["init_rate"], 0, r_f32.tobytes())
        write_u("tet_force", radius=np.float32(preset["radius"]), pion_mass=np.float32(preset["pion_mass"]))
        write_u("vert_verlet", dt=np.float32(preset["dt"]), radius=np.float32(preset["radius"]))
        write_u("tet_poke", radius=np.float32(preset["radius"]))
        write_u("stats_reduce", radius=np.float32(preset["radius"]))
        st = int(np.einsum("tfk,k->tf", coframe_wxyz, rotor_origin(preset["start_rotor"])).min(axis=1).argmax())
        enc_l = dev.create_command_encoder()
        cp_l = enc_l.begin_compute_pass()
        disp(cp_l, "load_state", "load_state", wg_v)
        disp(cp_l, "tet_force", "tet_force", wg_t)
        disp(cp_l, "vert_verlet", "init_accel", wg_v)
        cp_l.end()
        dev.queue.submit([enc_l.finish()])
        return st

    def read_stats() -> tuple[float, float, float, float]:
        enc_s = dev.create_command_encoder()
        cp_s = enc_s.begin_compute_pass()
        disp(cp_s, "stats_reduce", "reduce_stats", 1)
        cp_s.end()
        dev.queue.submit([enc_s.finish()])
        arr = np.frombuffer(dev.queue.read_buffer(buffers["stats_buckets"]), dtype=np.float32).reshape(64, 4)
        return float(arr[:, 0].sum()), float(arr[:, 1].sum()), float(arr[:, 2].sum()), float(arr[:, 3].max())

    def trace_image(preset: dict, st: int, mode: int) -> np.ndarray:
        write_u(
            "tet_slope",
            render_mode=np.uint32(mode),
            p_pos_ref=np.float32(preset["p_pos_ref"]),
            p_neg_ref=np.float32(preset["p_neg_ref"]),
        )
        write_u(
            "tracer",
            pixels=np.array([render_w, render_h], dtype=np.uint32),
            camera_rotor=np.array(preset["start_rotor"], dtype=np.float32),
            start_tet=np.uint32(st),
            half_height=np.float32(np.radians(preset["fov_deg"]) / 2.0),
            render_mode=np.uint32(mode),
            b_floor=np.float32(preset["b_floor_frac"] * preset["b_ref"]),
            b_scale=np.float32(0.18 * preset["b_ref"]),
            p_pos_ref=np.float32(preset["p_pos_ref"]),
            p_neg_ref=np.float32(preset["p_neg_ref"]),
            p_floor=np.float32(0.15),
            p_scale=np.float32(0.36),
            opacity=np.float32(7.4),
            grid_gain=np.float32(0.92),
        )
        enc_r = dev.create_command_encoder()
        cp_r = enc_r.begin_compute_pass()
        disp(cp_r, "tet_slope", "tet_slope", wg_t)
        disp(cp_r, "vert_slope", "vert_slope", wg_v)
        disp(cp_r, "tracer", "trace", (render_w + 7) // 8, (render_h + 7) // 8)
        cp_r.end()
        dev.queue.submit([enc_r.finish()])
        stride_f = int(data["image_stride"]) // 4
        image_buffer = np.frombuffer(dev.queue.read_buffer(buffers["image"]), dtype=np.float32).reshape(render_h, render_w, stride_f)
        return np.round(np.clip(image_buffer[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)

    # 2. Verify Scene 0 (Polyhedral Zoo): winding, Verlet energy conservation, click-to-poke recoil, and GPU timing.
    p0 = data["presets"][0]
    st0 = load_preset(p0)
    w0, ek0, ep0, _ = read_stats()
    h0 = ek0 + ep0

    t_sim = time.perf_counter()
    enc_v = dev.create_command_encoder()
    cp_v = enc_v.begin_compute_pass()
    for _ in range(n_steps):
        disp(cp_v, "vert_verlet", "kick_drift", wg_v)
        disp(cp_v, "tet_force", "tet_force", wg_t)
        disp(cp_v, "vert_verlet", "finish_kick", wg_v)
    cp_v.end()
    dev.queue.submit([enc_v.finish()])
    w1, ek1, ep1, _ = read_stats()
    gpu_ms_per_step = (time.perf_counter() - t_sim) / max(n_steps, 1) * 1e3
    h1 = ek1 + ep1
    rel_drift = abs(h1 - h0) / max(h0, 1e-8)

    # 3. Verify click-to-poke striking `^7Li`: `E_kin` jumps via Killing-field recoil while `B` stays exact.
    poke_across = np.array([0.0, -0.60] if n_verts >= 6000 else [0.0, 0.0], dtype=np.float32)
    write_u(
        "ray_pick",
        camera_rotor=np.array(p0["start_rotor"], dtype=np.float32),
        start_tet=np.uint32(st0),
        across=poke_across,
        b_thresh=np.float32(0.26 * p0["b_ref"]),
        strength=np.float32(0.36),
        wobble=np.float32(0.0),
        width=np.float32(0.62),
        mode=np.uint32(1),
    )
    enc_p = dev.create_command_encoder()
    cp_p = enc_p.begin_compute_pass()
    disp(cp_p, "ray_pick", "ray_pick", 1)
    disp(cp_p, "tet_poke", "tet_poke", wg_t)
    disp(cp_p, "vert_poke", "vert_poke", wg_v)
    for _ in range(8):
        disp(cp_p, "vert_verlet", "kick_drift", wg_v)
        disp(cp_p, "tet_force", "tet_force", wg_t)
        disp(cp_p, "vert_verlet", "finish_kick", wg_v)
    cp_p.end()
    dev.queue.submit([enc_p.finish()])
    w_poked, ek_poked, _, _ = read_stats()

    # 4. Verify dual-mode rendering on every preset.
    scene_renders = {}
    scene_windings = {}
    for preset in data["presets"]:
        st = load_preset(preset)
        w_s, _, _, _ = read_stats()
        scene_windings[preset["id"]] = w_s
        if render_all_scenes or preset["id"] == p0["id"]:
            img_rgb = trace_image(preset, st, 0)
            img_bg = trace_image(preset, st, 1)
            scene_renders[preset["id"]] = (img_rgb, img_bg)

    return GpuVerification(
        gpu_ms_per_step=gpu_ms_per_step,
        winding_start=w0,
        winding_after_steps=w1,
        winding_after_poke=w_poked,
        energy_rel_drift=rel_drift,
        ek_before_poke=ek1,
        ek_after_poke=ek_poked,
        scene_windings=scene_windings,
        scene_renders=scene_renders,
    )


def page(
    n_axis: int = scenarios.default_n_axis,
    n_relax: int = 120,
    presets_npz: Path | None = None,
    render_all_scenes: bool = False,
) -> tuple[ShaderValidation, GpuVerification, Path]:
    """Validates all shaders on `wgpu`, builds or loads all four scenes, verifies live GPU physics, and writes HTML."""
    data, _, _ = contents(n_axis=n_axis, n_relax=n_relax, presets_npz=presets_npz)
    actual_n = int(np.load(presets_npz)["n_axis"]) if presets_npz is not None else n_axis
    val = validate_web_shaders(n_axis=actual_n)
    phys = verify_web_gpu_physics(
        data=data, n_steps=30, render_size=(240, 160), render_all_scenes=render_all_scenes,
    )
    write_page(template_path, page_path, data)
    html_kb = page_path.stat().st_size / 1e3
    print(
        f"[WebGPU Skyrmion Universe] n={actual_n} | compile={val.compile_s:.2f}s | max_bufs={val.max_storage_buffers} | "
        f"gpu={phys.gpu_ms_per_step:.2f}ms/step | B={phys.winding_start:+.0f}->{phys.winding_after_steps:+.0f}"
        f" (poke {phys.winding_after_poke:+.0f}) | dH/H={phys.energy_rel_drift:.2e} | "
        f"dE_kin(poke)={phys.ek_after_poke - phys.ek_before_poke:+.2f} | page={html_kb:.0f} kB",
        flush=True,
    )
    return val, phys, page_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-axis", type=int, default=scenarios.default_n_axis)
    parser.add_argument("--n-relax", type=int, default=120)
    parser.add_argument("--presets", type=Path, default=None)
    args = parser.parse_args()
    page(n_axis=args.n_axis, n_relax=args.n_relax, presets_npz=args.presets)
