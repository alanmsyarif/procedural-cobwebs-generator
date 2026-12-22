"""Quantitative verification suite for Chaotic Cobweb realism.

Runs with plain Python + NumPy (no Blender required): `python test_cobweb.py`.
Lifts the production generator functions directly out of `generator.py` and
the GLSL kernels + helpers out of `gpu_native.py` via AST (same pattern as
`test_shot.py`) so tests cannot drift from the add-on source.

Benchmarks verified:
  1. Graph topology (Theridiidae micro-CT invariants: >=75% degree-3 Y-junctions,
     max interior valence <= 5, heavy-tailed span ratio, gumfoot trap lines,
     crevice-biased corner anchoring).
  2. Static equilibrium (FDM residual < 0.02, minimal frame-0->10 still-air drift).
  3. Discretization invariance (<8% sag & reaction-force drift across
     cobweb_detail=2 vs 5 and iterations=12 vs 32).
  4. Snap-recoil & viscoelastic hysteresis (>60% energy dissipated in cycle 1,
     arrested within <= 2 half-cycles).
  5. Cranford localized-damage robustness (collider sweep through 15% of web
     volume releases sacrificial gumfoot/tangle locally while >=70% of primary
     frame anchors survive).
  6. Aerodynamic coherence & slender-body drag anisotropy (divergence-free
     3D curl noise, spatial velocity autocorrelation R(r) > 0.7 within one
     eddy scale, 2:1 normal-vs-tangential Stokes drag decay).
  7. GLSL shader binding/push-constant audit (<=8 images, <=8 vec4 uniforms
     per kernel) and topology-aware span deterioration.
"""
import ast
import math
import pathlib
import random
import re
import types

import numpy as np

ROOT = pathlib.Path(__file__).parent


# ---------------------------------------------------------------------------
#  AST-lift production functions from generator.py & gpu_native.py
# ---------------------------------------------------------------------------

def _load_constants():
    src = (ROOT / "constants.py").read_text("utf-8")
    ns = {}
    exec(compile(src, "constants.py", "exec"), ns)
    return ns


def _load_generator(const_ns):
    src = (ROOT / "generator.py").read_text("utf-8")
    want = {"_sample_surface", "_rand_unit", "_buried",
            "_solve_fdm", "_build_cobweb_core"}
    tree = ast.parse(src)
    fns = [n for n in tree.body
           if isinstance(n, ast.FunctionDef) and n.name in want]
    assert {f.name for f in fns} == want, (
        "generator.py missing expected functions: %s"
        % (want - {f.name for f in fns})
    )
    ns = {
        "np": np,
        "math": math,
        "random": random,
        "SILK_FRAME": const_ns["SILK_FRAME"],
        "SILK_TANGLE": const_ns["SILK_TANGLE"],
        "SILK_GUMFOOT": const_ns["SILK_GUMFOOT"],
    }
    exec(compile(ast.Module(fns, []), "generator.py", "exec"), ns)
    return ns


def _load_gpu_native(const_ns):
    src = (ROOT / "gpu_native.py").read_text("utf-8")
    tree = ast.parse(src)
    want_fns = {"_push_names", "rest_slack", "_color_edges", "_deteriorate_cobweb"}
    want_vars = {
        "_PUSH_NAMES", "_COMMON", "_SDF_FUNCS", "_INTEGRATE", "_ZERO_LAM",
        "_SOLVE_COLOR", "_COLLIDE", "_BREAK_PINS", "_SOLVE", "_FOLLOW",
        "_ANCHOR", "_TEAR", "_TENSION",
    }
    nodes = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in want_fns:
            nodes.append(n)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in want_vars:
                    nodes.append(n)
                    break
    ns = {
        "np": np,
        "re": re,
        "random": random,
        "SILK_FRAME": const_ns["SILK_FRAME"],
    }
    exec(compile(ast.Module(nodes, []), "gpu_native.py", "exec"), ns)
    return ns, src


CONST = _load_constants()
GEN = _load_generator(CONST)
GPU, GPU_SRC = _load_gpu_native(CONST)


# ---------------------------------------------------------------------------
#  Synthetic 3D geometry & pure-NumPy raycaster (Möller-Trumbore)
# ---------------------------------------------------------------------------

def _make_corner_room(size=2.0):
    """3-plane concave corner (x=0, y=0, z=size ceiling) + z=0 floor."""
    s = float(size)
    verts = []
    tris = []

    def add_quad(p0, p1, p2, p3):
        b = len(verts)
        verts.extend([p0, p1, p2, p3])
        tris.append((b, b + 1, b + 2))
        tris.append((b, b + 2, b + 3))

    # Wall x=0 (normal +x)
    add_quad((0, 0, 0), (0, s, 0), (0, s, s), (0, 0, s))
    # Wall y=0 (normal +y)
    add_quad((0, 0, 0), (0, 0, s), (s, 0, s), (s, 0, 0))
    # Floor z=0 (normal +z)
    add_quad((0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0))
    # Ceiling z=s (normal -z)
    add_quad((0, 0, s), (0, s, s), (s, s, s), (s, 0, s))

    V = np.asarray(verts, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int64)
    e1 = V[T[:, 1]] - V[T[:, 0]]
    e2 = V[T[:, 2]] - V[T[:, 0]]
    cross = np.cross(e1, e2)
    area = np.linalg.norm(cross, axis=1)
    nrms = cross / np.maximum(area[:, None], 1e-12)
    cum = np.cumsum(area)
    cum /= cum[-1]

    v0 = V[T[:, 0]]

    def raycast(origin, direction, max_dist):
        o = np.asarray(origin, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        h = np.cross(d[None, :], e2)
        a = np.einsum('ij,ij->i', e1, h)
        mask = np.abs(a) > 1e-9
        if not mask.any():
            return None
        f = np.zeros_like(a)
        f[mask] = 1.0 / a[mask]
        sv = o[None, :] - v0
        u = f * np.einsum('ij,ij->i', sv, h)
        mask &= (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not mask.any():
            return None
        q = np.cross(sv, e1)
        v = f * np.einsum('ij,j->i', q, d)
        mask &= (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
        if not mask.any():
            return None
        t = f * np.einsum('ij,ij->i', e2, q)
        mask &= (t > 1e-5) & (t <= max_dist)
        if not mask.any():
            return None
        idx = int(np.flatnonzero(mask)[np.argmin(t[mask])])
        hit_p = o + d * t[idx]
        n = nrms[idx]
        if float(np.dot(n, d)) > 0.0:
            n = -n
        return hit_p, n

    return V, T, cum, raycast


def _default_params(**overrides):
    base = dict(
        seed=42,
        radius=1.0,
        cobweb_initial=36,
        cobweb_spiders=10,
        cobweb_steps=450,
        cobweb_spread=0.85,
        cobweb_jump=0.35,
        cobweb_bridge=0.25,
        cobweb_clump=0.8,
        cobweb_sag=0.10,
        cobweb_detail=4,
        cobweb_gumfoot=0.45,
        cobweb_age=0.25,
        jitter=0.05,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


# ---------------------------------------------------------------------------
#  Exact NumPy mirror of gpu_native.py curl_wind + XPBD + drag + break_pins
# ---------------------------------------------------------------------------

def _hash31_np(p):
    p = np.mod(p * 0.1031, 1.0)
    dot = np.sum(p * (p[:, [1, 2, 0]] + 33.33), axis=1, keepdims=True)
    p = p + dot
    return np.mod((p[:, 0] + p[:, 1]) * p[:, 2], 1.0)


def _vnoise3_grad_np(p):
    i = np.floor(p)
    f = p - i
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    du = 30.0 * f * f * (f - 1.0) * (f - 1.0)
    a = _hash31_np(i + np.array([0.0, 0.0, 0.0]))
    b = _hash31_np(i + np.array([1.0, 0.0, 0.0]))
    c = _hash31_np(i + np.array([0.0, 1.0, 0.0]))
    d = _hash31_np(i + np.array([1.0, 1.0, 0.0]))
    e = _hash31_np(i + np.array([0.0, 0.0, 1.0]))
    fv = _hash31_np(i + np.array([1.0, 0.0, 1.0]))
    g = _hash31_np(i + np.array([0.0, 1.0, 1.0]))
    h = _hash31_np(i + np.array([1.0, 1.0, 1.0]))

    k1 = b - a
    k2 = c - a
    k3 = e - a
    k4 = a - b - c + d
    k5 = a - c - e + g
    k6 = a - b - e + fv
    k7 = -a + b + c - d + e - fv - g + h

    gx = k1 + k4 * u[:, 1] + k6 * u[:, 2] + k7 * u[:, 1] * u[:, 2]
    gy = k2 + k5 * u[:, 2] + k4 * u[:, 0] + k7 * u[:, 2] * u[:, 0]
    gz = k3 + k6 * u[:, 0] + k5 * u[:, 1] + k7 * u[:, 0] * u[:, 1]
    return du * np.stack([gx, gy, gz], axis=1)


def _fbm3_grad_np(p):
    return (_vnoise3_grad_np(p) * 0.65
            + _vnoise3_grad_np(p * 2.03 + np.array([13.7, 7.1, 19.3]))
            * (0.35 * 2.03))


def curl_wind_np(P, t):
    """Exact NumPy mirror of analytic curl_wind(vec3 p, float t) in gpu_native.py."""
    q = P * 0.85 + np.array([t * 0.35, t * 0.17, -t * 0.21])
    o1 = np.array([31.41, 17.32, 53.19])
    o2 = np.array([71.23, 43.87, 11.61])
    gX = _fbm3_grad_np(q)
    gY = _fbm3_grad_np(q + o1)
    gZ = _fbm3_grad_np(q + o2)
    return np.stack([
        gZ[:, 1] - gY[:, 2],
        gX[:, 2] - gZ[:, 0],
        gY[:, 0] - gX[:, 1],
    ], axis=1) * 0.75


class CpuCobwebSolver:
    """Exact NumPy mirror of gpu_native.py's XPBD + J-curve + low-Re drag +
    sacrificial pin breakaway kernels for headless verification."""

    def __init__(self, data, tension=1.0, stiffness=0.8, damping=0.99,
                 tear_threshold=1.5, enable_tearing=True,
                 resist_compression=False):
        self.pos = data["verts"].astype(np.float64).copy()
        self.prev = self.pos.copy()
        self.edges = data["edges"].astype(np.int64).copy()
        self.pin = data["pin"].astype(np.bool_).copy()
        self.pin_break = data["pin_break"].astype(np.float64).copy()
        self.drag_scale = data["drag_scale"].astype(np.float64).copy()
        self.rad_scale = data["rad_scale"].astype(np.float64).copy()

        ia, ib = self.edges[:, 0], self.edges[:, 1]
        el0 = np.linalg.norm(self.pos[ib] - self.pos[ia], axis=1)
        self.rest = el0 * float(GPU["rest_slack"](tension))
        self.broken = np.zeros(len(self.edges), dtype=np.bool_)

        self.comp_len = data["compliance"].astype(np.float64) * self.rest
        self.tear_mult = data["tear_scale"].astype(np.float64).copy()
        self.yield_strain = data["yield_strain"].astype(np.float64).copy()
        self.hysteresis = data["hysteresis"].astype(np.float64).copy()

        n = len(self.pos)
        self.counts = np.zeros(n, dtype=np.int64)
        np.add.at(self.counts, ia, 1)
        np.add.at(self.counts, ib, 1)

        er = 0.5 * (self.rad_scale[ia] + self.rad_scale[ib])
        hm = 0.5 * el0 * (er * er)
        mass = np.zeros(n, dtype=np.float64)
        np.add.at(mass, ia, hm)
        np.add.at(mass, ib, hm)
        inv_m = 1.0 / np.maximum(mass, 1e-5)
        pos_m = inv_m[mass > 1e-5]
        if len(pos_m):
            inv_m = np.minimum(inv_m, float(np.median(pos_m)) * 5.0)
        self.inv_mass = inv_m

        col_flat, col_ranges = GPU["_color_edges"](self.edges, n)
        col_i = col_flat.astype(np.int64)
        self.color_groups = [col_i[off:off + cnt] for off, cnt in col_ranges]

        self.stiffness = stiffness
        self.damping = damping
        self.tear_threshold = tear_threshold
        self.enable_tearing = enable_tearing
        self.resist_compression = resist_compression
        self.t_now = 0.0
        self.last_h_dt = (1.0 / 24.0) / 24.0

        # Incidence list for tangent estimation
        self.adj = [[] for _ in range(n)]
        for e, (u, v) in enumerate(self.edges):
            self.adj[u].append((e, v))
            self.adj[v].append((e, u))

    def step(self, dt=1.0 / 24.0, substeps=4, iterations=16,
             gravity=(0.0, 0.0, -9.81), wind=(0.0, 0.0, 0.0),
             turbulence=0.0, sphere=None):
        g_vec = np.asarray(gravity, dtype=np.float64)
        w_vec = np.asarray(wind, dtype=np.float64)
        total = max(substeps * max(iterations, 1), 1)
        n_sub = max(substeps, min(total // 2, 24))
        n_it = max(total // n_sub, 1)
        h_dt = dt / n_sub
        self.last_h_dt = h_dt
        dt2 = h_dt * h_dt
        damp_sub = self.damping ** (substeps / float(n_sub))
        ia_all, ib_all = self.edges[:, 0], self.edges[:, 1]
        n = len(self.pos)
        m = len(self.edges)

        stiff = float(np.clip(self.stiffness, 0.05, 2.0))

        for s_idx in range(n_sub):
            self.t_now += h_dt
            # ---- _INTEGRATE ----
            gust = (curl_wind_np(self.pos, self.t_now) * turbulence
                    if turbulence > 0.0 else np.zeros_like(self.pos))
            u_air = w_vec[None, :] + gust
            old_p = self.pos.copy()
            free = ~self.pin

            # Compute local filament tangent for slender-body drag
            tang = np.zeros_like(self.pos)
            has_t = np.zeros(n, dtype=np.bool_)
            for i in np.flatnonzero(free & (self.drag_scale > 0.0)):
                dirs = []
                for e, nb in self.adj[i]:
                    if self.broken[e]:
                        continue
                    d = old_p[nb] - old_p[i]
                    l = float(np.linalg.norm(d))
                    if l > 1e-8:
                        dirs.append(d / l)
                        if len(dirs) == 2:
                            break
                if len(dirs) >= 2:
                    tv = dirs[0] - dirs[1]
                    tl = float(np.linalg.norm(tv))
                    tang[i] = tv / tl if tl > 1e-4 else dirs[0]
                    has_t[i] = True
                elif len(dirs) == 1:
                    tang[i] = dirs[0]
                    has_t[i] = True

            prev_p = self.prev.copy()
            v = (old_p - prev_p) / h_dt + g_vec[None, :] * h_dt
            self.prev = old_p.copy()

            drag_m = free & (self.drag_scale > 0.0)
            if drag_m.any():
                vrel = v[drag_m] - u_air[drag_m]
                tm = tang[drag_m]
                hm_t = has_t[drag_m]
                dot_t = np.sum(vrel * tm, axis=1, keepdims=True)
                vpar = np.where(hm_t[:, None], tm * dot_t, 0.0)
                vperp = vrel - vpar
                kpar = self.drag_scale[drag_m, None] * 2.4
                kperp = kpar * 2.0
                vnew = (u_air[drag_m]
                        + vpar * np.exp(-kpar * h_dt)
                        + vperp * np.exp(-kperp * h_dt))
                vnew *= damp_sub
                self.pos[drag_m] = old_p[drag_m] + vnew * h_dt

            leg_m = free & (self.drag_scale <= 0.0)
            if leg_m.any():
                vel = (old_p[leg_m] - prev_p[leg_m]) * damp_sub
                self.pos[leg_m] = (old_p[leg_m] + vel
                                   + (g_vec[None, :] + u_air[leg_m]) * dt2)

            # ---- _ZERO_LAM + Edge-Colored Symmetric Gauss-Seidel XPBD ----
            lam = np.zeros(m, dtype=np.float64)
            rev_groups = list(reversed(self.color_groups))
            for i_idx in range(n_it):
                order = (self.color_groups if ((s_idx + i_idx) & 1) == 0
                         else rev_groups)
                for grp in order:
                    ia, ib = ia_all[grp], ib_all[grp]
                    live = ~self.broken[grp]
                    d = self.pos[ib] - self.pos[ia]
                    length = np.linalg.norm(d, axis=1)
                    valid = live & (length > 1e-9)
                    nvec = np.zeros_like(d)
                    nvec[valid] = d[valid] / length[valid, None]

                    wA = np.where(self.pin[ia], 0.0, self.inv_mass[ia])
                    wB = np.where(self.pin[ib], 0.0, self.inv_mass[ib])
                    wSum = wA + wB
                    valid &= (wSum > 1e-12)

                    rest_g = self.rest[grp]
                    C = length - rest_g
                    alpha = self.comp_len[grp] / max(stiff, 0.1)

                    # Nonlinear silk J-curve
                    strain = np.maximum(C / np.maximum(rest_g, 1e-6), 0.0)
                    jmod = np.ones(len(grp), dtype=np.float64)
                    y1 = self.yield_strain[grp]
                    y2 = y1 * 2.5
                    has_y = (y1 > 0.0) & (strain > y1)
                    in_plat = has_y & (strain < y2)
                    if in_plat.any():
                        s = np.clip((strain[in_plat] - y1[in_plat])
                                    / np.maximum(y2[in_plat] - y1[in_plat],
                                                 1e-4), 0.0, 1.0)
                        jmod[in_plat] = 1.0 + 3.0 * np.sin(s * math.pi)
                    in_hard = has_y & (strain >= y2)
                    if in_hard.any():
                        s = np.clip((strain[in_hard] - y2[in_hard])
                                    / np.maximum(y1[in_hard] * 1.5, 1e-4),
                                    0.0, 1.0)
                        jmod[in_hard] = 1.0 - 0.65 * s
                    alpha_eff = alpha * jmod

                    # Viscoelastic unloading hysteresis + Rayleigh damping
                    dv = ((self.pos[ib] - self.prev[ib])
                          - (self.pos[ia] - self.prev[ia]))
                    dv_ax = np.sum(dv * nvec, axis=1)
                    hyst_g = self.hysteresis[grp]
                    unloading = ((hyst_g > 0.0) & (C > 0.0)
                                 & (dv_ax < -2e-4 * rest_g))
                    alpha_eff = np.where(
                        unloading,
                        alpha_eff / np.maximum(1.0 - 0.65 * hyst_g, 0.15),
                        alpha_eff,
                    )
                    a_tilde = alpha_eff / max(dt2, 1e-12)
                    gamma = np.clip((alpha_eff / max(h_dt, 1e-6)) * hyst_g * 8.0,
                                    0.0, 0.45)

                    lam_g = lam[grp]
                    num = -C - a_tilde * lam_g - gamma * dv_ax
                    den = (1.0 + gamma) * wSum + a_tilde
                    dlam = np.where(valid, num / np.maximum(den, 1e-12), 0.0)
                    lam_new = lam_g + dlam
                    if not self.resist_compression:
                        lam_new = np.minimum(lam_new, 0.0)
                    dlam_app = np.where(valid, lam_new - lam_g, 0.0)
                    lam[grp] = np.where(valid, lam_new, 0.0)

                    # Race-free in-place Gauss-Seidel update (omega = 1.0)
                    corr = nvec * (-dlam_app[:, None])
                    self.pos[ia] += corr * wA[:, None]
                    self.pos[ib] -= corr * wB[:, None]

            # ---- _COLLIDE ----
            if sphere is not None:
                sc, sr = np.asarray(sphere[:3], np.float64), float(sphere[3])
                off = self.pos - sc[None, :]
                dist = np.linalg.norm(off, axis=1)
                hit = (~self.pin) & (dist < sr)
                if hit.any():
                    nrm = off[hit] / np.maximum(dist[hit, None], 1e-9)
                    self.pos[hit] = sc[None, :] + nrm * sr

            # ---- _BREAK_PINS ----
            if self.enable_tearing:
                cand = self.pin & (self.pin_break > 0.0)
                if cand.any():
                    live = ~self.broken
                    d = self.pos[ib_all] - self.pos[ia_all]
                    length = np.linalg.norm(d, axis=1)
                    valid = live & (length > 1e-8)
                    strain = np.maximum((length - self.rest)
                                        / np.maximum(self.rest, 1e-6), 0.0)
                    c_unit = self.comp_len / np.maximum(self.rest, 1e-6)
                    k_rel = 1.0 / (1.0 + c_unit * 4000.0)
                    pull_e = np.zeros_like(d)
                    pull_e[valid] = (d[valid] / length[valid, None]) * (
                        strain[valid] * k_rel[valid])[:, None]
                    net_pull = np.zeros_like(self.pos)
                    np.add.at(net_pull, ia_all, pull_e)
                    np.add.at(net_pull, ib_all, -pull_e)
                    popped = cand & (np.linalg.norm(net_pull, axis=1)
                                     > self.pin_break)
                    self.pin[popped] = False

        # ---- _TEAR + plastic yield creep ----
        live = ~self.broken
        d = self.pos[ib_all] - self.pos[ia_all]
        length = np.linalg.norm(d, axis=1)
        tlim = 1.0 + max(self.tear_threshold - 1.0, 0.01) * np.maximum(
            self.tear_mult, 0.05)
        if self.enable_tearing:
            tore = live & (length > self.rest * tlim)
            self.broken |= tore
            live = ~self.broken
        creep = live & (self.yield_strain > 0.0)
        if creep.any():
            strain = length[creep] / np.maximum(self.rest[creep], 1e-6) - 1.0
            over = strain > self.yield_strain[creep]
            idx = np.flatnonzero(creep)[over]
            if len(idx):
                add = (strain[over] - self.yield_strain[idx]) * self.rest[idx] * 0.035
                self.rest[idx] = np.minimum(length[idx], self.rest[idx] + add)


# ---------------------------------------------------------------------------
#  Benchmarks 1 - 7
# ---------------------------------------------------------------------------

def bench_topology():
    V, T, cum, raycast = _make_corner_room(size=2.0)
    p = _default_params()
    data = GEN["_build_cobweb_core"](V, T, cum, raycast, p)
    assert data is not None and len(data["edges"]) > 0
    coarse = data["coarse"]

    pinned = coarse["pinned"]
    deg = coarse["deg"]
    segs = coarse["segs"]
    seg_cls = coarse["seg_cls"]
    verts_eq = coarse["verts"]

    # Interior branching vertices (non-pinned junctions)
    int_degs = [d for i, d in enumerate(deg) if i not in pinned and d >= 2]
    deg3_frac = sum(1 for d in int_degs if d == 3) / max(len(int_degs), 1)
    max_int_deg = max(int_degs, default=0)

    # Heavy-tailed span lengths: top-10% frame cables vs median tangle span
    lens = np.array([
        float(np.linalg.norm(verts_eq[ib] - verts_eq[ia]))
        for ia, ib in segs
    ])
    cls_arr = np.asarray(seg_cls)
    frame_lens = lens[cls_arr == CONST["SILK_FRAME"]]
    tangle_lens = lens[cls_arr == CONST["SILK_TANGLE"]]
    gum_count = int(np.sum(cls_arr == CONST["SILK_GUMFOOT"]))
    span_ratio = float(np.percentile(frame_lens, 90)
                       / max(np.median(tangle_lens), 1e-6))

    # Pin breakaway invariants: frame pins permanent (0), gumfoot pins weak
    gum_edges = data["edges"][data["silk_class"] == CONST["SILK_GUMFOOT"]]
    gum_pts = np.unique(gum_edges)
    gum_pins = gum_pts[data["pin"][gum_pts]]
    assert len(gum_pins) > 0, "expected pinned gumfoot anchors on floor"
    assert np.all((data["pin_break"][gum_pins] > 0.0)
                  & (data["pin_break"][gum_pins] <= 0.15))

    frame_edges = data["edges"][data["silk_class"] == CONST["SILK_FRAME"]]
    frame_pts = np.unique(frame_edges)
    frame_pins = frame_pts[data["pin"][frame_pts]]
    assert np.all(data["pin_break"][frame_pins] == 0.0), (
        "frame anchors must be permanent"
    )

    assert deg3_frac >= 0.75, (
        "expected >=75%% degree-3 Y-junctions, got %.1f%%" % (deg3_frac * 100)
    )
    assert max_int_deg <= 5, "max interior valence %d > 5" % max_int_deg
    assert gum_count >= 2, "expected vertical gumfoot lines on corner+floor"
    assert span_ratio > 1.5, "expected heavy-tailed span ratio, got %.2f" % span_ratio

    print("[PASS] 1. Topology: deg3=%.1f%%, max_val=%d, gumfoot=%d, "
          "frame90/tangle50=%.2fx"
          % (deg3_frac * 100, max_int_deg, gum_count, span_ratio))
    return data


def bench_static_equilibrium(data):
    fdm_res = data["coarse"]["fdm_residual"]
    assert fdm_res < 0.02, "FDM force-balance residual %.4f >= 0.02" % fdm_res

    sim = CpuCobwebSolver(data, tension=1.0, stiffness=0.85)
    p0 = sim.pos.copy()
    for _ in range(10):
        sim.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                 gravity=(0.0, 0.0, -9.81), wind=(0.0, 0.0, 0.0),
                 turbulence=0.0)
    rms_drift = float(np.sqrt(np.mean(np.sum((sim.pos - p0) ** 2, axis=1))))
    assert rms_drift < 0.12, "frame-0->10 still-air drift %.4f too large" % rms_drift
    print("[PASS] 2. Static Equilibrium: FDM_res=%.2e, frame0->10 RMS=%.4f m"
          % (fdm_res, rms_drift))


def _make_single_span(n_seg, length=1.0, compliance=0.0012, rad=0.75,
                      hyst=0.65, yield_str=0.0):
    ts = np.linspace(0.0, 1.0, n_seg + 1)
    verts = np.stack([ts * length, np.zeros_like(ts), np.zeros_like(ts)], 1)
    edges = np.stack([np.arange(n_seg), np.arange(1, n_seg + 1)], 1)
    pin = np.zeros(n_seg + 1, dtype=np.bool_)
    pin[0] = True
    pin[-1] = True
    return {
        "verts": verts,
        "edges": edges,
        "pin": pin,
        "pin_break": np.zeros(n_seg + 1, dtype=np.float32),
        "rad_scale": np.full(n_seg + 1, rad, dtype=np.float32),
        "drag_scale": np.full(n_seg + 1, 1.0 / rad, dtype=np.float32),
        "silk_class": np.ones(n_seg, dtype=np.int32),
        "compliance": np.full(n_seg, compliance, dtype=np.float32),
        "tear_scale": np.full(n_seg, 2.0, dtype=np.float32),
        "yield_strain": np.full(n_seg, yield_str, dtype=np.float32),
        "hysteresis": np.full(n_seg, hyst, dtype=np.float32),
    }


def bench_discretization_invariance():
    def run_case(n_seg, iterations):
        d = _make_single_span(n_seg, length=1.0, compliance=0.00012,
                              rad=0.8, hyst=0.6)
        sim = CpuCobwebSolver(d, tension=1.0, stiffness=0.8, damping=0.98,
                              enable_tearing=False)
        for _ in range(48):
            sim.step(dt=1.0 / 24.0, substeps=4, iterations=iterations,
                     gravity=(0.0, 0.0, -9.81))
        # Fit parabolic apex sag from all interior nodes (so odd segment
        # counts without a vertex at x=0.5 are compared on the true curve)
        x = sim.pos[1:-1, 0]
        basis = 4.0 * x * (1.0 - x)
        sag = float(np.dot(-sim.pos[1:-1, 2], basis) / np.dot(basis, basis))
        # Mean horizontal cable tension T_x normalized by analytical catenary
        # load scaling W_free^(2/3) (since pinned endpoints absorb 1/N of the
        # lumped self-weight on an N-segment chain)
        ia_e, ib_e = sim.edges[:, 0], sim.edges[:, 1]
        evec = sim.pos[ib_e] - sim.pos[ia_e]
        Ls = np.linalg.norm(evec, axis=1)
        Tx = (np.maximum(Ls - sim.rest, 0.0) / (sim.comp_len / 0.8)) * (
            evec[:, 0] / np.maximum(Ls, 1e-9)
        )
        wf = float(np.sum(1.0 / sim.inv_mass[~sim.pin]))
        force_norm = float(np.mean(Tx)) / max(wf ** (2.0 / 3.0), 1e-9)
        return sag, force_norm

    # Compare cobweb_detail=2 (3 segs) vs cobweb_detail=5 (6 segs)
    sag_d2, f_d2 = run_case(n_seg=3, iterations=20)
    sag_d5, f_d5 = run_case(n_seg=6, iterations=20)
    # Compare iterations=12 vs iterations=32
    sag_i12, f_i12 = run_case(n_seg=4, iterations=12)
    sag_i32, f_i32 = run_case(n_seg=4, iterations=32)

    drift_detail_sag = abs(sag_d5 - sag_d2) / max(sag_d5, 1e-6)
    drift_detail_f = abs(f_d5 - f_d2) / max(f_d5, 1e-6)
    drift_iter_sag = abs(sag_i32 - sag_i12) / max(sag_i32, 1e-6)
    drift_iter_f = abs(f_i32 - f_i12) / max(f_i32, 1e-6)

    assert drift_detail_sag < 0.08, (
        "detail sag drift %.1f%% >= 8%% (d2=%.4f, d5=%.4f)"
        % (drift_detail_sag * 100, sag_d2, sag_d5)
    )
    assert drift_detail_f < 0.08, (
        "detail reaction force drift %.1f%% >= 8%% (d2=%.3f, d5=%.3f)"
        % (drift_detail_f * 100, f_d2, f_d5)
    )
    assert drift_iter_sag < 0.08, (
        "iter sag drift %.1f%% >= 8%% (i12=%.4f, i32=%.4f)"
        % (drift_iter_sag * 100, sag_i12, sag_i32)
    )
    assert drift_iter_f < 0.08, (
        "iter reaction force drift %.1f%% >= 8%% (i12=%.3f, i32=%.3f)"
        % (drift_iter_f * 100, f_i12, f_i32)
    )
    print("[PASS] 3. Discretization Invariance: detail_sag=%.2f%%, "
          "detail_force=%.2f%%, iter_sag=%.2f%%, iter_force=%.2f%%"
          % (drift_detail_sag * 100, drift_detail_f * 100,
             drift_iter_sag * 100, drift_iter_f * 100))


def bench_snap_recoil():
    # Pre-tensioned 1.0 m strand (rest 0.85 m -> 17.6% stretch); sever right pin
    d = _make_single_span(n_seg=6, length=1.0, compliance=0.0005,
                          rad=0.65, hyst=0.70, yield_str=0.08)
    sim = CpuCobwebSolver(d, tension=1.0, stiffness=0.85, damping=0.99,
                          enable_tearing=False)
    sim.rest *= 0.85
    sim.pin[-1] = False  # snap!

    tip_vx = []
    tip_ke = []
    for _ in range(32):
        sim.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                 gravity=(0.0, 0.0, 0.0))
        v = (sim.pos[-1] - sim.prev[-1]) / sim.last_h_dt
        tip_vx.append(float(v[0]))
        tip_ke.append(0.5 * float(np.dot(v, v)))

    peak_ke = max(tip_ke)
    peak_idx = tip_ke.index(peak_ke)
    # Count velocity sign reversals (overshoot half-cycles) while speed > 5% peak
    v_thresh = math.sqrt(2.0 * peak_ke) * 0.05
    sig_signs = [1 if vx > 0 else -1 for vx in tip_vx if abs(vx) > v_thresh]
    reversals = sum(1 for a, b in zip(sig_signs, sig_signs[1:]) if a != b)

    # Energy remaining 6 frames (~0.25 s) after peak recoil
    after_idx = min(peak_idx + 6, len(tip_ke) - 1)
    dissipated = 1.0 - (tip_ke[after_idx] / max(peak_ke, 1e-12))

    assert dissipated > 0.60, (
        "expected >60%% recoil KE dissipation, got %.1f%%" % (dissipated * 100)
    )
    assert reversals <= 2, (
        "expected <=2 recoil half-cycles, got %d (elastic ringing)" % reversals
    )
    print("[PASS] 4. Snap-Recoil Hysteresis: dissipated=%.1f%%, "
          "half_cycles=%d" % (dissipated * 100, reversals))


def bench_cranford_damage(data):
    sim = CpuCobwebSolver(data, tension=1.0, stiffness=0.85, damping=0.99,
                          tear_threshold=1.5, enable_tearing=True)
    frame_edges = data["silk_class"] == CONST["SILK_FRAME"]
    frame_pts = np.unique(data["edges"][frame_edges])
    frame_pin_idx = frame_pts[data["pin"][frame_pts]]
    weak_pin_idx = np.flatnonzero(data["pin"] & (data["pin_break"] > 0.0))

    # Pick a lower-interior region where tangle + gumfoot lines pass and sweep
    # a 0.36 m sphere straight through ~15% of the web volume
    free_pts = sim.pos[~sim.pin]
    center0 = np.percentile(free_pts, [35, 35, 25], axis=0)
    c_start = np.array([center0[0, 0] - 0.5, center0[1, 1], center0[2, 2]])
    c_end = np.array([center0[0, 0] + 0.7, center0[1, 1] + 0.4, center0[2, 2] - 0.25])

    steps = 18
    for f in range(steps):
        u = f / max(steps - 1, 1)
        sc = c_start * (1.0 - u) + c_end * u
        sim.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                 gravity=(0.0, 0.0, -9.81), sphere=(sc[0], sc[1], sc[2], 0.36))

    # Frame anchor survival: still pinned AND has >= 1 intact incident edge
    intact_frame_anchors = 0
    for i in frame_pin_idx:
        if not sim.pin[i]:
            continue
        if any(not sim.broken[e] for e, _ in sim.adj[i]):
            intact_frame_anchors += 1
    frame_survival = intact_frame_anchors / max(len(frame_pin_idx), 1)
    popped_weak = int(np.sum(~sim.pin[weak_pin_idx])) if len(weak_pin_idx) else 0
    torn_tangle = int(np.sum(sim.broken[~frame_edges]))

    assert frame_survival >= 0.70, (
        "frame anchor survival %.1f%% < 70%%" % (frame_survival * 100)
    )
    assert (popped_weak + torn_tangle) > 0, (
        "expected sacrificial gumfoot/tangle release during collider sweep"
    )
    print("[PASS] 5. Cranford Damage Robustness: frame_survival=%.1f%%, "
          "weak_pins_popped=%d, sacrificial_tears=%d"
          % (frame_survival * 100, popped_weak, torn_tangle))


def bench_aerodynamics():
    # (a) Divergence-free check of 3D curl noise
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.0, 3.0, size=(120, 3))
    eps = 1e-3
    ux_p = curl_wind_np(pts + [eps, 0, 0], 1.2)[:, 0]
    ux_m = curl_wind_np(pts - [eps, 0, 0], 1.2)[:, 0]
    uy_p = curl_wind_np(pts + [0, eps, 0], 1.2)[:, 1]
    uy_m = curl_wind_np(pts - [0, eps, 0], 1.2)[:, 1]
    uz_p = curl_wind_np(pts + [0, 0, eps], 1.2)[:, 2]
    uz_m = curl_wind_np(pts - [0, 0, eps], 1.2)[:, 2]
    div = (ux_p - ux_m + uy_p - uy_m + uz_p - uz_m) / (2.0 * eps)
    curl_rms = float(np.sqrt(np.mean(np.sum(curl_wind_np(pts, 1.2) ** 2, 1))))
    rel_div = float(np.mean(np.abs(div))) / max(curl_rms, 1e-6)
    assert rel_div < 0.02, "curl field not divergence-free (rel_div=%.4f)" % rel_div

    # (b) Spatial velocity autocorrelation at r = 0.15 m (within one eddy scale)
    r = 0.15
    u0 = curl_wind_np(pts, 1.2)
    u1 = curl_wind_np(pts + np.array([r, 0.0, 0.0]), 1.2)
    u0c = u0 - u0.mean(axis=0)
    u1c = u1 - u1.mean(axis=0)
    corr = float(np.sum(u0c * u1c) / math.sqrt(
        max(float(np.sum(u0c * u0c) * np.sum(u1c * u1c)), 1e-12)))

    # Contrast with old white-noise hash n1
    def old_n1(P, t, seed):
        s = np.sin(P @ np.array([12.9898, 78.233, 37.719]) + t * 2.1 + seed) * 43758.5453
        return np.mod(s, 1.0) * 2.0 - 1.0

    w0 = np.stack([old_n1(pts, 1.2, s) for s in (0.0, 17.0, 39.0)], 1)
    w1 = np.stack([old_n1(pts + [r, 0, 0], 1.2, s) for s in (0.0, 17.0, 39.0)], 1)
    w0c, w1c = w0 - w0.mean(0), w1 - w1.mean(0)
    old_corr = float(np.sum(w0c * w1c) / math.sqrt(
        max(float(np.sum(w0c * w0c) * np.sum(w1c * w1c)), 1e-12)))

    assert corr > 0.70, "curl wind autocorrelation %.3f <= 0.70" % corr
    assert abs(old_corr) < 0.25, "sanity: old white-noise should be uncorrelated"

    # (c) Slender-body 2:1 normal-vs-tangential drag decay test
    d = _make_single_span(n_seg=4, length=1.0, compliance=0.001, rad=1.0)
    d["pin"][:] = False  # free-floating horizontal filament along +X
    sim = CpuCobwebSolver(d, tension=1.0, stiffness=0.8, damping=1.0,
                          enable_tearing=False)
    h_dt = (1.0 / 24.0) / 4.0
    # Launch with equal parallel (vx=1.0) and perpendicular (vz=1.0) speed
    sim.prev = sim.pos - np.array([[1.0, 0.0, 1.0]]) * h_dt
    sim.step(dt=1.0 / 24.0, substeps=4, iterations=1,
             gravity=(0.0, 0.0, 0.0), wind=(0.0, 0.0, 0.0), turbulence=0.0)
    v_end = (sim.pos[2] - sim.prev[2]) / sim.last_h_dt
    decay_par = -math.log(max(float(v_end[0]), 1e-9))
    decay_perp = -math.log(max(float(v_end[2]), 1e-9))
    ratio = decay_perp / max(decay_par, 1e-9)
    assert abs(ratio - 2.0) < 0.05, (
        "expected 2:1 slender-body drag ratio, got %.3f" % ratio
    )
    print("[PASS] 6. Aerodynamics: rel_div=%.4f, R(0.15m)=%.3f (old=%.3f), "
          "k_perp/k_par=%.3f" % (rel_div, corr, old_corr, ratio))


def bench_glsl_and_deteriorate(data):
    # Audit all GLSL kernels for <=8 push constants and <=8 image bindings
    kernels = {
        "_INTEGRATE":    (GPU["_INTEGRATE"],    5),
        "_ZERO_LAM":     (GPU["_ZERO_LAM"],     1),
        "_SOLVE_COLOR":  (GPU["_SOLVE_COLOR"],  7),
        "_COLLIDE":      (GPU["_COLLIDE"],      3),
        "_BREAK_PINS":   (GPU["_BREAK_PINS"],   6),
        "_SOLVE":        (GPU["_SOLVE"],        7),
        "_FOLLOW":       (GPU["_FOLLOW"],       2),
        "_ANCHOR":       (GPU["_ANCHOR"],       3),
        "_TEAR":         (GPU["_TEAR"],         3),
        "_TENSION":      (GPU["_TENSION"],      6),
    }
    img_re = re.compile(r"\bimage(?:Load|Store)\s*\(\s*([A-Za-z_]\w*)")
    for name, (src, expected_imgs) in kernels.items():
        pnames = GPU["_push_names"](src)
        assert len(pnames) <= 8, "%s exceeds 8 push constants: %s" % (name, pnames)
        code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", src, flags=re.S)
        imgs = set(img_re.findall(code))
        assert len(imgs) <= 8, "%s exceeds 8 OpenGL images: %s" % (name, imgs)
        assert len(imgs) == expected_imgs, (
            "%s image count mismatch: found %d (%s), expected %d"
            % (name, len(imgs), sorted(imgs), expected_imgs)
        )

    # Topology-aware deterioration test
    edges = data["edges"]
    n = len(data["verts"])
    counts = np.zeros(n, dtype=np.int64)
    np.add.at(counts, edges[:, 0], 1)
    np.add.at(counts, edges[:, 1], 1)
    pin_f = data["pin"].astype(np.float32)
    brk, pin_out = GPU["_deteriorate_cobweb"](
        edges, counts, data["silk_class"], pin_f, data["pin_break"], 0.4, 123
    )
    frame_mask = data["silk_class"] == CONST["SILK_FRAME"]
    assert np.all(brk[frame_mask] < 0.5), "deteriorate must preserve frame cables"
    assert brk.sum() > 0, "expected non-frame span cuts"
    # Whole-span cuts: fraction of torn edges should be roughly deteriorate / (detail+1),
    # far lower than naive per-edge 40% chopping
    torn_frac = float(brk[~frame_mask].mean())
    assert torn_frac < 0.20, (
        "expected whole-span single cuts (<20%% edges), got %.1f%%"
        % (torn_frac * 100)
    )
    print("[PASS] 7. GLSL Audit & Deterioration: all %d kernels <=8 imgs & "
          "<=8 push constants, span_cut_edge_frac=%.1f%%"
          % (len(kernels), torn_frac * 100))


if __name__ == "__main__":
    cobweb = bench_topology()
    bench_static_equilibrium(cobweb)
    bench_discretization_invariance()
    bench_snap_recoil()
    bench_cranford_damage(cobweb)
    bench_aerodynamics()
    bench_glsl_and_deteriorate(cobweb)
    print("ALL BENCHMARKS PASSED")
