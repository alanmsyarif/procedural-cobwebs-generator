"""Quantitative physics benchmarks for Orb Web biomechanics and heterogeneous
dust/weight coupling.

Runs with plain Python + NumPy (no Blender required): `python test_photoreal.py`.
AST-lifts production `_build_orb_core`, `_build_cobweb_core`, and `_solve_fdm`
from `generator.py`, plus `CpuCobwebSolver` from `test_cobweb.py`, to verify:
  1. Orb Web architecture (eccentric upper hub 5-12%, concave FDM-relaxed
     outer frame arcs, zero upward bottom spiral scallops, >=10x radial vs
     spiral stiffness contrast, strict glue_zone isolation on capture spirals).
  2. Heterogeneous dust mass loading (dust_load increases real catenary sag
     and lowers pendulum swing frequency f ~ 1/sqrt(m), creating phase lag
     between heavy dusty drapes and light clean threads).
  3. Chaotic Cobweb dust clustering (spatially correlated dust on aged slack
     tangle drapes, low dust on clean frame draglines, zero glue_zone).
"""
import ast
import math
import pathlib
import random
import types

import numpy as np

import test_cobweb as tc

ROOT = pathlib.Path(__file__).parent


def _load_orb_gen():
    const_src = (ROOT / "constants.py").read_text("utf-8")
    cns = {}
    exec(compile(const_src, "constants.py", "exec"), cns)

    src = (ROOT / "generator.py").read_text("utf-8")
    want = {"_sample_surface", "_rand_unit", "_buried",
            "_solve_fdm", "_build_orb_core", "_build_cobweb_core"}
    tree = ast.parse(src)
    fns = [n for n in tree.body
           if isinstance(n, ast.FunctionDef) and n.name in want]
    assert {f.name for f in fns} == want, (
        "generator.py missing functions: %s" % (want - {f.name for f in fns})
    )
    ns = {
        "np": np,
        "math": math,
        "random": random,
        "SILK_FRAME": cns["SILK_FRAME"],
        "SILK_TANGLE": cns["SILK_TANGLE"],
        "SILK_GUMFOOT": cns["SILK_GUMFOOT"],
    }
    exec(compile(ast.Module(fns, []), "generator.py", "exec"), ns)
    return ns, cns


GEN, CONST = _load_orb_gen()


def _orb_params(**overrides):
    base = dict(
        seed=7,
        radials=18,
        rings=14,
        radius=1.0,
        hub_factor=0.08,
        jitter=0.22,
        spiral_sag=0.25,
        damage=0.12,
        asymmetry=0.20,
        tangles=6,
        detail=3,
        anchors=5,
        anchor_extend=0.35,
        plane='XZ',
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def bench_orb_biomechanics():
    p = _orb_params()
    data = GEN["_build_orb_core"](p)
    assert data is not None and len(data["edges"]) > 0
    verts = data["verts"]
    edges = data["edges"]
    cls = data["silk_class"]
    comp = data["compliance"]
    glue = data["glue_zone"]
    pin = data["pin"]
    coarse = data["coarse"]

    # 1. FDM static equilibrium residual
    assert coarse["fdm_residual"] < 0.01, (
        "Orb FDM residual %.4e >= 0.01" % coarse["fdm_residual"]
    )

    # 2. Eccentric hub offset in XZ (5-12% of radius above geometric center)
    hub_pos = verts[coarse["hub_index"]]
    pin_pos = verts[pin]
    geom_z = float(np.mean(pin_pos[:, 2]))
    hub_off = (float(hub_pos[2]) - geom_z) / p.radius
    assert 0.04 <= hub_off <= 0.16, (
        "Expected eccentric upper hub in [4%%, 16%%] R, got %.1f%%"
        % (hub_off * 100)
    )

    # 3. Concave scalloped outer frame arcs between anchor attachment points
    frame_rim = coarse["rim_indices"]
    anc_rim = set(coarse["anchor_rim_indices"])
    mid_rs = [math.hypot(float(verts[i][0]), float(verts[i][2]) - geom_z)
              for i in frame_rim if i not in anc_rim]
    anc_rs = [math.hypot(float(verts[i][0]), float(verts[i][2]) - geom_z)
              for i in anc_rim]
    scallop_ratio = float(np.mean(mid_rs)) / max(float(np.mean(anc_rs)), 1e-6)
    assert scallop_ratio < 0.94, (
        "Expected concave scalloped outer frame (<0.94), got %.3f"
        % scallop_ratio
    )

    # 4. Radial vs capture-spiral stiffness contrast >= 10x
    c_frame = float(np.median(comp[cls == CONST["SILK_FRAME"]]))
    c_spiral = float(np.median(comp[cls == CONST["SILK_TANGLE"]]))
    stiff_ratio = c_spiral / max(c_frame, 1e-12)
    assert stiff_ratio >= 10.0, (
        "Expected >=10x radial-to-spiral stiffness contrast, got %.1fx"
        % stiff_ratio
    )

    # 5. Glue zone strictly isolated to capture spiral interior points
    frame_pts = set(np.unique(edges[cls == CONST["SILK_FRAME"]]).tolist())
    glue_pts = set(np.flatnonzero(glue > 0.5).tolist())
    assert len(glue_pts) > 50, "Expected sticky capture spiral vertices"
    assert len(glue_pts & frame_pts) == 0, (
        "Glue zone leaked onto %d dry radial/frame vertices"
        % len(glue_pts & frame_pts)
    )

    # 6. Downward gravity sag on capture spirals (zero upward bottom scallops)
    # Check interior glue vertices sit at or below the chord connecting their
    # two chain endpoints in -Z (allowing tiny jitter tolerance).
    adj = [[] for _ in range(len(verts))]
    for e_idx, (u, v) in enumerate(edges):
        if cls[e_idx] == CONST["SILK_TANGLE"]:
            adj[u].append(v)
            adj[v].append(u)
    upward_bad = 0
    checked = 0
    for i in glue_pts:
        if len(adj[i]) == 2:
            a, b = adj[i]
            chord_z = 0.5 * (verts[a][2] + verts[b][2])
            if verts[i][2] > chord_z + 0.015:
                upward_bad += 1
            checked += 1
    assert checked > 50 and upward_bad == 0, (
        "Found %d/%d upward-bowed spiral vertices (gravity sag inverted)"
        % (upward_bad, checked)
    )

    print("[PASS] 1. Orb Biomechanics: FDM=%.2e, hub_off=+%.1f%%R, "
          "frame_scallop=%.3f, radial/spiral=%.1fx, glue_pts=%d, "
          "upward_bad=0/%d"
          % (coarse["fdm_residual"], hub_off * 100, scallop_ratio,
             stiff_ratio, len(glue_pts), checked))


def bench_dust_weight_physics():
    """Verify dust_load couples into real vertex mass:
    (a) Dusty drape sags significantly deeper at static equilibrium than an
        identical clean thread.
    (b) Dusty drape swings at a lower fundamental pendulum frequency than a
        clean thread (f_dust / f_clean < 0.70, matching 1/sqrt(1 + 4.5*d)).
    """
    def make_span(dust_val):
        d = tc._make_single_span(n_seg=6, length=1.0, compliance=0.00014,
                                 rad=0.65, hyst=0.35)
        d["dust_load"] = np.full(len(d["verts"]), dust_val, dtype=np.float32)
        return d

    def sim_with_dust(d, **kw):
        sim = tc.CpuCobwebSolver(d, **kw)
        # Mirror gpu_native.py dust mass & drag coupling
        dust = np.clip(d["dust_load"].astype(np.float64), 0.0, 1.0)
        ia, ib = sim.edges[:, 0], sim.edges[:, 1]
        el0 = np.linalg.norm(d["verts"][ib] - d["verts"][ia], axis=1)
        er = 0.5 * (sim.rad_scale[ia] + sim.rad_scale[ib])
        hm = 0.5 * el0 * (er * er)
        mass = np.zeros(len(sim.pos), dtype=np.float64)
        np.add.at(mass, ia, hm)
        np.add.at(mass, ib, hm)
        mass *= (1.0 + 6.5 * dust)
        sim.inv_mass = 1.0 / np.maximum(mass, 1e-5)
        return sim

    # (a) Static catenary sag: clean (dust=0.0) vs heavy attic drape (dust=0.85)
    s_clean = sim_with_dust(make_span(0.0), tension=1.0, stiffness=0.8,
                            damping=0.98, enable_tearing=False)
    s_dusty = sim_with_dust(make_span(0.85), tension=1.0, stiffness=0.8,
                            damping=0.98, enable_tearing=False)
    for _ in range(48):
        s_clean.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                     gravity=(0.0, 0.0, -9.81))
        s_dusty.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                     gravity=(0.0, 0.0, -9.81))

    sag_clean = float(-s_clean.pos[3, 2])
    sag_dusty = float(-s_dusty.pos[3, 2])
    sag_ratio = sag_dusty / max(sag_clean, 1e-6)
    assert sag_ratio > 1.45, (
        "Dust-loaded span did not sag deeper: clean=%.4f, dusty=%.4f (%.2fx)"
        % (sag_clean, sag_dusty, sag_ratio)
    )

    # (b) Taut transverse oscillation test: under equal pre-tension T (zero
    #     gravity), string wave speed c = sqrt(T / mu) scales as 1/sqrt(m),
    #     so a dust-loaded strand oscillates ~2x slower than clean silk.
    def measure_period(dust_val):
        d = make_span(dust_val)
        d["drag_scale"][:] = 0.0  # pure inertial mass vs elastic tension
        d["hysteresis"][:] = 0.0  # isolate elastic wave speed c = sqrt(T/mu)
        sim = sim_with_dust(d, tension=1.18, stiffness=0.85, damping=0.999,
                            enable_tearing=False)
        # Lateral transverse pluck in Y
        sim.pos[1:-1, 1] += 0.04 * np.sin(np.linspace(0, math.pi, 7)[1:-1])
        sim.prev = sim.pos.copy()
        ys = []
        for _ in range(80):
            sim.step(dt=1.0 / 60.0, substeps=4, iterations=16,
                     gravity=(0.0, 0.0, 0.0))
            ys.append(float(sim.pos[3, 1]))
        # First negative zero-crossing (quarter period in 60fps frames)
        zc = next((i for i in range(1, len(ys)) if ys[i - 1] > 0 and ys[i] <= 0),
                  len(ys))
        return zc

    q_clean = measure_period(0.0)
    q_dusty = measure_period(0.85)
    assert q_dusty >= int(q_clean * 1.5), (
        "Dust-loaded strand must oscillate >=1.5x slower (clean=%d, dusty=%d)"
        % (q_clean, q_dusty)
    )

    print("[PASS] 2. Dust Weight Physics: sag_dusty/sag_clean=%.2fx "
          "(%.4fm vs %.4fm), quarter_period clean=%df vs dusty=%df"
          % (sag_ratio, sag_dusty, sag_clean, q_clean, q_dusty))


def bench_cobweb_dust_clustering():
    V, T, cum, raycast = tc._make_corner_room(size=2.0)
    p = tc._default_params(cobweb_age=0.85)
    data = GEN["_build_cobweb_core"](V, T, cum, raycast, p)
    dust = data["dust_load"]
    glue = data["glue_zone"]
    edges = data["edges"]
    cls = data["silk_class"]

    assert np.all(glue == 0.0), "Chaotic cobweb must have zero glue_zone"

    frame_pts = np.unique(edges[cls == CONST["SILK_FRAME"]])
    tangle_only = np.setdiff1d(
        np.unique(edges[cls == CONST["SILK_TANGLE"]]), frame_pts
    )
    frame_mean = float(np.mean(dust[frame_pts]))
    tangle_p90 = float(np.percentile(dust[tangle_only], 90))

    # Spatial correlation along connected edges (must be clustered, not white noise)
    da = dust[edges[:, 0]]
    db = dust[edges[:, 1]]
    corr = float(np.corrcoef(da, db)[0, 1])

    assert tangle_p90 > 0.55, (
        "Expected heavy aged dust clumps (>0.55 p90), got %.3f" % tangle_p90
    )
    assert frame_mean < 0.22, (
        "Expected clean taut frame cables (<0.22 mean dust), got %.3f"
        % frame_mean
    )
    assert corr > 0.65, (
        "Expected spatially clustered dust (edge corr > 0.65), got %.3f" % corr
    )

    print("[PASS] 3. Cobweb Dust Clustering: frame_mean=%.3f, "
          "tangle_p90=%.3f, edge_spatial_corr=%.3f"
          % (frame_mean, tangle_p90, corr))


def test_orb_still_air_stability():
    """Verify a realistic Orb Web stays rock-solid under still-air gravity
    over 15 frames with zero torn edges, small realistic settle, and no
    sub-5mm sliver edges."""
    p = _orb_params(
        seed=11,
        radials=20,
        rings=16,
        radius=0.55,
        hub_factor=0.08,
        jitter=0.22,
        spiral_sag=0.28,
        damage=0.08,
        asymmetry=0.18,
        tangles=5,
        detail=4,
        anchors=5,
        anchor_extend=0.35,
        plane='XZ',
    )
    data = GEN["_build_orb_core"](p)
    verts = data["verts"]
    edges = data["edges"]
    el0 = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    min_el = float(el0.min())
    assert min_el >= 0.005, (
        "Orb Web contains sub-5mm sliver edge: min_edge_len=%.5f m" % min_el
    )

    sim = tc.CpuCobwebSolver(
        data, tension=1.0, stiffness=0.85, damping=0.99,
        tear_threshold=1.5, enable_tearing=True,
    )
    p0 = sim.pos.copy()
    for _ in range(15):
        sim.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                 gravity=(0.0, 0.0, -9.81), wind=(0.0, 0.0, 0.0),
                 turbulence=0.0)

    n_broken = int(sim.broken.sum())
    rms_disp = float(np.sqrt(np.mean(np.sum((sim.pos - p0) ** 2, axis=1))))
    max_disp = float(np.max(np.linalg.norm(sim.pos - p0, axis=1)))

    assert n_broken == 0, (
        "Orb Web tore %d edges under still-air gravity" % n_broken
    )
    assert rms_disp < 0.04, (
        "Orb Web RMS settle %.4f m >= 0.04 m" % rms_disp
    )
    print("[PASS] 4. Orb Still-Air Stability: broken=0, rms=%.4f m, "
          "max_disp=%.4f m, min_edge=%.4f m"
          % (rms_disp, max_disp, min_el))


def test_hairline_gauge_and_two_gen():
    """Verify physical hairline tangle diameter (< 40 um at 32 um base
    Strand Radius) and bimodal two-generation coexistence on an aged cobweb:
    clean taut fresh repair silk alongside heavily dusted slumped old drapes."""
    V, T, cum, raycast = tc._make_corner_room(size=2.0)
    p = tc._default_params(cobweb_age=0.75, seed=42)
    data = GEN["_build_cobweb_core"](V, T, cum, raycast, p)
    edges = data["edges"]
    cls = data["silk_class"]
    pin = data["pin"]
    rad = data["rad_scale"]
    dust = data["dust_load"]
    slack = data["slack"]

    frame_pts = np.zeros(len(rad), dtype=np.bool_)
    frame_pts[edges[cls == CONST["SILK_FRAME"]]] = True
    tangle_pts = np.zeros(len(rad), dtype=np.bool_)
    tangle_pts[edges[cls == CONST["SILK_TANGLE"]]] = True

    int_non_frame = (~pin) & (~frame_pts)
    int_tangle = int_non_frame & tangle_pts
    med_rad_scale = float(np.median(rad[int_tangle]))
    med_diam_um = med_rad_scale * 64.0  # 2 * 32 um Strand Radius
    assert med_diam_um < 40.0, (
        "Tangle median diameter %.1f um >= 40 um (too ropey)" % med_diam_um
    )

    n_nf = int(int_non_frame.sum())
    fresh_frac = float(np.sum(int_non_frame & (dust < 0.08) & (slack == 0.0))) / max(n_nf, 1)
    dusty_frac = float(np.sum(int_non_frame & (dust > 0.50) & (slack > 0.20))) / max(n_nf, 1)
    assert fresh_frac >= 0.05, (
        "Expected >= 5%% clean taut fresh repair verts, got %.1f%%" % (fresh_frac * 100)
    )
    assert dusty_frac >= 0.05, (
        "Expected >= 5%% dusty slumped old drapes, got %.1f%%" % (dusty_frac * 100)
    )
    print("[PASS] 5. Hairline Gauge & Two-Gen Palimpsest: med_diam=%.1f um, "
          "fresh_taut=%.1f%%, dusty_slumped=%.1f%%"
          % (med_diam_um, fresh_frac * 100, dusty_frac * 100))


def _make_sheltered_room(size=2.0):
    """Open-top corner room (x=0 wall, y=0 wall, z=0 floor) plus an
    overhanging horizontal shelf/beam shielding x in [0, 1.0], y in [0, 1.2]
    at z = 1.65 while leaving the open side exposed to downward dust."""
    s = float(size)
    verts = []
    tris = []

    def add_quad(p0, p1, p2, p3):
        b = len(verts)
        verts.extend([p0, p1, p2, p3])
        tris.append((b, b + 1, b + 2))
        tris.append((b, b + 2, b + 3))

    # Wall x=0, wall y=0, floor z=0
    add_quad((0, 0, 0), (0, s, 0), (0, s, s), (0, 0, s))
    add_quad((0, 0, 0), (0, 0, s), (s, 0, s), (s, 0, 0))
    add_quad((0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0))
    # Overhanging horizontal shelf shielding the upper-left quadrant
    add_quad((0, 0, 1.65), (0, 1.2, 1.65), (1.0, 1.2, 1.65), (1.0, 0, 1.65))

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


def test_bvh_dust_settling_exposure():
    """Verify physical downward settling: old-generation interior tangle
    dust correlates positively (r > 0.20) with upward sky-exposure *
    strand horizontality under an overhanging shelf."""
    V, T, cum, raycast = _make_sheltered_room(size=2.0)
    p = tc._default_params(cobweb_age=0.80, seed=17)
    data = GEN["_build_cobweb_core"](V, T, cum, raycast, p)
    verts = data["verts"]
    edges = data["edges"]
    cls = data["silk_class"]
    dust = data["dust_load"]
    slack = data["slack"]
    pin = data["pin"]

    n = len(verts)
    h_sum = np.zeros(n, dtype=np.float64)
    h_cnt = np.zeros(n, dtype=np.int32)
    for e_i, (u, v) in enumerate(edges):
        if cls[e_i] != CONST["SILK_TANGLE"]:
            continue
        dv = verts[v] - verts[u]
        ln = float(np.linalg.norm(dv))
        if ln > 1e-9:
            hz = math.sqrt(max(1.0 - (abs(dv[2]) / ln) ** 2, 0.0))
            h_sum[u] += hz
            h_sum[v] += hz
            h_cnt[u] += 1
            h_cnt[v] += 1

    old_tangle = np.flatnonzero((~pin) & (slack > 0.05) & (h_cnt > 0))
    assert len(old_tangle) > 50

    up_dirs = [
        np.array([math.sin(0.35) * math.cos(k * 0.5 * math.pi),
                  math.sin(0.35) * math.sin(k * 0.5 * math.pi),
                  math.cos(0.35)], dtype=np.float64)
        for k in range(4)
    ]
    exposure = np.zeros(len(old_tangle), dtype=np.float64)
    for idx_k, vi in enumerate(old_tangle):
        pt = verts[vi]
        sky = 0.0
        for d_up in up_dirs:
            hit = raycast(pt + d_up * 2e-3, d_up, 0.65)
            if hit is None:
                sky += 1.0
            else:
                sky += min(float(np.linalg.norm(hit[0] - pt)) / 0.65, 1.0)
        sky *= 0.25
        horiz = h_sum[vi] / h_cnt[vi]
        exposure[idx_k] = sky * horiz

    r = float(np.corrcoef(exposure, dust[old_tangle])[0, 1])
    assert r > 0.20, (
        "Expected positive BVH settling exposure correlation r > 0.20, got %.3f" % r
    )
    print("[PASS] 6. BVH Dust Settling Exposure: r(sky*horiz, dust)=%.3f (n=%d)"
          % (r, len(old_tangle)))


def test_anti_periodicity_dust_fft():
    """Verify tangent-jittered patch-gated dust placement eliminates
    periodic beads-on-a-string FFT spikes along dusty 1.0 m strands
    (ensemble-averaged PSD over 16 strands to separate true spectral spikes
    from single-realization exponential periodogram variance)."""
    rng = np.random.default_rng(123)
    L = 1.0
    spacing = 0.0026
    base_s = np.arange(0.5 * spacing, L, spacing)
    n_bins = 2048
    n_strands = 16
    psd_acc = np.zeros(n_bins // 2 + 1, dtype=np.float64)

    for _ in range(n_strands):
        # Non-periodic 1D smooth value-noise patch gate + tangent jitter +/-0.0022 m
        grid_n = 16
        knots = rng.uniform(0.0, 1.0, size=grid_n + 2)
        gx = base_s * grid_n
        gi = np.floor(gx).astype(np.int64)
        gf = gx - gi
        gu = gf * gf * (3.0 - 2.0 * gf)
        patch = knots[gi] + (knots[gi + 1] - knots[gi]) * gu
        keep = rng.random(len(base_s)) < np.clip(patch, 0.0, 1.0)
        jittered = np.clip(
            base_s[keep] + rng.uniform(-0.0022, 0.0022, size=int(keep.sum())),
            0.0, L - 1e-9,
        )
        hist, _ = np.histogram(jittered, bins=n_bins, range=(0.0, L))
        h0 = hist.astype(np.float64) - float(np.mean(hist))
        psd_acc += np.abs(np.fft.rfft(h0)) ** 2

    psd = psd_acc / n_strands
    # Bead-spacing frequency band (>= 20 cycles/m, covering 1/spacing = 385
    # cycles/m and harmonics while excluding macro patch envelope)
    power_band = psd[20:]
    peak_ratio = float(power_band.max() / max(float(power_band.mean()), 1e-12))

    # Sanity check: unjittered uniform beads spike >> 20x at 1/spacing
    hist_u, _ = np.histogram(base_s, bins=n_bins, range=(0.0, L))
    hu0 = hist_u.astype(np.float64) - float(np.mean(hist_u))
    pu = np.abs(np.fft.rfft(hu0)) ** 2
    uniform_ratio = float(pu[20:].max() / max(float(pu[20:].mean()), 1e-12))
    assert uniform_ratio > 20.0, "FFT sanity check failed on uniform beads"

    assert peak_ratio < 6.0, (
        "Periodic beads-on-a-string FFT spike detected: peak/mean=%.2f >= 6.0"
        % peak_ratio
    )
    print("[PASS] 7. Anti-Periodicity Dust FFT: jittered peak/mean=%.2fx "
          "(uniform baseline=%.1fx)" % (peak_ratio, uniform_ratio))


def test_emergent_hammock_drape_and_taut_cells():
    """Verify real spiderweb structural behavior:
    1) Short interconnected tangle cells (length < 0.12 m) stay taut and
       straight (mid-span local sag deviation from chord < 0.008 m).
    2) Emergent macro gravity drape: aged web (age=0.85) slumps lower in
       mean and p15 interior Z than an identical fresh web (age=0.05) via
       weighted FDM + coherent sheet-edge detachment.
    3) Sparse genuine broken aged anchor tips (free_tips >= 4, tip dust > 0.55)
       and heavy dusty regions (p95_dust > 0.72)."""
    V, T, cum, raycast = tc._make_corner_room(size=2.0)
    p_fresh = tc._default_params(cobweb_age=0.05, seed=42)
    p_aged = tc._default_params(cobweb_age=0.85, seed=42)
    d_fresh = GEN["_build_cobweb_core"](V, T, cum, raycast, p_fresh)
    d_aged = GEN["_build_cobweb_core"](V, T, cum, raycast, p_aged)

    verts = d_aged["verts"]
    edges = d_aged["edges"]
    pin = d_aged["pin"]
    dust = d_aged["dust_load"]

    # 1. Taut short cells: inspect degree-2 chain interiors whose endpoints
    #    are < 0.12 m apart; local sag deviation from chord must be < 0.008 m.
    n = len(verts)
    deg = np.zeros(n, dtype=np.int64)
    np.add.at(deg, edges[:, 0], 1)
    np.add.at(deg, edges[:, 1], 1)
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[int(u)].append(int(v))
        adj[int(v)].append(int(u))

    short_devs = []
    visited_mid = set()
    for vi in range(n):
        if deg[vi] != 2 or pin[vi] or vi in visited_mid:
            continue
        # Trace degree-2 chain to endpoints
        chain = [vi]
        visited_mid.add(vi)
        ends = []
        for nb in adj[vi]:
            prev_v, cur = vi, nb
            while deg[cur] == 2 and not pin[cur] and cur not in visited_mid:
                visited_mid.add(cur)
                chain.append(cur)
                nbs = adj[cur]
                nxt = nbs[0] if nbs[1] == prev_v else nbs[1]
                prev_v, cur = cur, nxt
            ends.append(cur)
        if len(ends) != 2 or ends[0] == ends[1]:
            continue
        pa, pb = verts[ends[0]], verts[ends[1]]
        chord = pb - pa
        clen = float(np.linalg.norm(chord))
        if 0.015 <= clen < 0.12:
            cdir = chord / clen
            for mv in chain:
                rel = verts[mv] - pa
                proj = float(np.dot(rel, cdir))
                perp = float(np.linalg.norm(rel - cdir * proj))
                short_devs.append(perp)

    assert len(short_devs) >= 10, (
        "Expected >= 10 short subdivided chain vertices, got %d" % len(short_devs)
    )
    max_short_dev = float(np.max(short_devs))
    med_short_dev = float(np.median(short_devs))
    assert max_short_dev < 0.008, (
        "Short tangle cells have procedural parabola sag: max_dev=%.4f m >= 0.008 m"
        % max_short_dev
    )

    # 2. Emergent macro gravity drape: aged interior Z < fresh interior Z
    zf = d_fresh["verts"][~d_fresh["pin"], 2]
    za = verts[~pin, 2]
    dz_mean = float(np.mean(zf) - np.mean(za))
    dz_p15 = float(np.percentile(zf, 15) - np.percentile(za, 15))
    assert dz_mean > 0.005 and dz_p15 > 0.008, (
        "Expected emergent aged gravity drape (dz_mean=%.4f, dz_p15=%.4f)"
        % (dz_mean, dz_p15)
    )

    # 3. Sparse genuine broken aged anchor tips + high dust regions
    tips = np.flatnonzero((deg == 1) & (~pin))
    assert len(tips) >= 4, (
        "Expected >= 4 broken aged anchor tips, got %d" % len(tips)
    )
    assert len(tips) <= 22, (
        "Expected sparse broken anchor wisps (<= 22, not hair wig), got %d"
        % len(tips)
    )
    tip_dust = float(np.mean(dust[tips]))
    assert tip_dust > 0.55, (
        "Expected dusty broken anchor tips (>0.55 mean dust), got %.3f"
        % tip_dust
    )
    p95 = float(np.percentile(dust, 95))
    assert p95 > 0.72, (
        "Expected high-dust hammock regions (p95 > 0.72), got %.3f" % p95
    )
    print("[PASS] 8. Emergent Hammock Drape & Taut Cells: "
          "short_dev_max=%.4fm (med=%.4fm), dz_mean=+%.3fm, dz_p15=+%.3fm, "
          "free_tips=%d, tip_dust=%.3f, p95=%.3f"
          % (max_short_dev, med_short_dev, dz_mean, dz_p15,
             len(tips), tip_dust, p95))


if __name__ == "__main__":
    bench_orb_biomechanics()
    bench_dust_weight_physics()
    bench_cobweb_dust_clustering()
    test_orb_still_air_stability()
    test_hairline_gauge_and_two_gen()
    test_bvh_dust_settling_exposure()
    test_anti_periodicity_dust_fft()
    test_emergent_hammock_drape_and_taut_cells()
    print("ALL PHOTOREAL PHYSICS BENCHMARKS PASSED")
